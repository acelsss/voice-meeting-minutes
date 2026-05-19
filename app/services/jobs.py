import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, List, Optional

from fastapi import HTTPException

from app.config import settings
from app.models import JobDetail, JobSummary, ProcessResult
from app.services.asr import ASRError, create_transcriber
from app.services.audio import AudioProcessingError, convert_to_wav_16k_mono
from app.services.db import connect, hash_token, new_token, safe_filename, utc_now
from app.services.diarization import apply_speaker_diarization
from app.services.exports import create_docx_export, export_basename
from app.services.llm import LLMError, format_transcript, generate_minutes
from app.services.voiceprint import apply_voiceprint_matching, save_job_speaker_labels


_executor: Optional[ThreadPoolExecutor] = None
_executor_lock = threading.Lock()


def start_job_worker() -> None:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=max(settings.job_worker_count, 1))


def stop_job_worker() -> None:
    global _executor
    with _executor_lock:
        if _executor is not None:
            _executor.shutdown(wait=False, cancel_futures=False)
            _executor = None


def enqueue_job(job_id: str) -> None:
    start_job_worker()
    assert _executor is not None
    _executor.submit(process_job, job_id)


def create_job_record(user_id: str, filename: str, suffix: str) -> tuple[str, Path]:
    job_id = uuid.uuid4().hex
    job_dir = settings.upload_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source_path = job_dir / f"source{suffix}"
    wav_path = job_dir / "audio_16k_mono.wav"
    result_path = settings.result_dir / f"{job_id}.json"
    now = utc_now()
    with connect() as db:
        db.execute(
            """
            INSERT INTO jobs (
                id, user_id, filename, source_path, wav_path, result_path,
                status, stage, progress, message, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                user_id,
                filename,
                str(source_path),
                str(wav_path),
                str(result_path),
                "queued",
                "queued",
                5,
                "已上传，等待后台处理。",
                now,
                now,
            ),
        )
    return job_id, source_path


def process_job(job_id: str) -> None:
    try:
        row = get_job_row(job_id)
        if row is None:
            return
        _update_job(
            job_id,
            status="running",
            stage="preparing",
            progress=8,
            message="准备处理音频。",
            error="",
            started_at=utc_now(),
        )

        source_path = Path(row["source_path"])
        wav_path = Path(row["wav_path"])
        provider = settings.asr_provider.lower()
        if is_aliyun_provider(provider) and not settings.threed_speaker_repo:
            normalized_audio = source_path
            if settings.app_public_base_url:
                public_token = issue_public_audio_token(job_id)
                asr_audio = (
                    f"{settings.app_public_base_url.rstrip('/')}/api/public/audio/{job_id}"
                    f"?token={public_token}"
                )
            else:
                asr_audio = source_path
            _update_job(job_id, stage="preparing", progress=15, message="正在准备原始压缩音频用于云端 ASR。")
        else:
            _update_job(job_id, stage="converting", progress=15, message="正在转码为 16k 单声道音频。")
            normalized_audio = convert_to_wav_16k_mono(source_path, wav_path)
            asr_audio = normalized_audio

        _update_job(job_id, stage="asr", progress=25, message="正在进行 ASR 转写，长音频可能需要较久。")
        transcriber = create_transcriber()
        segments = transcriber.transcribe(str(asr_audio))

        _update_job(job_id, stage="diarization", progress=72, message="正在整理说话人和时间戳。")
        segments = apply_speaker_diarization(normalized_audio, segments, source_path.parent)
        warnings = []
        has_provider_speakers = any(segment.speaker and segment.speaker != "speaker_01" for segment in segments)
        if not settings.threed_speaker_repo and not has_provider_speakers:
            warnings.append("未配置 3D-Speaker，当前仅保留默认 speaker_01；后续可接入说话人分离。")

        _update_job(job_id, stage="voiceprint", progress=78, message="正在进行声纹匹配。")
        segments, voiceprint_metadata, voiceprint_warnings = apply_voiceprint_matching(
            row["user_id"],
            source_path,
            segments,
            source_path.parent,
        )
        warnings.extend(voiceprint_warnings)
        labels = (voiceprint_metadata.get("voiceprint") or {}).get("speaker_labels") or {}
        if labels:
            save_job_speaker_labels(job_id, labels)

        _update_job(job_id, stage="minutes", progress=84, message="正在生成会议纪要。")
        minutes = generate_minutes(segments, source_name=row["filename"])
        transcript_text = format_transcript(segments)
        metadata = {
            "asr_provider": settings.asr_provider,
            "asr_model": get_asr_model_name(),
            "llm_provider": settings.llm_provider,
            "llm_model": settings.deepseek_model if settings.deepseek_api_key else "local-template",
        }
        metadata.update(voiceprint_metadata)
        result = ProcessResult(
            job_id=job_id,
            filename=row["filename"],
            transcript_text=transcript_text,
            transcript_segments=segments,
            meeting_minutes=minutes,
            warnings=warnings,
            metadata=metadata,
        )
        save_process_result(result, Path(row["result_path"]))

        _update_job(job_id, stage="exporting", progress=94, message="正在生成 Word 导出文件。")
        docx_path = get_export_path(result, "docx")
        create_docx_export(result, docx_path)

        _update_job(
            job_id,
            status="succeeded",
            stage="done",
            progress=100,
            message="处理完成。",
            completed_at=utc_now(),
        )
    except (AudioProcessingError, ASRError, LLMError, RuntimeError) as exc:
        _fail_job(job_id, str(exc))
    except Exception as exc:
        _fail_job(job_id, f"未知错误：{exc}")


def list_jobs_for_user(user_id: str, role: str) -> List[JobSummary]:
    with connect() as db:
        if role == "admin":
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 100").fetchall()
        else:
            rows = db.execute(
                "SELECT * FROM jobs WHERE user_id = ? ORDER BY created_at DESC LIMIT 100",
                (user_id,),
            ).fetchall()
    return [job_summary_from_row(row) for row in rows]


def get_job_detail_for_user(job_id: str, user_id: str, role: str) -> JobDetail:
    row = require_job_row(job_id, user_id, role)
    detail = job_detail_from_row(row)
    if row["status"] == "succeeded" and Path(row["result_path"]).exists():
        result = load_process_result(Path(row["result_path"]))
        detail.warnings = result.warnings
        detail.metadata = result.metadata
        detail.transcript_text = result.transcript_text
        detail.transcript_segments = result.transcript_segments
        detail.meeting_minutes = result.meeting_minutes
    return detail


def require_job_row(job_id: str, user_id: str, role: str):
    row = get_job_row(job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="未找到该任务。")
    if role != "admin" and row["user_id"] != user_id:
        raise HTTPException(status_code=403, detail="无权访问该任务。")
    return row


def get_job_row(job_id: str):
    with connect() as db:
        return db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()


def issue_public_audio_token(job_id: str, hours: int = 24) -> str:
    token = new_token()
    expires_at = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat(timespec="seconds")
    with connect() as db:
        db.execute(
            "UPDATE jobs SET public_audio_token_hash = ?, public_audio_expires_at = ?, updated_at = ? WHERE id = ?",
            (hash_token(token), expires_at, utc_now(), job_id),
        )
    return token


def save_process_result(result: ProcessResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_process_result(path: Path) -> ProcessResult:
    return ProcessResult.model_validate_json(path.read_text(encoding="utf-8"))


def get_export_path(result: ProcessResult, kind: str) -> Path:
    suffix = {"docx": ".docx", "md": ".md", "txt": ".txt"}[kind]
    return settings.export_dir / result.job_id / f"{export_basename(result.filename)}{suffix}"


def job_summary_from_row(row) -> JobSummary:
    return JobSummary(
        id=row["id"],
        filename=row["filename"],
        status=row["status"],
        stage=row["stage"],
        progress=int(row["progress"]),
        message=row["message"] or "",
        error=row["error"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        completed_at=row["completed_at"],
    )


def job_detail_from_row(row) -> JobDetail:
    return JobDetail(**job_summary_from_row(row).model_dump())


def _update_job(job_id: str, **updates) -> None:
    updates["updated_at"] = utc_now()
    fields = ", ".join(f"{key} = ?" for key in updates)
    values = list(updates.values()) + [job_id]
    with connect() as db:
        db.execute(f"UPDATE jobs SET {fields} WHERE id = ?", values)


def _fail_job(job_id: str, error: str) -> None:
    _update_job(
        job_id,
        status="failed",
        stage="failed",
        progress=0,
        message="处理失败。",
        error=error,
        completed_at=utc_now(),
    )


def get_asr_model_name() -> str:
    provider = settings.asr_provider.lower()
    if provider == "bigmodel":
        return settings.bigmodel_asr_model
    if provider in {"aliyun_paraformer", "dashscope_paraformer", "paraformer_v2"}:
        return settings.aliyun_asr_model
    return settings.asr_model


def is_aliyun_provider(provider: str) -> bool:
    return provider in {"aliyun_paraformer", "dashscope_paraformer", "paraformer_v2"}

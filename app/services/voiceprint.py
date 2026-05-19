import json
import math
import secrets
import subprocess
import sys
import wave
from pathlib import Path
from typing import Iterable, List, Optional

from fastapi import HTTPException, UploadFile

from app.config import settings
from app.models import ProcessResult, TranscriptSegment, VoiceprintPerson, VoiceprintSampleResponse
from app.services.audio import AudioProcessingError, convert_to_wav_16k_mono
from app.services.db import connect, safe_filename, utc_now
from app.services.llm import format_transcript


class VoiceprintError(RuntimeError):
    pass


def list_people(user_id: str) -> list[VoiceprintPerson]:
    with connect() as db:
        rows = db.execute(
            """
            SELECT id, name, notes, sample_count, embedding_json, created_at, updated_at
            FROM voiceprint_people
            WHERE user_id = ?
            ORDER BY name COLLATE NOCASE
            """,
            (user_id,),
        ).fetchall()
    return [_person_from_row(row) for row in rows]


def create_person(user_id: str, name: str, notes: str = "") -> VoiceprintPerson:
    clean_name = _clean_name(name)
    person_id = secrets.token_hex(16)
    now = utc_now()
    with connect() as db:
        try:
            db.execute(
                """
                INSERT INTO voiceprint_people (id, user_id, name, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (person_id, user_id, clean_name, notes.strip(), now, now),
            )
        except Exception as exc:
            if "UNIQUE" in str(exc).upper():
                raise HTTPException(status_code=409, detail="声纹库里已经有这个人员。") from exc
            raise
        row = db.execute("SELECT * FROM voiceprint_people WHERE id = ?", (person_id,)).fetchone()
    return _person_from_row(row)


def update_person(user_id: str, person_id: str, name: Optional[str], notes: Optional[str]) -> VoiceprintPerson:
    row = _require_person_row(user_id, person_id)
    updates = {}
    if name is not None:
        updates["name"] = _clean_name(name)
    if notes is not None:
        updates["notes"] = notes.strip()
    if not updates:
        return _person_from_row(row)
    updates["updated_at"] = utc_now()
    fields = ", ".join(f"{key} = ?" for key in updates)
    values = list(updates.values()) + [person_id, user_id]
    with connect() as db:
        try:
            db.execute(f"UPDATE voiceprint_people SET {fields} WHERE id = ? AND user_id = ?", values)
        except Exception as exc:
            if "UNIQUE" in str(exc).upper():
                raise HTTPException(status_code=409, detail="声纹库里已经有这个人员。") from exc
            raise
        updated = db.execute("SELECT * FROM voiceprint_people WHERE id = ? AND user_id = ?", (person_id, user_id)).fetchone()
    return _person_from_row(updated)


def delete_person(user_id: str, person_id: str) -> None:
    _require_person_row(user_id, person_id)
    with connect() as db:
        db.execute("DELETE FROM voiceprint_people WHERE id = ? AND user_id = ?", (person_id, user_id))


async def add_sample(user_id: str, person_id: str, file: UploadFile) -> VoiceprintSampleResponse:
    person = _require_person_row(user_id, person_id)
    if not file.filename:
        raise HTTPException(status_code=400, detail="请上传声纹样本音频。")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}:
        raise HTTPException(status_code=400, detail="暂不支持该音频格式。")

    sample_id = secrets.token_hex(16)
    person_dir = settings.voiceprint_dir / user_id / person_id
    source_path = person_dir / f"{sample_id}_source{suffix}"
    wav_path = person_dir / f"{sample_id}_16k.wav"
    person_dir.mkdir(parents=True, exist_ok=True)
    with source_path.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)

    try:
        normalized = convert_to_wav_16k_mono(source_path, wav_path)
    except AudioProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    duration = wav_duration_seconds(normalized)
    if duration < 6:
        raise HTTPException(status_code=400, detail="声纹样本太短，建议上传 20-60 秒本人讲话音频。")
    embedding_audio = normalized
    if duration > settings.voiceprint_max_sample_seconds:
        embedding_audio = person_dir / f"{sample_id}_sample_for_embedding.wav"
        trim_wav(normalized, embedding_audio, settings.voiceprint_max_sample_seconds)
        duration = wav_duration_seconds(embedding_audio)

    try:
        embeddings = extract_embeddings([embedding_audio])
    except VoiceprintError as exc:
        raise HTTPException(status_code=500, detail=f"声纹提取失败：{exc}") from exc
    embedding = embeddings[str(embedding_audio)]
    now = utc_now()
    with connect() as db:
        db.execute(
            """
            INSERT INTO voiceprint_samples (
                id, person_id, user_id, filename, source_path, wav_path,
                embedding_json, duration_seconds, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sample_id,
                person_id,
                user_id,
                file.filename,
                str(source_path),
                str(normalized),
                json.dumps(embedding),
                duration,
                now,
            ),
        )
        sample_rows = db.execute(
            "SELECT embedding_json FROM voiceprint_samples WHERE person_id = ? AND user_id = ?",
            (person_id, user_id),
        ).fetchall()
        averaged = average_embeddings([json.loads(row["embedding_json"]) for row in sample_rows])
        db.execute(
            """
            UPDATE voiceprint_people
            SET embedding_json = ?, sample_count = ?, updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (json.dumps(averaged), len(sample_rows), now, person_id, user_id),
        )
    return VoiceprintSampleResponse(
        id=sample_id,
        person_id=person["id"],
        filename=file.filename,
        duration_seconds=round(duration, 2),
        created_at=now,
    )


def apply_voiceprint_matching(
    user_id: str,
    audio_path: Path,
    segments: list[TranscriptSegment],
    job_dir: Path,
) -> tuple[list[TranscriptSegment], dict, list[str]]:
    if not settings.voiceprint_enabled:
        return _ensure_speaker_ids(segments), {}, []

    people = _load_people_with_embeddings(user_id)
    if not people:
        return _ensure_speaker_ids(segments), {"voiceprint": {"status": "skipped", "reason": "no_enrolled_people"}}, []

    try:
        wav_path = audio_path
        if audio_path.suffix.lower() != ".wav":
            wav_path = convert_to_wav_16k_mono(audio_path, job_dir / "voiceprint_audio_16k.wav")
        speaker_clips = create_speaker_clips(wav_path, segments, job_dir / "voiceprint_clips")
        if not speaker_clips:
            return _ensure_speaker_ids(segments), {"voiceprint": {"status": "skipped", "reason": "not_enough_speech"}}, []
        clip_embeddings = extract_embeddings(list(speaker_clips.values()))
    except Exception as exc:
        warning = f"声纹匹配未完成：{exc}"
        return _ensure_speaker_ids(segments), {"voiceprint": {"status": "failed", "error": str(exc)}}, [warning]

    labels = {}
    speaker_scores = {}
    for speaker_id, clip_path in speaker_clips.items():
        embedding = clip_embeddings.get(str(clip_path))
        if not embedding:
            continue
        best = _best_match(embedding, people)
        if not best:
            continue
        person, score, margin = best
        speaker_scores[speaker_id] = {
            "best_label": person["name"],
            "best_person_id": person["id"],
            "best_score": round(score, 4),
            "margin": round(margin, 4),
        }
        if score >= settings.voiceprint_threshold and margin >= settings.voiceprint_margin_threshold:
            labels[speaker_id] = {
                "label": person["name"],
                "person_id": person["id"],
                "confidence": round(score, 4),
                "margin": round(margin, 4),
                "source": "voiceprint",
            }

    matched = apply_speaker_labels(segments, labels)
    metadata = {
        "voiceprint": {
            "status": "matched" if labels else "no_confident_match",
            "model": settings.voiceprint_model_id,
            "threshold": settings.voiceprint_threshold,
            "margin_threshold": settings.voiceprint_margin_threshold,
            "speaker_labels": labels,
            "speaker_scores": speaker_scores,
        }
    }
    return matched, metadata, []


def apply_manual_label_to_result(result: ProcessResult, speaker: str, label: str) -> ProcessResult:
    clean_label = _clean_name(label)
    speaker_id = speaker.strip()
    if not speaker_id:
        raise HTTPException(status_code=400, detail="请选择要改名的说话人。")

    labels = _speaker_labels_from_result(result)
    labels[speaker_id] = {
        "label": clean_label,
        "source": "manual",
        "confidence": None,
    }
    updated_segments = apply_speaker_labels(result.transcript_segments, labels)
    metadata = dict(result.metadata or {})
    voiceprint = dict(metadata.get("voiceprint") or {})
    voiceprint["speaker_labels"] = labels
    voiceprint["status"] = "manual_updated"
    metadata["voiceprint"] = voiceprint
    updated_minutes = replace_speaker_labels_in_text(result.meeting_minutes, labels)
    return result.model_copy(
        update={
            "transcript_segments": updated_segments,
            "transcript_text": format_transcript(updated_segments),
            "meeting_minutes": updated_minutes,
            "metadata": metadata,
        }
    )


def apply_speaker_labels(segments: Iterable[TranscriptSegment], labels: dict) -> list[TranscriptSegment]:
    updated = []
    for segment in segments:
        speaker_id = segment.speaker_id or _canonical_speaker_id(segment.speaker)
        item = labels.get(speaker_id)
        display = item["label"] if item else segment.speaker
        updated.append(segment.model_copy(update={"speaker_id": speaker_id, "speaker": display}))
    return updated


def replace_speaker_labels_in_text(text: str, labels: dict) -> str:
    updated = text
    for speaker_id, item in sorted(labels.items(), key=lambda pair: len(pair[0]), reverse=True):
        label = item.get("label")
        if label:
            updated = updated.replace(speaker_id, label)
    return updated


def create_speaker_clips(wav_path: Path, segments: list[TranscriptSegment], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[TranscriptSegment]] = {}
    for segment in segments:
        if segment.start is None or segment.end is None:
            continue
        speaker_id = segment.speaker_id or _canonical_speaker_id(segment.speaker)
        if not speaker_id:
            continue
        grouped.setdefault(speaker_id, []).append(segment)

    clip_paths = {}
    with wave.open(str(wav_path), "rb") as src:
        sample_rate = src.getframerate()
        channels = src.getnchannels()
        sample_width = src.getsampwidth()
        if sample_rate != 16000 or channels != 1:
            raise VoiceprintError("声纹匹配需要 16k 单声道 WAV。")
        for speaker_id, speaker_segments in grouped.items():
            frames = []
            total_seconds = 0.0
            for segment in speaker_segments:
                duration = max(0.0, float(segment.end or 0) - float(segment.start or 0))
                if duration < 1.0:
                    continue
                start_frame = max(0, int(float(segment.start or 0) * sample_rate))
                frame_count = max(0, int(duration * sample_rate))
                src.setpos(min(start_frame, src.getnframes()))
                chunk = src.readframes(min(frame_count, src.getnframes() - start_frame))
                if chunk:
                    frames.append(chunk)
                    total_seconds += len(chunk) / (sample_rate * channels * sample_width)
                if total_seconds >= settings.voiceprint_max_speaker_seconds:
                    break
            if total_seconds < settings.voiceprint_min_speaker_seconds:
                continue
            clip_path = out_dir / f"{safe_filename(speaker_id)}.wav"
            with wave.open(str(clip_path), "wb") as dst:
                dst.setnchannels(1)
                dst.setsampwidth(sample_width)
                dst.setframerate(sample_rate)
                dst.writeframes(b"".join(frames))
            clip_paths[speaker_id] = clip_path
    return clip_paths


def extract_embeddings(audio_paths: list[Path]) -> dict[str, list[float]]:
    if not audio_paths:
        return {}
    repo = _voiceprint_repo()
    python = settings.voiceprint_python.strip() or sys.executable
    script = settings.project_root / "tools" / "voiceprint_embed.py"
    output_path = settings.voiceprint_dir / "tmp" / f"{secrets.token_hex(8)}.json"
    cmd = [
        python,
        str(script),
        "--repo-dir",
        str(repo),
        "--model-id",
        settings.voiceprint_model_id,
        "--output",
        str(output_path),
        "--audio",
        *[str(path) for path in audio_paths],
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if completed.returncode != 0:
        detail = "\n".join(part for part in [completed.stderr.strip(), completed.stdout.strip()] if part)
        raise VoiceprintError(detail or "声纹 embedding 提取失败")
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    output_path.unlink(missing_ok=True)
    return {item["path"]: item["embedding"] for item in payload.get("results", [])}


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / float(audio.getframerate())


def trim_wav(input_path: Path, output_path: Path, max_seconds: float) -> Path:
    with wave.open(str(input_path), "rb") as src:
        frame_count = min(src.getnframes(), int(src.getframerate() * max_seconds))
        frames = src.readframes(frame_count)
        with wave.open(str(output_path), "wb") as dst:
            dst.setnchannels(src.getnchannels())
            dst.setsampwidth(src.getsampwidth())
            dst.setframerate(src.getframerate())
            dst.writeframes(frames)
    return output_path


def average_embeddings(items: list[list[float]]) -> list[float]:
    if not items:
        return []
    size = len(items[0])
    sums = [0.0] * size
    for item in items:
        for idx, value in enumerate(item):
            sums[idx] += float(value)
    averaged = [value / len(items) for value in sums]
    return normalize(averaged)


def normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0:
        return values
    return [value / norm for value in values]


def cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return -1.0
    return sum(float(a) * float(b) for a, b in zip(left, right)) / (
        math.sqrt(sum(float(a) * float(a) for a in left)) *
        math.sqrt(sum(float(b) * float(b) for b in right))
    )


def save_job_speaker_labels(job_id: str, labels: dict) -> None:
    with connect() as db:
        for speaker_id, item in labels.items():
            db.execute(
                """
                INSERT INTO job_speaker_labels (job_id, speaker, label, source, confidence, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, speaker) DO UPDATE SET
                    label = excluded.label,
                    source = excluded.source,
                    confidence = excluded.confidence,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    speaker_id,
                    item["label"],
                    item.get("source") or "voiceprint",
                    item.get("confidence"),
                    utc_now(),
                ),
            )


def _best_match(embedding: list[float], people: list[dict]):
    scored = sorted(
        ((person, cosine(embedding, person["embedding"])) for person in people),
        key=lambda item: item[1],
        reverse=True,
    )
    if not scored:
        return None
    best_person, best_score = scored[0]
    second_score = scored[1][1] if len(scored) > 1 else -1.0
    return best_person, best_score, best_score - second_score


def _load_people_with_embeddings(user_id: str) -> list[dict]:
    with connect() as db:
        rows = db.execute(
            "SELECT id, name, embedding_json FROM voiceprint_people WHERE user_id = ? AND embedding_json != ''",
            (user_id,),
        ).fetchall()
    people = []
    for row in rows:
        try:
            embedding = json.loads(row["embedding_json"])
        except json.JSONDecodeError:
            continue
        if embedding:
            people.append({"id": row["id"], "name": row["name"], "embedding": embedding})
    return people


def _speaker_labels_from_result(result: ProcessResult) -> dict:
    voiceprint = (result.metadata or {}).get("voiceprint") or {}
    labels = voiceprint.get("speaker_labels") or {}
    return {str(key): dict(value) for key, value in labels.items()}


def _ensure_speaker_ids(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    return [
        segment.model_copy(update={"speaker_id": segment.speaker_id or _canonical_speaker_id(segment.speaker)})
        for segment in segments
    ]


def _canonical_speaker_id(speaker: str) -> str:
    text = (speaker or "").strip()
    if text.startswith("speaker_"):
        return text
    return text


def _require_person_row(user_id: str, person_id: str):
    with connect() as db:
        row = db.execute("SELECT * FROM voiceprint_people WHERE id = ? AND user_id = ?", (person_id, user_id)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="未找到该人员。")
    return row


def _person_from_row(row) -> VoiceprintPerson:
    return VoiceprintPerson(
        id=row["id"],
        name=row["name"],
        notes=row["notes"] or "",
        sample_count=int(row["sample_count"] or 0),
        has_embedding=bool(row["embedding_json"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _clean_name(name: str) -> str:
    clean = name.strip()
    if not clean:
        raise HTTPException(status_code=400, detail="名称不能为空。")
    if len(clean) > 40:
        raise HTTPException(status_code=400, detail="名称不能超过 40 个字符。")
    return clean


def _voiceprint_repo() -> Path:
    configured = settings.voiceprint_repo.strip() or settings.threed_speaker_repo.strip() or "/tmp/3D-Speaker"
    repo = Path(configured).expanduser()
    if not repo.exists():
        raise VoiceprintError(f"未找到 3D-Speaker 仓库：{repo}")
    return repo

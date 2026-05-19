from pathlib import Path
from urllib.parse import quote
from datetime import datetime, timezone
import hmac

from fastapi import Depends, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.models import (
    AuthResponse,
    JobCreateResponse,
    JobDetail,
    JobSummary,
    LoginRequest,
    RegisterRequest,
    SpeakerLabelUpdate,
    UserPublic,
    VoiceprintPerson,
    VoiceprintPersonCreate,
    VoiceprintPersonUpdate,
    VoiceprintSampleResponse,
)
from app.services.auth import authenticate, clear_login, get_token, issue_login, register_user, require_user
from app.services.db import init_db
from app.services.db import hash_token
from app.services.exports import build_minutes_markdown, build_transcript_text, create_docx_export, export_basename
from app.services.jobs import (
    create_job_record,
    enqueue_job,
    get_export_path,
    get_job_detail_for_user,
    list_jobs_for_user,
    load_process_result,
    require_job_row,
    start_job_worker,
    stop_job_worker,
    save_process_result,
)
from app.services.voiceprint import (
    add_sample,
    apply_manual_label_to_result,
    create_person,
    delete_person,
    list_people as list_voiceprint_people,
    save_job_speaker_labels,
    update_person,
)


app = FastAPI(title="智能会议纪要与声纹识别系统")
app.mount("/static", StaticFiles(directory=settings.project_root / "app" / "static"), name="static")
app.mount("/voice-meeting/static", StaticFiles(directory=settings.project_root / "app" / "static"), name="voice-meeting-static")


@app.on_event("startup")
def startup() -> None:
    init_db()
    start_job_worker()


@app.on_event("shutdown")
def shutdown() -> None:
    stop_job_worker()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _index_html()


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(job_id: str) -> str:
    return _index_html()


@app.post("/api/auth/register", response_model=AuthResponse)
def register(payload: RegisterRequest, response: Response) -> AuthResponse:
    user = register_user(payload.username, payload.password, payload.invite_code)
    token = issue_login(response, user)
    return AuthResponse(token=token, user=user)


@app.post("/api/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, response: Response) -> AuthResponse:
    user = authenticate(payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码不正确。")
    token = issue_login(response, user)
    return AuthResponse(token=token, user=user)


@app.post("/api/auth/logout")
def logout(response: Response, token: str = Depends(get_token)) -> dict:
    clear_login(response, token)
    return {"ok": True}


@app.get("/api/auth/me", response_model=UserPublic)
def me(user: UserPublic = Depends(require_user)) -> UserPublic:
    return user


@app.post("/api/jobs", response_model=JobCreateResponse)
async def create_job(file: UploadFile = File(...), user: UserPublic = Depends(require_user)) -> JobCreateResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="请上传音频文件。")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}:
        raise HTTPException(status_code=400, detail="暂不支持该音频格式，请上传 MP3/WAV/M4A/AAC/FLAC/OGG。")

    job_id, source_path = create_job_record(user.id, file.filename, suffix)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with source_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail=f"音频文件超过 {settings.max_upload_mb} MB 限制。")
                out.write(chunk)
    except HTTPException:
        source_path.unlink(missing_ok=True)
        raise

    enqueue_job(job_id)
    return JobCreateResponse(
        job_id=job_id,
        status="queued",
        stage="queued",
        progress=5,
        message="已上传，后台任务已开始排队处理。",
    )


@app.get("/api/jobs", response_model=list[JobSummary])
def list_jobs(user: UserPublic = Depends(require_user)) -> list[JobSummary]:
    return list_jobs_for_user(user.id, user.role)


@app.get("/api/jobs/{job_id}", response_model=JobDetail)
def get_job(job_id: str, user: UserPublic = Depends(require_user)) -> JobDetail:
    return get_job_detail_for_user(job_id, user.id, user.role)


@app.get("/api/voiceprints/people", response_model=list[VoiceprintPerson])
def voiceprint_people(user: UserPublic = Depends(require_user)) -> list[VoiceprintPerson]:
    return list_voiceprint_people(user.id)


@app.post("/api/voiceprints/people", response_model=VoiceprintPerson)
def voiceprint_person_create(payload: VoiceprintPersonCreate, user: UserPublic = Depends(require_user)) -> VoiceprintPerson:
    return create_person(user.id, payload.name, payload.notes)


@app.patch("/api/voiceprints/people/{person_id}", response_model=VoiceprintPerson)
def voiceprint_person_update(
    person_id: str,
    payload: VoiceprintPersonUpdate,
    user: UserPublic = Depends(require_user),
) -> VoiceprintPerson:
    return update_person(user.id, person_id, payload.name, payload.notes)


@app.delete("/api/voiceprints/people/{person_id}")
def voiceprint_person_delete(person_id: str, user: UserPublic = Depends(require_user)) -> dict:
    delete_person(user.id, person_id)
    return {"ok": True}


@app.post("/api/voiceprints/people/{person_id}/samples", response_model=VoiceprintSampleResponse)
async def voiceprint_sample_upload(
    person_id: str,
    file: UploadFile = File(...),
    user: UserPublic = Depends(require_user),
) -> VoiceprintSampleResponse:
    return await add_sample(user.id, person_id, file)


@app.patch("/api/jobs/{job_id}/speaker-label", response_model=JobDetail)
def update_job_speaker_label(
    job_id: str,
    payload: SpeakerLabelUpdate,
    user: UserPublic = Depends(require_user),
) -> JobDetail:
    row = require_job_row(job_id, user.id, user.role)
    result = _load_completed_result(row)
    updated = apply_manual_label_to_result(result, payload.speaker, payload.label)
    save_process_result(updated, Path(row["result_path"]))
    labels = ((updated.metadata or {}).get("voiceprint") or {}).get("speaker_labels") or {}
    if labels:
        save_job_speaker_labels(job_id, labels)
    docx_path = get_export_path(updated, "docx")
    if docx_path.exists():
        create_docx_export(updated, docx_path)
    return get_job_detail_for_user(job_id, user.id, user.role)


@app.get("/api/public/audio/{job_id}")
def public_audio_for_asr(job_id: str, token: str = Query(default="")) -> FileResponse:
    row = require_public_job_row(job_id, token)
    path = Path(row["source_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="音频文件不存在。")
    return FileResponse(path, filename=row["filename"])


@app.get("/api/jobs/{job_id}/exports/minutes.md", response_class=PlainTextResponse)
def export_minutes(job_id: str, user: UserPublic = Depends(require_user)) -> PlainTextResponse:
    row = require_job_row(job_id, user.id, user.role)
    result = _load_completed_result(row)
    return PlainTextResponse(
        build_minutes_markdown(result),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": _download_header(f"{export_basename(result.filename)}.md")},
    )


@app.get("/api/jobs/{job_id}/exports/transcript.txt", response_class=PlainTextResponse)
def export_transcript(job_id: str, user: UserPublic = Depends(require_user)) -> PlainTextResponse:
    row = require_job_row(job_id, user.id, user.role)
    result = _load_completed_result(row)
    return PlainTextResponse(
        build_transcript_text(result),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": _download_header(f"{export_basename(result.filename)}-逐字稿.txt")},
    )


@app.get("/api/jobs/{job_id}/exports/minutes.docx")
def export_docx(job_id: str, user: UserPublic = Depends(require_user)) -> FileResponse:
    row = require_job_row(job_id, user.id, user.role)
    result = _load_completed_result(row)
    path = get_export_path(result, "docx")
    if not path.exists():
        create_docx_export(result, path)
    return FileResponse(
        path,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=f"{export_basename(result.filename)}.docx",
    )


def _load_completed_result(row):
    if row["status"] != "succeeded":
        raise HTTPException(status_code=409, detail="任务尚未完成，暂不能导出。")
    result_path = Path(row["result_path"])
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="结果文件不存在。")
    return load_process_result(result_path)


def require_public_job_row(job_id: str, token: str):
    if len(job_id) != 32 or any(ch not in "0123456789abcdef" for ch in job_id):
        raise HTTPException(status_code=404, detail="未找到该音频。")
    from app.services.jobs import get_job_row

    row = get_job_row(job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="未找到该音频。")
    stored_hash = row["public_audio_token_hash"] if "public_audio_token_hash" in row.keys() else ""
    expires_at = row["public_audio_expires_at"] if "public_audio_expires_at" in row.keys() else ""
    if not token or not stored_hash or not hmac.compare_digest(hash_token(token), stored_hash):
        raise HTTPException(status_code=404, detail="未找到该音频。")
    try:
        expiry = datetime.fromisoformat(expires_at)
    except (TypeError, ValueError):
        raise HTTPException(status_code=404, detail="未找到该音频。")
    if expiry < datetime.now(timezone.utc):
        raise HTTPException(status_code=404, detail="未找到该音频。")
    return row


def _index_html() -> str:
    return (settings.project_root / "app" / "static" / "index.html").read_text(encoding="utf-8")


def _download_header(filename: str) -> str:
    fallback = "download"
    return f"attachment; filename={fallback}; filename*=UTF-8''{quote(filename)}"

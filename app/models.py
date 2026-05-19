from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TranscriptSegment(BaseModel):
    speaker: str = "speaker_01"
    speaker_id: Optional[str] = None
    start: Optional[float] = None
    end: Optional[float] = None
    text: str


class ProcessResult(BaseModel):
    job_id: str
    filename: str
    transcript_text: str
    transcript_segments: List[TranscriptSegment] = Field(default_factory=list)
    meeting_minutes: str
    warnings: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(LoginRequest):
    invite_code: str = ""


class UserPublic(BaseModel):
    id: str
    username: str
    role: str = "user"


class AuthResponse(BaseModel):
    token: str
    user: UserPublic


class JobCreateResponse(BaseModel):
    job_id: str
    status: str
    stage: str
    progress: int
    message: str


class JobSummary(BaseModel):
    id: str
    filename: str
    status: str
    stage: str
    progress: int
    message: str = ""
    error: str = ""
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


class JobDetail(JobSummary):
    warnings: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    transcript_text: str = ""
    transcript_segments: List[TranscriptSegment] = Field(default_factory=list)
    meeting_minutes: str = ""


class VoiceprintPersonCreate(BaseModel):
    name: str
    notes: str = ""


class VoiceprintPersonUpdate(BaseModel):
    name: Optional[str] = None
    notes: Optional[str] = None


class VoiceprintPerson(BaseModel):
    id: str
    name: str
    notes: str = ""
    sample_count: int = 0
    has_embedding: bool = False
    created_at: str
    updated_at: str


class VoiceprintSampleResponse(BaseModel):
    id: str
    person_id: str
    filename: str
    duration_seconds: float
    created_at: str


class SpeakerLabelUpdate(BaseModel):
    speaker: str
    label: str

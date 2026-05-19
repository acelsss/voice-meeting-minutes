import subprocess
from pathlib import Path
from typing import List

from app.config import settings
from app.models import TranscriptSegment


class DiarizationWarning(RuntimeError):
    pass


def apply_speaker_diarization(wav_path: Path, segments: List[TranscriptSegment], job_dir: Path) -> List[TranscriptSegment]:
    repo = Path(settings.threed_speaker_repo).expanduser() if settings.threed_speaker_repo else None
    if not repo or not repo.exists():
        return _ensure_speakers(segments)

    script = repo / "speakerlab" / "bin" / "infer_diarization.py"
    if not script.exists():
        return _ensure_speakers(segments)

    out_dir = job_dir / "diarization"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["python", str(script), "--wav", str(wav_path), "--out_dir", str(out_dir)]
    completed = subprocess.run(cmd, capture_output=True, text=True, cwd=str(repo))
    if completed.returncode != 0:
        return _ensure_speakers(segments)

    diarization_segments = _load_rttm_segments(out_dir)
    if not diarization_segments:
        return _ensure_speakers(segments)

    return [_assign_speaker(segment, diarization_segments) for segment in segments]


def _ensure_speakers(segments: List[TranscriptSegment]) -> List[TranscriptSegment]:
    if not segments:
        return []
    return [
        segment.model_copy(update={"speaker": segment.speaker or "speaker_01"})
        for segment in segments
    ]


def _load_rttm_segments(out_dir: Path):
    items = []
    for path in out_dir.rglob("*.rttm"):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 8 or parts[0] != "SPEAKER":
                continue
            start = float(parts[3])
            duration = float(parts[4])
            items.append({"start": start, "end": start + duration, "speaker": parts[7]})
    return items


def _assign_speaker(segment: TranscriptSegment, diarization_segments):
    if segment.start is None or segment.end is None:
        return segment.model_copy(update={"speaker": segment.speaker or "speaker_01"})

    mid = (segment.start + segment.end) / 2
    for item in diarization_segments:
        if item["start"] <= mid <= item["end"]:
            return segment.model_copy(update={"speaker": item["speaker"]})
    return segment.model_copy(update={"speaker": segment.speaker or "speaker_01"})

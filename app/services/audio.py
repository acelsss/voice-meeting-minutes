import shutil
import subprocess
from pathlib import Path
from typing import Optional


class AudioProcessingError(RuntimeError):
    pass


def convert_to_wav_16k_mono(input_path: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() == ".wav":
        # Keep the original WAV when ffmpeg is not available. FunASR can read many WAVs directly.
        if get_ffmpeg_binary() is None:
            return input_path

    ffmpeg = get_ffmpeg_binary()
    if ffmpeg is None:
        raise AudioProcessingError(
            "当前系统没有安装 ffmpeg，无法把该音频转为 16k 单声道 WAV。请先运行 `brew install ffmpeg`。"
        )

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        str(output_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise AudioProcessingError(completed.stderr.strip() or "ffmpeg 转码失败")
    return output_path


def get_ffmpeg_binary() -> Optional[str]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()

#!/usr/bin/env python3
"""Smoke-test speaker embedding matching on existing meeting audio.

This script is intentionally separate from the web app. It answers one
question before product integration: can a local speaker embedding model
separate "same speaker" from "different speaker" on our real meeting audio?
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import torch


MODEL_ID = "iic/speech_campplus_sv_zh-cn_16k-common"
MODEL_REVISION = "v1.0.0"
MODEL_FILE = "campplus_cn_common.bin"
MODEL_CONFIG = {
    "obj": "speakerlab.models.campplus.DTDNN.CAMPPlus",
    "args": {"feat_dim": 80, "embedding_size": 192},
}


@dataclass(frozen=True)
class Segment:
    speaker: str
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a CAM++ speaker matching smoke test.")
    parser.add_argument("--audio", required=True, type=Path, help="16 kHz mono WAV meeting audio.")
    parser.add_argument("--result-json", required=True, type=Path, help="ASR result JSON with transcript segments.")
    parser.add_argument("--repo-dir", default="/tmp/3D-Speaker", type=Path, help="Local 3D-Speaker repository path.")
    parser.add_argument("--out-dir", default=Path("data/voiceprint_smoke"), type=Path)
    parser.add_argument("--target-seconds", default=18.0, type=float)
    parser.add_argument("--min-segment-seconds", default=1.2, type=float)
    return parser.parse_args()


def load_segments(path: Path) -> list[Segment]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_segments = data.get("transcript_segments") or data.get("segments") or data
    segments: list[Segment] = []
    for item in raw_segments:
        try:
            speaker = str(item.get("speaker") or "speaker_01")
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        text = str(item.get("text") or "")
        if end > start:
            segments.append(Segment(speaker=speaker, start=start, end=end, text=text))
    return segments


def choose_speaker_clips(segments: Iterable[Segment], target_seconds: float, min_segment_seconds: float):
    grouped: dict[str, list[Segment]] = {}
    for segment in segments:
        if segment.duration >= min_segment_seconds:
            grouped.setdefault(segment.speaker, []).append(segment)
    ranked = sorted(grouped.items(), key=lambda item: sum(s.duration for s in item[1]), reverse=True)
    if len(ranked) < 2:
        raise RuntimeError("需要至少两个说话人且每人有足够长的片段，才能做声纹 smoke test。")

    same_speaker, same_segments = ranked[0]
    diff_speaker, diff_segments = ranked[1]
    first_half, second_half = split_segments(same_segments, target_seconds)
    diff_clip = take_segments(diff_segments, target_seconds)
    return {
        "same_a": (same_speaker, first_half),
        "same_b": (same_speaker, second_half),
        "diff": (diff_speaker, diff_clip),
    }


def take_segments(segments: list[Segment], target_seconds: float) -> list[Segment]:
    chosen: list[Segment] = []
    total = 0.0
    for segment in segments:
        chosen.append(segment)
        total += segment.duration
        if total >= target_seconds:
            break
    if total < max(6.0, target_seconds / 3):
        raise RuntimeError("可用片段太短，声纹结果不可信。")
    return chosen


def split_segments(segments: list[Segment], target_seconds: float) -> tuple[list[Segment], list[Segment]]:
    left = take_segments(segments, target_seconds)
    left_ids = {id(segment) for segment in left}
    right_candidates = [segment for segment in segments if id(segment) not in left_ids]
    right = take_segments(right_candidates, target_seconds)
    return left, right


def write_clip(audio: np.ndarray, sample_rate: int, segments: list[Segment], path: Path) -> float:
    chunks = []
    for segment in segments:
        start = max(0, int(segment.start * sample_rate))
        end = min(len(audio), int(segment.end * sample_rate))
        if end > start:
            chunks.append(audio[start:end])
    if not chunks:
        raise RuntimeError(f"没有可写入的音频片段：{path}")
    clip = np.concatenate(chunks)
    sf.write(path, clip, sample_rate)
    return len(clip) / sample_rate


def load_embedding_model(repo_dir: Path):
    if not repo_dir.exists():
        raise RuntimeError(f"找不到 3D-Speaker 仓库：{repo_dir}")
    sys.path.insert(0, str(repo_dir))

    from modelscope.hub.snapshot_download import snapshot_download
    from speakerlab.process.processor import FBank
    from speakerlab.utils.builder import dynamic_import

    cache_dir = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION))
    model_path = cache_dir / MODEL_FILE
    if not model_path.exists():
        raise RuntimeError(f"模型文件不存在：{model_path}")

    model = dynamic_import(MODEL_CONFIG["obj"])(**MODEL_CONFIG["args"])
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    feature_extractor = FBank(80, sample_rate=16000, mean_nor=True)
    return model, feature_extractor


def compute_embedding(model, feature_extractor, wav_path: Path) -> np.ndarray:
    import torchaudio

    wav, sample_rate = torchaudio.load(str(wav_path))
    if sample_rate != 16000:
        wav = torchaudio.functional.resample(wav, sample_rate, 16000)
    if wav.shape[0] > 1:
        wav = wav[:1, :]
    feat = feature_extractor(wav).unsqueeze(0)
    with torch.no_grad():
        return model(feat).detach().squeeze(0).numpy()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    audio, sample_rate = sf.read(args.audio, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sample_rate != 16000:
        raise RuntimeError(f"当前脚本要求 16k WAV，实际采样率是 {sample_rate}。")

    segments = load_segments(args.result_json)
    clips = choose_speaker_clips(segments, args.target_seconds, args.min_segment_seconds)

    clip_paths: dict[str, Path] = {}
    clip_meta: dict[str, dict] = {}
    for name, (speaker, clip_segments) in clips.items():
        path = args.out_dir / f"{name}_{speaker}.wav"
        duration = write_clip(audio, sample_rate, clip_segments, path)
        clip_paths[name] = path
        clip_meta[name] = {
            "speaker": speaker,
            "duration_seconds": round(duration, 2),
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text[:80]} for s in clip_segments
            ],
        }

    started = time.perf_counter()
    model, feature_extractor = load_embedding_model(args.repo_dir)
    load_seconds = time.perf_counter() - started

    embeddings = {name: compute_embedding(model, feature_extractor, path) for name, path in clip_paths.items()}
    same_score = cosine(embeddings["same_a"], embeddings["same_b"])
    diff_score = cosine(embeddings["same_a"], embeddings["diff"])

    report = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "audio": str(args.audio),
        "result_json": str(args.result_json),
        "model_load_seconds": round(load_seconds, 2),
        "clips": {name: {**clip_meta[name], "path": str(clip_paths[name])} for name in clip_paths},
        "scores": {
            "same_speaker_cosine": round(same_score, 4),
            "different_speaker_cosine": round(diff_score, 4),
            "margin": round(same_score - diff_score, 4),
        },
    }
    (args.out_dir / "voiceprint_smoke_result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["scores"], ensure_ascii=False, indent=2))
    print(f"result={args.out_dir / 'voiceprint_smoke_result.json'}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())

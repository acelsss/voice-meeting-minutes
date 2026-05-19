#!/usr/bin/env python3
"""Extract speaker embeddings with 3D-Speaker CAM++.

The web app calls this script as a subprocess so the heavy PyTorch/modelscope
dependencies can live in a separate virtualenv on small servers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


DEFAULT_MODEL_ID = "iic/speech_campplus_sv_zh-cn_16k-common"
MODEL_REVISION = "v1.0.0"
MODEL_FILE = "campplus_cn_common.bin"
MODEL_CONFIG = {
    "obj": "speakerlab.models.campplus.DTDNN.CAMPPlus",
    "args": {"feat_dim": 80, "embedding_size": 192},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract CAM++ speaker embeddings.")
    parser.add_argument("--repo-dir", required=True, type=Path)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--audio", nargs="+", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_model(repo_dir: Path, model_id: str):
    if not repo_dir.exists():
        raise RuntimeError(f"3D-Speaker repo not found: {repo_dir}")
    sys.path.insert(0, str(repo_dir))

    from modelscope.hub.snapshot_download import snapshot_download
    from speakerlab.process.processor import FBank
    from speakerlab.utils.builder import dynamic_import

    cache_dir = Path(snapshot_download(model_id, revision=MODEL_REVISION))
    model_path = cache_dir / MODEL_FILE
    if not model_path.exists():
        raise RuntimeError(f"Model file not found: {model_path}")

    model = dynamic_import(MODEL_CONFIG["obj"])(**MODEL_CONFIG["args"])
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    feature_extractor = FBank(80, sample_rate=16000, mean_nor=True)
    return model, feature_extractor


def compute_embedding(model, feature_extractor, audio_path: Path) -> list[float]:
    import torchaudio

    wav, sample_rate = torchaudio.load(str(audio_path))
    if sample_rate != 16000:
        wav = torchaudio.functional.resample(wav, sample_rate, 16000)
    if wav.shape[0] > 1:
        wav = wav[:1, :]
    feature = feature_extractor(wav).unsqueeze(0)
    with torch.no_grad():
        embedding = model(feature).detach().squeeze(0).cpu().tolist()
    return [float(value) for value in embedding]


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    model, feature_extractor = load_model(args.repo_dir, args.model_id)
    results = []
    for audio_path in args.audio:
        results.append(
            {
                "path": str(audio_path),
                "embedding": compute_embedding(model, feature_extractor, audio_path),
            }
        )
    payload = {
        "model_id": args.model_id,
        "load_and_extract_seconds": round(time.perf_counter() - started, 3),
        "results": results,
    }
    text = json.dumps(payload, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())

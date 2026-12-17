"""Predict bird species and supported annotation type from an audio file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from birdcall.inference import predict_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--beats-checkpoint", type=Path)
    parser.add_argument("--beats-source", type=Path)
    parser.add_argument("--birdnet-checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = predict_audio(args.model, args.audio, device=args.device, top_k=args.top_k,
                           beats_checkpoint=args.beats_checkpoint, beats_source=args.beats_source, birdnet_checkpoint=args.birdnet_checkpoint)
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

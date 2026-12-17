"""Run the preregistered CPU-only CatMeows recording-context experiment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/context_training_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/catmeows_context_v1")
    args = parser.parse_args()
    # Set before importing any numeric backend; this task has no GPU permission or need.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    from animal_voice.context_training import train_context_experiment
    train_context_experiment(args.config, args.output)


if __name__ == "__main__":
    main()

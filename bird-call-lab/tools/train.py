"""Train on local labeled bird audio, with an explicit final-test boundary."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from birdcall.features import FeatureConfig
from birdcall.training import finalize_test, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--feature", choices=("logmel", "beats", "hybrid", "birdnet"), default="logmel")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beats-checkpoint", type=Path)
    parser.add_argument("--beats-source", type=Path)
    parser.add_argument("--beats-sha256")
    parser.add_argument("--birdnet-checkpoint", type=Path)
    parser.add_argument("--birdnet-sha256")
    parser.add_argument("--chunk-seconds", type=float, default=4.8)
    parser.add_argument("--max-chunks", type=int, default=24)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--classifiers", nargs="+", choices=("linear", "mlp"), default=["linear"])
    parser.add_argument("--regularizations", nargs="+", type=float, default=[.01, .1, 1., 10.])
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--split", type=Path, help="Reuse fixed split from another feature experiment on identical data")
    parser.add_argument("--min-train-count", type=int, default=5)
    parser.add_argument("--min-train-groups", type=int, default=2)
    parser.add_argument("--target-accuracy", type=float, default=.85)
    parser.add_argument("--min-accepted", type=int, default=5)
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate the selected model on test after validation selection")
    parser.add_argument("--finalize-test", action="store_true", help="Evaluate an existing frozen run once; do not train")
    args = parser.parse_args()
    if args.finalize_test:
        finalize_test(args.manifest, args.output, project_root=args.project_root, device=args.device,
                      beats_checkpoint=args.beats_checkpoint, beats_source=args.beats_source, birdnet_checkpoint=args.birdnet_checkpoint)
        return
    config = FeatureConfig(kind=args.feature, chunk_seconds=args.chunk_seconds, max_chunks=args.max_chunks,
                           cpu_threads=args.cpu_threads)
    for name in ("beats_checkpoint", "beats_source", "beats_sha256", "birdnet_checkpoint", "birdnet_sha256"):
        if getattr(args, name) is not None:
            setattr(config, name, str(getattr(args, name)))
    report = train(args.manifest, args.output, project_root=args.project_root, feature_config=config, device=args.device,
                   split_file=args.split, regularizations=args.regularizations, classifiers=args.classifiers,
                   seed=args.seed, min_train_count=args.min_train_count, min_train_groups=args.min_train_groups,
                   target_accuracy=args.target_accuracy, min_accepted=args.min_accepted, evaluate_test=args.evaluate_test)
    print(f"Saved {args.output.resolve()} | validation selection score={report['selection']['selected_score']:.6f} | test={report['test']['status']}")


if __name__ == "__main__":
    main()

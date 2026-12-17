"""Freeze source-grouped input comparisons, train LR, then evaluate clean/stress."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["draft", "freeze", "train", "freeze-selections", "evaluate", "freeze-stress", "evaluate-stress"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/affect_augmentation_v3")
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/affect_features_v3")
    parser.add_argument("--feature-protocol", type=Path, default=ROOT / "configs/affect_augmentation_features_v3.json")
    parser.add_argument("--stage", choices=["augmentation", "boundary", "all"], default="all")
    parser.add_argument("--task", action="append")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.cpu_threads)
    from animal_voice import affect_augmentation_v3 as experiment
    from animal_voice.common import write_json
    if args.phase == "draft":
        path = ROOT / "configs/affect_augmentation_training_v3_draft.json"
        write_json(path, experiment.protocol_blueprint())
        print(f"Reviewable draft saved: {path}; no supervised fitting performed", flush=True)
    elif args.phase == "freeze":
        result = experiment.freeze_protocol(args.output, cache_root=args.cache_root,
            feature_protocol_path=args.feature_protocol, cpu_threads=args.cpu_threads)
        print(f"Frozen {len(result['model_specs'])} groups and {len(result['main_cache_snapshot'])} main artifacts", flush=True)
    elif args.phase == "train":
        experiment.train_stage(args.output, stage=args.stage, task_filter=args.task)
    elif args.phase == "freeze-selections":
        result = experiment.freeze_selections(args.output)
        print(f"All {result['all_task_fold_models']} choices frozen before held-out evaluation", flush=True)
    elif args.phase == "evaluate":
        result = experiment.evaluate(args.output)
        print(f"Clean evaluation complete: {len(result['tasks'])} tasks", flush=True)
    elif args.phase == "freeze-stress":
        result = experiment.freeze_stress_cache(args.output)
        print(f"Frozen {len(result['artifacts'])} stress artifacts; no stress selection", flush=True)
    else:
        result = experiment.evaluate_stress(args.output)
        print(f"Stress evaluation complete: {len(result['tasks'])} tasks", flush=True)


if __name__ == "__main__":
    main()

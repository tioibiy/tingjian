"""Freeze, train in resumable stages, then evaluate all preregistered V2 models."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "train", "freeze-selections", "evaluate"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/affect_benchmark_v2")
    parser.add_argument("--stage", choices=["heads", "egemaps", "beats", "temporal", "all"], default="heads")
    parser.add_argument("--task", action="append", help="Optional exact task ID, repeat to select multiple tasks")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.cpu_threads)
    from animal_voice import affect_benchmark_v2 as benchmark
    if args.phase == "freeze":
        result = benchmark.freeze_protocol(args.output, cpu_threads=args.cpu_threads)
        print(f"Protocol frozen: {args.output / 'protocol.json'}; {len(result['model_specs'])} model groups", flush=True)
    elif args.phase == "train":
        benchmark.train_stage(args.output, stage=args.stage, task_filter=args.task)
    elif args.phase == "freeze-selections":
        result = benchmark.freeze_selections(args.output)
        print(f"All {result['all_task_fold_models']} task/fold/model selections frozen; test not yet evaluated", flush=True)
    else:
        result = benchmark.evaluate(args.output)
        print(f"Evaluation complete for {len(result['tasks'])} tasks: {args.output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()

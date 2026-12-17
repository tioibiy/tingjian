"""Run the predeclared official-split canine affect-label experiment."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from animal_voice.dog_training import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Train research classifiers of human-perceived canine arousal/valence")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/emotionalcanines_research/clean_manifest.jsonl")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dog_emotion_training_v1.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/emotionalcanines_research/features_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/dog_emotion_v1")
    args = parser.parse_args()
    result = run_experiment(args.manifest, args.config, args.cache, args.output)
    print(f"Completed {result['model_artifact_count']} trained models; report: {args.output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()

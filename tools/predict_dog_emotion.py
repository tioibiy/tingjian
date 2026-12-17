"""Predict the two human-rated canine affect dimensions from a local WAV."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from animal_voice.affect_inference import predict_dog_audio
from animal_voice.dog_training import write_json


def main():
    parser = argparse.ArgumentParser(description="Research prediction of human-perceived canine affect labels")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--breed", choices=("husky", "shiba"), required=True)
    parser.add_argument("--experiment", type=Path, default=ROOT / "runs/dog_emotion_v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    result = predict_dog_audio(args.audio, args.experiment, args.breed)
    write_json(args.output, result)
    print(json.dumps({attribute: row["label"] for attribute, row in result["predictions"].items()}, ensure_ascii=False))
    print(args.output)


if __name__ == "__main__":
    main()

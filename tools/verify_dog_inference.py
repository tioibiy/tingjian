"""Check independent WAV inference against held-out cached-feature predictions."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.affect_inference import predict_dog_audio
from animal_voice.dog_training import digest, write_json


def main():
    run = ROOT / "runs/dog_emotion_v1"
    saved = [json.loads(line) for line in (run / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    checks = []
    for breed in ("husky", "shiba"):
        audio_id = f"{breed}_test_00000"
        source = ROOT / "data/emotionalcanines_research" / breed / "test" / (audio_id + ".wav")
        inference = predict_dog_audio(source, run, breed)
        for attribute, prediction in inference["predictions"].items():
            recorded = [row for row in saved if row["audio_id"] == audio_id and row["task"] == f"{breed}_{attribute}" and row["primary"]]
            if len(recorded) != 1:
                raise ValueError("Missing or duplicate saved prediction")
            actual = np.asarray(list(prediction["class_scores"].values()))
            expected = np.asarray(recorded[0]["probabilities"])
            if not np.allclose(actual, expected, atol=1e-12, rtol=1e-12) or prediction["label"] != recorded[0]["predicted_label"]:
                raise ValueError("Real audio inference differs from held-out evaluation")
            checks.append({"audio_id": audio_id, "task": f"{breed}_{attribute}", "feature": prediction["feature_family"],
                           "audio_sha256": digest(source), "maximum_probability_difference": float(np.abs(actual-expected).max()),
                           "predicted_label_identical": True, "interpretation": "inference consistency only; not new independent accuracy evidence"})
    output = ROOT / "reports/dog_inference_verification_v1.json"
    write_json(output, {"status": "passed", "checks": checks, "model_source": str(run), "saved_predictions_sha256": digest(run / "test_predictions.jsonl")})
    print(output)


if __name__ == "__main__":
    main()

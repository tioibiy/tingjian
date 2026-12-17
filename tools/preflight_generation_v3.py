"""Validate the reviewed cat/dog cohort and freeze a GPU pilot specification.

This command performs CPU validation only. The emitted specification describes
a separate training step using the existing pinned SA3 trainer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_generation_data_v3 import approved_crop, audit_isolation, analyze_wave
from train_animal_lora import read_manifest


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def validate(manifest, animal="both"):
    import numpy as np
    import soundfile as sf
    manifest = Path(manifest).resolve()
    if not manifest.is_file():
        return {"status": "awaiting_human_review", "manifest": str(manifest),
                "review_page": str(manifest.parent / "review.html"), "gpu_training_started": False}
    parts = read_manifest(manifest)
    if parts["test"]:
        raise ValueError("This quality pilot uses reviewed training and validation cohorts only")
    rows = parts["train"] + parts["validation"]
    candidates = {row["audio_id"]: row for row in read_jsonl(manifest.parent / "available_candidates.jsonl")}
    labels = {"cat", "dog"} if animal == "both" else {animal}
    identities = {}
    for row in rows:
        if row["label"] not in labels or row.get("review_status") != "accepted" or row.get("manually_verified") is not True:
            raise ValueError("Expected reviewed rows for the selected animal cohort")
        source = candidates.get(row["audio_id"])
        if source is None or row["split"] != source["split"] or row["author"] != source["author"]:
            raise ValueError("Reviewed source identity or original split changed")
        if any(row.get(key) != source.get(key) for key in ("source_pcm_sha256", "label", "license", "license_url")):
            raise ValueError("Reviewed source provenance changed")
        crop = approved_crop(source, row["human_review"])
        if crop is None or row["prompt"] != crop[2] or row.get("prompt_source") != "human_listening_review":
            raise ValueError("Reviewed caption or decision changed")
        start, end, _ = crop
        if abs(row["crop_start_seconds"] - start) > 1e-9 or abs(row["crop_end_seconds"] - end) > 1e-9:
            raise ValueError("Prepared crop differs from reviewed crop")
        source_path, path = Path(source["path"]).resolve(), Path(row["path"]).resolve()
        if not path.is_relative_to(manifest.parent / "reviewed_audio"):
            raise ValueError("Prepared audio must be within this reviewed dataset")
        if row["source_sha256"] != source["sha256"] or sha256(source_path) != source["sha256"] or sha256(path) != row["sha256"]:
            raise ValueError("Audio hash differs from reviewed or prepared evidence")
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != 44100 or audio.shape[1] != 2 or not .3 <= len(audio) / rate <= 5.0001 or not np.isfinite(audio).all():
            raise ValueError("Expected finite stereo 44.1 kHz reviewed audio of 0.3 to 5 seconds")
        original, source_rate = sf.read(source_path, dtype="float32", always_2d=True)
        expected = original[round(start * source_rate):round(end * source_rate)]
        if source_rate != 44100:
            from math import gcd
            from scipy.signal import resample_poly
            divisor = gcd(source_rate, 44100)
            expected = resample_poly(expected, 44100 // divisor, source_rate // divisor, axis=0)
        if expected.shape[1] == 1:
            expected = np.repeat(expected, 2, axis=1)
        elif expected.shape[1] != 2:
            expected = np.repeat(expected.mean(axis=1, keepdims=True), 2, axis=1)
        if not np.array_equal(audio, expected.astype(np.float32)):
            raise ValueError("Prepared waveform differs from the reviewed source crop")
        metrics = analyze_wave(path.read_bytes())
        if not metrics["automatic_technical_checks_passed"]:
            raise ValueError("Prepared crop failed technical checks: " + ", ".join(metrics["technical_flags"]))
        for key in ("source_pcm_sha256", "source_sha256"):
            identity = (key, row[key])
            if identity in identities:
                raise ValueError("Duplicate source in the reviewed pilot")
            identities[identity] = row["split"]
    isolation = audit_isolation(rows)
    counts = {split: dict(Counter(row["label"] for row in parts[split])) for split in ("train", "validation")}
    minimum_train, minimum_validation = (10, 3) if animal == "both" else (20, 5)
    for label in labels:
        if counts["train"].get(label, 0) < minimum_train or counts["validation"].get(label, 0) < minimum_validation:
            raise ValueError(f"Reviewed {label} cohort requires {minimum_train} train and {minimum_validation} validation clips")
    if animal == "both" and len(set(counts["train"].values())) != 1:
        raise ValueError("Use reviewed_balanced.jsonl for equal cat/dog training exposure")
    return {"status": "ready_for_gpu_pilot", "manifest": str(manifest), "manifest_sha256": sha256(manifest),
            "candidate_manifest_sha256": sha256(manifest.parent / "available_candidates.jsonl"),
            "counts": counts, "isolation": isolation, "gpu_training_started": False,
            "selection_scope": "Reviewed development cohort; later comparison uses independent sources and fixed new seeds"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/generation_quality_v3/reviewed_balanced.jsonl")
    parser.add_argument("--animal", choices=("both", "cat", "dog"), default="both")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/generation_quality_v3/training_preflight.json")
    args = parser.parse_args()
    try:
        report = validate(args.manifest, args.animal)
    except (ValueError, OSError, KeyError) as exc:
        report = {"status": "blocked", "reason": str(exc), "gpu_training_started": False}
    if report["status"] == "ready_for_gpu_pilot":
        config = ROOT / "configs/stable_audio_3_base_local.json"
        report.update(model_config_sha256=sha256(config), model_config=json.loads(config.read_text(encoding="utf-8")),
                      training_script_sha256=sha256(ROOT / "tools/train_animal_lora.py"),
                      proposed_run={"steps": 100, "batch_size": 2, "rank": 8, "learning_rate": 5e-5,
                                    "seed": 20261207, "max_minutes": 20, "checkpoint_every": 50},
                      comparison_seeds=[127, 263, 401, 557],
                      gpu_budget={"reference_device": "RTX 5050 Laptop 8GB", "historical_600_step_seconds": 832.281,
                                  "historical_peak_allocated_bytes": 2305293312,
                                  "pilot_runtime_budget_minutes": 20})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "ready_for_gpu_pilot" else 2


if __name__ == "__main__":
    raise SystemExit(main())

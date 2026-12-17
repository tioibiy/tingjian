"""Paired evaluation for the separately trained, 50-example cat-label pilot."""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil

from compare_models import ROOT, STUDIO, file_hash, read, write_json
from conditions import cat_emotion_conditions, label, make_job


def jobs():
    protocol = read(STUDIO / "data/cat_emotion_pilot_v1/protocol.json")
    return [make_job(condition, seed) for condition in cat_emotion_conditions()
            for seed in protocol["evaluation_seeds"]]


def publish():
    import torch
    from safetensors import safe_open
    training = read(STUDIO / "runs/cat_emotion_lora_v1/training.json")
    if training["status"] != "complete" or training["global_step"] < training["args"]["steps"]:
        raise ValueError("The pilot must complete before release")
    adapter = STUDIO / "runs/cat_emotion_lora_v1/condition_lora.safetensors"
    if file_hash(adapter) != training["adapter_sha256"]:
        raise ValueError("Adapter hash mismatch")
    with safe_open(adapter, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        if len(keys) != training["adapter_tensors"] or not keys:
            raise ValueError("Adapter tensor count mismatch")
        if any(not bool(torch.isfinite(handle.get_tensor(key)).all()) for key in keys):
            raise ValueError("Non-finite adapter weights")
    config = read(STUDIO / "models/base.json")
    config.update(adapter_path=adapter.relative_to(ROOT).as_posix(), adapter_sha256=file_hash(adapter),
                  adapter_strength=1.0, experiment_name="cat_emotion_labels_pilot_v1")
    write_json(STUDIO / "models/cat_emotion_v1.json", config)
    write_json(STUDIO / "models/cat_emotion_model_card.json", {
        "status": "small_sample_research_pilot", "training_steps": training["global_step"],
        "adapter_tensors": len(keys), "config": config, "training_protocol": training["data_protocol"],
        "quality_improvement_validated": False, "human_listening_completed": False,
        "psychological_emotion_ground_truth": False, "automatic_emotion_accuracy_available": False})
    print("Published cat-label pilot", config["adapter_sha256"], flush=True)


def generate(variant):
    from animal_voice.planning import make_plan
    from animal_voice.runner import run_plan
    config = read(STUDIO / "models" / ("base.json" if variant == "base" else "cat_emotion_v1.json"))
    run_plan(make_plan(jobs(), config), STUDIO / "runs/cat_emotion_comparison_v1" / variant, limit=len(jobs()))


def evaluate():
    import numpy as np
    import soundfile as sf
    directory = STUDIO / "runs/cat_emotion_comparison_v1"
    runs = {variant: read(directory / variant / "run.json") for variant in ("base", "trained")}
    expected = jobs()
    ignored = {"adapter_path", "adapter_sha256", "adapter_strength", "experiment_name"}
    configs = [{k: v for k, v in run["plan"]["config"].items() if k not in ignored} for run in runs.values()]
    if configs[0] != configs[1]:
        raise ValueError("Sampling configuration differs")
    for run in runs.values():
        if run["status"] != "complete" or len(run["completed_jobs"]) != len(expected) or run["plan"]["jobs"] != expected:
            raise ValueError("Incomplete or changed fixed comparison plan")
    lookup = {v: {row["job_id"]: row for row in run["completed_jobs"]} for v, run in runs.items()}
    pairs = []
    for job in expected:
        pair = {"id": job["job_id"], "label": label(job["condition"]), "condition": job["condition"], "seed": job["seed"]}
        for variant in runs:
            row = lookup[variant][job["job_id"]]
            source = directory / variant / row["path"]
            wave, rate = sf.read(source, dtype="float32", always_2d=True)
            if file_hash(source) != row["sha256"] or len(wave) != round(rate * job["duration_seconds"]) or not np.isfinite(wave).all():
                raise ValueError("Invalid generated audio")
            pair[variant] = {"relative_path": source.relative_to(STUDIO).as_posix(), "sha256": row["sha256"],
                "frames": len(wave), "sample_rate": rate, "peak": float(np.abs(wave).max()),
                "rms": float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))), "generation_seconds": row["generation_seconds"],
                "audio_url": f"/api/cat-emotion-comparison/audio/{job['job_id']}/{variant}"}
        pairs.append(pair)
    training = read(STUDIO / "runs/cat_emotion_lora_v1/training.json")
    report = {"schema": "cat-emotion-pilot-comparison-v1", "status": "complete", "pair_count": len(pairs),
        "audio_count": 2 * len(pairs), "human_ratings_count": 0, "pairs": pairs,
        "validation_loss": {"before": training["baseline_validation_metrics"]["metrics"]["val/avg_loss"],
                            "after": training["validation_metrics"]["metrics"]["val/avg_loss"],
                            "fixed_panel_size": 10, "fixed_noise_seed": 20261102},
        "all_requested_seeds_included": True, "human_naturalness_improvement_established": False,
        "automatic_emotion_accuracy_available": False,
        "conclusion": "猫叫标签小样本试验：40 段训练、10 段验证。已保留 10 类标签的全部配对音频；尚无盲听评分，标签符合度与自然度改善未确立。",
        "limitations": training["data_protocol"]["limitations"]}
    write_json(STUDIO / "reports/cat_emotion_comparison.json", report)
    blind = STUDIO / "reports/cat_emotion_blind_listening"
    if not blind.exists():
        (blind / "audio").mkdir(parents=True)
        entries = [(pair, variant) for pair in pairs for variant in runs]
        random.Random(20261102).shuffle(entries)
        key = []
        with (blind / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "requested_label", "cat_match_1_to_5", "label_impression_match_1_to_5", "naturalness_1_to_5", "artifact_absence_1_to_5", "notes"])
            for index, (pair, variant) in enumerate(entries, 1):
                identity = f"sample_{index:03d}"
                shutil.copyfile(STUDIO / pair[variant]["relative_path"], blind / "audio" / (identity + ".wav"))
                writer.writerow([identity, pair["label"], "", "", "", "", ""])
                key.append({"sample_id": identity, "pair_id": pair["id"], "variant": variant, "sha256": pair[variant]["sha256"]})
        write_json(blind / "organizer_key.json", key)
        (blind / "README.txt").write_text("只向评分者提供 audio 与 ratings.csv；organizer_key.json 由组织者保管。\n每项 1 分最差、5 分最好，无法判断留空。标签匹配仅评价人的听感印象，不验证猫的真实心理状态。\n", encoding="utf-8")
    print(json.dumps({"pairs": len(pairs), "validation_loss": report["validation_loss"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "generate", "evaluate"))
    parser.add_argument("--variant", choices=("base", "trained"))
    args = parser.parse_args()
    if args.action == "publish":
        publish()
    elif args.action == "generate":
        if not args.variant:
            parser.error("--variant is required")
        generate(args.variant)
    else:
        evaluate()

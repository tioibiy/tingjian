"""Frozen paired base/adapter generation, auditable proxy checks and blind listening."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

STUDIO = Path(__file__).resolve().parent
ROOT = STUDIO.parent
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, write_json
from conditions import all_conditions, condition_id, label, make_job


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jobs():
    protocol = read(STUDIO / "data/condition_v1/protocol.json")
    return [make_job(c, seed) for c in all_conditions() if protocol["train_counts"].get(condition_id(c), 0)
            for seed in protocol["evaluation_seeds"]]


def publish_model():
    from safetensors import safe_open
    training = read(STUDIO / "runs/condition_lora_v1/training.json")
    if training["status"] != "complete" or training["global_step"] < training["args"]["steps"]:
        raise ValueError("Training must actually complete before publishing a model")
    adapter = STUDIO / "runs/condition_lora_v1/condition_lora.safetensors"
    if file_hash(adapter) != training["adapter_sha256"]:
        raise ValueError("Adapter hash mismatch")
    import torch
    with safe_open(adapter, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        if len(keys) != training["adapter_tensors"] or not keys:
            raise ValueError("Adapter tensor count mismatch")
        if any(not bool(torch.isfinite(handle.get_tensor(key)).all()) for key in keys):
            raise ValueError("Non-finite adapter weights")
    config = read(STUDIO / "models/base.json")
    config.update(adapter_path=adapter.relative_to(ROOT).as_posix(), adapter_sha256=file_hash(adapter),
                  adapter_strength=1.0, experiment_name="cat_context_dog_affect_lora_v1")
    write_json(STUDIO / "models/condition_v1.json", config)
    write_json(STUDIO / "models/model_card.json", {"schema": "animal-condition-model-card-v1", "status": "research_trained",
               "training_steps": training["global_step"], "adapter_tensors": len(keys), "config": config,
               "trainable_parameters": training["trainable_parameters"], "training_protocol": training["data_protocol"],
               "quality_improvement_validated": False, "human_listening_completed": False})
    print("Published independently trained conditional adapter", config["adapter_sha256"], flush=True)


def generate(variant):
    from animal_voice.planning import make_plan
    from animal_voice.runner import run_plan
    config = read(STUDIO / "models" / ("base.json" if variant == "base" else "condition_v1.json"))
    output = STUDIO / "runs/comparison_v1" / variant
    run_plan(make_plan(jobs(), config), output, limit=len(jobs()))


def evaluate():
    import numpy as np
    import soundfile as sf
    runs = {v: read(STUDIO / f"runs/comparison_v1/{v}/run.json") for v in ("base", "trained")}
    expected = jobs()
    if any(r["status"] != "complete" or len(r["completed_jobs"]) != len(expected) for r in runs.values()):
        raise ValueError("Both full runs must complete; no cherry-picked subsets")
    if runs["base"]["plan"]["jobs"] != runs["trained"]["plan"]["jobs"]:
        raise ValueError("Paired conditions differ")
    left, right = runs["base"]["plan"]["config"], runs["trained"]["plan"]["config"]
    ignored = {"adapter_path", "adapter_sha256", "adapter_strength", "experiment_name"}
    if {k:v for k,v in left.items() if k not in ignored} != {k:v for k,v in right.items() if k not in ignored}:
        raise ValueError("Non-adapter sampling configuration differs")
    tasks, summaries = [], {}
    for variant, run in runs.items():
        done_by_id = {r["job_id"]: r for r in run["completed_jobs"]}
        summaries[variant] = {}
        for job in expected:
            row = done_by_id[job["job_id"]]
            source = STUDIO / "runs/comparison_v1" / variant / row["path"]
            if file_hash(source) != row["sha256"]:
                raise ValueError("Generated file changed")
            wave, rate = sf.read(source, dtype="float32", always_2d=True)
            if len(wave) != round(rate * job["duration_seconds"]) or not np.isfinite(wave).all():
                raise ValueError("Invalid generated duration or samples")
            folder = STUDIO / "runs/comparison_v1/proxy" / variant / job["job_id"]
            folder.mkdir(parents=True, exist_ok=True)
            request = {"source": str(source), "animal": job["condition"]["animal"], "breed": job["condition"].get("breed")}
            write_json(folder / "request.json", request)
            tasks.append((folder, source))
            summaries[variant][job["job_id"]] = {"relative_path": source.relative_to(STUDIO).as_posix(),
                "sha256": row["sha256"], "frames": len(wave), "sample_rate": rate,
                "peak": float(np.max(np.abs(wave))), "rms": float(np.sqrt(np.mean(wave.astype(np.float64)**2))),
                "generation_seconds": row["generation_seconds"],
                "audio_url": f"/api/comparison/audio/{job['job_id']}/{variant}"}

    def proxy(task):
        folder, source = task
        result_file = folder / "result.json"
        if result_file.exists():
            return
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        with (folder / "worker.log").open("w", encoding="utf-8") as log:
            subprocess.run([str(ROOT / ".venv-analysis/Scripts/python.exe"), str(STUDIO / "worker.py"),
                            "--kind", "recognize", "--request", str(folder / "request.json"), "--output", str(result_file)],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)
        print("Proxy evaluated:", source.name, flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(proxy, tasks))
    pairs, scores = [], {v: {"cat_context": [], "dog_arousal": [], "dog_valence": []} for v in runs}
    for job in expected:
        pair = {"id": job["job_id"], "label": label(job["condition"]), "condition": job["condition"], "seed": job["seed"]}
        for variant in runs:
            entry = summaries[variant][job["job_id"]]
            result = read(STUDIO / "runs/comparison_v1/proxy" / variant / job["job_id"] / "result.json")
            truth, raw = job["condition"], result["raw"]
            if truth["animal"] == "cat":
                agreement = {"cat_context": raw["predicted_context_code"] == truth["context"]}
            else:
                agreement = {"dog_" + key: raw["predictions"][key]["label"] == truth[key] for key in ("arousal", "valence")}
            for key, value in agreement.items():
                scores[variant][key].append(int(value))
            pair[variant] = {**entry, "proxy_agreement": agreement, "proxy_summary": result["summary"]}
        pairs.append(pair)
    training = read(STUDIO / "runs/condition_lora_v1/training.json")
    before = training["baseline_validation_metrics"]["metrics"]["val/avg_loss"]
    after = training["validation_metrics"]["metrics"]["val/avg_loss"]
    report = {"schema": "animal-condition-comparison-v1", "status": "complete", "pair_count": len(pairs),
              "audio_count": len(pairs) * 2, "human_ratings_count": 0,
              "validation_loss": {"before": before, "after": after, "fixed_panel_size": 42, "fixed_noise_seed": 20261102},
              "proxy_agreement": {v: {k: {"matched": sum(vals), "total": len(vals), "fraction": sum(vals)/len(vals)} for k, vals in attrs.items()} for v, attrs in scores.items()},
              "pairs": pairs, "all_requested_seeds_included": True, "human_naturalness_improvement_established": False,
              "conclusion": "已完成固定条件的训练前后对照。分类器一致性仅为代理指标；尚无人工盲听评分，不能据此认定自然度或真实情绪控制改善。",
              "limitations": read(STUDIO / "data/condition_v1/protocol.json")["limitations"]}
    write_json(STUDIO / "reports/comparison.json", report)
    blind = STUDIO / "reports/blind_listening"
    if not blind.exists():
        blind.mkdir(parents=True)
        (blind / "audio").mkdir()
        entries = [(pair, variant) for pair in pairs for variant in runs]
        random.Random(20261102).shuffle(entries)
        key = []
        with (blind / "ratings.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "requested_condition", "animal_match_1_to_5", "condition_match_1_to_5", "naturalness_1_to_5", "artifact_absence_1_to_5", "notes"])
            for index, (pair, variant) in enumerate(entries, 1):
                identity = f"sample_{index:03d}"
                shutil.copyfile(STUDIO / pair[variant]["relative_path"], blind / "audio" / (identity + ".wav"))
                writer.writerow([identity, pair["label"], "", "", "", "", ""])
                key.append({"sample_id": identity, "pair_id": pair["id"], "variant": variant, "sha256": pair[variant]["sha256"]})
        write_json(blind / "organizer_key.json", key)
        (blind / "README.txt").write_text("向评分者提供 audio 文件夹和 ratings.csv，保管 organizer_key.json，不向评分者透露模型身份。\n每项 1 分最差、5 分最好；无法判断请留空。猫评分针对采集情境的听感印象，不是验证心理状态。\n", encoding="utf-8")
    print(json.dumps({"pairs": len(pairs), "validation_loss": report["validation_loss"], "proxy_agreement": report["proxy_agreement"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "generate", "evaluate"))
    parser.add_argument("--variant", choices=("base", "trained"))
    args = parser.parse_args()
    if args.action == "publish":
        publish_model()
    elif args.action == "generate":
        if not args.variant:
            parser.error("--variant is required for generate")
        generate(args.variant)
    else:
        evaluate()

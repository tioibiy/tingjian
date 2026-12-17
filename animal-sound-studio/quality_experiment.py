"""Frozen full-panel clipping/LoRA-strength experiment; never overwrites old runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

STUDIO = Path(__file__).resolve().parent
ROOT = STUDIO.parent
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, object_hash, write_json
from conditions import all_conditions, cat_emotion_conditions, make_job, label

STRENGTHS = (0.0, 0.25, 0.5, 1.0)
SEEDS = (101, 211)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def strength_id(value):
    return {0.0: "s000", 0.25: "s025", 0.5: "s050", 1.0: "s100"}[value]


def protocol():
    profiles = []
    for name, filename, conditions in (("context_dog", "condition_v1.json", all_conditions()),
                                        ("cat_labels", "cat_emotion_v1.json", cat_emotion_conditions())):
        config = read(STUDIO / "models" / filename)
        profiles.append({"id": name, "config": config,
                         "jobs": [make_job(c, s) for c in conditions for s in SEEDS]})
    return {"schema": "animal-audio-quality-v1", "profiles": profiles, "strengths": STRENGTHS,
            "planned_generations": 248, "condition_seed_groups": 62,
            "sampling_unchanged": "5 seconds, 50 steps, CFG 7, original prompts, original seeds 101/211",
            "capture": "Capture exact decoder output before upstream final clamp; assert clipped raw equals upstream output sample-for-sample.",
            "playback": "Preserve raw FLOAT; constant attenuation only, estimated 4x peak <= -1 dBFS; no filter/compressor/denoiser.",
            "listening": "Match BS.1770 integrated loudness within each condition/seed group by constant gain (amplification allowed for matching), maximum -23 LUFS; constrain all to estimated -1 dBTP.",
            "selection": "All 31 existing conditions, both previous seeds, all four strengths; no result-based exclusion.",
            "limitations": ["Same development conditions and seeds, not an external validation set.",
                            "No human listening ratings yet; clipping removal does not establish improved naturalness.",
                            "Cat labels mix author-labelled emotions and behaviors; dog affect is human perception."]}


def run(output, limit=None, cpu_threads=None):
    from animal_voice.runner import select_gpu, resolve_local_sa3, load_verified_lora, package_versions
    from quality_audio import generate_raw, safe_playback, save_wave
    select_gpu()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    os.chdir(ROOT)
    if output.exists():
        raise FileExistsError("Choose a fresh experiment directory")
    output.mkdir(parents=True)
    plan = protocol()
    write_json(output / "protocol.json", plan)
    record = {"status": "loading", "started_at": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": object_hash(plan), "smoke_limit": limit,
              "source_sha256": {p.name: file_hash(p) for p in (Path(__file__), STUDIO / "quality_audio.py")},
              "packages": package_versions(), "completed_jobs": [], "profiles": {}}
    write_json(output / "run.json", record)
    started = time.perf_counter()
    try:
        import torch
        import numpy as np
        import soundfile as sf
        from stable_audio_3 import StableAudioModel
        from stable_audio_3.loading_utils import load_diffusion_cond
        import stable_audio_3.model as module
        import stable_audio_3.inference.sampling as sampling
        if cpu_threads is not None:
            torch.set_num_threads(cpu_threads)
        record["cpu_threads"] = torch.get_num_threads()
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device")
        torch.cuda.reset_peak_memory_stats()
        record["gpu"] = {"name": torch.cuda.get_device_name(0),
                         "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory}
        record["upstream_sha256"] = {"model": file_hash(module.__file__), "sampling": file_hash(sampling.__file__)}
        for profile in plan["profiles"]:
            config = profile["config"]
            model_config, checkpoint, provenance = resolve_local_sa3(config)
            network = load_diffusion_cond(model_config, checkpoint, device="cuda", model_half=True)
            network.use_lora = False
            network.lora_names = []
            model = StableAudioModel(network, model_config, "cuda", True)
            provenance["adapter"] = load_verified_lora(model, config, torch)
            record["profiles"][profile["id"]] = provenance
            record["status"] = "generating"
            for job in profile["jobs"]:
                for strength in STRENGTHS:
                    mark = time.perf_counter()
                    model.set_lora_strength(strength)
                    raw, legacy = generate_raw(model, job, config)
                    torch.cuda.synchronize()
                    rate = int(model.model.sample_rate)
                    safe, gain = safe_playback(raw, rate)
                    identity = f"{job['job_id']}-{strength_id(strength)}"
                    saved = {}
                    for kind, values in (("raw", raw), ("legacy", legacy), ("safe", safe)):
                        item = save_wave(output / "audio" / f"{identity}-{kind}.wav", values, rate)
                        item["relative_path"] = Path(item.pop("path")).relative_to(STUDIO).as_posix()
                        saved[kind] = item
                    row = {"id": identity, "profile": profile["id"], "job": job, "label": label(job["condition"]),
                           "strength": strength, "gain": gain, "audio": saved,
                           "exact_upstream_clamp_verified": True, "generation_seconds": time.perf_counter() - mark}
                    if strength in (0, 1):
                        old_dir = "comparison_v1" if profile["id"] == "context_dog" else "cat_emotion_comparison_v1"
                        old = STUDIO / "runs" / old_dir / ("base" if strength == 0 else "trained") / (job["job_id"] + ".wav")
                        old_wave, old_rate = sf.read(old, dtype="float32", always_2d=True)
                        row["previous_output_check"] = {"sha256": file_hash(old), "sample_rate": old_rate,
                            "exact_equal": bool(np.array_equal(old_wave, legacy)),
                            "max_abs_difference": float(np.max(np.abs(old_wave - legacy)))}
                    record["completed_jobs"].append(row)
                    record.update(elapsed_seconds=time.perf_counter() - started,
                                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
                    write_json(output / "run.json", record)
                    print(f"{len(record['completed_jobs'])}/{limit or 248} {identity} raw_peak={saved['raw']['peak']:.4f} gain={gain:.4f}", flush=True)
                    if limit and len(record["completed_jobs"]) >= limit:
                        break
                if limit and len(record["completed_jobs"]) >= limit:
                    break
            del model, network
            torch.cuda.empty_cache()
            if limit and len(record["completed_jobs"]) >= limit:
                break
        record["status"] = "smoke_complete" if limit else "complete"
        record["elapsed_seconds"] = time.perf_counter() - started
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "run.json", record)
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - started)
        write_json(output / "run.json", record)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDIO / "runs/quality_v1")
    parser.add_argument("--smoke-limit", type=int)
    parser.add_argument("--cpu-threads", type=int)
    args = parser.parse_args()
    if args.smoke_limit is not None and not 1 <= args.smoke_limit <= 248:
        parser.error("Smoke limit must be between 1 and 248")
    if args.cpu_threads is not None and not 1 <= args.cpu_threads <= 32:
        parser.error("CPU threads must be between 1 and 32")
    run(args.output.resolve(), args.smoke_limit, args.cpu_threads)

"""Capture decoded audio before the official SA3 clamp, from the same sample call."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

from generation_v2_common import (ROOT, file_hash, load_sa3, object_hash, prepare_device,
                                  project_path, read_json, save_clamp_comparison, write_json)


def capture_once(model, module, kwargs, torch):
    original = module.sample_diffusion
    captured = []

    def capture(*args, **options):
        if not options.get("decode"):
            raise ValueError("Raw capture requires decoded audio")
        result = original(*args, **options)
        captured.append(result.detach().float().cpu().clone())
        return result

    module.sample_diffusion = capture
    try:
        official = model.generate(**kwargs).detach().float().cpu()
    finally:
        module.sample_diffusion = original
    if len(captured) != 1 or official.ndim != 3 or official.shape[0] != 1:
        raise ValueError("Unexpected sampling call count or output dimensions")
    raw = captured[0][..., :official.shape[-1]]
    if raw.shape != official.shape or not torch.equal(raw.clamp(-1, 1), official):
        raise ValueError("Raw sample does not reproduce the official returned audio")
    return raw[0].transpose(0, 1).numpy(), official[0].transpose(0, 1).numpy()


def validate_jobs(plan):
    jobs = plan["jobs"]
    if not jobs or len({j["job_id"] for j in jobs}) != len(jobs):
        raise ValueError("Jobs must be nonempty and uniquely identified")
    for job in jobs:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", job["job_id"]):
            raise ValueError("Unsafe job id")
        if not isinstance(job["seed"], int) or isinstance(job["seed"], bool) or job["seed"] < 0:
            raise ValueError("Each job needs a fixed nonnegative integer seed")
        if not 1 <= job["duration_seconds"] <= 30 or not job["prompt"].strip():
            raise ValueError("Diagnostic jobs require a prompt and 1-30 second duration")
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu")
    args = parser.parse_args()
    config, plan = read_json(project_path(args.config)), read_json(project_path(args.plan))
    jobs = validate_jobs(plan)
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    record = {"schema_version": "animal-voice-raw-capture-v2", "status": "starting",
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "config": config,
              "plan": plan, "plan_sha256": object_hash(plan), "completed_jobs": [],
              "source_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("generation_v2_*.py"))}}
    write_json(output / "diagnostic.json", record)
    started = time.perf_counter()
    try:
        torch, runtime = prepare_device(args.device, args.gpu)
        record["runtime"] = runtime
        load_start = time.perf_counter()
        model, module, provenance = load_sa3(config, args.device, torch)
        record["model"] = provenance
        record["model_load_seconds"] = time.perf_counter() - load_start
        sample_rate = int(model.model.sample_rate)
        for job in jobs:
            kwargs = {"prompt": job["prompt"], "negative_prompt": config.get("negative_prompt") or None,
                      "duration": job["duration_seconds"], "steps": job.get("num_inference_steps", config["num_inference_steps"]),
                      "cfg_scale": job.get("guidance_scale", config["guidance_scale"]), "seed": job["seed"], "batch_size": 1}
            if "chunked_decode" in job:
                kwargs["chunked_decode"] = job["chunked_decode"]
            job_started = time.perf_counter()
            raw, official = capture_once(model, module, kwargs, torch)
            result = save_clamp_comparison(output / job["job_id"], raw, official, sample_rate)
            result.update({"job": job, "effective_generate_kwargs": kwargs, "elapsed_seconds": time.perf_counter() - job_started})
            reference = job.get("reference_audio")
            if reference:
                import numpy as np
                import soundfile as sf
                path = project_path(reference)
                ref, ref_sr = sf.read(path, dtype="float32", always_2d=True)
                same = ref_sr == sample_rate and ref.shape == official.shape
                result["reference_replay"] = {"file": str(path), "sha256": file_hash(path),
                    "same_sample_rate_and_shape": same, "samples_exactly_equal": same and bool(np.array_equal(ref, official)),
                    "max_abs_difference": float(np.max(np.abs(ref - official))) if same else None}
            record["completed_jobs"].append(result)
            record["status"] = "running"
            write_json(output / "diagnostic.json", record)
            print(json.dumps({"completed": len(record["completed_jobs"]), "total": len(jobs), "job_id": job["job_id"],
                              "raw_peak": result["artifacts"]["raw_decoder"]["peak_amplitude"],
                              "overrange": result["artifacts"]["raw_decoder"]["overrange_sample_fraction"]}), flush=True)
        record["status"] = "complete"
        if args.device == "cuda":
            record["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated()
    except Exception as exc:
        record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / "diagnostic.json", record)


if __name__ == "__main__":
    main()

"""Pinned offline TangoFlux inference using the text encoder bundled in its weights."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time

from generation_v2_common import (audio_statistics, file_hash, object_hash, prepare_device,
                                  project_path, read_json, save_audio, write_json)
from generation_v2_raw_capture import validate_jobs


from animal_voice.tangoflux_backend import load_tangoflux, generate_tangoflux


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
    if any("guidance_scale" in j or "num_inference_steps" in j or "chunked_decode" in j for j in jobs):
        raise ValueError("TangoFlux plan cannot silently use SA3-specific parameter overrides")
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    record = {"schema_version": "animal-voice-candidate-run-v2", "status": "starting",
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "config": config,
              "plan": plan, "plan_sha256": object_hash(plan), "completed_jobs": []}
    started = time.perf_counter()
    write_json(output / "run.json", record)
    try:
        torch, runtime = prepare_device(args.device, args.gpu)
        record["runtime"] = runtime
        load_start = time.perf_counter()
        network, vae, provenance = load_tangoflux(config, args.device, torch)
        record.update(model=provenance, model_load_seconds=time.perf_counter() - load_start)
        sample_rate = int(vae.config.sampling_rate)
        for job in jobs:
            job_started = time.perf_counter()
            raw, generation_metadata = generate_tangoflux(network, vae, job, config, torch, return_metadata=True)
            generation_seconds = time.perf_counter() - job_started
            target = output / job["job_id"]
            target.mkdir()
            raw_artifact = save_audio(target / "raw_decoder.wav", raw, sample_rate)
            gain = min(1.0, 0.95 / max(raw_artifact["peak_amplitude"], 1e-12))
            preview = save_audio(target / "preview.wav", raw * gain, sample_rate)
            result = {"job": job, "raw_decoder": raw_artifact, "preview": preview,
                      "generation_metadata": generation_metadata, "generation_seconds": generation_seconds,
                      "generation_timing_scope": "inference_flow, VAE decode, finite check, and CPU transfer; excludes audio file writes and statistics",
                      "preview_constant_gain": gain, "processing": "no clamp; preview uses one constant gain only",
                      "elapsed_seconds": time.perf_counter() - job_started}
            record["completed_jobs"].append(result)
            record["status"] = "running"
            write_json(output / "run.json", record)
            print(json.dumps({"completed": len(record["completed_jobs"]), "total": len(jobs), "job_id": job["job_id"],
                              "raw_peak": raw_artifact["peak_amplitude"]}), flush=True)
        record["status"] = "complete"
        if args.device == "cuda":
            record["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated()
    except Exception as exc:
        record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / "run.json", record)


if __name__ == "__main__":
    main()

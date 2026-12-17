"""Studio inference with preserved decoder output and selectable playback treatment."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import time

from animal_voice.common import file_hash, write_json
from animal_voice.planning import make_plan
from animal_voice.runner import select_gpu, resolve_local_sa3, load_verified_lora, package_versions
from quality_audio import generate_raw, safe_playback, save_wave


def run_one(job, config, output, output_mode="safe"):
    if output_mode not in ("safe", "legacy"):
        raise ValueError("Unknown output treatment")
    select_gpu()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Do not overwrite earlier generated outputs")
    output.mkdir(parents=True)
    started = time.perf_counter()
    record = {"schema_version": "animal-voice-preserved-output-v1", "status": "loading",
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "plan": make_plan([job], config),
              "packages": package_versions(), "completed_jobs": [], "output_mode": output_mode,
              "source_sha256": {p.name: file_hash(p) for p in (Path(__file__), Path(__file__).with_name("quality_audio.py"))}}
    write_json(output / "run.json", record)
    try:
        import torch
        from stable_audio_3 import StableAudioModel
        from stable_audio_3.loading_utils import load_diffusion_cond
        import stable_audio_3.model as module
        if not torch.cuda.is_available():
            raise RuntimeError("GPU generation is unavailable")
        torch.cuda.reset_peak_memory_stats()
        record["gpu"] = {"name": torch.cuda.get_device_name(0), "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory}
        model_config, checkpoint, provenance = resolve_local_sa3(config)
        network = load_diffusion_cond(model_config, checkpoint, device="cuda", model_half=True)
        network.use_lora = False
        network.lora_names = []
        model = StableAudioModel(network, model_config, "cuda", True)
        if config.get("adapter_path"):
            provenance["adapter"] = load_verified_lora(model, config, torch)
        provenance["upstream_model_module_sha256"] = file_hash(module.__file__)
        record.update(model=provenance, status="generating")
        write_json(output / "run.json", record)
        mark = time.perf_counter()
        raw, legacy = generate_raw(model, job, config)
        torch.cuda.synchronize()
        rate = int(model.model.sample_rate)
        safe, gain = safe_playback(raw, rate)
        raw_info = save_wave(output / (job["job_id"] + ".raw.wav"), raw, rate)
        legacy_info = save_wave(output / (job["job_id"] + ".legacy.wav"), legacy, rate)
        playback = save_wave(output / (job["job_id"] + ".wav"), safe if output_mode == "safe" else legacy, rate)
        metadata = {**playback, "path": Path(playback["path"]).name, "job_id": job["job_id"], "seed": job["seed"],
                    "raw_path": Path(raw_info["path"]).name, "raw_sha256": raw_info["sha256"], "raw_peak_amplitude": raw_info["peak"],
                    "legacy_path": Path(legacy_info["path"]).name, "legacy_sha256": legacy_info["sha256"],
                    "playback_constant_gain": gain if output_mode == "safe" else 1.0,
                    "output_mode": output_mode, "exact_upstream_clamp_verified": True,
                    "generation_seconds": time.perf_counter() - mark,
                    "processing": "Raw decoder FLOAT retained. " + ("Playback uses constant attenuation only, with -1 dB estimated 4x peak headroom." if output_mode == "safe" else "Playback reproduces original upstream hard clamp.")}
        record.update(status="complete", completed_jobs=[metadata], elapsed_seconds=time.perf_counter() - started,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), sample_rate=rate)
        write_json(output / "run.json", record)
        return record
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "run.json", record)
        raise

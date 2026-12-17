"""CPU-only full-model adapter loading audit; never generates audio."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, write_json
from animal_voice.planning import validate_config
from animal_voice.runner import load_verified_lora, resolve_local_sa3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/stable_audio_3_lora_pilot.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new audit output; preserve previous evidence")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    validate_config(config)
    if not config.get("adapter_path"):
        raise ValueError("An adapter configuration is required")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    started = time.monotonic()
    record = {"schema_version": "animal-voice-lora-loading-audit-v1", "status": "loading", "device": "cpu",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "config_sha256": file_hash(args.config),
              "verifier_sha256": file_hash(__file__), "runner_sha256": file_hash(ROOT / "src/animal_voice/runner.py"),
              "generates_audio": False, "uses_gpu": False}
    write_json(args.output, record)
    try:
        import torch
        from stable_audio_3 import StableAudioModel
        from stable_audio_3.loading_utils import load_diffusion_cond
        import stable_audio_3.model as model_module
        torch.set_num_threads(4)
        effective, weights, provenance = resolve_local_sa3(config)
        # Preserve the production base dtype and identical upstream constructor;
        # only the device differs. No forward pass or CUDA allocation is needed.
        network = load_diffusion_cond(effective, weights, device="cpu", model_half=True)
        network.use_lora = False
        network.lora_names = []
        model = StableAudioModel(network, effective, "cpu", True)
        record["adapter"] = load_verified_lora(model, config, torch)
        record["base"] = provenance
        record["upstream_model_module_sha256"] = file_hash(model_module.__file__)
        record["cuda_initialized"] = torch.cuda.is_initialized()
        if record["cuda_initialized"]:
            raise RuntimeError("CPU audit unexpectedly initialized CUDA")
        previous = []
        for path in sorted((ROOT / "runs").rglob("run.json")):
            run = json.loads(path.read_text(encoding="utf8"))
            previous_config = run.get("plan", {}).get("config", {})
            previous_model = run.get("model", {})
            if previous_config.get("adapter_sha256") != config["adapter_sha256"]:
                continue
            previous.append({"run": str(path.relative_to(ROOT)), "run_sha256": file_hash(path),
                "status": run.get("status"), "completed_audio_count": len(run.get("completed_jobs", [])),
                "recorded_adapter_sha256": previous_model.get("adapter", {}).get("sha256"),
                "same_adapter": previous_model.get("adapter", {}).get("sha256") == config["adapter_sha256"],
                "same_base_revision": previous_model.get("resolved_revision") == provenance["resolved_revision"],
                "same_upstream_model_module": previous_model.get("upstream_model_module_sha256") == record["upstream_model_module_sha256"]})
        record.update(status="complete", matching_prior_runs=previous,
                      scope="Verifies every adapter key, shape and finite value against a CPU reload using the same upstream loader and production base dtype. Prior run files are read-only and are not rewritten.")
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

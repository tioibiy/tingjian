"""CPU-only strict checkpoint-loading check; never generate audio or acquire GPU."""
import argparse
from datetime import datetime, timezone
import json
import time

from generation_v2_common import prepare_device, project_path, read_json, write_json
from generation_v2_tangoflux import load_tangoflux


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tangoflux_v2.json")
    parser.add_argument("--output", default="reports/generation_v2_tangoflux_load_check.json")
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.wait_seconds <= 3600:
        raise ValueError("Bounded wait must be between zero and one hour")
    config = read_json(project_path(args.config))
    output = project_path(args.output)
    if output.exists():
        raise ValueError("Do not overwrite an earlier load check")
    manifest = project_path(config["local_model_dir"]) / "download_manifest.json"
    deadline = time.monotonic() + args.wait_seconds
    while not manifest.is_file():
        if time.monotonic() >= deadline:
            raise RuntimeError("Model download manifest not yet complete")
        print("Waiting for the existing pinned model download; no extra download or GPU use", flush=True)
        time.sleep(min(30, max(0, deadline - time.monotonic())))
    started = time.perf_counter()
    torch, runtime = prepare_device("cpu")
    network, vae, provenance = load_tangoflux(config, "cpu", torch)
    if any(value.device.type != "cpu" for value in list(network.parameters()) + list(vae.parameters())):
        raise RuntimeError("Strict load check placed model weights outside CPU")
    result = {"schema_version": "animal-voice-tangoflux-load-check-v2", "status": "complete",
              "checked_at_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime,
              "model": provenance, "sample_rate": int(vae.config.sampling_rate),
              "max_duration_seconds": network.max_duration, "elapsed_seconds": time.perf_counter() - started,
              "all_model_parameters_on_cpu": True,
              "limit": "CPU exact-weight loading and architecture/tokenizer compatibility only; no audio generation, listening result, GPU check, or quality claim"}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

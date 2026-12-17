"""CPU strict load audit for the existing publisher's SA3 loader; no generation."""
import argparse
from datetime import datetime, timezone
import json
import time

from generation_v2_common import load_sa3, prepare_device, project_path, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = project_path(args.output)
    if output.exists():
        raise ValueError("Do not overwrite prior load evidence")
    config = read_json(project_path(args.config))
    torch, runtime = prepare_device("cpu")
    started = time.perf_counter()
    record = {"schema_version": "animal-voice-sa3-load-check-v2", "status": "starting", "runtime": runtime, "config": config}
    write_json(output, record)
    try:
        model, module, provenance = load_sa3(config, "cpu", torch)
        record.update(status="complete", model=provenance, sample_rate=int(model.model.sample_rate),
                      checked_at_utc=datetime.now(timezone.utc).isoformat(),
                      limit="CPU exact-weight load only; no GPU, audio generation, speed or quality validation")
    except Exception as exc:
        record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        write_json(output, record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()

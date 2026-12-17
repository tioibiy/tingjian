"""Read-only dependency and actual CUDA operation probe; never touches legacy files."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    result = {"checked_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "platform": platform.platform(), "executable": sys.executable, "packages": {}}
    for name in ("numpy", "scipy", "sklearn", "soundfile", "torch", "torchaudio"):
        try:
            module = importlib.import_module(name)
            result["packages"][name] = {"available": True, "version": module.__version__}
        except Exception as exc:
            result["packages"][name] = {"available": False, "error": str(exc)}
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            x = torch.arange(1024, device="cuda", dtype=torch.float32)
            result["cuda_operation_passed"] = bool(torch.equal(x * x, x.square()))
            torch.cuda.synchronize()
            result["gpu"] = torch.cuda.get_device_name(0)
            result["cuda_version"] = torch.version.cuda
            result["gpu_total_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except Exception as exc:
        result["cuda_error"] = str(exc)
    if args.weights:
        digest = hashlib.sha256()
        with args.weights.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        result["weights"] = {"path": str(args.weights), "sha256": digest.hexdigest(),
                             "bytes": args.weights.stat().st_size}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Inventory the old project without writing to it; verify the frozen inventory.

Uses only the Python standard library. Large/binary data receive metadata checks,
not a misleading claim of full content verification. New-project files are outside
the inventory. This manifest is not an independent disaster-recovery backup.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys


SCHEMA = "bird-call-lab-legacy-snapshot-v1"
DIRECTORIES = ("benchmarks", "configs", "src", "tools", "tests", "docs", "web",
               "reports", "data", "runs", "models", "vendor")
SKIP_DIRECTORIES = {"__pycache__", ".git", ".cache", ".pytest_cache"}
METADATA_SUFFIXES = {".zip", ".gz", ".tar", ".7z", ".rar", ".whl", ".wav",
                     ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".mp4", ".webm",
                     ".pth", ".pt", ".ckpt", ".safetensors", ".bin", ".onnx",
                     ".npy", ".npz", ".pkl", ".pickle", ".joblib", ".pyc"}
MAX_HASH_BYTES = 8 * 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_relative(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe manifest path: {relative}")
    path = root.joinpath(*parts.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Manifest path escapes root: {relative}")
    return path


def inventory_paths(root: Path):
    """Same stable scope at snapshot and verification; never follow symlinks."""
    for path in sorted(root.iterdir()):
        if path.is_file() and not path.is_symlink():
            yield path
    for name in DIRECTORIES:
        base = root / name
        if not base.is_dir() or base.is_symlink():
            continue
        for current, directories, files in os.walk(base, followlinks=False):
            directories[:] = sorted(d for d in directories
                                    if d not in SKIP_DIRECTORIES
                                    and not (Path(current) / d).is_symlink())
            for filename in sorted(files):
                path = Path(current) / filename
                if path.is_file() and not path.is_symlink():
                    yield path


def record_file(root: Path, path: Path) -> dict:
    stat = path.stat()
    record = {"path": path.relative_to(root).as_posix(), "bytes": stat.st_size,
              "mtime_ns": stat.st_mtime_ns, "sha256": None}
    if path.suffix.lower() in METADATA_SUFFIXES:
        record["verification"] = "metadata_only_binary_or_archive"
    elif stat.st_size > MAX_HASH_BYTES:
        record["verification"] = "metadata_only_over_8_mib"
    else:
        record["verification"] = "sha256"
        record["sha256"] = sha256(path)
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise RuntimeError(f"File changed during snapshot: {path}")
    return record


def write_json(path: Path, data: dict):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_output(root: Path, output: Path) -> None:
    allowed = (root / "bird-call-lab").resolve()
    if not output.resolve().is_relative_to(allowed):
        raise ValueError("All outputs must stay inside the independent bird-call-lab directory.")


def snapshot(root: Path, output: Path) -> dict:
    check_output(root, output)
    output.mkdir(parents=True, exist_ok=True)
    baseline = output / "snapshot.json"
    inventory = output / "inventory.jsonl"
    sums = output / "SHA256SUMS.txt"
    if any(path.exists() for path in (baseline, inventory, sums)):
        raise FileExistsError("Snapshot already exists; use verify or a different output directory.")
    records = [record_file(root, path) for path in inventory_paths(root)]
    inventory.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                         encoding="utf-8")
    sums.write_text("".join(f"{r['sha256']}  {r['path']}\n" for r in records if r["sha256"]),
                    encoding="utf-8")
    groups: dict[str, dict] = {}
    for record in records:
        group = record["path"].split("/")[0] if "/" in record["path"] else "root_files"
        entry = groups.setdefault(group, {"files": 0, "bytes": 0, "sha256_files": 0})
        entry["files"] += 1
        entry["bytes"] += record["bytes"]
        entry["sha256_files"] += bool(record["sha256"])
    summary = {"schema": SCHEMA, "created_at_utc": utc_now(), "legacy_root": str(root),
               "scope_directories": list(DIRECTORIES), "scope_root_files": True,
               "excluded_root_directories": sorted(p.name for p in root.iterdir()
                                                   if p.is_dir() and p.name not in DIRECTORIES),
               "excluded_nested_directories": sorted(SKIP_DIRECTORIES),
               "symlinks_followed": False, "hash_size_limit_bytes": MAX_HASH_BYTES,
               "metadata_only_suffixes": sorted(METADATA_SUFFIXES),
               "files": len(records), "bytes": sum(r["bytes"] for r in records),
               "sha256_files": sum(bool(r["sha256"]) for r in records),
               "verification_counts": dict(Counter(r["verification"] for r in records)),
               "groups": groups, "inventory_sha256": sha256(inventory),
               "sha256sums_sha256": sha256(sums), "disaster_recovery_copy": False,
               "limits": ["Large files, audio, model weights and binary caches are inventoried by size and mtime only.",
                          "Existing remote-only artifacts and old virtual environments are not copied or verified.",
                          "Local original paths remain the authoritative artifacts; this is not a separate backup."]}
    write_json(baseline, summary)
    return summary


def verify(root: Path, output: Path, result_path: Path) -> dict:
    check_output(root, result_path)
    baseline = json.loads((output / "snapshot.json").read_text(encoding="utf-8"))
    if baseline.get("schema") != SCHEMA:
        raise ValueError("Unsupported snapshot schema")
    inventory = output / "inventory.jsonl"
    if sha256(inventory) != baseline["inventory_sha256"]:
        raise ValueError("Frozen inventory itself has changed")
    if sha256(output / "SHA256SUMS.txt") != baseline["sha256sums_sha256"]:
        raise ValueError("SHA256SUMS.txt itself has changed")
    records = [json.loads(line) for line in inventory.read_text(encoding="utf-8").splitlines()]
    known = {record["path"] for record in records}
    if len(known) != len(records):
        raise ValueError("Duplicate paths in snapshot")
    missing, changed, metadata_changed = [], [], []
    hashed_checked = metadata_checked = 0
    for record in records:
        path = safe_relative(root, record["path"])
        if not path.is_file() or path.is_symlink():
            missing.append(record["path"])
            continue
        stat = path.stat()
        if record["sha256"]:
            hashed_checked += 1
            if sha256(path) != record["sha256"]:
                changed.append({"path": record["path"], "reason": "sha256"})
        else:
            metadata_checked += 1
            if stat.st_size != record["bytes"]:
                changed.append({"path": record["path"], "reason": "size"})
        if stat.st_mtime_ns != record["mtime_ns"]:
            metadata_changed.append({"path": record["path"], "hashed": bool(record["sha256"])})
    current = {path.relative_to(root).as_posix() for path in inventory_paths(root)}
    added = sorted(current - known)
    unverified_changed = [record for record in metadata_changed if not record["hashed"]]
    result = {"schema": SCHEMA + "-verification", "checked_at_utc": utc_now(),
              "status": "passed" if not (missing or changed or unverified_changed or added) else "changed",
              "legacy_root": str(root), "snapshot_created_at_utc": baseline["created_at_utc"],
              "sha256_checked": hashed_checked, "metadata_only_checked": metadata_checked,
              "missing": missing, "changed": changed, "added": added,
              "mtime_changes": metadata_changed,
              "scope_note": "Passed confirms all inventoried hashes and remaining file metadata; it does not fully hash large binary files or establish a separate backup."}
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("snapshot", "verify"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, help="Snapshot directory, inside bird-call-lab")
    parser.add_argument("--result", type=Path, help="Verification JSON destination")
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / "bird-call-lab/reports/legacy_snapshot").resolve()
    if args.command == "snapshot":
        result = snapshot(root, output)
        brief = {key: result[key] for key in ("files", "bytes", "sha256_files")}
    else:
        result = verify(root, output, (args.result or output / "verification.json").resolve())
        brief = {key: result[key] for key in ("status", "sha256_checked", "metadata_only_checked")}
        brief.update({key: len(result[key]) for key in ("missing", "changed", "added", "mtime_changes")})
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if result.get("status", "passed") == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())

"""Reuse only checksum-matched public wheel bodies from this user's pip cache."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
wheelhouse = ROOT / "vendor/tangoflux_wheels"
manifest = json.loads((ROOT / "reports/generation_v2_minimal_wheels_manifest.json").read_text())
expected = {(item["bytes"], item["sha256"]): item for item in manifest["files"]}
sizes = {key[0] for key in expected}
reused = []
for body in (Path.home() / ".cache/pip/http-v2").rglob("*.body"):
    if body.stat().st_size not in sizes:
        continue
    with body.open("rb") as stream:
        if stream.read(4) != b"PK\x03\x04":
            continue
    digest = hashlib.sha256(body.read_bytes()).hexdigest()
    item = expected.get((body.stat().st_size, digest))
    if item is None:
        continue
    target = wheelhouse / item["file"]
    if target.exists() and target.stat().st_size == item["bytes"] and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        continue
    shutil.copyfile(body, target)
    reused.append(item["file"])
missing = []
for item in manifest["files"]:
    target = wheelhouse / item["file"]
    if not target.is_file() or target.stat().st_size != item["bytes"] or hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]:
        missing.append(item["file"])
report = {"reused": reused, "missing": missing}
(ROOT / "reports/generation_v2_wheel_cache_reuse.json").write_text(json.dumps(report, indent=2))
if not missing:
    (wheelhouse / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(report, indent=2))

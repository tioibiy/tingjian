"""Fetch the official BirdNET v2.4 FP32 artifact, verify release MD5 and record SHA256."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

URL = "https://zenodo.org/records/15050749/files/BirdNET_v2.4_tflite.zip"
EXPECTED_MD5 = "c13f7fd28a5f7a3b092cd993087f93f7"
EXPECTED_SIZE = 76822925
ROOT = Path(__file__).resolve().parents[1]


def checksum(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "models/birdnet_v24")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "BirdNET_v2.4_tflite.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.partial")
        request = urllib.request.Request(URL, headers={"User-Agent": "bird-call-lab/0.1 research"})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as target:
            received, last_report = 0, 0
            while block := response.read(1024 * 1024):
                target.write(block)
                received += len(block)
                if received - last_report >= 10 * 1024 * 1024:
                    print(f"BirdNET download {received}/{EXPECTED_SIZE} bytes", flush=True)
                    last_report = received
        partial.replace(archive)
    if archive.stat().st_size != EXPECTED_SIZE or checksum(archive, "md5") != EXPECTED_MD5:
        raise ValueError("Official archive size/MD5 mismatch; artifact not extracted")
    extracted = {}
    with zipfile.ZipFile(archive) as bundle:
        for member in ("audio-model.tflite", "labels/en_us.txt", "labels/zh.txt"):
            if member not in bundle.namelist():
                if member == "audio-model.tflite":
                    raise ValueError(f"Expected model missing; archive entries={bundle.namelist()}")
                continue
            destination = args.output / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            content = bundle.read(member)
            if destination.exists() and destination.read_bytes() != content:
                raise ValueError(f"Refusing to overwrite differing existing artifact: {destination}")
            destination.write_bytes(content)
            extracted[member] = {"sha256": checksum(destination), "bytes": len(content)}
    provenance = {"model": "BirdNET V2.4 FP32", "official_release_url": "https://zenodo.org/records/15050749",
        "official_package_downloader_source": "https://github.com/birdnet-team/birdnet/blob/main/src/birdnet/acoustic/models/v2_4/tf.py",
        "download_url": URL, "archive_bytes": archive.stat().st_size, "published_md5_verified": True,
        "published_md5": EXPECTED_MD5, "archive_sha256": checksum(archive), "files": extracted,
        "license": "CC BY-NC-SA 4.0", "license_source": "https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html",
        "pretraining_overlap": "Unknown; Xeno-canto overlap with evaluation recordings has not been excluded",
        "embedding": {"dimension": 1024, "sample_rate": 48000, "window_seconds": 3.0,
                      "official_fp32_embedding_tensor_index": 545}}
    (args.output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

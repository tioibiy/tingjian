"""Fetch the licensed official Dog Play Pant release with immutable byte checks.

No model inference, target mapping, split selection, or audio preprocessing.
The narrower noncommercial restriction in the author's README is retained
because the repository API advertises CC-BY while the README specifies BY-NC.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/affect_external_v3/dog_play_pant/source"
RECORD_SHA256 = "46626c9b116e1a7e6bb4c7a350516da6f11dd5f6ffee2c62a87e71e78b2ede9c"
FILES = {
    "06 Readme.txt": (7021, "95bc78d42092df06bcfb05c584ba74c2"),
    "05 Metadata.csv": (7555, "21081dc58e2d158512462b768ec0b2e7"),
    "04 Annotations.zip": (123181, "d6905fd9a6db21afa96b91a3d58a311d"),
    "03 Play session recordings.zip": (376734434, "655f4ea80ebdc1c2cd5ac0c7eee4b5d3"),
}


def file_hash(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", help="Explicit optional HTTP(S) proxy; credentials are not saved")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    record_path = SOURCE / "zenodo_record.json"
    if file_hash(record_path) != RECORD_SHA256:
        raise ValueError("Frozen official record snapshot changed")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Unexpected registry license")
    source_files = {item["key"]: item for item in record["files"]}
    proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else {}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    results, network_bytes = [], 0
    started = time.perf_counter()
    for name, (expected_size, expected_md5) in FILES.items():
        if args.metadata_only and name.startswith("03 "):
            continue
        source = source_files[name]
        if source["size"] != expected_size or source["checksum"] != "md5:" + expected_md5:
            raise ValueError("Published file metadata differs from reviewed release")
        target = SOURCE / name
        downloaded = False
        if not target.exists():
            partial = target.with_suffix(target.suffix + ".part")
            if partial.exists():
                raise FileExistsError("Incomplete prior download preserved; inspect before retrying: " + str(partial))
            request = urllib.request.Request(source["links"]["self"], headers={"User-Agent": "animal-voice-research/0.1"})
            total, last_print = 0, 0
            with opener.open(request, timeout=60) as response, partial.open("xb") as stream:
                if response.status != 200:
                    raise ValueError("Expected complete public file response")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != expected_size:
                    raise ValueError("Unexpected HTTP content length")
                while block := response.read(1024 * 1024):
                    total += len(block)
                    network_bytes += len(block)
                    if total > expected_size:
                        raise ValueError("Response exceeds frozen byte count")
                    stream.write(block)
                    if total - last_print >= 16 * 1024 * 1024:
                        print(json.dumps({"file": name, "downloaded_bytes": total, "expected_bytes": expected_size}), flush=True)
                        last_print = total
            if total != expected_size or file_hash(partial, "md5") != expected_md5:
                raise ValueError("Downloaded bytes fail published length/MD5 check")
            partial.replace(target)
            downloaded = True
        if target.stat().st_size != expected_size or file_hash(target, "md5") != expected_md5:
            raise ValueError("Stored official source fails published byte checks")
        results.append({"filename": name, "path": target.relative_to(ROOT).as_posix(),
                        "source_url": source["links"]["self"], "bytes": expected_size,
                        "published_md5": expected_md5, "published_md5_verified": True,
                        "sha256": file_hash(target), "downloaded_this_invocation": downloaded})
    readme = (SOURCE / "06 Readme.txt").read_text(encoding="utf-8-sig")
    if "CC BY-NC 4.0" not in readme:
        raise ValueError("Reviewed author README restriction missing")
    report = {"schema_version": "affect-external-source-download-v3", "status": "metadata_only" if args.metadata_only else "complete",
              "source_page": "https://zenodo.org/records/18972388", "record_sha256": RECORD_SHA256,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "files": results,
              "license_conflict": {"repository_api": "CC-BY-4.0", "author_readme": "CC-BY-NC-4.0",
                                   "operating_restriction": "Research/noncommercial use; retain both source statements and attribution; no commercial permission inferred"},
              "network_bytes_this_invocation": network_bytes, "elapsed_seconds": time.perf_counter() - started,
              "excluded_large_original_av_zip_bytes": 43391278265, "inference_or_training_performed": False,
              "raw_labels_changed": False}
    destination = ROOT / "reports/affect_external_v3/dog_play_pant_download.json"
    write_json(destination, report)
    print(json.dumps({"status": report["status"], "files": len(results), "network_bytes": network_bytes,
                      "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()

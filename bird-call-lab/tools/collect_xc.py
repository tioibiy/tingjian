"""Bounded official XC v3 collection, reusable imported metadata and resumable audio."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from birdcall.data import (XCClient, audit_records, collection_query, download_record,
                          load_records, normalize_xc_record, select_records, utc_now, write_jsonl)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/xc_pilot.json")
    parser.add_argument("--key-file", type=Path, help="Optional user-authorized temporary secret file; never copied or logged")
    parser.add_argument("--import-metadata", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Maximum downloaded recordings this run, 0 means all selected")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, help="Default data/manifest.jsonl under project root")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    manifest = args.manifest or data / "manifest.jsonl"
    existing = {r["id"]: r for r in load_records(manifest)} if manifest.exists() else {}
    if args.import_metadata:
        records = load_records(args.import_metadata)
    else:
        key = args.key_file.read_text(encoding="utf-8").strip() if args.key_file else None
        client = XCClient(key=key, delay=config.get("api_delay_seconds", 3))
        records = []
        source_dir = data / "xc_metadata"
        source_dir.mkdir(exist_ok=True)
        survey = []
        for species in config["species"]:
            for sound_type in config["types"]:
                query = collection_query(species, sound_type, config.get("quality", "AB"))
                for page in range(1, config.get("max_pages_per_query", 1) + 1):
                    slug = species.replace(" ", "_") + "_" + sound_type.replace(" ", "_") + f"_{page}"
                    cache = source_dir / (slug + ".json")
                    if cache.exists():
                        payload = json.loads(cache.read_text(encoding="utf-8"))
                    else:
                        payload = client.search(query, page=page)
                        cache.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    batch = [normalize_xc_record(r, query=query) for r in payload["recordings"]]
                    records.extend(batch)
                    survey.append({"species": species, "type": sound_type, "query": query,
                                   "page": page, "numRecordings": payload.get("numRecordings"),
                                   "retrieved": len(batch)})
                    print(json.dumps(survey[-1], ensure_ascii=False), flush=True)
                    write_jsonl(data / "metadata_all.jsonl", records)
                    if page >= int(payload.get("numPages", 1)):
                        break
        (data / "survey.json").write_text(json.dumps(survey, ensure_ascii=False, indent=2), encoding="utf-8")
    selected, report = select_records(records, per_cell=config.get("per_cell", 40),
                                     max_per_recorder_cell=config.get("max_per_recorder_cell", 3),
                                     allow_noncommercial=config.get("allow_noncommercial", True))
    # Interleave all cells for a useful first batch, instead of one species at a time.
    grouped = {}
    for row in selected:
        grouped.setdefault((row["species"], row.get("single_type_label")), []).append(row)
    selected = [rows[i] for i in range(max(map(len, grouped.values()), default=0))
                for _, rows in sorted(grouped.items()) if i < len(rows)]
    write_jsonl(data / "metadata_selected.jsonl", selected)
    report["coverage"] = audit_records(selected)
    (data / "selection_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected": len(selected), "cells": report["coverage"]["cells"]}, ensure_ascii=False), flush=True)
    if args.download:
        failures, done = [], 0
        for row in selected:
            if args.limit and done >= args.limit:
                break
            previous = existing.get(row["id"])
            if previous:
                row.update({k: previous[k] for k in ("sha256", "audio_path", "pcm_sha256", "downloaded_at") if k in previous})
            try:
                updated = download_record(row, root)
                existing[row["id"]] = updated
                write_jsonl(manifest, list(existing.values()))
                done += 1
                print(json.dumps({"downloaded": done, "id": row["id"], "species": row["species"], "types": row["types"]}, ensure_ascii=False), flush=True)
            except Exception as exc:
                # Audio URLs are public, but errors still use terse type-only logs.
                failures.append({"id": row["id"], "error_type": type(exc).__name__})
                print(json.dumps(failures[-1]), flush=True)
            time.sleep(max(1, config.get("download_delay_seconds", 3)))
        (data / "download_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        audit = audit_records(list(existing.values()), root)
        (data / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0 if audit["passed"] and not failures else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

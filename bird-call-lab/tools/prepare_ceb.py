"""Prepare source-grouped event crops from the published CEB v1.1 training set.

Run with the Python environment containing numpy and soundfile. The independent
test_soundscape subset is never read here. Every crop retains original XC credit,
license, parent recording hashes, exact interval and CEB annotation source rows.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from birdcall.data import license_allowed, normalized_recorder, pcm_sha256, sha256_file, utc_now, write_jsonl
from birdcall.labels import normalize_types

CEB_URL = "https://zenodo.org/records/21821133"
CEB_ARCHIVE_MD5 = "15bea4f2496241a08a49aa392203b6c4"
DEFAULT_SPECIES = ("Parus major", "Cyanistes caeruleus", "Erithacus rubecula", "Turdus merula",
                   "Fringilla coelebs", "Phylloscopus collybita")


def license_url(value: str) -> str:
    if value == "CC0 1.0":
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    match = re.fullmatch(r"CC-(BY(?:-NC)?(?:-SA)?) (\d\.\d)", value)
    if match:
        return f"https://creativecommons.org/licenses/{match.group(1).lower()}/{match.group(2)}/"
    return ""


def read_annotations(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for i, row in enumerate(rows):
        row["_csv_row"] = i + 2
    return rows


def annotation_type(row: dict) -> str | None:
    combined = row.get("ebird#voc_type", "")
    if "|" in combined or "|" in row.get("scientific_name", ""):
        return None
    raw = combined.partition("#")[2]
    known, unknown = normalize_types(raw)
    return known[0] if len(known) == 1 and not unknown else None


def intervals(row: dict) -> tuple[float, float] | None:
    try:
        start, end = float(row["start_time"]), float(row["end_time"])
        if start >= 0 and end > start and row.get("label_status") != "zero_area_box":
            return start, end
    except (ValueError, KeyError):
        pass
    return None


def metadata_survey(rows: list[dict]) -> dict:
    cells = defaultdict(lambda: {"events": 0, "parents": set(), "recorders": set()})
    for row in rows:
        label = annotation_type(row)
        if label and intervals(row) and license_allowed(license_url(row.get("license", ""))):
            cell = cells[(row["scientific_name"], label)]
            cell["events"] += 1
            cell["parents"].add(row["filepath"])
            cell["recorders"].add(normalized_recorder(row.get("xc_recordist", "")))
    return {"source": CEB_URL, "version": "1.1", "raw_annotations": len(rows),
            "raw_files": len({r["filepath"] for r in rows}),
            "raw_species": len({r["scientific_name"] for r in rows}),
            "raw_type_counts": dict(Counter(r.get("ebird#voc_type", "").partition("#")[2] or "(missing)" for r in rows)),
            "license_counts": dict(Counter(r["license"] or "(missing)" for r in rows)),
            "cells": [{"species": species, "type": label, "events": c["events"],
                       "parent_recordings": len(c["parents"]), "recorders": len(c["recorders"] - {""})}
                      for (species, label), c in sorted(cells.items())]}


def extract_archive(archive: Path, destination: Path, partial: bool = False,
                    expected_md5: str = CEB_ARCHIVE_MD5) -> dict:
    with archive.open("rb") as file:
        checksum = hashlib.md5()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
        actual = checksum.hexdigest()
    if not partial and actual != expected_md5:
        raise ValueError("CEB archive MD5 differs from the official v1.1 record")
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    extracted, ended_early = 0, False
    try:
        with tarfile.open(archive, "r|gz") as bundle:
            for member in bundle:
                target = (root / member.name).resolve()
                if not target.is_relative_to(root) or (not member.isdir() and not member.isfile()):
                    raise ValueError("Unsafe archive member")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.name.endswith(".flac"):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = bundle.extractfile(member)
                    if source is None:
                        raise ValueError("Archive member has no readable contents")
                    temporary = target.with_suffix(".flac.part")
                    try:
                        with source, temporary.open("wb") as output:
                            for block in iter(lambda: source.read(1024 * 1024), b""):
                                output.write(block)
                        if temporary.stat().st_size != member.size:
                            raise EOFError("Incomplete FLAC member")
                        temporary.replace(target)
                        extracted += 1
                    finally:
                        if temporary.exists():
                            temporary.unlink()
    except (tarfile.ReadError, EOFError):
        if not partial:
            raise
        ended_early = True
    evidence = {"archive_md5": actual, "expected_archive_md5": expected_md5,
                "archive_integrity_verified": actual == expected_md5,
                "partial_archive": partial, "ended_early": ended_early,
                "archive_bytes": archive.stat().st_size, "complete_audio_members": extracted}
    (destination.parent / "archive_evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return evidence


def conflict_fraction(start: float, end: float, row: dict, others: list[dict]) -> float:
    conflicts = []
    for other in others:
        interval = intervals(other)
        if not interval:
            continue
        if (other["scientific_name"], annotation_type(other)) == (row["scientific_name"], annotation_type(row)):
            continue
        a, b = max(start, interval[0]), min(end, interval[1])
        if b > a:
            conflicts.append((a, b))
    if not conflicts:
        return 0.0
    merged = [list(sorted(conflicts)[0])]
    for a, b in sorted(conflicts)[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged) / (end - start)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--partial-archive", action="store_true", help="Exploratory only: extract complete members of an incomplete download; integrity remains unverified")
    parser.add_argument("--survey-only", action="store_true")
    parser.add_argument("--species", nargs="+", default=list(DEFAULT_SPECIES))
    parser.add_argument("--all-supported-species", action="store_true", help="Select all species with at least 2 supported vocalization types")
    parser.add_argument("--min-parents-per-cell", type=int, default=10)
    parser.add_argument("--min-recorders-per-cell", type=int, default=5)
    parser.add_argument("--min-events-per-cell", type=int, default=20)
    parser.add_argument("--max-crops-per-parent-type", type=int, default=3)
    parser.add_argument("--minimum-seconds", type=float, default=0.15)
    parser.add_argument("--maximum-seconds", type=float, default=5.0)
    parser.add_argument("--maximum-conflict-fraction", type=float, default=0.20)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    data = root / "data/ceb"
    rows = read_annotations(data / "train_xenocanto.csv")
    survey = metadata_survey(rows)
    (data / "metadata_survey.json").write_text(json.dumps(survey, ensure_ascii=False, indent=2), encoding="utf-8")
    supported = {(r["species"], r["type"]) for r in survey["cells"]
                 if r["parent_recordings"] >= args.min_parents_per_cell
                 and r["recorders"] >= args.min_recorders_per_cell and r["events"] >= args.min_events_per_cell}
    species_support = Counter(s for s, _ in supported)
    species = {s for s, count in species_support.items() if count >= 2} if args.all_supported_species else set(args.species)
    eligible = {(s, t) for s, t in supported if s in species}
    print(json.dumps({"eligible_cells": sorted(eligible), "raw_annotations": len(rows)}, ensure_ascii=False), flush=True)
    if args.survey_only:
        return 0
    import numpy as np
    import soundfile as sf
    audio_dir = data / "audio"
    if args.archive:
        evidence = extract_archive(args.archive.resolve(), audio_dir, partial=args.partial_archive)
    else:
        evidence_path = data / "archive_evidence.json"
        evidence = json.loads(evidence_path.read_text()) if evidence_path.exists() else {"archive_integrity_verified": False}
    if not audio_dir.is_dir():
        raise FileNotFoundError("CEB audio missing; pass --archive with the verified official train_xenocanto archive")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["filepath"]].append(row)
    manifest, discarded = [], Counter()
    crop_dir = data / "crops"
    crop_dir.mkdir(exist_ok=True)
    for file_index, (relative, parent_rows) in enumerate(sorted(grouped.items())):
        candidates = [r for r in parent_rows if (r["scientific_name"], annotation_type(r)) in eligible
                      and intervals(r) and license_allowed(license_url(r["license"])) and r.get("xc_recordist")]
        if not candidates:
            continue
        parent = audio_dir / relative
        if not parent.is_file():
            discarded["missing_parent"] += len(candidates)
            continue
        waveform, sample_rate = sf.read(parent, dtype="float32", always_2d=True)
        parent_duration = len(waveform) / sample_rate
        parent_hash, parent_pcm_hash = sha256_file(parent), pcm_sha256(parent)
        used = Counter()
        # Long events are often more informative; ordering is fixed without consulting model results.
        candidates.sort(key=lambda r: (-(intervals(r)[1] - intervals(r)[0]), r["_csv_row"]))
        for row in candidates:
            label = annotation_type(row)
            cell = row["scientific_name"], label
            if used[cell] >= args.max_crops_per_parent_type:
                discarded["parent_type_cap"] += 1
                continue
            start, end = intervals(row)
            if end > parent_duration + 1.0 / sample_rate:
                discarded["annotation_outside_audio"] += 1
                continue
            end = min(end, start + args.maximum_seconds, parent_duration)
            if end - start < args.minimum_seconds:
                discarded["short_event"] += 1
                continue
            fraction = conflict_fraction(start, end, row, parent_rows)
            if fraction > args.maximum_conflict_fraction:
                discarded["overlapping_incompatible_annotation"] += 1
                continue
            first, last = round(start * sample_rate), round(end * sample_rate)
            clip = waveform[first:last]
            if not np.isfinite(clip).all() or not np.any(clip):
                discarded["invalid_or_silent_audio"] += 1
                continue
            event_id = f"CEB-XC{row['xc_id']}-ann{row['_csv_row']}"
            target = crop_dir / (event_id + ".flac")
            sf.write(target, clip, sample_rate, subtype="PCM_16")
            start, end = first / sample_rate, last / sample_rate
            raw_type = row["ebird#voc_type"].partition("#")[2]
            record = {"id": event_id, "species": row["scientific_name"], "common_name": row["common_name"],
                      "types": [label], "raw_type": raw_type, "types_complete": False, "negative_types": [],
                      "recorder": row["xc_recordist"], "url": row["xc_url"],
                      "audio_path": target.relative_to(root).as_posix(), "license": license_url(row["license"]),
                      "quality": "not provided by CEB", "annotation_quality": row["label_quality"],
                      "date": "", "location": "", "sha256": sha256_file(target), "pcm_sha256": pcm_sha256(target),
                      "source": "CEB v1.1 train_xenocanto", "dataset_url": CEB_URL,
                      "annotation_license": "https://creativecommons.org/licenses/by/4.0/",
                      "parent_id": "XC" + row["xc_id"], "source_group": "XC" + row["xc_id"],
                      "parent_audio_path": parent.relative_to(root).as_posix(),
                      "parent_sha256": parent_hash, "parent_pcm_sha256": parent_pcm_hash,
                      "parent_duration_seconds": parent_duration, "duration_seconds": end - start,
                      "start_seconds": start, "end_seconds": end, "sample_rate": sample_rate,
                      "overlapping_annotation_fraction": fraction, "source_metadata": row,
                      "processing": "Exact annotation crop; max 5s; no extension, filtering or pitch change; PCM16 FLAC",
                      "archive_integrity_verified": evidence["archive_integrity_verified"],
                      "retrieved_at": utc_now()}
            manifest.append(record)
            used[cell] += 1
        if file_index % 100 == 0:
            print(json.dumps({"parents_processed": file_index, "crops": len(manifest)}), flush=True)
    destination = args.manifest or root / "data/ceb_manifest.jsonl"
    write_jsonl(destination, manifest)
    cells = defaultdict(lambda: {"crops": 0, "parents": set(), "recorders": set()})
    for record in manifest:
        cell = cells[(record["species"], record["types"][0])]
        cell["crops"] += 1; cell["parents"].add(record["parent_id"]); cell["recorders"].add(record["recorder"])
    summary = {"manifest": str(destination.relative_to(root)), "records": len(manifest), "source": CEB_URL,
               "archive_evidence": evidence, "discarded": dict(discarded),
               "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "cells": [{"species": k[0], "type": k[1], "crops": v["crops"], "parent_recordings": len(v["parents"]), "recorders": len(v["recorders"])} for k, v in sorted(cells.items())]}
    (data / "preparation_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if manifest else 2


if __name__ == "__main__":
    raise SystemExit(main())

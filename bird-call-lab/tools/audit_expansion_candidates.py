"""Audit verified local CEB metadata and export training-only rare-call crops."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from birdcall.data import load_records, pcm_sha256, sha256_file, write_jsonl, utc_now
from birdcall.splitting import normalize_recorder
from prepare_ceb import annotation_type, conflict_fraction, intervals, license_url, read_annotations
from birdcall.data import license_allowed

CHECKSUMS = {"scientific_name_counts.json": "9df90add9df31d5a6745329024d36a62",
             "voc_types.json": "8acf24a00eecca15abc563a48e69b3bb",
             "train_xenocanto.csv": "bed2e0268834cd46dfe8946df6b5ac2e"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/data_expansion_v1")
    parser.add_argument("--crop-output", type=Path, default=ROOT / "data/ceb_rare_training_v1")
    args = parser.parse_args()
    if args.output.exists() or args.crop_output.exists():
        raise FileExistsError("Choose fresh output directories to preserve audit evidence")
    verified = {}
    for filename, expected in CHECKSUMS.items():
        path = ROOT / "data/ceb" / filename
        actual = hashlib.md5(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Official metadata checksum mismatch: {filename}")
        verified[filename] = actual
    old = load_records(ROOT / "data/ceb_manifest.jsonl")
    split = json.loads((ROOT / "data/ceb/split_full_v1.json").read_text(encoding="utf-8"))["assignment"]
    old_ids = {r["id"] for r in old}
    support = json.loads((ROOT / "runs/ceb_full_birdnet_v2/report.json").read_text(encoding="utf-8"))["training_support"]
    species = {name for name, details in support["species"].items() if details["supported"]}
    source_roles = defaultdict(set)
    parent_hashes = defaultdict(set)
    for r in old:
        source_roles[normalize_recorder(r["recorder"])].add(split[r["id"]])
        parent_hashes[r["parent_id"]].add(r["parent_sha256"])
    if any(len(v) > 1 for k, v in source_roles.items() if k):
        raise ValueError("Existing recorder roles conflict")
    counts = json.loads((ROOT / "data/ceb/scientific_name_counts.json").read_text(encoding="utf-8"))["scientific_name_counts"]
    type_counts = json.loads((ROOT / "data/ceb/voc_types.json").read_text(encoding="utf-8"))["voc_type_counts"]
    train = [r for r in old if split[r["id"]] == "train"]
    coverage = [{"species": sp, "current_train_crops": sum(r["species"] == sp for r in train),
                 "soundscape_species_annotations": counts.get(sp, {}).get("train_soundscape", 0)} for sp in sorted(species)]
    groups = defaultdict(list)
    for r in read_annotations(ROOT / "data/ceb/train_xenocanto.csv"):
        groups[r["filepath"]].append(r)
    candidates = []
    for relative, siblings in sorted(groups.items()):
        for r in siblings:
            typ, bounds = annotation_type(r), intervals(r)
            event_id = f"CEB-XC{r['xc_id']}-ann{r['_csv_row']}"
            if typ not in {"alarm call", "excitement call"} or not bounds or r["scientific_name"] not in species or event_id in old_ids:
                continue
            if not license_allowed(license_url(r["license"])):
                continue
            start, end = bounds[0], min(bounds[1], bounds[0] + 5)
            fraction = conflict_fraction(start, end, r, siblings)
            if end - start < .15 or fraction > .20:
                continue
            roles = source_roles.get(normalize_recorder(r["xc_recordist"]), set())
            role = next(iter(roles)) if roles else "unassigned_new_recorder"
            parent = ROOT / "data/ceb/audio" / relative
            candidates.append({"id": event_id, "species": r["scientific_name"], "type": typ,
                "inherited_role": role, "parent_id": "XC" + r["xc_id"], "recorder": r["xc_recordist"],
                "source_relative_path": relative, "local_parent_available": parent.exists(),
                "start_seconds": start, "end_seconds": end, "overlap_fraction": fraction,
                "source_metadata": r})
    args.output.mkdir(parents=True)
    args.crop_output.mkdir(parents=True)
    import soundfile as sf
    import numpy as np
    added, skipped = [], Counter()
    seen_pcm = {r["pcm_sha256"] for r in old}
    for row in candidates:
        if row["inherited_role"] != "train" or not row["local_parent_available"]:
            continue
        parent = ROOT / "data/ceb/audio" / row["source_relative_path"]
        parent_hash = sha256_file(parent)
        if parent_hash not in parent_hashes.get(row["parent_id"], set()):
            skipped["parent_identity_unverified"] += 1
            continue
        data, rate = sf.read(parent, dtype="float32", always_2d=True)
        first, last = round(row["start_seconds"] * rate), round(row["end_seconds"] * rate)
        if last > len(data) + 1 or first < 0:
            skipped["out_of_range"] += 1; continue
        clip = data[first:min(last, len(data))]
        if len(clip) < .15 * rate or not np.isfinite(clip).all() or not np.any(clip):
            skipped["invalid_crop"] += 1; continue
        target = args.crop_output / (row["id"] + ".flac")
        sf.write(target, clip, rate, subtype="PCM_16")
        pcm = pcm_sha256(target)
        if pcm in seen_pcm:
            target.unlink(); skipped["duplicate_crop"] += 1; continue
        seen_pcm.add(pcm)
        meta = row["source_metadata"]
        added.append({"id": row["id"], "species": row["species"], "types": [row["type"]],
            "types_complete": False, "negative_types": [], "raw_type": row["type"],
            "audio_path": str(target.relative_to(ROOT).as_posix()), "sha256": sha256_file(target),
            "pcm_sha256": pcm, "parent_id": row["parent_id"], "source_group": row["parent_id"],
            "parent_sha256": parent_hash, "parent_pcm_sha256": pcm_sha256(parent),
            "parent_audio_path": parent.relative_to(ROOT).as_posix(), "recorder": row["recorder"],
            "url": meta["xc_url"], "license": license_url(meta["license"]),
            "annotation_license": "https://creativecommons.org/licenses/by/4.0/",
            "source": "CEB v1.1 train_xenocanto rare-call expansion", "annotation_quality": "strong",
            "start_seconds": first/rate, "end_seconds": min(last,len(data))/rate,
            "duration_seconds": len(clip)/rate, "sample_rate": rate, "source_metadata": meta,
            "archive_integrity_verified": True, "parent_verified_against_frozen_manifest": True,
            "split": "train", "retrieved_at": utc_now()})
    write_jsonl(args.crop_output / "added_manifest.jsonl", added)
    write_jsonl(args.output / "rare_candidates.jsonl", candidates)
    with (args.output / "species_coverage.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage[0]))
        writer.writeheader(); writer.writerows(coverage)
    summary = {"created_at": utc_now(), "source": "https://zenodo.org/records/21821133",
        "metadata_verified_md5": verified,
        "released_species": len(species), "covered_species_in_train_soundscape": sum(r["soundscape_species_annotations"] > 0 for r in coverage),
        "soundscape_annotation_assignments_in_release_scope": sum(r["soundscape_species_annotations"] for r in coverage),
        "count_unit": "Published species-label assignments, including multilabel rows; audio preparation determines usable crops",
        "soundscape_rare_type_annotations_all_species": {t: type_counts[t]["train_soundscape"] for t in ("alarm call", "excitement call")},
        "existing_train_rare": {t: {"crops": sum(r["types"] == [t] for r in train),
            "species": sorted({r["species"] for r in train if r["types"] == [t]})} for t in ("alarm call", "excitement call")},
        "rare_candidates_by_role": {role: dict(Counter(r["type"] for r in candidates if r["inherited_role"] == role))
            for role in sorted({r["inherited_role"] for r in candidates})},
        "rare_candidates_existing_train_source": sum(r["inherited_role"] == "train" for r in candidates),
        "actual_added_crops": len(added), "actual_added_seconds": sum(r["duration_seconds"] for r in added),
        "actual_added_cells": dict(Counter(r["species"]+" | "+r["types"][0] for r in added)),
        "skipped_materialization": dict(skipped),
        "audio_download_status": "present_unverified" if (ROOT / "data/ceb/train_soundscape.tar.gz").is_file() else "awaiting_download",
        "soundscape_metadata_download_status": "present_unverified" if (ROOT / "data/ceb/train_soundscape.csv").is_file() else "awaiting_download",
        "network_probe_performed_by_this_audit": False, "gpu_training_started": False,
        "frozen_release_changed": False, "historical_test_used_for_training": False}
    if added:
        combined = old + added
        write_jsonl(args.crop_output / "combined_manifest.jsonl", combined)
        from birdcall.training import load_manifest, manifest_identity
        from birdcall.splitting import audit_split, split_digest
        effective, data_audit = load_manifest(args.crop_output / "combined_manifest.jsonl", project_root=ROOT)
        assignment = {r["id"]: split.get(r["id"], "train") for r in effective}
        audit = audit_split(effective, assignment)
        payload = {"dataset_identity": manifest_identity(effective), "assignment": assignment,
            "assignment_sha256": split_digest(assignment), "audit": audit,
            "test_role": "historical regression only; use the reserved new soundscape projects for future confirmation"}
        (args.crop_output / "combined_split.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["expanded_corpus"] = {"recordings": len(effective), "original_split_roles_preserved": all(assignment[k] == v for k,v in split.items()),
            "source_leakage_detected": audit["leakage_detected"], "data_audit": data_audit}
    (args.output / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

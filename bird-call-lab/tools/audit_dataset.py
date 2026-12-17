#!/usr/bin/env python3
"""Independent manifest audit: identities, grouped leakage, labels and crops.

JSON/JSONL is accepted. --split accepts a direct id -> split mapping or the
training output split.json. Missing public license/provenance fields are reported,
not automatically treated as invalid labels. By default the audit does not decode
or hash audio: --verify-files explicitly checks files and declared SHA256 values.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from birdcall.labels import CANONICAL_TYPES  # Shared vocabulary, independent checks.
from birdcall.data import dataset_root

SPLIT_NAMES = {"train", "validation", "test"}
MISSING = {"", "unknown", "unknown recorder", "unspecified", "n/a", "na", "none", "null", "nan", "anonymous"}
PARENT_FIELDS = ("parent_id", "parent", "source_recording_id", "original_recording_id")
HASH_FIELDS = ("sha256", "file_sha256", "audio_sha256", "parent_sha256")
PCM_FIELDS = ("pcm_sha256", "pcm_hash", "decoded_pcm_sha256", "parent_pcm_sha256", "source_pcm_sha256")


def token(value, *, casefold=False):
    if value is None or isinstance(value, (dict, list, bool)):
        return ""
    value = " ".join(unicodedata.normalize("NFKC", str(value)).strip().split())
    return "" if value.casefold() in MISSING else value.casefold() if casefold else value


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_pcm_identity(path):
    """Recompute both documented native float32 policies without resampling."""
    import numpy as np
    import soundfile as sf
    with sf.SoundFile(path) as audio:
        channels_digest = hashlib.sha256(f"{audio.samplerate}:{audio.channels}:float32le".encode())
        mono_digest = hashlib.sha256(str(int(audio.samplerate)).encode() + b"\0")
        frames = 0
        for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("Audio contains non-finite decoded samples")
            channels_digest.update(np.ascontiguousarray(block, dtype="<f4").tobytes())
            mono_digest.update(np.ascontiguousarray(block.mean(axis=1), dtype="<f4").tobytes())
            frames += len(block)
        if frames <= 0 or audio.samplerate <= 0:
            raise ValueError("Audio is empty or has invalid sample rate")
        return {"native_channels_float32le": channels_digest.hexdigest(),
                "native_mono_float32le": mono_digest.hexdigest(),
                "frames": frames, "sample_rate": audio.samplerate, "channels": audio.channels,
                "duration_seconds": frames / audio.samplerate}


def read_manifest(path):
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(payload, dict):
        payload = payload.get("records", [payload])
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise ValueError("Manifest must contain JSON objects in a list or JSONL")
    return payload


def read_assignment(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict) and "assignment" in payload:
        payload = payload["assignment"]
    if not isinstance(payload, dict) or any(not isinstance(v, str) for v in payload.values()):
        raise ValueError("Split must be an id-to-name mapping or contain assignment")
    return {str(key): value for key, value in payload.items()}


def identity_keys(row):
    """Parent hash/id connects a crop to its parent as well as to other crops."""
    result = set()
    for field in ("id", *PARENT_FIELDS):
        if value := token(row.get(field)):
            result.add(("recording_identity", value))
    for field in ("source_group", "group", "recording_group"):
        if value := token(row.get(field)):
            result.add(("source_group", value))
    for field in ("recorder", "recordist", "rec"):
        if value := token(row.get(field), casefold=True):
            result.add(("recorder", value))
    for fields, namespace in ((HASH_FIELDS, "sha256"), (PCM_FIELDS, "pcm_sha256")):
        for field in fields:
            if value := token(row.get(field), casefold=True):
                result.add((namespace, value))
    for field in ("audio_path", "parent_audio_path"):
        if value := token(row.get(field)):
            result.add(("audio_path", value.replace("\\", "/")))
    return result


def _finite_number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def audit_records(records, assignment=None, *, project_root=None, verify_files=False,
                  min_type_count=5, min_type_groups=2, feature_audit=None,
                  verify_parent_files=True, verify_pcm=False):
    if verify_files:
        if project_root is None:
            raise ValueError("project_root is required for file verification")
        allowed_roots = (Path(project_root).resolve(), dataset_root(project_root))
    errors, warning_ids, seen_ids = [], defaultdict(list), defaultdict(list)
    parent = list(range(len(records)))
    edge_rows = defaultdict(list)
    split_values, row_ids, row_types = [], [], []
    file_checks = {"requested": verify_files, "checked_unique_files": 0,
                   "verified_declared_sha256": 0, "pcm_recomputation_requested": verify_pcm,
                   "parent_audio_files_requested": bool(verify_files and verify_parent_files),
                   "verified_parent_file_hashes": 0,
                   "parent_files_scope": "Included when declared" if verify_parent_files else "Intentionally not opened; declared identities only",
                   "verified_declared_pcm_hashes": 0, "pcm_hash_matched_policies": {}}
    feature_checks = {"requested": feature_audit is not None, "rows_checked": 0}
    actual_files, actual_pcm, matched_pcm_policies = {}, {}, Counter()
    if verify_pcm and not verify_files:
        raise ValueError("verify_pcm requires verify_files")

    def issue(code, index=None, **details):
        item = {"code": code, **details}
        if index is not None:
            item.update(row=index + 1, id=row_ids[index])
        errors.append(item)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    if not records:
        issue("empty_manifest")
    for index, row in enumerate(records):
        record_id = token(row.get("id"))
        row_ids.append(record_id or f"<missing-id-row-{index + 1}>")
        if not record_id:
            issue("missing_id", index)
        else:
            seen_ids[record_id].append(index)
        if not isinstance(row.get("species"), str) or not token(row.get("species")):
            issue("missing_species", index)
        split = assignment.get(record_id) if assignment is not None else row.get("split")
        if assignment is not None and record_id not in assignment:
            issue("missing_split_assignment", index)
        if split is not None and (not isinstance(split, str) or split not in SPLIT_NAMES):
            issue("invalid_split", index, value=split)
        if assignment is not None and row.get("split") is not None and row["split"] != split:
            issue("embedded_split_conflict", index, embedded=row["split"], assigned=split)
        split_values.append(split if isinstance(split, str) and split in SPLIT_NAMES else "unassigned")
        for key in identity_keys(row):
            edge_rows[key].append(index)
            union(index, edge_rows[key][0])

        types = row.get("types")
        if not isinstance(types, list) or any(not isinstance(t, str) for t in types):
            issue("types_not_string_list", index)
            types = []
        elif len(types) != len(set(types)):
            warning_ids["duplicate_positive_type_labels"].append(row_ids[index])
        unsupported = sorted(set(types) - set(CANONICAL_TYPES))
        if unsupported:
            issue("unknown_canonical_type", index, values=unsupported)
        negatives = row.get("negative_types", [])
        if not isinstance(negatives, list) or any(not isinstance(t, str) for t in negatives):
            issue("negative_types_not_string_list", index)
            negatives = []
        if set(types) & set(negatives):
            issue("positive_negative_type_conflict", index, values=sorted(set(types) & set(negatives)))
        if set(negatives) - set(CANONICAL_TYPES):
            issue("unknown_negative_type", index, values=sorted(set(negatives) - set(CANONICAL_TYPES)))
        if "types_complete" in row and not isinstance(row["types_complete"], bool):
            issue("types_complete_not_boolean", index)
        canonical = sorted(set(types) & set(CANONICAL_TYPES))
        row_types.append(canonical)
        if not canonical:
            warning_ids["missing_type_supervision"].append(row_ids[index])
        if row.get("unmapped_types"):
            warning_ids["unmapped_raw_type_fragments"].append(row_ids[index])
        if len(canonical) > 1:
            warning_ids["mixed_types_single_label_baseline_excludes"].append(row_ids[index])
        if not any(token(row.get(field), casefold=True) for field in ("recorder", "recordist", "rec")):
            warning_ids["missing_recorder_identity"].append(row_ids[index])
        if not token(row.get("license")):
            warning_ids["missing_license_metadata"].append(row_ids[index])
        if not any(token(row.get(field)) for field in ("url", "source_url", "source", "dataset_source")):
            warning_ids["missing_source_provenance"].append(row_ids[index])
        if not any(token(row.get(field)) for field in (*HASH_FIELDS, *PCM_FIELDS)):
            warning_ids["missing_audio_identity_hash"].append(row_ids[index])
        for field in (*HASH_FIELDS, *PCM_FIELDS):
            value = token(row.get(field), casefold=True)
            if value and not re.fullmatch(r"[0-9a-f]{64}", value):
                issue("invalid_sha256_format", index, field=field)

        duration = row.get("duration_seconds")
        duration_value = _finite_number(duration)
        if duration is not None and (duration_value is None or duration_value <= 0):
            issue("invalid_audio_duration", index, value=repr(duration))
        for start_key, end_key in (("crop_start_seconds", "crop_end_seconds"),
                                   ("start_seconds", "end_seconds"), ("start_time", "end_time")):
            if start_key not in row and end_key not in row:
                continue
            start, end = _finite_number(row.get(start_key)), _finite_number(row.get(end_key))
            if start is None or end is None or start < 0 or end <= start:
                issue("invalid_crop_bounds", index, fields=[start_key, end_key],
                      start=repr(row.get(start_key)), end=repr(row.get(end_key)))
                continue
            parent_coordinate = (start_key.startswith("crop_") or bool(row.get("parent_audio_path"))
                                 or any(token(row.get(field)) for field in PARENT_FIELDS))
            bound_keys = ("parent_duration_seconds", "source_duration_seconds", "original_duration_seconds") if parent_coordinate else ("audio_duration_seconds", "duration_seconds")
            upper = next((_finite_number(row[field]) for field in bound_keys if row.get(field) is not None), None)
            if upper is None:
                warning_ids["crop_parent_duration_missing" if parent_coordinate else "crop_audio_duration_missing"].append(row_ids[index])
            elif upper <= 0 or end > upper + 1e-5:
                issue("crop_exceeds_source_duration", index, end=end, source_duration=upper)
            if parent_coordinate and duration_value is not None and abs(duration_value - (end - start)) > .01:
                issue("crop_duration_mismatch", index, declared=duration_value, interval=end - start)

        if verify_files:
            for path_field, hash_field in (("audio_path", "sha256"), ("parent_audio_path", "parent_sha256")):
                if path_field == "parent_audio_path" and not verify_parent_files:
                    continue
                raw_path = row.get(path_field)
                if not raw_path:
                    if path_field == "audio_path":
                        issue("missing_audio_path", index)
                    continue
                if not isinstance(raw_path, str):
                    issue("audio_path_not_string", index, field=path_field)
                    continue
                path = Path(raw_path)
                if not path.is_absolute():
                    path = Path(project_root) / path
                path = path.resolve()
                if not any(path.is_relative_to(r) for r in allowed_roots):
                    issue("audio_path_outside_project", index, field=path_field)
                    continue
                if not path.is_file():
                    issue("audio_file_missing", index, field=path_field)
                    continue
                if str(path) not in actual_files:
                    actual_files[str(path)] = digest_file(path)
                expected = token(row.get(hash_field), casefold=True)
                if expected:
                    if expected != actual_files[str(path)]:
                        issue("audio_sha256_mismatch", index, field=hash_field)
                    else:
                        file_checks["verified_declared_sha256"] += 1
                        file_checks["verified_parent_file_hashes"] += path_field == "parent_audio_path"
                if verify_pcm:
                    if str(path) not in actual_pcm:
                        try:
                            actual_pcm[str(path)] = decoded_pcm_identity(path)
                        except (RuntimeError, ValueError) as exc:
                            issue("audio_decode_failed", index, field=path_field, reason=str(exc))
                            actual_pcm[str(path)] = None
                    decoded = actual_pcm[str(path)]
                    if decoded is None:
                        continue
                    pcm_field = "pcm_sha256" if path_field == "audio_path" else "parent_pcm_sha256"
                    declared_pcm = token(row.get(pcm_field), casefold=True)
                    if declared_pcm:
                        policies = [policy for policy in ("native_channels_float32le", "native_mono_float32le")
                                    if declared_pcm == decoded[policy]]
                        if not policies:
                            issue("decoded_pcm_sha256_mismatch", index, field=pcm_field)
                        else:
                            file_checks["verified_declared_pcm_hashes"] += 1
                            matched_pcm_policies.update(policies)
                    else:
                        warning_ids["missing_declared_pcm_hash"].append(row_ids[index])
                    if path_field == "audio_path":
                        if row.get("sample_rate") is not None and row["sample_rate"] != decoded["sample_rate"]:
                            issue("decoded_sample_rate_mismatch", index, declared=row["sample_rate"], actual=decoded["sample_rate"])
                        if duration_value is not None and abs(duration_value - decoded["duration_seconds"]) > max(.001, 2 / decoded["sample_rate"]):
                            issue("decoded_duration_mismatch", index, declared=duration_value, actual=decoded["duration_seconds"])

    for record_id, indices in sorted(seen_ids.items()):
        if len(indices) > 1:
            issue("duplicate_id", id=record_id, rows=[i + 1 for i in indices])
    if assignment is not None:
        extra = sorted(set(assignment) - set(seen_ids))
        if extra:
            issue("split_ids_absent_from_manifest", ids=extra)
    if feature_audit is not None:
        features_by_id = {}
        signatures = set()
        for feature in feature_audit:
            record_id = token(feature.get("id"))
            if not record_id or record_id in features_by_id:
                issue("duplicate_or_missing_feature_audit_id", id=record_id)
            features_by_id[record_id] = feature
            if value := token(feature.get("extractor_signature")):
                signatures.add(value)
            else:
                issue("missing_feature_extractor_signature", id=record_id)
        if set(features_by_id) != set(seen_ids):
            issue("feature_audit_id_coverage_mismatch", missing=sorted(set(seen_ids) - set(features_by_id)),
                  extra=sorted(set(features_by_id) - set(seen_ids)))
        if len(signatures) != 1:
            issue("inconsistent_feature_extractor_signature", count=len(signatures))
        for index, row in enumerate(records):
            feature = features_by_id.get(row_ids[index])
            if feature is None:
                continue
            feature_checks["rows_checked"] += 1
            for manifest_field, feature_field in (("sha256", "audio_sha256"), ("pcm_sha256", "pcm_sha256")):
                declared, extracted = token(row.get(manifest_field), casefold=True), token(feature.get(feature_field), casefold=True)
                if not declared or not extracted:
                    issue("missing_feature_identity_hash", index, field=manifest_field)
                elif declared != extracted:
                    issue("feature_identity_hash_mismatch", index, field=manifest_field)
        feature_checks["extractor_signatures"] = sorted(signatures)
    components = defaultdict(list)
    for index in range(len(records)):
        components[find(index)].append(index)
    group_ids = {root: "audit-" + hashlib.sha256("\n".join(sorted(row_ids[i] for i in indices)).encode()).hexdigest()[:20]
                 for root, indices in components.items()}
    leakage, crossed_keys = [], []
    for (namespace, value), indices in sorted(edge_rows.items()):
        assigned = sorted({split_values[i] for i in indices} - {"unassigned"})
        if len(assigned) > 1:
            crossed_keys.append({"identity_kind": namespace, "value": value,
                                 "splits": assigned, "ids": [row_ids[i] for i in indices]})
    for component, indices in components.items():
        assigned = sorted({split_values[i] for i in indices} - {"unassigned"})
        if len(assigned) > 1:
            leakage.append({"group": group_ids[component], "splits": assigned,
                            "ids": [row_ids[i] for i in indices]})
    if leakage:
        issue("cross_split_identity_leakage", components=len(leakage), directly_crossing_identity_keys=len(crossed_keys))
    audio_identities = defaultdict(set)
    for index, row in enumerate(records):
        for fields, namespace in ((("sha256", "file_sha256", "audio_sha256"), "sha256"),
                                  (("pcm_sha256", "pcm_hash", "decoded_pcm_sha256"), "pcm_sha256")):
            for field in fields:
                if value := token(row.get(field), casefold=True):
                    audio_identities[(namespace, value)].add(index)
    duplicate_audio_groups, disagreed_groups = [], set()
    for (namespace, value), indices in sorted(audio_identities.items()):
        if len(indices) < 2:
            continue
        ordered = sorted(indices)
        label_sets = {(token(records[i].get("species")), tuple(row_types[i])) for i in ordered}
        duplicate_audio_groups.append({"identity_kind": namespace, "value": value,
                                       "ids": [row_ids[i] for i in ordered],
                                       "labels_agree": len(label_sets) == 1})
        if len(label_sets) > 1 and tuple(ordered) not in disagreed_groups:
            disagreed_groups.add(tuple(ordered))
            issue("exact_audio_label_disagreement", ids=[row_ids[i] for i in ordered],
                  note="Could be incomplete/multispecies annotation; resolve before exclusive-label deduplication.")
    assigned_count = sum(value != "unassigned" for value in split_values)
    if assigned_count != len(records):
        warning_ids["split_not_available_for_all_rows"] = [row_ids[i] for i, split in enumerate(split_values) if split == "unassigned"]
    if 0 < assigned_count < len(records) and assignment is None:
        issue("partial_embedded_split")

    def support(indices):
        species_support, type_support, cells = defaultdict(list), defaultdict(list), defaultdict(list)
        for i in indices:
            species = token(records[i].get("species")) or "unknown"
            species_support[species].append(i)
            for kind in row_types[i]:
                type_support[kind].append(i)
                cells[(species, kind)].append(i)

        def count(values):
            groups = len({find(i) for i in values})
            sources = {next((token(records[i].get(key)) for key in PARENT_FIELDS if token(records[i].get(key))), row_ids[i]) for i in values}
            recorders = {token(records[i].get("recorder"), casefold=True) for i in values} - {""}
            return {"rows": len(values), "parent_recordings": len(sources), "independent_groups": groups,
                    "recorders": len(recorders), "meets_support_threshold": len(values) >= min_type_count and groups >= min_type_groups}

        return {"rows": len(indices), "independent_groups": len({find(i) for i in indices}),
                "species": {name: count(values) for name, values in sorted(species_support.items())},
                "types_explicit_positives": {name: count(values) for name, values in sorted(type_support.items())},
                "species_type_cells": [{"species": sp, "type": ty, **count(values)} for (sp, ty), values in sorted(cells.items())],
                "single_type_eligible_rows": sum(len(row_types[i]) == 1 and not records[i].get("unmapped_types") for i in indices),
                "note": "Only explicit positive labels counted. Missing or mixed labels are never fabricated as negative labels."}

    file_checks["checked_unique_files"] = len(actual_files)
    file_checks["decoded_unique_files"] = len(actual_pcm)
    file_checks["pcm_hashes_recomputed"] = any(value is not None for value in actual_pcm.values())
    file_checks["pcm_hash_matched_policies"] = dict(matched_pcm_policies)
    warnings = [{"code": code, "count": len(set(ids)), "sample_ids": list(dict.fromkeys(ids))[:20]}
                for code, ids in sorted(warning_ids.items())]
    return {"schema": "birdcall-independent-dataset-audit-v1", "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "failed" if errors else "passed_with_warnings" if warnings else "passed",
            "passed": not errors, "rows": len(records), "independent_groups": len(components),
            "split_check": "complete" if assigned_count == len(records) and records else "not_fully_available",
            "split_counts": dict(Counter(split_values)), "errors": errors, "warnings": warnings,
            "leakage_components": leakage, "cross_split_identity_keys": crossed_keys,
            "duplicate_audio_groups": duplicate_audio_groups,
            "support_thresholds": {"rows": min_type_count, "independent_groups": min_type_groups},
            "support": {"all": support(list(range(len(records)))),
                        **{name: support([i for i, split in enumerate(split_values) if split == name]) for name in sorted(set(split_values))}},
            "file_checks": file_checks,
            "feature_checks": feature_checks,
            "limits": ["Metadata identity checks do not discover acoustic near duplicates or recorder aliases beyond Unicode/case/whitespace normalization.",
                       "PCM hashes are recomputed only with --verify-pcm; both documented native float32 hash policies are checked and matching policies reported.",
                       "Missing public provenance/license metadata is a warning, not automatic rejection of all records.",
                       "Passing an unassigned manifest does not establish train/validation/test separation.",
                       "Pretrained model overlap, annotation correctness and real bird intent are not established."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--verify-files", action="store_true")
    parser.add_argument("--verify-pcm", action="store_true", help="Decode verified audio and independently recompute declared PCM identity")
    parser.add_argument("--skip-parent-files", action="store_true", help="Verify crop files only; parent identities remain metadata checks")
    parser.add_argument("--feature-audit", type=Path, help="Training feature_audit.json; bind actual extraction to effective manifest hashes")
    parser.add_argument("--min-type-count", type=int, default=5)
    parser.add_argument("--min-type-groups", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.min_type_count < 1 or args.min_type_groups < 1:
        parser.error("Support thresholds must be positive")
    if args.verify_pcm and not args.verify_files:
        parser.error("--verify-pcm requires --verify-files")
    records = read_manifest(args.manifest)
    assignment = read_assignment(args.split) if args.split else None
    report = audit_records(records, assignment, project_root=args.project_root, verify_files=args.verify_files,
                           min_type_count=args.min_type_count, min_type_groups=args.min_type_groups,
                           feature_audit=read_manifest(args.feature_audit) if args.feature_audit else None,
                           verify_parent_files=not args.skip_parent_files, verify_pcm=args.verify_pcm)
    report["inputs"] = {"manifest": str(args.manifest.resolve()), "manifest_sha256": digest_file(args.manifest),
                        "split": str(args.split.resolve()) if args.split else None,
                        "split_sha256": digest_file(args.split) if args.split else None,
                        "feature_audit_sha256": digest_file(args.feature_audit) if args.feature_audit else None,
                        "auditor_sha256": digest_file(__file__)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "rows", "independent_groups", "split_counts")}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

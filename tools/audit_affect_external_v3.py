"""Audit the original Dog Play Pant release; never infer emotion or create splits.

Only writes within affect_external_v3. All interval decisions are label-only and
recorded before any inference; no train/test assignment is made here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/affect_external_v3/dog_play_pant"
OUT = ROOT / "reports/affect_external_v3"
EXPECTED = {
    "06 Readme.txt": "95bc78d42092df06bcfb05c584ba74c2",
    "05 Metadata.csv": "21081dc58e2d158512462b768ec0b2e7",
    "04 Annotations.zip": "d6905fd9a6db21afa96b91a3d58a311d",
    "03 Play session recordings.zip": "655f4ea80ebdc1c2cd5ac0c7eee4b5d3",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path, algorithm="sha256"):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_table(raw, delimiter):
    # The source has CRCRLF; removing empty lines does not change any field.
    text = raw.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO("\n".join(line for line in text.splitlines() if line.strip())), delimiter=delimiter))


def pcm_info(raw):
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Expected original RIFF WAV")
    pos, fmt, data = 12, None, []
    while pos + 8 <= len(raw):
        name, length = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        if pos + length > len(raw):
            raise ValueError("Truncated WAV chunk")
        chunk = raw[pos:pos + length]
        if name == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", chunk)
            if fmt[0] == 65534:
                fmt = (struct.unpack_from("<H", chunk, 24)[0],) + fmt[1:]
        if name == b"data":
            data.append(chunk)
        pos += length + (length & 1)
    if fmt is None or len(data) != 1 or fmt[0] not in (1, 3):
        raise ValueError("Unexpected WAV encoding/data chunks")
    format_tag, channels, sample_rate, byte_rate, align, bits = fmt
    if align != channels * bits // 8 or byte_rate != sample_rate * align or len(data[0]) % align:
        raise ValueError("Inconsistent WAV geometry")
    frames = len(data[0]) // align
    return {"format_tag": format_tag, "sample_rate": sample_rate, "channels": channels,
            "bits_per_sample": bits, "block_align": align, "frames": frames,
            "duration_seconds": frames / sample_rate, "pcm_sha256": digest(data[0]),
            "file_sha256": digest(raw)}, data[0]


def overlap(a, b):
    return max(Decimal(0), min(a["end_decimal"], b["end_decimal"]) - max(a["start_decimal"], b["start_decimal"]))


def union_duration(intervals):
    total, last_start, last_end = Decimal(0), None, None
    for start, end in sorted(intervals):
        if last_end is None:
            last_start, last_end = start, end
        elif start <= last_end:
            last_end = max(last_end, end)
        else:
            total += last_end - last_start
            last_start, last_end = start, end
    return total + (last_end - last_start if last_end is not None else Decimal(0))


def make_annotations(source, metadata):
    annotations, members, errors = [], [], []
    with zipfile.ZipFile(source / "04 Annotations.zip") as archive:
        names = sorted(n for n in archive.namelist() if "/SecondLayer/" in n and n.endswith(".Table") and not n.startswith("__MACOSX/"))
        for name in names:
            stem = Path(name).stem
            audio_name = stem + ".wav"
            if audio_name not in metadata:
                raise ValueError("Annotation without metadata: " + name)
            raw = archive.read(name)  # zipfile verifies each member's CRC.
            table = read_table(raw, "\t")
            members.append({"member": name, "sha256": digest(raw), "bytes": len(raw), "rows": len(table), "zip_crc_verified": True})
            for row_index, row in enumerate(table, 1):
                start, end = Decimal(row["tmin"]), Decimal(row["tmax"])
                if not start.is_finite() or not end.is_finite() or start < 0 or end <= start:
                    raise ValueError("Invalid original annotation interval")
                label = row["text"].strip()  # Unicode whitespace only; preserve original.
                annotations.append({"annotation_id": f"{stem}:{row_index:04d}", "audio_file": audio_name,
                    "dog_id": metadata[audio_name]["ID_dog"], "session": metadata[audio_name]["Session"],
                    "annotation_member": name, "annotation_row_1based": row_index, "raw_fields": row,
                    "tier": row["tier"], "label_raw": row["text"], "label": label,
                    "label_normalization": "strip Unicode whitespace only", "start_seconds": float(start),
                    "end_seconds": float(end), "duration_seconds": float(end-start),
                    "start_decimal": start, "end_decimal": end,
                    "arousal": None, "valence": None, "manually_verified_by_project": False,
                    "label_origin": "author expert-reviewed second-layer sound-type annotation"})
    by_audio = defaultdict(list)
    for a in annotations:
        by_audio[a["audio_file"]].append(a)
    pair_overlaps = []
    for name, rows in by_audio.items():
        for i, a in enumerate(rows):
            touched = []
            for j, b in enumerate(rows):
                if i == j:
                    continue
                dt = overlap(a, b)
                if dt <= 0:
                    continue
                touched.append({"annotation_id": b["annotation_id"], "tier": b["tier"], "label": b["label"], "seconds": float(dt)})
                if i < j:
                    pair_overlaps.append({"audio_file": name, "left_id": a["annotation_id"], "right_id": b["annotation_id"],
                        "left_tier": a["tier"], "right_tier": b["tier"], "left_label": a["label"], "right_label": b["label"], "seconds": float(dt)})
            a["overlaps"] = touched
            a["human_overlap"] = any(t["tier"] == "noise" and t["label"] == "Human" for t in touched)
            a["noise_overlap"] = any(t["tier"] == "noise" for t in touched)
            a["different_call_overlap"] = a["tier"] == "calls" and any(t["tier"] == "calls" and t["label"] != a["label"] for t in touched)
            a["same_call_overlap"] = a["tier"] == "calls" and any(t["tier"] == "calls" and t["label"] == a["label"] for t in touched)
            a["unmixed_call_candidate"] = a["tier"] == "calls" and not a["noise_overlap"] and not a["different_call_overlap"]
            a["split"] = None
    return annotations, members, pair_overlaps


def duplicate_groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        if row.get(key) is not None:
            groups[str(row[key])].append(row["id"])
    return [values for values in groups.values() if len(values) > 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    source = DATA / "source"
    artifacts = []
    for name, md5 in EXPECTED.items():
        if args.metadata_only and name.startswith("03 "):
            continue
        path = source / name
        if file_hash(path, "md5") != md5:
            raise ValueError("Official file checksum mismatch: " + name)
        artifacts.append({"path": str(path.relative_to(ROOT)), "sha256": file_hash(path), "md5_verified": md5, "bytes": path.stat().st_size})
    metadata_rows = read_table((source / "05 Metadata.csv").read_bytes(), ";")
    metadata = {r["Audio_file"]: r for r in metadata_rows}
    if len(metadata_rows) != 30 or len(metadata) != 30 or len({r["ID_dog"] for r in metadata_rows}) != 17:
        raise ValueError("Unexpected published session/dog count")
    if len({(r["ID_dog"], r["Session"]) for r in metadata_rows}) != 30:
        raise ValueError("Dog/session identity is not unique")
    dogs = {}
    for row in metadata_rows:
        match = re.fullmatch(r"P-(\d\d)-([SG])-P_(\d)\.wav", row["Audio_file"])
        if not match or match[1] != row["ID_dog"] or int(match[3]) != int(row["Session"]):
            raise ValueError("Filename/metadata identity mismatch")
        identity = {k: row[k] for k in ["ID_dog", "Dog_name", "Dog_breed", "Dog_sex", "Dog_weight-kg", "Dog_age-months"]}
        if row["ID_dog"] in dogs and dogs[row["ID_dog"]] != identity:
            raise ValueError("Dog identity fields differ across sessions")
        dogs[row["ID_dog"]] = identity
    annotations, members, pairs = make_annotations(source, metadata)
    sessions, crop_hashes, audio_errors, metadata_warnings = [], [], [], []
    old_paths = [ROOT / "data/catmeows_research/manifest.jsonl", ROOT / "data/emotionalcanines_research/manifest.jsonl"]
    old_rows = [json.loads(line) for p in old_paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    old_file = defaultdict(list)
    old_pcm = defaultdict(list)
    for row in old_rows:
        identity = row.get("filename", row.get("audio_id"))
        old_file[row["file_sha256"]].append(identity)
        sig = f"{row['sample_rate']}|{row['channels']}|{row['sample_width_bytes']*8}|{row['pcm_sha256']}"
        old_pcm[sig].append(identity)
    if not args.metadata_only:
        import numpy as np
        import soundfile as sf
        with zipfile.ZipFile(source / "03 Play session recordings.zip") as archive:
            names = sorted(n for n in archive.namelist() if n.lower().endswith(".wav") and not n.startswith("__MACOSX/"))
            if len(names) != 30 or {Path(n).name for n in names} != set(metadata):
                raise ValueError("Audio archive inventory differs from 30 metadata sessions")
            for name in names:
                raw = archive.read(name)
                info, pcm = pcm_info(raw)
                short = Path(name).name
                meta = metadata[short]
                values, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                if values.shape != (info["frames"], info["channels"]) or rate != info["sample_rate"] or not np.isfinite(values).all():
                    raise ValueError("Independent decoder geometry/nonfinite error")
                for key, source_key in [("sample_rate", "Sample_rate-hz"), ("channels", "Channels"), ("bits_per_sample", "Bit_depth")]:
                    if info[key] != int(meta[source_key]):
                        audio_errors.append({"audio_file": short, "field": key, "actual": info[key], "metadata": meta[source_key]})
                dt = info["duration_seconds"] - float(meta["Total_duration-s"])
                if abs(dt) > 0.02:
                    metadata_warnings.append({"audio_file": short, "field": "duration_seconds", "actual": info["duration_seconds"], "published": meta["Total_duration-s"], "difference_seconds": dt})
                target = DATA / "audio" / short
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and file_hash(target) != digest(raw):
                    raise ValueError("Existing extracted audio differs; refusing overwrite")
                if not target.exists():
                    target.write_bytes(raw)
                signature = f"{info['sample_rate']}|{info['channels']}|{info['bits_per_sample']}|{info['pcm_sha256']}"
                s = {"id": short, "audio_file": short, "audio_path": str(target.relative_to(ROOT)), "archive_member": name,
                    "zip_crc32": f"{archive.getinfo(name).CRC:08x}", "zip_crc_verified": True,
                    "bytes": len(raw), **info, "pcm_signature": signature, "metadata": meta,
                    "dog_id": meta["ID_dog"], "owner_id": None, "session": meta["Session"],
                    "source_video_id": None, "arousal": None, "valence": None, "split": None,
                    "peak_abs": float(np.max(np.abs(values))), "rms": float(np.sqrt(np.mean(values.astype(np.float64)**2))),
                    "prior_exact_file_matches": old_file.get(info["file_sha256"], []),
                    "prior_exact_native_pcm_matches": old_pcm.get(signature, [])}
                sessions.append(s)
                for a in annotations:
                    if a["audio_file"] != short:
                        continue
                    sr = info["sample_rate"]
                    start = int((a["start_decimal"]*sr).to_integral_value(rounding=ROUND_FLOOR))
                    end = int((a["end_decimal"]*sr).to_integral_value(rounding=ROUND_CEILING))
                    if start < 0 or end > info["frames"] or end <= start:
                        audio_errors.append({"annotation_id": a["annotation_id"], "error": "annotation outside actual audio", "start": start, "end": end, "frames": info["frames"]})
                        continue
                    piece = pcm[start*info["block_align"]:end*info["block_align"]]
                    sig = f"{sr}|{info['channels']}|{info['bits_per_sample']}|{digest(piece)}"
                    a.update({"start_sample_inclusive": start, "end_sample_exclusive": end,
                        "sample_boundary_rule": "floor(start*sr), ceil(end*sr); no padding/merging; end-exclusive",
                        "crop_pcm_sha256": digest(piece), "crop_pcm_signature": sig,
                        "prior_exact_native_pcm_matches": old_pcm.get(sig, [])})
                    if a["tier"] == "calls":
                        crop_hashes.append({"id": a["annotation_id"], "signature": sig})
                print(json.dumps({"audited": short, "seconds": info["duration_seconds"], "session": len(sessions)}), flush=True)
    counts = Counter((a["tier"], a["label"]) for a in annotations)
    label_summary = []
    for (tier, label), count in sorted(counts.items()):
        subset = [a for a in annotations if a["tier"] == tier and a["label"] == label]
        durations = sorted(a["duration_seconds"] for a in subset)
        label_summary.append({"tier": tier, "label": label, "count": count,
            "dog_count": len({a["dog_id"] for a in subset}), "session_count": len({a["audio_file"] for a in subset}),
            "duration_min_seconds": min(durations), "duration_median_seconds": (durations[(len(durations)-1)//2]+durations[len(durations)//2])/2,
            "duration_max_seconds": max(durations), "duration_sum_seconds": sum(durations),
            "human_overlap_calls": sum(a["human_overlap"] for a in subset),
            "noise_overlap_calls": sum(a["noise_overlap"] for a in subset),
            "different_call_overlap_calls": sum(a["different_call_overlap"] for a in subset),
            "unmixed_call_candidates": sum(a["unmixed_call_candidate"] for a in subset)})
    per_dog = []
    for dog_id, identity in sorted(dogs.items()):
        subset = [a for a in annotations if a["dog_id"] == dog_id]
        per_dog.append({**identity, "owner_id": None,
            "sessions": sorted({a["audio_file"] for a in subset}),
            "calls_by_label": dict(Counter(a["label"] for a in subset if a["tier"] == "calls")),
            "unmixed_calls_by_label": dict(Counter(a["label"] for a in subset if a["unmixed_call_candidate"]))})
    coverage = []
    for name in sorted(metadata):
        rows = [a for a in annotations if a["audio_file"] == name]
        cats = {"human": [a for a in rows if a["tier"] == "noise" and a["label"] == "Human"],
                "all_noise": [a for a in rows if a["tier"] == "noise"], "calls": [a for a in rows if a["tier"] == "calls"]}
        coverage.append({"audio_file": name, **{key+"_union_seconds": float(union_duration([(a["start_decimal"],a["end_decimal"]) for a in vals])) for key,vals in cats.items()}})
    rules = {"scope": "candidate source audit only; no training, inference, target mapping, or split assignment",
        "annotation_layer": "expert-reviewed SecondLayer .Table; original raw fields retained",
        "interval_semantics": "half-open intervals; positive-duration intersection counts; touching endpoints do not overlap",
        "human_overlap_rule": "any positive intersection with noise-tier Human is marked; absence is absence of annotation, not proof of no speech",
        "noise_overlap_rule": "any positive intersection with any noise-tier interval is marked",
        "call_overlap_rule": "retain all; separately mark same-label and different-label overlaps; never force single label",
        "unmixed_call_candidate_rule": "calls tier, no annotated noise overlap, no different-call overlap; label-only screening, not task acceptance",
        "emotion_mapping": None, "split": None, "primary_generalization_group_if_future_authorized": "dog_id; sessions nested; owner independence unverified",
        "audio_boundary_rule": "floor(start*sample_rate), ceil(end*sample_rate); no padding/merging/normalization",
        "inference_performed": False, "training_performed": False}
    report = {"schema_version": "animal-voice-external-source-audit-v3", "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "metadata_only" if args.metadata_only else ("failed" if audio_errors else "audited_candidate_only"),
        "official_url": "https://zenodo.org/records/18972388", "source_artifacts": artifacts,
        "dog_count": len(dogs), "session_count": len(metadata), "actual_audio_count": len(sessions),
        "actual_duration_seconds": sum(s["duration_seconds"] for s in sessions),
        "breeds": dict(Counter(d["Dog_breed"] for d in dogs.values())), "includes_husky_or_shiba": False,
        "owner_identity_available": False, "source_video_identity_available": False,
        "license": {"registry_api": "CC-BY-4.0", "author_readme": "CC-BY-NC-4.0", "conflict": True,
            "project_use_scope": "noncommercial school research only; preserve both notices; do not represent registry license as resolved"},
        "original_task_compatibility": {"cat_three_context": False, "dog_three_level_arousal": False, "dog_three_level_valence": False,
            "reason": "single social-play context; sound-type intervals without arousal/valence ratings; no Husky/Shiba; cannot substitute context or sound type for emotion"},
        "rules": rules, "annotation_members": members, "annotation_rows": len(annotations), "label_summary": label_summary,
        "per_dog": per_dog, "coverage_by_session": coverage, "overlap_pairs": pairs,
        "duplicate_audit": {"reference_manifests": [{"path": str(p.relative_to(ROOT)),"sha256": file_hash(p)} for p in old_paths],
            "reference_rows_including_preexclusion": len(old_rows),
            "exact_session_file_duplicate_groups": duplicate_groups(sessions, "file_sha256"),
            "exact_session_pcm_duplicate_groups": duplicate_groups(sessions, "pcm_signature"),
            "exact_annotated_call_pcm_duplicate_groups": duplicate_groups(crop_hashes,"signature"),
            "prior_exact_session_matches": [s["id"] for s in sessions if s["prior_exact_file_matches"] or s["prior_exact_native_pcm_matches"]],
            "prior_exact_annotated_interval_matches": [a["annotation_id"] for a in annotations if a.get("prior_exact_native_pcm_matches")],
            "limits": "native exact file/PCM and exact annotated crops only; different sample rates, transcoding, amplitude changes, unannotated subsequences and near-duplicates are not excluded; unknown original dog/video IDs prevent proof of subject independence",
            "proven_independent_new_animal_test_set": False},
        "audio_errors": audio_errors, "metadata_duration_differences": metadata_warnings,
        "scientific_limits": ["These are author sound-type labels, not animal emotional ground truth.",
            "No model outputs have influenced selection or overlap rules.", "17 dogs does not establish 17 owners.",
            "No project listening review has been performed; unannotated human/noise may remain."]}
    serial_annotations = [{k:v for k,v in a.items() if k not in ("start_decimal","end_decimal")} for a in annotations]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dog_play_pant_annotations.jsonl").write_text("".join(json.dumps(a,ensure_ascii=False,allow_nan=False)+"\n" for a in serial_annotations),encoding="utf-8")
    (OUT / "dog_play_pant_sessions.jsonl").write_text("".join(json.dumps(s,ensure_ascii=False,allow_nan=False)+"\n" for s in sessions),encoding="utf-8")
    report["derived_manifests"] = [{"path": str(p.relative_to(ROOT)), "sha256":file_hash(p)} for p in [OUT/"dog_play_pant_annotations.jsonl",OUT/"dog_play_pant_sessions.jsonl"]]
    write_json(OUT / "dog_play_pant_audit.json", report)
    print(json.dumps({"status":report["status"],"dogs":len(dogs),"sessions":len(sessions),"annotations":len(annotations),"errors":len(audio_errors)}))
    if audio_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

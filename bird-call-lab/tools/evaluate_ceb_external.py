"""One-time external CEB oracle-event classification after model choice is frozen.

This does not implement continuous-soundscape detection: ground-truth event
boundaries are supplied. The soundscapes are not used for class selection,
threshold selection, fitting, or hyperparameter changes. Class support is frozen
in the supplied model, and out-of-scope truth remains visible in the report.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from birdcall.data import load_records, pcm_sha256, sha256_file, utc_now, write_jsonl
from prepare_ceb import (CEB_URL, annotation_type, conflict_fraction, extract_archive,
                         intervals, license_url, read_annotations)

TEST_ARCHIVE_MD5 = "82596a26bafe944c70d8789bf7456ead"
TEST_METADATA_MD5 = "f572155ae41714e17b218e95d97b1ce9"


def checked_model(run: Path, frozen_sha256: str):
    import joblib
    from birdcall.model import inference_source_hashes
    path = run / "model.joblib"
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    actual = sha256_file(path)
    if actual != frozen_sha256 or actual != report["model_sha256"]:
        raise ValueError("Model does not match the explicit frozen SHA256 and saved validation report")
    if report.get("status") not in {"trained_validation_selected", "trained_and_tested_once"}:
        raise ValueError("A validation-selected model is required")
    artifact = joblib.load(path)
    if artifact.get("inference_source_hashes") != inference_source_hashes():
        raise ValueError("Executable inference implementation differs from the frozen model")
    return artifact, report


def source_overlap(train: list[dict], external_parents: list[dict]) -> dict:
    """Check known identities only; lack of public uploader IDs cannot prove independence."""
    fields = ("parent_id", "parent_sha256", "parent_pcm_sha256")
    index = {field: {r.get(field) for r in train if r.get(field)} for field in fields}
    # A training manifest can also contain whole parent audio as its sample.
    index["parent_sha256"].update(r.get("sha256") for r in train if r.get("sha256"))
    index["parent_pcm_sha256"].update(r.get("pcm_sha256") for r in train if r.get("pcm_sha256"))
    hits = [{"parent_id": row["parent_id"], "field": field}
            for row in external_parents for field in fields if row.get(field) in index[field]]
    return {"exact_source_overlap": hits, "checked_fields": list(fields),
            "passed_exact_identity_check": not hits,
            "recordist_independence": "unknown: test_soundscape metadata does not disclose recordists",
            "location_independence": "unknown: soundscape coordinates are rounded, focal coordinates are absent",
            "near_duplicate_independence": "not verified; exact native PCM cannot detect arbitrary edits or field-session overlap",
            "claim": "Published separate test soundscapes; exact identity audit only, not a guarantee of all independence dimensions"}


def execution_feature_config(config: dict, defaults: dict, overrides: dict) -> dict:
    """Relocate identical frozen encoders; paths are excluded from feature identity."""
    result = dict(config)
    for key in ("beats_checkpoint", "beats_source", "birdnet_checkpoint"):
        if overrides.get(key) is not None:
            result[key] = str(overrides[key])
        elif not Path(result[key]).exists() and Path(defaults[key]).exists():
            result[key] = defaults[key]
    return result


def prediction_records(model, x, records: list[dict]) -> list[dict]:
    """Persist fixed-model outputs and full-source groups for independent recomputation."""
    from birdcall.splitting import core_type, leakage_groups
    from birdcall.training import _decode
    scores = model.scores(x)
    species_pred, species_conf = _decode(scores["species"], model.species_classes)
    type_pred, type_conf = _decode(scores["type"], model.type_classes)
    groups = leakage_groups(records)
    return [{"id": row["id"], "group": groups[i], "source_group": row["source_group"],
             "parent_id": row["parent_id"], "truth_species": row["species"], "truth_type": core_type(row),
             "predicted_species": str(species_pred[i]), "predicted_type": str(type_pred[i]),
             "species_score": float(species_conf[i]), "type_score": float(type_conf[i]),
             "species_accepted": bool(species_conf[i] >= model.thresholds["species"]),
             "type_accepted": bool(type_conf[i] >= model.thresholds["type"]),
             "in_trained_species_and_type_scope": row["species"] in model.species_classes and core_type(row) in model.type_classes}
            for i, row in enumerate(records)]


def prediction_counts(predictions: list[dict]) -> dict:
    return {"event_count": len(predictions),
            "parent_count": len({r["parent_id"] for r in predictions}),
            "source_group_count": len({r["source_group"] for r in predictions}),
            "independent_group_count": len({r["group"] for r in predictions})}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--frozen-model-sha256", required=True, help="Hash recorded after choosing the model using validation only")
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="Official test_soundscape.tar.gz")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beats-checkpoint", type=Path)
    parser.add_argument("--beats-source", type=Path)
    parser.add_argument("--birdnet-checkpoint", type=Path)
    parser.add_argument("--maximum-events", type=int, default=0, help="Optional fixed hash-selected event budget; 0 means all. Declare before examining results.")
    args = parser.parse_args()
    if args.maximum_events < 0:
        raise ValueError("maximum-events cannot be negative")
    root = args.project_root.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("External evaluation output already exists; preserve the original one-time evaluation")
    artifact, model_report = checked_model(args.run, args.frozen_model_sha256)
    if (args.run / "external_evaluation_receipt.json").exists():
        raise FileExistsError("This frozen run already has an external evaluation receipt; do not retune against it")
    train_rows = load_records(args.training_manifest)
    if sha256_file(args.training_manifest) != model_report["data"]["source_manifest_sha256"]:
        raise ValueError("Training manifest does not match the frozen model's verified training input")
    if not train_rows or any(r.get("archive_integrity_verified") is False for r in train_rows):
        raise ValueError("Use the full verified training manifest before external evaluation")
    # Resolve and verify the frozen encoder before inspecting external labels/audio.
    from dataclasses import asdict
    from birdcall.features import FeatureConfig, FeatureExtractor
    config = execution_feature_config(artifact["feature_config"], asdict(FeatureConfig()),
                                      {name: getattr(args, name) for name in ("beats_checkpoint", "beats_source", "birdnet_checkpoint")})
    if config["kind"] == "birdnet" and args.device != "cpu":
        raise ValueError("BirdNET V2.4 LiteRT must use --device cpu")
    extractor = FeatureExtractor(config, device=args.device)
    if extractor.signature != artifact["feature_signature"]:
        raise ValueError("External feature extractor differs from frozen model")
    metadata = root / "data/ceb/test_soundscape.csv"
    with metadata.open("rb") as file:
        checksum = hashlib.md5(file.read()).hexdigest()
    if checksum != TEST_METADATA_MD5:
        raise ValueError("External metadata checksum differs from CEB v1.1")
    import numpy as np
    import soundfile as sf
    from birdcall.training import evaluate, write_json
    output.mkdir(parents=True)
    # Receipt is written before reading labels/audio, so failed attempts are explicit.
    receipt = {"status": "started", "time": utc_now(), "model_sha256": args.frozen_model_sha256,
               "protocol": "CEB-v1.1-oracle-event-classification-v1", "output": str(output),
               "maximum_events": args.maximum_events, "training_manifest_sha256": sha256_file(args.training_manifest),
               "model_selection_uses_external_test": False}
    write_json(args.run / "external_evaluation_receipt.json", receipt)
    base = root / "data/ceb/external"
    evidence = extract_archive(args.archive.resolve(), base / "audio", expected_md5=TEST_ARCHIVE_MD5)
    rows = read_annotations(metadata)
    grouped = defaultdict(list)
    excluded = Counter()
    for row in rows:
        if not intervals(row):
            excluded["invalid_or_zero_area_interval"] += 1
        elif annotation_type(row) is None:
            excluded["unspecified_or_noncanonical_type"] += 1
        else:
            grouped[row["filepath"]].append(row)
    # Deterministic budget sampling is independent of classes and model scores.
    eligible_ids = [r["_csv_row"] for items in grouped.values() for r in items]
    if args.maximum_events:
        eligible_ids = sorted(eligible_ids, key=lambda value: hashlib.sha256(str(value).encode()).hexdigest())[:args.maximum_events]
    eligible_ids = set(eligible_ids)
    crops, parent_records = [], []
    crop_dir = base / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for relative, parent_rows in sorted(grouped.items()):
        parent = (base / "audio" / relative).resolve()
        if not parent.is_relative_to((base / "audio").resolve()):
            raise ValueError("Unsafe metadata filepath")
        parent_relative = (base / "audio").relative_to(root) / parent.relative_to((base / "audio").resolve())
        waveform, sample_rate = sf.read(parent, dtype="float32", always_2d=True)
        duration = len(waveform) / sample_rate
        parent_id = "CEBtest:" + relative
        hashes = {"parent_id": parent_id, "parent_sha256": sha256_file(parent), "parent_pcm_sha256": pcm_sha256(parent)}
        parent_records.append(hashes)
        # Group morning/evening parts with the same anonymized recording stem.
        source_group = "CEBtest:" + str(Path(relative).with_name(Path(relative).stem.split("_")[0])).replace("\\", "/")
        for row in parent_rows:
            if row["_csv_row"] not in eligible_ids:
                excluded["predeclared_hash_sample_budget"] += 1
                continue
            start, end = intervals(row)
            if end > duration + 1.0 / sample_rate:
                excluded["annotation_outside_audio"] += 1
                continue
            end = min(end, start + 5.0, duration)
            if end - start < 0.15:
                excluded["shorter_than_fixed_0.15s_protocol"] += 1
                continue
            first, last = round(start * sample_rate), round(end * sample_rate)
            clip = waveform[first:last]
            if not np.isfinite(clip).all() or not np.any(clip):
                excluded["invalid_or_silent_audio"] += 1
                continue
            event_id = f"CEBtest-ann{row['_csv_row']}"
            target = crop_dir / (event_id + ".flac")
            sf.write(target, clip, sample_rate, subtype="PCM_16")
            start, end = first / sample_rate, last / sample_rate
            crops.append({"id": event_id, "species": row["scientific_name"], "types": [annotation_type(row)],
                          "raw_type": row["ebird#voc_type"].partition("#")[2], "recorder": "",
                          "recorder_status": "not disclosed by dataset", "url": CEB_URL,
                          "audio_path": target.relative_to(root).as_posix(), "license": license_url(row["license"]),
                          "quality": "not provided by CEB", "date": "", "location": "rounded region only",
                          "sha256": sha256_file(target), "pcm_sha256": pcm_sha256(target), **hashes,
                          "source_group": source_group, "parent_audio_path": parent_relative.as_posix(),
                          "parent_duration_seconds": duration, "start_seconds": start, "end_seconds": end,
                          "duration_seconds": end - start, "source_metadata": row, "split": "external_test",
                          "source": "CEB v1.1 test_soundscape", "annotation_license": license_url(row["license"]),
                          "archive_integrity_verified": True, "annotation_quality": "strong",
                          "overlapping_annotation_fraction": conflict_fraction(start, end, row, parent_rows)})
    audit = source_overlap(train_rows, parent_records)
    write_json(output / "source_overlap_audit.json", audit)
    if not audit["passed_exact_identity_check"]:
        raise ValueError("Exact train/external source overlap detected; evaluation refused")
    if not crops:
        raise ValueError("No external events survived fixed protocol")
    write_jsonl(output / "external_manifest.jsonl", crops)
    vectors = []
    for i, row in enumerate(crops):
        vector, _ = extractor.extract_file(root / row["audio_path"], cache_directory=base / "feature_cache")
        vectors.append(vector)
        if i % 100 == 0:
            print(json.dumps({"external_events_extracted": i + 1, "total": len(crops)}), flush=True)
    x = np.stack(vectors)
    model = artifact["model"]
    known = np.array([r["species"] in model.species_classes and r["types"][0] in model.type_classes for r in crops])
    predictions = prediction_records(model, x, crops)
    prediction_path = output / "test_predictions.jsonl"
    write_jsonl(prediction_path, predictions)
    counts = prediction_counts(predictions)
    result = {"protocol": receipt["protocol"], "model_sha256": args.frozen_model_sha256,
              "evaluated_at": utc_now(), "source": CEB_URL, "archive_evidence": evidence,
              "source_overlap_audit": audit, "raw_annotation_count": len(rows), "evaluated_events": len(crops),
              "predictions_file": prediction_path.name, "predictions_sha256": sha256_file(prediction_path),
              "external_manifest_sha256": sha256_file(output / "external_manifest.jsonl"),
              "evaluated_parent_count": counts["parent_count"],
              "evaluated_source_group_count": counts["source_group_count"],
              "evaluated_independent_group_count": counts["independent_group_count"],
              "in_scope_sample_counts": prediction_counts([r for r in predictions if r["in_trained_species_and_type_scope"]]),
              "grouping_policy": "Full evaluated set connected components of source_group and exact audio/parent identities; source_group joins matching anonymized soundscape stems. Recordists and field sessions remain unverified.",
              "excluded_by_fixed_protocol": dict(excluded), "in_scope_event_count": int(known.sum()),
              "in_scope_event_fraction": float(known.mean()), "model_selection_uses_external_test": False,
              "all_canonical_events": evaluate(model, x, crops, priors=artifact["priors"]),
              "trained_species_and_type_scope": evaluate(model, x[known], [r for r,k in zip(crops,known) if k], priors=artifact["priors"]) if known.any() else None,
              "limitations": ["Ground-truth time boundaries supplied: oracle event classification, not soundscape detection.",
                              "Metrics are correlated within parent recordings and field sessions; event count is not independent sample count.",
                              "External recordists and exact sites are unavailable; only exact identity overlap has been checked.",
                              "Pretrained encoder exposure to XC or these data is unknown.",
                              "No threshold or model was fitted or selected on this external set."]}
    write_json(output / "report.json", result)
    receipt.update(status="completed", completed_at=utc_now(), report_sha256=sha256_file(output / "report.json"))
    write_json(args.run / "external_evaluation_receipt.json", receipt)
    print(json.dumps({"completed": True, "events": len(crops), "report": str(output / "report.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

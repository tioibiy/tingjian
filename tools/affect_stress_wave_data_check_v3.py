"""Independently reconstruct all V3 stress waveforms and bind source caches.

No production feature/transform helper is imported and no encoder is run.
The audit writes only its own report. Frozen inputs are never modified.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/affect_features_v3"
OUT = ROOT / "reports/affect_stress_wave_data_check_v3.json"
CONDITIONS = ("gain_low", "gain_high", "noise20", "noise30", "silence", "composite")
PROCESSORS = ("right_uniform", "center_uniform", "right_coverage", "center_coverage")
DIMENSIONS = {"egemaps88": 88, "panns_mean": 2048, "beats_mean": 768}
KEYS = tuple((feature, processor) for feature in DIMENSIONS
             for processor in (("right_uniform",) if feature == "egemaps88" else PROCESSORS))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def within(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "Path leaves declared artifact root")
    return path


def pcm_hash(value):
    return hashlib.sha256(np.asarray(value, dtype="<f4", order="C").tobytes()).hexdigest()


def reconstruct(original, rate, dataset, sample_id, condition):
    """Implement the frozen numerical contract without consulting cache records."""
    seed_bytes = hashlib.sha256(
        f"affect-v3-stress-20261016|{dataset}|{sample_id}|{condition}".encode("utf-8")
    ).digest()[:8]
    seed = int.from_bytes(seed_bytes, byteorder="little", signed=False)
    generator = np.random.Generator(np.random.PCG64(seed))
    factor = {"gain_low": .35, "gain_high": 1.6, "composite": .35}.get(condition)
    active = original.copy() if factor is None else original * np.float32(factor)
    reference = float(np.sqrt(np.mean(np.square(active.astype(np.float64)))))
    requested = {"noise20": 20., "noise30": 30., "composite": 20.}.get(condition)
    added, measured = 0., None
    if requested is not None:
        random_noise = generator.standard_normal(len(active))
        added = reference * 10. ** (-requested / 20.)
        random_noise *= added / np.sqrt(np.mean(np.square(random_noise)))
        clean64 = active.astype(np.float64)
        active = np.asarray(clean64 + random_noise, dtype=np.float32)
        if reference != 0.:
            actual_noise_rms = np.sqrt(np.mean(np.square(active.astype(np.float64) - clean64)))
            measured = float(20. * np.log10(reference / actual_noise_rms))
    before, after = ((round(.15 * rate), round(.30 * rate))
                     if condition in ("silence", "composite") else (0, 0))
    transformed = np.concatenate((np.zeros(before, dtype=np.float32), active,
                                  np.zeros(after, dtype=np.float32)))
    return transformed, {
        "phase": "stress", "condition": condition, "seed": seed,
        "original_samples": len(original), "transformed_samples": len(transformed),
        "sample_rate": rate, "gain_db": None if factor is None else 20. * math.log10(factor),
        "snr_db": None if reference == 0. else requested,
        "requested_snr_db": requested, "measured_snr_db": measured,
        "zero_signal_snr_undefined": reference == 0. and requested is not None,
        "noise_reference_rms": reference, "noise_added_rms": added,
        "silence_before_samples": before, "silence_after_samples": after,
        "clipping_applied": False, "peak": float(np.max(np.abs(transformed))),
        "original_sha256": pcm_hash(original), "transformed_sha256": pcm_hash(transformed),
        "order": "gain then noise over active segment then silence; artificial silence remains valid input",
    }


def check_fields(actual, expected, description):
    require(set(actual) == set(expected), description + ": field names differ")
    for key, value in expected.items():
        found = actual[key]
        if isinstance(value, float):
            require(isinstance(found, (int, float)) and np.isfinite(found)
                    and abs(found - value) <= 2e-12,
                    f"{description}.{key}: {found!r} != {value!r}")
        else:
            require(found == value, f"{description}.{key}: {found!r} != {value!r}")


def check_boundary(record, vectors, native_length, rate, counts):
    evidence_spec = record["boundary_evidence"]
    expected_families = [family for family, limit in (("panns", .32), ("beats", .175))
                         if native_length / rate < limit]
    require(bool(evidence_spec) == bool(expected_families), "Boundary evidence presence mismatch")
    evidence = {}
    if evidence_spec:
        evidence_path = within(CACHE, evidence_spec["relative_path"])
        require(sha(evidence_path) == evidence_spec["sha256"], "Boundary evidence checksum mismatch")
        with np.load(evidence_path, allow_pickle=False) as archive:
            evidence = {key: archive[key] for key in archive.files}
        require(set(evidence) == {f+suffix for f in expected_families
                                 for suffix in ("_sequence", "_coverage")}, "Unexpected evidence keys")
        counts["boundary_evidence_files"] += 1
    for family, step, support in (("panns", .32, .32), ("beats", .16, .175)):
        audit = record["boundary_audit"][family]
        prefix = family + "_mean__"
        if family not in expected_families:
            require(audit.get("center_applied") is False, "Long waveform incorrectly centered")
            for right, center in (("right_uniform", "center_uniform"),
                                  ("right_coverage", "center_coverage")):
                require(np.array_equal(vectors[prefix+right], vectors[prefix+center]),
                        "Long-waveform centering changed a vector")
            continue
        seq, coverage = evidence[family+"_sequence"], evidence[family+"_coverage"]
        require(seq.ndim == 2 and seq.shape[1] == DIMENSIONS[family+"_mean"]
                and seq.dtype == np.float32 and np.isfinite(seq).all(), "Invalid centered sequence")
        if family == "panns":
            padding = math.ceil(.32 * rate) - native_length
            left = padding // 2
            require(audit["center_left_samples"] == left
                    and audit["center_right_samples"] == padding - left
                    and audit["real_original_samples"] == native_length,
                    "PANNs center padding geometry mismatch")
            duration, shift = native_length / rate, left / rate
        else:
            resampled = (native_length * 16000 + rate - 1) // rate
            patches = (resampled + 2559) // 2560
            needed = (patches * 16 - 1) * 160 + 400
            padding = needed - resampled
            left = padding // 2
            require(audit["original_samples_16k"] == resampled
                    and audit["center_left_samples_16k"] == left
                    and audit["center_right_samples_16k"] == padding - left
                    and audit["time_patches"] == patches
                    and audit["required_samples_same_as_v2"] == needed
                    and len(seq) == patches, "BEATs center padding geometry mismatch")
            duration, shift = resampled / 16000, left / 16000
        starts = np.arange(len(seq), dtype=np.float64) * step
        expected_coverage = np.maximum(0., np.minimum(starts+support, shift+duration)
                                       - np.maximum(starts, shift)) / support
        expected_coverage = np.clip(expected_coverage, 0., 1.).astype(np.float32)
        require(coverage.dtype == np.float32 and np.array_equal(coverage, expected_coverage),
                "Centered nominal support coverage mismatch")
        valid = coverage > 0
        require(valid.any(), "Centered waveform has no valid tokens")
        uniform = seq[valid].mean(axis=0)
        if valid.sum() == 1:
            weighted = seq[valid][0]
            counts["center_single_token_controls"] += 1
        else:
            weights = coverage.astype(np.float64)
            weighted = ((seq.astype(np.float64) * weights[:, None]).sum(axis=0)
                        / weights.sum()).astype(np.float32)
        require(np.array_equal(vectors[prefix+"center_uniform"], uniform), "Centered uniform pool mismatch")
        require(np.array_equal(vectors[prefix+"center_coverage"], weighted), "Centered coverage pool mismatch")
        counts[family+"_center_recalculations"] += 1


def run():
    started = time.perf_counter()
    counts = Counter()
    feature_protocol_path = ROOT / "configs/affect_augmentation_features_v3.json"
    protocol = load(feature_protocol_path)
    config_path = ROOT / protocol["feature_config"]
    config = load(config_path)
    require(tuple(protocol["stress_conditions"]) == CONDITIONS
            and protocol["stress_gain_factors"] == [.35, 1.6]
            and protocol["stress_noise_snr_db"] == [20., 30.]
            and protocol["stress_silence_seconds"] == [.15, .30], "Stress contract changed")
    provenance_path = CACHE / "provenance.json"
    provenance = load(provenance_path)
    provenance_hash, protocol_hash = sha(provenance_path), sha(feature_protocol_path)
    require(provenance["transform_protocol_sha256"] == protocol_hash
            and provenance["v2_feature_config_sha256"] == sha(config_path), "Protocol provenance mismatch")
    for relative, expected in provenance["code_sha256"].items():
        require(sha(within(ROOT, relative)) == expected, "Extraction code changed since cache generation")
    index_path = CACHE / "stress_index.json"
    index = load(index_path)
    require(index["stage"] == "stress" and index["transform_protocol_sha256"] == protocol_hash
            and index["provenance_sha256"] == provenance_hash, "Stress index binding mismatch")
    require(index["source_counts"] == [{"dataset": "cat", "sources": 439},
                                        {"dataset": "dog", "sources": 196}], "Stress population changed")
    indexed = {entry["relative_path"]: entry for entry in index["artifacts"]}
    require(len(indexed) == len(index["artifacts"]) == 108, "Stress index duplicates or count mismatch")
    expected_paths = {f"stress/{d}/{f}/{p}/{c}.npz" for d in ("cat", "dog")
                      for f, p in KEYS for c in CONDITIONS}
    require(set(indexed) == expected_paths, "Stress index is not the frozen complete Cartesian product")
    source_summary, transform_summary = {}, []
    for dataset in ("cat", "dog"):
        cfg = config["datasets"][dataset]
        manifest_path = ROOT / cfg["manifest"]
        manifest_hash = sha(manifest_path)
        require(manifest_hash == cfg["manifest_sha256"], "Original manifest hash mismatch")
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8-sig").splitlines() if line]
        expected_meta = {"source_manifest_sha256": manifest_hash, "source_protocol_sha256": None}
        source_archive = None
        if dataset == "cat":
            split_path = ROOT / cfg["protocol"]
            names = load(split_path)["included_filenames"]
            require(len(names) == len(set(names)) == 439, "Cat selected source IDs invalid")
            by_name = {row["filename"]: row for row in rows}
            rows = [{**by_name[name], "sample_id": name} for name in names]
            archive_path = ROOT / cfg["archive"]
            require(sha(archive_path) == cfg["archive_sha256"], "Cat archive checksum mismatch")
            source_archive = zipfile.ZipFile(archive_path)
            expected_meta.update(source_protocol_sha256=sha(split_path),
                                 source_archive_sha256=cfg["archive_sha256"])
        else:
            require(len(rows) == cfg["expected_samples"] == 1390, "Dog clean manifest population mismatch")
            rows = [{**row, "sample_id": row["audio_id"]} for row in rows if row["split"] == "test"]
        rows.sort(key=lambda row: row["sample_id"])
        ids = [row["sample_id"] for row in rows]
        require(len(ids) == len(set(ids)) == (439 if dataset == "cat" else 196), "Stress source count mismatch")
        arrays = {}
        for condition in CONDITIONS:
            for feature, processor in KEYS:
                relative = f"stress/{dataset}/{feature}/{processor}/{condition}.npz"
                entry = indexed[relative]
                path, meta_path = within(CACHE, relative), within(CACHE, entry["metadata_path"])
                require(sha(path) == entry["artifact_sha256"] and sha(meta_path) == entry["metadata_sha256"],
                        "Dense artifact/index hash mismatch")
                meta = load(meta_path)
                expected = {"schema_version": "affect-features-v3-dense", "dataset": dataset,
                            "feature": feature, "condition": condition, "processor": processor,
                            **expected_meta, "transform_protocol_sha256": protocol_hash,
                            "provenance_sha256": provenance_hash, "rows": len(ids),
                            "columns": DIMENSIONS[feature], "artifact_sha256": entry["artifact_sha256"]}
                require(meta == expected, "Dense metadata identity mismatch")
                with np.load(path, allow_pickle=False) as data:
                    require(set(data.files) == {"sample_ids", "values"}, "Unexpected dense array fields")
                    require(data["sample_ids"].tolist() == ids, "Dense source order changed")
                    values = data["values"]
                require(values.dtype == np.float32 and values.shape == (len(ids), DIMENSIONS[feature]),
                        "Dense array dtype or shape mismatch")
                arrays[(condition, feature+"__"+processor)] = values
                counts["dense_artifacts_verified"] += 1
        for source_number, row in enumerate(rows):
            source_id = row["sample_id"]
            raw = (source_archive.read(row["archive_member"]) if source_archive is not None
                   else within(ROOT / "data/emotionalcanines_research", row["member"]).read_bytes())
            require(hashlib.sha256(raw).hexdigest() == row["file_sha256"], "Original audio bytes mismatch")
            decoded, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            require(decoded.shape == (row["frames"], row["channels"]) and rate == row["sample_rate"]
                    and np.isfinite(decoded).all(), "Original source geometry/nonfinite mismatch")
            original = np.ascontiguousarray(decoded.mean(axis=1))
            counts["original_sources_verified"] += 1
            for condition in CONDITIONS:
                key = hashlib.sha256(f"stress|{dataset}|{source_id}|{condition}".encode()).hexdigest()
                record_path, array_path = CACHE / "records" / (key+".json"), CACHE / "records" / (key+".npz")
                record = load(record_path)
                for field, expected in {"dataset": dataset, "sample_id": source_id, "stage": "stress",
                                        "condition": condition, "original_file_sha256": row["file_sha256"],
                                        "provenance_sha256": provenance_hash, "artifact_sha256": sha(array_path)}.items():
                    require(record[field] == expected, f"Per-source {field} mismatch")
                transformed, expected_transform = reconstruct(original, rate, dataset, source_id, condition)
                check_fields(record["transform"], expected_transform, dataset+"/"+source_id+"/"+condition)
                audit = record["feature_audit"]
                require(audit["native_samples"] == len(transformed) and audit["native_rate"] == rate
                        and audit["duration_seconds"] == len(transformed) / rate,
                        "Feature input geometry does not match reconstructed waveform")
                egemaps = audit["families"]["egemaps"]
                require(egemaps["input_samples"] == len(transformed) and egemaps["input_rate"] == rate
                        and egemaps["padding_samples"] == 0, "eGeMAPS input geometry mismatch")
                with np.load(array_path, allow_pickle=False) as data:
                    vectors = {name: data[name] for name in data.files}
                require(set(vectors) == {f+"__"+p for f, p in KEYS}, "Unexpected per-source vector inventory")
                for feature, processor in KEYS:
                    name = feature+"__"+processor
                    value = vectors[name]
                    require(value.dtype == np.float32 and value.shape == (DIMENSIONS[feature],),
                            "Per-source vector dtype or shape mismatch")
                    require(not np.isinf(value).any() and (feature == "egemaps88" or np.isfinite(value).all()),
                            "Invalid cached feature values")
                    require(np.array_equal(value, arrays[(condition, name)][source_number], equal_nan=True),
                            "Dense vector differs from per-source cached vector")
                    counts["dense_rows_bound_to_records"] += 1
                require(np.flatnonzero(~np.isfinite(vectors["egemaps88__right_uniform"])).tolist()
                        == egemaps["missing_indices"], "eGeMAPS missing mask mismatch")
                check_boundary(record, vectors, len(transformed), rate, counts)
                counts["waveforms_byte_exact_reconstructed"] += 1
                transform_summary.append({"dataset": dataset, "sample_id": source_id, "condition": condition,
                                          "original_file_sha256": row["file_sha256"],
                                          "transformed_sha256": expected_transform["transformed_sha256"],
                                          "record_sha256": sha(record_path), "artifact_sha256": sha(array_path)})
            if (source_number + 1) % 100 == 0:
                print(json.dumps({"dataset": dataset, "sources_checked": source_number+1,
                                  "sources_total": len(rows)}), flush=True)
        if source_archive is not None:
            source_archive.close()
        source_summary[dataset] = {"sources": len(rows), "waveforms": len(rows)*6,
                                   "dense_artifacts": 54, "source_manifest_sha256": manifest_hash}
        del arrays
    require(counts["waveforms_byte_exact_reconstructed"] == 3810
            and counts["dense_rows_bound_to_records"] == 34290, "Final audited population incomplete")
    return {"schema_version": "affect-stress-wave-independent-audit-v3",
            "status": "passed", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter()-started, "counts": dict(counts),
            "sources": source_summary, "stress_index_sha256": sha(index_path),
            "transform_protocol_sha256": protocol_hash, "provenance_sha256": provenance_hash,
            "auditor_sha256": sha(Path(__file__)), "records": transform_summary,
            "limitations": ["No encoder inference is repeated by this audit; encoder feature values are bound by hashes and exact record-to-dense comparisons.",
                            "Centered short-input coverage and pooling are independently recalculated from stored sequence evidence; right-side sequence evidence is not present in these stress records.",
                            "Stress audio is a deterministic perturbation of existing held-out sources, not independently collected data."]}


if __name__ == "__main__":
    try:
        result = run()
    except Exception as error:
        failure = {"schema_version": "affect-stress-wave-independent-audit-v3", "status": "failed",
                   "error_type": type(error).__name__, "error": str(error),
                   "completed_at_utc": datetime.now(timezone.utc).isoformat()}
        OUT.write_text(json.dumps(failure, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        raise
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "counts": result["counts"], "report": str(OUT)}), flush=True)

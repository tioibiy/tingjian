"""Independent checks for V3 source-weighted training and identity-separated data.

This module does not fit models, mutate frozen V1/V2 artifacts, or infer labels.
Protocol-specific audit entry points are added only after the V3 protocol exists.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import argparse
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIMENSIONS = {"egemaps88": 88, "panns_mean": 2048, "beats_mean": 768}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_base_weights(source_ids):
    """One total unit of weight per original recording, irrespective of copies."""
    ids = list(source_ids)
    require(bool(ids), "Empty source list")
    require(all(isinstance(x, str) and x for x in ids), "Invalid source identifier")
    counts = Counter(ids)
    return np.array([1.0 / counts[x] for x in ids], dtype=np.float64)


def source_class_weights(source_ids, labels, class_order, balanced):
    ids, labels, classes = list(source_ids), list(labels), list(class_order)
    require(len(ids) == len(labels) and len(set(classes)) == len(classes) and classes,
            "Invalid labels or class order")
    labels_by_source = {}
    for source, label in zip(ids, labels):
        require(label in classes, "Unknown target label")
        require(source not in labels_by_source or labels_by_source[source] == label,
                "Augmented copies changed target label")
        labels_by_source[source] = label
    base = source_base_weights(ids)
    counts = Counter(labels_by_source.values())
    require(all(counts[c] > 0 for c in classes), "Training source class is missing")
    factors = {c: len(labels_by_source) / (len(classes) * counts[c]) if balanced else 1.0
               for c in classes}
    return base * np.array([factors[y] for y in labels], dtype=np.float64)


def independent_preprocessing(values, source_ids):
    """Compute impute-then-scale statistics with exact rational median weights.

    Rational 1/K weights distinguish true median ties from floating summation
    artifacts and make identical-copy splitting invariant by construction.
    """
    x = np.asarray(values, dtype=np.float64)
    ids = list(source_ids)
    require(x.ndim == 2 and len(x) == len(ids) and x.shape[1] > 0,
            "Invalid preprocessing matrix")
    require(not np.isinf(x).any(), "Infinite feature value")
    weights = source_base_weights(ids)
    counts = Counter(ids)
    exact = [Fraction(1, counts[source]) for source in ids]
    medians = []
    for col in x.T:
        masses = defaultdict(Fraction)
        for value, weight in zip(col, exact):
            if np.isfinite(value):
                masses[float(value)] += weight
        if not masses:
            medians.append(0.0)
            continue
        ordered = sorted(masses)
        total = sum(masses.values(), Fraction())
        cumulative = Fraction()
        for index, value in enumerate(ordered):
            cumulative += masses[value]
            if cumulative * 2 > total:
                medians.append(value)
                break
            if cumulative * 2 == total:
                require(index + 1 < len(ordered), "Invalid median boundary")
                medians.append((value + ordered[index + 1]) / 2)
                break
    median = np.asarray(medians, dtype=np.float64)
    filled = np.where(np.isnan(x), median[None, :], x)
    mass = float(len(counts))
    mean = np.array([math.fsum(float(w * v) for w, v in zip(weights, col)) / mass
                     for col in filled.T], dtype=np.float64)
    variance = np.array([math.fsum(float(w * (v - mu) ** 2) for w, v in zip(weights, col)) / mass
                         for col, mu in zip(filled.T, mean)], dtype=np.float64)
    scale = np.sqrt(variance)
    scale[scale < np.finfo(np.float64).eps] = 1.0
    return {"imputer_median": median, "scaler_mean": mean, "scaler_scale": scale,
            "source_base_weights": weights}


def verify_training_copies(rows, train_source_ids, source_labels, variants, clean_variant="clean"):
    """Validate actual fitted rows against original train membership and labels."""
    rows = list(rows)
    train_source_ids = list(train_source_ids)
    train = set(train_source_ids)
    require(len(train) == len(train_source_ids) and train, "Invalid train membership")
    variants = tuple(variants)
    require(variants and len(variants) == len(set(variants)) and clean_variant in variants,
            "Invalid declared training variants")
    expected = {(source, variant) for source in train for variant in variants}
    observed, masses = set(), defaultdict(float)
    for row in rows:
        source, variant = row["source_id"], row["variant"]
        key = source, variant
        require(key in expected and key not in observed, "Unexpected or duplicate fitted copy")
        require(row["label"] == source_labels[source], "Copy label differs from source")
        weight = float(row["base_weight"])
        require(np.isfinite(weight) and weight > 0, "Invalid fitted base weight")
        require(abs(weight - 1 / len(variants)) <= 1e-12, "Copy has unequal source weight")
        observed.add(key)
        masses[source] += weight
    require(observed == expected, "Missing fitted source or variant")
    require(all(abs(total - 1.0) <= 1e-12 for total in masses.values()),
            "Source weight is not conserved")
    return {"sources": len(train), "copies": len(rows), "total_base_weight": sum(masses.values())}


def verify_clean_selection_rows(rows, expected_source_ids, clean_variant="clean"):
    rows, expected = list(rows), list(expected_source_ids)
    observed = []
    for row in rows:
        require(row.get("variant") == clean_variant, "Selection or calibration used perturbed input")
        observed.append(row["source_id"])
    require(len(observed) == len(set(observed)) and set(observed) == set(expected)
            and len(expected) == len(set(expected)), "Selection membership differs from frozen clean set")


def verify_identity_partition(records, partitions, identity_fields=("animal_id", "session_id")):
    """Reject clip-level splits that overlap known animal or source-session IDs.

    Missing optional owner metadata is not invented; required identity fields
    must exist and be nonempty on every record.
    """
    records = list(records)
    by_id = {row["source_id"]: row for row in records}
    require(len(by_id) == len(records), "Duplicate external source identifier")
    all_ids = []
    assignments = {field: {} for field in identity_fields}
    for partition, source_ids in partitions.items():
        require(bool(source_ids), "Empty identity partition")
        for source in source_ids:
            require(source in by_id, "Unknown external source")
            all_ids.append(source)
            row = by_id[source]
            for field in identity_fields:
                value = row.get(field)
                require(isinstance(value, str) and bool(value.strip()), "Missing required external identity")
                prior = assignments[field].setdefault(value, partition)
                require(prior == partition, f"External {field} crosses partitions")
    require(len(all_ids) == len(set(all_ids)) and set(all_ids) == set(by_id),
            "External partition is not an exact disjoint cover")
    return {field: len(values) for field, values in assignments.items()}


def verify_target_mapping(records, mapping, target_kind, claimed_evaluation_kind):
    """Only explicit source-label mappings are permitted; sound type is not affect."""
    records = list(records)
    require(target_kind in {"vocalization_type", "recorded_context", "perceived_affect"},
            "Unknown external target kind")
    require(claimed_evaluation_kind == target_kind, "External target claim changes source semantics")
    require(mapping and all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()),
            "Invalid target mapping")
    for row in records:
        raw = row["raw_label"]
        normalized = raw.strip()
        require(normalized in mapping, "External raw label absent from frozen mapping")
        require(row["target_label"] == mapping[normalized], "External target differs from frozen mapping")
    return {"target_kind": target_kind, "records_checked": len(records)}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def pcm_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f4").tobytes()).hexdigest()


def independent_perturb(waveform, rate, dataset, source_id, condition, phase):
    """Reconstruct the frozen V3 transformations without production helpers."""
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    require(x.ndim == 1 and len(x) > 1 and np.isfinite(x).all(), "Invalid source PCM")
    original = x.copy()
    key = "|".join([f"affect-v3-{phase}-20261016", dataset, source_id, condition])
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], byteorder="little")
    rng = np.random.Generator(np.random.PCG64(seed))
    gain_db, target_snr, requested_snr, before, after = None, None, None, 0, 0
    if condition in {"gain", "gain_low", "gain_high", "composite"}:
        gain_db = float(rng.uniform(-9, 6)) if phase == "train" else 20 * math.log10(1.6 if condition == "gain_high" else .35)
        x = (x * np.float32(10 ** (gain_db / 20))).astype(np.float32)
    reference_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    noise_rms, measured_snr = 0.0, None
    if condition in {"noise", "noise20", "noise30", "composite"}:
        requested_snr = float(rng.uniform(20, 35)) if phase == "train" else (30.0 if condition == "noise30" else 20.0)
        target_snr = requested_snr if reference_rms > 0 else None
        noise = rng.standard_normal(len(x))
        # The protocol specifies float64 noise, then a single float32 rounding.
        # Multiplication by 10**(-SNR/20) matches its declared arithmetic exactly.
        noise_rms = reference_rms * 10 ** (-requested_snr / 20)
        noise *= noise_rms / np.sqrt(np.mean(noise ** 2))
        previous = x.astype(np.float64)
        x = (previous + noise).astype(np.float32)
        if reference_rms > 0:
            measured_snr = float(20 * np.log10(reference_rms / np.sqrt(np.mean((x.astype(np.float64) - previous) ** 2))))
    if condition in {"silence", "composite"}:
        ends = [float(rng.uniform(.05, .25)), float(rng.uniform(.05, .25))] if phase == "train" else [.15, .30]
        before, after = [round(value * rate) for value in ends]
    result = np.concatenate((np.zeros(before, dtype=np.float32), x, np.zeros(after, dtype=np.float32)))
    expected = {"phase": phase, "condition": condition, "seed": seed, "original_samples": len(original),
                "transformed_samples": len(result), "sample_rate": rate, "gain_db": gain_db,
                "snr_db": target_snr, "requested_snr_db": requested_snr, "measured_snr_db": measured_snr,
                "zero_signal_snr_undefined": reference_rms == 0 and requested_snr is not None,
                "noise_reference_rms": reference_rms, "noise_added_rms": noise_rms,
                "silence_before_samples": before, "silence_after_samples": after,
                "clipping_applied": False, "peak": float(np.abs(result).max()),
                "original_sha256": pcm_hash(original), "transformed_sha256": pcm_hash(result)}
    return result, expected


def independent_pool(sequence, coverage):
    x, weights = np.asarray(sequence, dtype=np.float32), np.asarray(coverage, dtype=np.float64)
    require(x.ndim == 2 and weights.shape == (len(x),) and np.isfinite(x).all()
            and np.isfinite(weights).all() and np.all((weights >= 0) & (weights <= 1))
            and weights.sum() > 0, "Invalid temporal pooling evidence")
    chosen = weights > 0
    if chosen.sum() == 1:
        return x[chosen][0].copy()
    return np.average(x.astype(np.float64), weights=weights, axis=0).astype(np.float32)


def independent_coverage(count, step_samples, support_samples, left, length):
    return np.array([max(0, min(i * step_samples + support_samples, left + length)
                            - max(i * step_samples, left)) / support_samples for i in range(count)], dtype=np.float32)


def source_rows(dataset, root=ROOT):
    cfg = read_json(root / "configs/affect_features_v2.json")["datasets"][dataset]
    require(file_hash(root / cfg["manifest"]) == cfg["manifest_sha256"], "Source manifest changed")
    rows = read_jsonl(root / cfg["manifest"])
    if dataset == "cat":
        included = read_json(root / cfg["protocol"])["included_filenames"]
        index = {row["filename"]: row for row in rows}
        rows = [{**index[source], "sample_id": source} for source in included]
    else:
        rows = [{**row, "sample_id": row["audio_id"]} for row in rows]
    rows.sort(key=lambda row: row["sample_id"])
    require(len(rows) == cfg["expected_samples"] and len({row["sample_id"] for row in rows}) == len(rows), "Unexpected source set")
    return rows, cfg


def load_source_audio(row, dataset, cfg, archive, root=ROOT):
    import soundfile as sf
    if dataset == "cat":
        raw = archive.read(row["archive_member"])
    else:
        path = Path(row["local_path"])
        if not path.is_absolute():
            path = root / path
        if not path.resolve().is_relative_to(root.resolve()):
            path = root / "data/emotionalcanines_research" / row["member"]
        raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row["file_sha256"], "Source audio bytes changed")
    x, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    require(x.shape == (row["frames"], row["channels"]) and rate == row["sample_rate"], "Source audio header changed")
    return np.mean(x, axis=1).astype(np.float32), rate


def verify_matrix(specs):
    expected = {}
    for feature in FEATURE_DIMENSIONS:
        for augmentation in ["clean", "gain", "noise", "silence", "combined"]:
            conditions = ["clean"] if augmentation == "clean" else (["clean", "gain", "noise", "silence"] if augmentation == "combined" else ["clean", augmentation])
            expected[feature + "__" + augmentation] = (feature, augmentation, "right_uniform", conditions, "clean", "augmentation")
    for feature in ["panns_mean", "beats_mean"]:
        for processor in ["center_uniform", "right_coverage", "center_coverage"]:
            expected[feature + "__" + processor] = (feature, "clean", processor, [processor], processor, "boundary")
    require(len(specs) == 21 and {s["model_id"] for s in specs} == set(expected), "The frozen 21-group matrix changed")
    for spec in specs:
        actual = tuple(spec[key] for key in ["feature", "augmentation", "processor", "training_conditions", "clean_condition", "stage"])
        require(actual == expected[spec["model_id"]], "Matrix confounds augmentation and boundary factors")
    return {"status": "passed", "groups": 21, "augmentation_groups": 15, "additional_clean_boundary_groups": 6}


def verify_main_features(feature_root, root=ROOT):
    folder = Path(feature_root)
    index = read_json(folder / "main_index.json")
    require(len(index["artifacts"]) == 36, "Main index must have exactly 36 entries")
    provenance = read_json(folder / "provenance.json")
    provenance_hash = file_hash(folder / "provenance.json")
    protocol_hash = file_hash(root / "configs/affect_augmentation_features_v3.json")
    require(index["stage"] == "main" and index["provenance_sha256"] == provenance_hash
            and index["transform_protocol_sha256"] == protocol_hash, "Main index provenance changed")
    require(provenance["transform_protocol_sha256"] == protocol_hash, "Transform protocol changed")
    for path, expected_hash in provenance["code_sha256"].items():
        require(file_hash(root / path) == expected_hash, "Feature code differs from frozen provenance")
    all_arrays, artifact_paths = {}, set()
    for entry in index["artifacts"]:
        path, meta_path = folder / entry["relative_path"], folder / entry["metadata_path"]
        require(path.resolve().is_relative_to(folder.resolve()) and meta_path.resolve().is_relative_to(folder.resolve()), "Outside cache path")
        require(entry["relative_path"] not in artifact_paths, "Duplicate cache artifact")
        artifact_paths.add(entry["relative_path"])
        require(file_hash(path) == entry["artifact_sha256"] and file_hash(meta_path) == entry["metadata_sha256"], "Dense cache hash differs")
        meta = read_json(meta_path)
        require(meta["artifact_sha256"] == entry["artifact_sha256"] and meta["provenance_sha256"] == provenance_hash, "Dense metadata provenance differs")
        with np.load(path, allow_pickle=False) as z:
            require(set(z.files) == {"sample_ids", "values"}, "Unexpected dense cache keys")
            ids, values = z["sample_ids"].tolist(), z["values"]
        require(values.shape == (len(ids), FEATURE_DIMENSIONS[meta["feature"]]) and len(ids) == len(set(ids)), "Invalid dense cache geometry")
        require(not np.isinf(values).any() and (meta["feature"] == "egemaps88" or np.isfinite(values).all()), "Nonfinite learned feature")
        require(meta["rows"] == len(ids) and meta["columns"] == values.shape[1], "Metadata shape differs")
        all_arrays[(meta["dataset"], meta["feature"], meta["condition"])] = (ids, values)
    require(len(all_arrays) == 36, "Main cache matrix must contain exactly 36 artifacts")
    totals, max_pool_error, max_coverage_error, waveform_count, center_counts = [], 0., 0., 0, Counter()
    for dataset in ["cat", "dog"]:
        rows, cfg = source_rows(dataset, root)
        ids = [row["sample_id"] for row in rows]
        augmented_ids = [row["sample_id"] for row in rows if dataset == "cat" or row["split"] == "train"]
        v2 = {}
        for feature in [*FEATURE_DIMENSIONS, "panns_sequence", "beats_sequence"]:
            old = root / "data/affect_features_v2" / dataset / feature
            require(file_hash(old / "artifact.npz") == read_json(old / "metadata.json")["artifact_sha256"], "Frozen V2 cache changed")
            with np.load(old / "artifact.npz", allow_pickle=False) as z:
                v2[feature] = {name: z[name] for name in z.files}
            require(v2[feature]["sample_ids"].tolist() == ids, "V2 source order differs")
        for feature in FEATURE_DIMENSIONS:
            require(all_arrays[(dataset, feature, "clean")][0] == ids, "Clean membership differs")
            require(np.array_equal(all_arrays[(dataset, feature, "clean")][1], v2[feature]["values"], equal_nan=True), "Clean features are not bitwise V2 copies")
            for condition in ["gain", "noise", "silence"]:
                require(all_arrays[(dataset, feature, condition)][0] == augmented_ids, "Augmentation includes validation/test sources or misses training sources")
            if feature != "egemaps88":
                for condition in ["center_uniform", "right_coverage", "center_coverage"]:
                    require(all_arrays[(dataset, feature, condition)][0] == ids, "Boundary cache membership differs")
        augmented_positions = {source: i for i, source in enumerate(augmented_ids)}
        archive = zipfile.ZipFile(root / cfg["archive"]) if dataset == "cat" else None
        try:
            for i, row in enumerate(rows):
                source = row["sample_id"]
                wave, rate = load_source_audio(row, dataset, cfg, archive, root)
                boundary = read_json(folder / "boundary_audit" / dataset / (source + ".json"))
                evidence = {}
                if "evidence" in boundary:
                    evidence_path = folder / boundary["evidence"]["relative_path"]
                    require(file_hash(evidence_path) == boundary["evidence"]["sha256"], "Centered evidence hash changed")
                    with np.load(evidence_path, allow_pickle=False) as z:
                        evidence = {name: z[name] for name in z.files}
                for family, threshold in [("panns", .32), ("beats", .175)]:
                    feature = family + "_mean"
                    seqdata = v2[family + "_sequence"]
                    begin, end = seqdata["offsets"][i:i+2]
                    right_sequence, right_cov = seqdata["values"][begin:end], seqdata["coverage_fraction"][begin:end]
                    expected = {"right_coverage": independent_pool(right_sequence, right_cov)}
                    if len(wave) / rate < threshold:
                        center_counts[dataset + ":" + family] += 1
                        seq, coverage = evidence[family + "_sequence"], evidence[family + "_coverage"]
                        if family == "panns":
                            support = math.ceil(.32 * rate)
                            padding = max(0, support - len(wave))
                            expected_cov = independent_coverage(len(seq), support, support, padding // 2, len(wave))
                            require(boundary[family]["center_left_samples"] == padding // 2 and boundary[family]["center_right_samples"] == padding - padding // 2, "PANNs center padding differs")
                        else:
                            length = math.ceil(len(wave) * 16000 / rate)
                            patches = max(1, math.ceil(length / 2560))
                            required = (patches * 16 - 1) * 160 + 400
                            padding = required - length
                            expected_cov = independent_coverage(patches, 2560, 2800, padding // 2, length)
                            require(len(seq) == patches and boundary[family]["center_left_samples_16k"] == padding // 2
                                    and boundary[family]["center_right_samples_16k"] == padding - padding // 2, "BEATs center geometry differs")
                        cov_error = float(np.max(np.abs(coverage - expected_cov)))
                        max_coverage_error = max(max_coverage_error, cov_error)
                        require(cov_error <= 1e-7, "Centered coverage differs from independent integer intersections")
                        expected["center_uniform"] = np.mean(seq[coverage > 0], axis=0)
                        expected["center_coverage"] = independent_pool(seq, coverage)
                    else:
                        require(boundary[family].get("center_applied") is False, "Long original waveform was centered")
                        expected["center_uniform"] = v2[feature]["values"][i]
                        expected["center_coverage"] = expected["right_coverage"]
                    for condition, vector in expected.items():
                        actual = all_arrays[(dataset, feature, condition)][1][i]
                        error = float(np.max(np.abs(actual - vector)))
                        max_pool_error = max(max_pool_error, error)
                        require(np.allclose(actual, vector, atol=1e-6, rtol=1e-6), "Boundary pooling differs from saved sequence")
                    if len(wave)/rate >= threshold:
                        require(np.array_equal(all_arrays[(dataset, feature, "center_uniform")][1][i], v2[feature]["values"][i]), "Long-input center negative control changed values")
                if source not in augmented_positions:
                    continue
                for condition in ["gain", "noise", "silence"]:
                    key = hashlib.sha256(f"main|{dataset}|{source}|{condition}".encode()).hexdigest()
                    record = read_json(folder / "records" / (key + ".json"))
                    require(record["dataset"] == dataset and record["sample_id"] == source and record["stage"] == "main"
                            and record["condition"] == condition and record["original_file_sha256"] == row["file_sha256"]
                            and record["provenance_sha256"] == provenance_hash, "Per-source feature binding differs")
                    transformed, transform = independent_perturb(wave, rate, dataset, source, condition, "train")
                    require(all(record["transform"].get(key) == value for key, value in transform.items()), "Independent waveform reconstruction or audit differs")
                    require(record["feature_audit"]["native_samples"] == len(transformed)
                            and record["feature_audit"]["native_rate"] == rate, "Extractor did not receive the transformed waveform geometry")
                    artifact = folder / "records" / (key + ".npz")
                    require(file_hash(artifact) == record["artifact_sha256"], "Per-source feature artifact changed")
                    with np.load(artifact, allow_pickle=False) as z:
                        for feature in FEATURE_DIMENSIONS:
                            actual = all_arrays[(dataset, feature, condition)][1][augmented_positions[source]]
                            require(np.array_equal(actual, z[feature + "__right_uniform"], equal_nan=True), "Dense cache differs from per-source feature record")
                    waveform_count += 1
        finally:
            if archive is not None:
                archive.close()
        totals.append({"dataset": dataset, "sources": len(ids), "augmented_sources": len(augmented_ids), "clean_features_bitwise_equal_v2": True})
    require(waveform_count == 4305, "Missing transformed training source")
    return {"status": "passed", "artifacts": 36, "datasets": totals, "independently_rebuilt_waveforms": waveform_count,
            "centered_original_sources": dict(center_counts), "maximum_pooling_error": max_pool_error,
            "maximum_coverage_error": max_coverage_error, "main_index_sha256": file_hash(folder / "main_index.json"),
            "scope": "All original bytes, training waveform reconstruction, cache membership/hash/provenance, clean V2 equality and saved-sequence boundary pooling. No second complete learned-encoder inference."}


def legacy_oracle():
    path = ROOT / "tools/audit_affect_benchmark_v2.py"
    spec = importlib.util.spec_from_file_location("independent_v2_for_v3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def uniform_copy_preprocessing(values, source_ids):
    """Fast equivalent oracle for this fixed design's equal K in every source.

    Its validity is checked rather than assumed. Unequal copies must use the
    rational-weight implementation above. Sorting and compensated sums are
    independent of the training implementation's weighted unique/bincount.
    """
    x = np.asarray(values, dtype=np.float64)
    counts = Counter(source_ids)
    require(x.ndim == 2 and len(x) == len(source_ids) and len(set(counts.values())) == 1,
            "Uniform-copy shortcut requires equal original-source copy counts")
    require(not np.isinf(x).any(), "Infinite fitted feature")
    medians = []
    for col in x.T:
        ordered = np.sort(col[np.isfinite(col)])
        n = len(ordered)
        medians.append(0. if not n else float(ordered[n // 2]) if n % 2
                       else float(ordered[n // 2 - 1] / 2 + ordered[n // 2] / 2))
    median = np.asarray(medians)
    filled = np.where(np.isnan(x), median, x)
    mean = np.array([math.fsum(col) / len(col) for col in filled.T])
    scale = np.sqrt(np.array([math.fsum((col - mu) ** 2) / len(col)
                              for col, mu in zip(filled.T, mean)]))
    scale[scale < np.finfo(float).eps] = 1.
    return {"median": median, "mean": mean, "scale": scale,
            "all_missing_columns": np.flatnonzero(np.isnan(x).all(axis=0))}


def verify_calibration(logits, labels, weights, calibration, oracle=None):
    oracle = oracle or legacy_oracle()
    candidates = calibration["candidates"]
    names = ["identity", "lower_endpoint", "upper_endpoint", "bounded_optimizer"]
    require([row["name"] for row in candidates] == names, "Temperature candidate inventory changed")
    require([row["temperature"] for row in candidates[:3]] == [1., .1, 10.],
            "Temperature exact endpoints were omitted")
    losses = []
    for row in candidates:
        temperature = row["temperature"]
        require(.1 <= temperature <= 10, "Temperature outside frozen bounds")
        p = oracle._softmax(logits, temperature)
        loss = float(np.average(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-15, 1)), weights=weights))
        require(abs(loss - row["log_loss"]) <= 1e-10, "Temperature candidate NLL differs")
        losses.append(loss)
    # Reuse the saved full-precision objective for its exact tie decision;
    # recomputed losses above independently check those values to 1e-10.
    choice = min(range(4), key=lambda i: (candidates[i]["log_loss"], i))
    require(calibration["selected_candidate"] == names[choice]
            and calibration["temperature"] == candidates[choice]["temperature"],
            "Temperature choice does not minimize its recorded objective")
    require(abs(calibration["before_log_loss"] - losses[0]) <= 1e-10
            and abs(calibration["after_log_loss"] - losses[choice]) <= 1e-10
            and losses[choice] <= losses[0] + 1e-10, "Calibration worsened clean NLL")
    require(calibration["selection_clips"] == len(labels)
            and calibration["scope"] == "clean selection logits only", "Calibration population changed")
    grid_losses = [float(np.average(-np.log(np.clip(oracle._softmax(logits, t)[np.arange(len(labels)), labels], 1e-15, 1)), weights=weights))
                   for t in np.geomspace(.1, 10, 101)]
    require(losses[choice] <= min(grid_losses) + 1e-8, "Calibrated temperature misses independent bounded grid")
    return oracle._softmax(logits, calibration["temperature"])


class AuditFeatureStore:
    def __init__(self, protocol, root=ROOT, extra_entries=()):
        self.root = Path(root) / protocol["cache_root"]
        self.entries = {row["relative_path"]: row for row in [*protocol["main_cache_snapshot"], *extra_entries]}
        self.cache = {}

    def get(self, dataset, feature, condition, ids, processor=None):
        name = f"{dataset}/{feature}/{condition}.npz" if processor is None else f"stress/{dataset}/{feature}/{processor}/{condition}.npz"
        if name not in self.cache:
            entry = self.entries[name]
            path = self.root / name
            require(path.resolve().is_relative_to(self.root.resolve()), "Feature path escapes cache")
            require(file_hash(path) == entry["artifact_sha256"]
                    and file_hash(self.root / entry["metadata_path"]) == entry["metadata_sha256"], "Frozen feature changed")
            with np.load(path, allow_pickle=False) as z:
                sources, values = z["sample_ids"].tolist(), z["values"].copy()
            require(len(sources) == len(set(sources)), "Duplicate dense feature source")
            self.cache[name] = {source: i for i, source in enumerate(sources)}, values
        lookup, values = self.cache[name]
        return values[[lookup[source] for source in ids]]


def verify_fit_record(record, ids, conditions, group_by_id, all_ids, *, validation=None, clean_condition=None):
    expanded = list(ids) * len(conditions)
    variants = [condition for condition in conditions for _ in ids]
    require(len(set(ids)) == len(ids) and set(ids) <= set(all_ids), "Invalid original training set")
    require(not ({group_by_id[s] for s in ids} & {group_by_id[s] for s in set(all_ids) - set(ids)}),
            "Original identity group crosses training boundary")
    require(record["train_ids_sha256"] == canonical_hash(ids)
            and record["expanded_source_condition_sha256"] == canonical_hash(list(zip(expanded, variants))),
            "Fitted source/condition membership differs")
    require(record["training_rows"] == len(expanded) and record["original_recordings"] == len(ids)
            and record["training_conditions"] == conditions, "Training copy count differs")
    require(abs(record["base_weight_sum"] - len(ids)) <= 1e-9
            and abs(record["loss_weight_sum"] - len(ids)) <= 1e-9, "Fitted original source mass changed")
    if validation is not None:
        require(record["validation_ids_sha256"] == canonical_hash(validation)
                and record["validation_condition"] == clean_condition, "Candidate selection includes wrong or perturbed sources")


def verify_training(run_path, root=ROOT, require_complete=False):
    run_path = Path(run_path)
    protocol = read_json(run_path / "protocol.json")
    protocol_hash = file_hash(run_path / "protocol.json")
    verify_matrix(protocol["model_specs"])
    oracle, store = legacy_oracle(), AuditFeatureStore(protocol, root)
    metric_error = preprocessing_error = validation_replay_error = 0.
    checked, missing, preprocess_cache = [], [], {}
    fits_checked, candidate_count, calibration_choices = 0, 0, Counter()
    for spec in protocol["model_specs"]:
        for task in protocol["tasks"]:
            labels_by_id = dict(zip(task["ids"], task["labels"]))
            group_by_id = dict(zip(task["ids"], task["groups"]))
            for fold in task["folds"]:
                directory = run_path / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold['outer_fold']}"
                if not (directory / "completed.json").is_file():
                    missing.append(str(directory.relative_to(run_path)))
                    continue
                contract = {"protocol_sha256": protocol_hash, "main_cache_snapshot_sha256": protocol["main_cache_snapshot_sha256"],
                            "task": task["task"], "model_id": spec["model_id"], "fold": fold["outer_fold"]}
                completed = read_json(directory / "completed.json")
                require(completed["contract"] == contract, "Completed training contract differs")
                actual_files = {str(p.relative_to(directory)).replace("\\", "/") for p in directory.rglob("*") if p.is_file() and p.name != "completed.json"}
                require(actual_files == set(completed["artifact_hashes"]), "Completed artifact inventory differs")
                for name, digest in completed["artifact_hashes"].items():
                    require(file_hash(directory / name) == digest, "Completed artifact hash differs")
                selection = read_json(directory / "selection.json")
                selection_ids = fold["train_filenames"] if task["dataset"] == "cat" else fold["validation_filenames"]
                require(selection["train_ids"] == fold["train_filenames"] and selection["selection_ids"] == selection_ids
                        and selection["test_ids"] == fold["test_filenames"], "Selection membership differs from frozen protocol")
                require(all(selection[k] == v for k, v in {**contract, **spec}.items())
                        and selection["test_logits_computed"] is False and selection["seed"] == protocol["seed"]
                        and selection["class_order"] == task["class_order"], "Selection identity or test gate differs")
                labels = np.array([labels_by_id[source] for source in selection_ids], dtype=int)
                counts = Counter(group_by_id[source] for source in selection_ids)
                weights = np.array([1 / counts[group_by_id[s]] for s in selection_ids]) if task["dataset"] == "cat" else None
                require(len(selection["candidates"]) == len(protocol["grid"]) == 6, "Candidate grid count differs")
                candidate_metrics, candidate_logits = [], []
                for index, candidate in enumerate(selection["candidates"]):
                    require(candidate["candidate_index"] == index and candidate["parameters"] == protocol["grid"][index], "Candidate grid differs")
                    cache_path = run_path / candidate["cache"]
                    require(file_hash(cache_path) == candidate["logits_sha256"], "Candidate logits changed")
                    metadata = read_json(cache_path.with_suffix(".json"))
                    expected = {**contract, "parameters": candidate["parameters"], "seed": protocol["seed"],
                                "selection_ids_sha256": canonical_hash(selection_ids), "selection_condition": spec["clean_condition"]}
                    require(metadata["contract"] == expected and metadata["logits_sha256"] == candidate["logits_sha256"], "Candidate source contract differs")
                    with np.load(cache_path, allow_pickle=False) as z:
                        require(set(z.files) == {"source_ids", "labels", "logits"}
                                and z["source_ids"].tolist() == selection_ids and np.array_equal(z["labels"], labels), "Candidate source/label rows differ")
                        logits = z["logits"].copy()
                    require(logits.shape == (len(labels), 3) and np.isfinite(logits).all(), "Invalid candidate logits")
                    score = oracle.independent_metrics(labels, oracle._softmax(logits), weights)
                    metric_error = max(metric_error, oracle._metric_error(candidate["selection_metrics"], score))
                    splits = fold["inner_splits"] if task["dataset"] == "cat" else [{"train_filenames": fold["train_filenames"], "test_filenames": selection_ids}]
                    require(len(splits) == len(metadata["fits"]), "Candidate fitting fold count differs")
                    for inner, (fit, split) in enumerate(zip(metadata["fits"], splits)):
                        verify_fit_record(fit, split["train_filenames"], spec["training_conditions"], group_by_id, task["ids"],
                                          validation=split["test_filenames"], clean_condition=spec["clean_condition"])
                        if task["dataset"] == "cat":
                            require(fit["inner_fold"] == inner, "Inner fold order differs")
                        fits_checked += 1
                    candidate_metrics.append(score)
                    candidate_logits.append(logits)
                    candidate_count += 1
                selected_index = min(range(6), key=lambda i: (-round(candidate_metrics[i]["macro_f1"], 12), round(candidate_metrics[i]["log_loss"], 12), i))
                require(selection["selected_candidate_index"] == selected_index and selection["selected_parameters"] == protocol["grid"][selected_index], "Selected LR candidate violates frozen rule")
                selected_logits = candidate_logits[selected_index]
                probabilities = verify_calibration(selected_logits, labels, weights, selection["calibration"], oracle)
                calibration_choices[selection["calibration"]["selected_candidate"]] += 1
                metric_error = max(metric_error, oracle._metric_error(selection["primary_selection_metrics"], oracle.independent_metrics(labels, probabilities, weights)))
                with np.load(directory / "selection_predictions.npz", allow_pickle=False) as z:
                    require(z["source_ids"].tolist() == selection_ids and np.array_equal(z["labels"], labels)
                            and np.array_equal(z["logits"], selected_logits) and np.allclose(z["probabilities"], probabilities, atol=1e-12, rtol=0), "Saved selection predictions differ")
                trained = read_json(directory / "trained_selection.json")
                require({k: v for k, v in trained.items() if k != "model_records"} == selection and len(trained["model_records"]) == 1, "Training changed earlier selection")
                record = trained["model_records"][0]
                model_metadata = run_path / record["metadata_path"]
                require(file_hash(model_metadata) == record["metadata_sha256"], "Model metadata changed")
                model = read_json(model_metadata)
                require(all(model[k] == v for k, v in {**contract, **spec}.items()) and model["head"] == "linear"
                        and model["train_ids"] == fold["train_filenames"] and model["selection_ids"] == selection_ids
                        and model["test_ids"] == fold["test_filenames"] and model["seed"] == protocol["seed"] == record["seed"]
                        and model["parameters"] == selection["selected_parameters"]
                        and model["temperature"] == selection["calibration"]["temperature"]
                        and model["selection_sha256"] == file_hash(directory / "selection.json"), "Model selection or source binding differs")
                train_ids = fold["train_filenames"]
                verify_fit_record(model["training_input_contract"], train_ids, spec["training_conditions"], group_by_id, task["ids"])
                fits_checked += 1
                sources = train_ids * len(spec["training_conditions"])
                training_labels = [labels_by_id[source] for source in sources]
                base = source_base_weights(sources)
                loss = source_class_weights(sources, training_labels, [0, 1, 2], model["parameters"]["class_weight"] == "balanced")
                weighting = model["source_weighting"]
                original_counts = np.bincount([labels_by_id[source] for source in train_ids], minlength=3)
                factors = len(train_ids) / (3 * original_counts) if model["parameters"]["class_weight"] == "balanced" else np.ones(3)
                require(weighting["original_recordings"] == len(train_ids) and weighting["training_rows"] == len(sources)
                        and weighting["original_class_counts"] == original_counts.tolist()
                        and weighting["class_loss_factors"] == factors.tolist()
                        and weighting["copies_per_source"] == dict(Counter(sources))
                        and weighting["preprocessor_class_weighted"] is False
                        and weighting["source_label_pairs_sha256"] == canonical_hash(sorted((s, labels_by_id[s]) for s in train_ids))
                        and weighting["base_weights_sha256"] == hashlib.sha256(base.astype("<f8").tobytes()).hexdigest()
                        and weighting["loss_weights_sha256"] == hashlib.sha256(loss.astype("<f8").tobytes()).hexdigest(), "Source or class loss weighting differs")
                key = task["dataset"], spec["feature"], tuple(spec["training_conditions"]), canonical_hash(train_ids)
                if key not in preprocess_cache:
                    values = np.concatenate([store.get(task["dataset"], spec["feature"], cond, train_ids) for cond in spec["training_conditions"]])
                    preprocess_cache[key] = uniform_copy_preprocessing(values, sources)
                expected_preprocess = preprocess_cache[key]
                path = model_metadata.parent / model["model_file"]
                require(file_hash(path) == model["model_sha256"] == record["model_sha256"], "Model numeric artifact changed")
                with np.load(path, allow_pickle=False) as z:
                    require(set(z.files) == {"preprocessor__" + n for n in expected_preprocess} | {"coefficients", "intercept"}, "Unexpected numeric model arrays")
                    for name, expected in expected_preprocess.items():
                        actual = z["preprocessor__" + name]
                        require(actual.shape == expected.shape, "Fitted preprocessing shape differs")
                        error = float(np.max(np.abs(actual - expected))) if len(expected) else 0.
                        preprocessing_error = max(preprocessing_error, error)
                        require(np.allclose(actual, expected, atol=1e-10, rtol=1e-12), "Preprocessing differs from independent current-train statistics")
                    require(z["coefficients"].shape == (3, FEATURE_DIMENSIONS[spec["feature"]])
                            and z["intercept"].shape == (3,) and np.isfinite(z["coefficients"]).all() and np.isfinite(z["intercept"]).all(), "Invalid LR numeric export")
                if task["dataset"] == "dog":
                    values = store.get(task["dataset"], spec["feature"], spec["clean_condition"], selection_ids)
                    replay, _ = oracle._replay_numeric_model(model_metadata, values)
                    error = float(np.max(np.abs(replay - probabilities)))
                    validation_replay_error = max(validation_replay_error, error)
                    require(error <= 1e-10 and np.array_equal(replay.argmax(1), probabilities.argmax(1)), "Final LR differs from selected validation predictions")
                checked.append({"task": task["task"], "model_id": spec["model_id"], "fold": fold["outer_fold"], "selected_candidate": selected_index,
                                "calibration_choice": selection["calibration"]["selected_candidate"], "temperature": selection["calibration"]["temperature"]})
    if require_complete:
        require(not missing and len(checked) == 189 and fits_checked == 2583 and candidate_count == 1134, "Full 189-model/2583-fit inventory is required")
    return {"status": "passed" if not missing else "partial_completed_artifacts_passed", "models_checked": len(checked),
            "candidate_scores_checked": candidate_count, "fitting_source_records_checked": fits_checked,
            "maximum_metric_error": metric_error, "maximum_preprocessing_absolute_error": preprocessing_error,
            "maximum_dog_validation_numeric_replay_error": validation_replay_error, "calibration_choices": dict(calibration_choices),
            "missing_models": missing, "checked": checked,
            "scope": "All candidate metrics, clean selection sources, fit memberships/masses, final class weights and current-train preprocessing, calibration grid/endpoints, model hashes and Dog validation numeric replay. No held-out prediction computed."}


def verify_global_selection(run_path):
    run_path = Path(run_path)
    protocol, frozen = read_json(run_path / "protocol.json"), read_json(run_path / "selection_freeze.json")
    require(frozen["protocol_sha256"] == file_hash(run_path / "protocol.json")
            and frozen["main_cache_snapshot_sha256"] == protocol["main_cache_snapshot_sha256"]
            and frozen["all_model_groups"] == 21 and frozen["all_task_fold_models"] == 189
            and frozen["test_evaluated_by_v3_before_this_freeze"] is False and frozen["stress_used_for_selection"] is False,
            "Global selection contract differs")
    records = {(row["task"], row["fold"], row["model_id"]): row for row in frozen["records"]}
    require(len(records) == len(frozen["records"]) == 189, "Global record inventory differs")
    selected = []
    for task in protocol["tasks"]:
        for fold in task["folds"]:
            choices = []
            for order, spec in enumerate(protocol["model_specs"]):
                row = records[(task["task"], fold["outer_fold"], spec["model_id"])]
                path = run_path / row["trained_selection"]
                require(file_hash(path) == row["trained_selection_sha256"] and file_hash(path.parent / "completed.json") == row["completed_sha256"], "Global selected artifact changed")
                score = read_json(path)["primary_selection_metrics"]
                choices.append(((-round(score["macro_f1"], 12), round(score["log_loss"], 12), order), spec["model_id"], score))
            _, model_id, score = min(choices)
            require(frozen["selected_primary"][task["task"]][str(fold["outer_fold"])] == {"model_id": model_id, "selection_metrics": score}, "Global family choice violates selection rule")
            selected.append({"task": task["task"], "fold": fold["outer_fold"], "model_id": model_id})
    return {"status": "passed", "selection_freeze_sha256": file_hash(run_path / "selection_freeze.json"), "groups": 21, "models": 189, "selected": selected}


def verify_predictions(run_path, *, stress=False, root=ROOT):
    """Replay every exported LR from numeric arrays, without its model loader."""
    from threadpoolctl import threadpool_limits
    run_path, root = Path(run_path), Path(root)
    global_check = verify_global_selection(run_path)
    protocol = read_json(run_path / "protocol.json")
    protocol_hash = file_hash(run_path / "protocol.json")
    freeze_hash = global_check["selection_freeze_sha256"]
    for name, digest in protocol["source_fingerprints"].items():
        require(file_hash(root / name) == digest, "Frozen source changed before prediction audit")
    require(canonical_hash({k: v for k, v in protocol.items() if k != "protocol_content_sha256"})
            == protocol["protocol_content_sha256"], "Protocol content changed")
    stage_root = run_path / "stress" if stress else run_path
    report = read_json(stage_root / "report.json")
    require(report["status"] == "complete" and report["protocol_sha256"] == protocol_hash
            and report["selection_freeze_sha256"] == freeze_hash, "Prediction report is incomplete or unbound")
    extra, stress_hash = [], None
    if stress:
        stress_freeze = read_json(run_path / "stress_cache_freeze.json")
        stress_hash = file_hash(run_path / "stress_cache_freeze.json")
        require(stress_freeze["protocol_sha256"] == protocol_hash and stress_freeze["selection_freeze_sha256"] == freeze_hash
                and stress_freeze["main_report_sha256"] == file_hash(run_path / "report.json")
                and stress_freeze["stress_index_sha256"] == file_hash(root / protocol["cache_root"] / "stress_index.json")
                and stress_freeze["artifacts_sha256"] == canonical_hash(stress_freeze["artifacts"])
                and stress_freeze["stress_used_for_selection"] is False
                and report["stress_cache_freeze_sha256"] == stress_hash, "Stress feature freeze differs")
        extra = stress_freeze["artifacts"]
        require(len(extra) == 108, "Stress cache inventory differs")
    store, oracle = AuditFeatureStore(protocol, root, extra), legacy_oracle()
    source_meta = {dataset: {row["sample_id"]: row for row in source_rows(dataset, root)[0]} for dataset in ["cat", "dog"]}
    replay_features, replay_manifest = {}, None
    if not stress:
        replay_manifest = read_json(root / "reports/affect_v3_clean_feature_replay.json")
        require(replay_manifest["status"] == "passed" and replay_manifest["sources"] == 635
                and len(replay_manifest["artifacts"]) == 18, "Clean re-extraction record is incomplete")
        for entry in replay_manifest["artifacts"]:
            path = root / "data/affect_features_v3/clean_replay" / entry["relative_path"]
            require(file_hash(path) == entry["sha256"], "Clean re-extraction artifact changed")
            with np.load(path, allow_pickle=False) as z:
                ids, values = z["sample_ids"].tolist(), z["values"].copy()
            require(len(ids) == len(set(ids)), "Duplicate clean re-extracted source")
            dataset, feature, processor = entry["relative_path"].removesuffix(".npz").split("/")
            replay_features[(dataset, feature, processor)] = ({name: i for i, name in enumerate(ids)}, values)
    maximum_error = maximum_clean_replay_error = maximum_feature_replay_error = 0.
    checked_rows, checked_models, task_checks = 0, set(), []
    conditions = protocol["stress_conditions"] if stress else ["clean"]
    with threadpool_limits(limits=2):
        for task in protocol["tasks"]:
            task_ref = report["tasks"][task["task"]]
            path = run_path / task_ref["path"]
            require(file_hash(path) == task_ref["sha256"], "Task report changed")
            task_report = read_json(path)
            predictions_path = path.parent / "predictions.jsonl"
            require(file_hash(predictions_path) == task_report["prediction_sha256"]
                    and task_report["protocol_sha256"] == protocol_hash and task_report["selection_freeze_sha256"] == freeze_hash,
                    "Task predictions not bound to frozen selection")
            rows = read_jsonl(predictions_path)
            by_key = {(row["model_id"], row["condition"], row["source_id"]): row for row in rows}
            all_test_ids = task["ids"] if task["dataset"] == "cat" else task["folds"][0]["test_filenames"]
            expected_keys = {(s["model_id"], condition, source) for s in protocol["model_specs"] for condition in conditions for source in all_test_ids}
            require(set(by_key) == expected_keys and len(rows) == len(by_key) == task_report["prediction_rows"], "Prediction inventory is not an exact held-out cover")
            labels_by_id, groups = dict(zip(task["ids"], task["labels"])), dict(zip(task["ids"], task["groups"]))
            task_error, task_replay_error = 0., 0.
            alignment = {}
            if not stress:
                old_folder = root / "runs/affect_benchmark_v2/tasks" / task["task"]
                old_rows = read_jsonl(old_folder / "predictions.jsonl")
                for feature, old_model in [("egemaps88", "egemaps88__linear"), ("panns_mean", "panns__linear"), ("beats_mean", "beats_mean__linear")]:
                    old = {row["source_id"]: row["probabilities"] for row in old_rows if row["model_id"] == old_model and row["seed"] == protocol["seed"]}
                    require(set(old) == set(all_test_ids), "V2 clean reference membership differs")
                    actual = np.array([by_key[(feature + "__clean", "clean", source)]["probabilities"] for source in all_test_ids])
                    reference = np.array([old[source] for source in all_test_ids])
                    error = float(np.max(np.abs(actual - reference)))
                    changes = int(np.count_nonzero(actual.argmax(1) != reference.argmax(1)))
                    parameters_equal = []
                    for fold in task["folds"]:
                        old_selection = read_json(old_folder / "models" / old_model / f"fold_{fold['outer_fold']}" / "trained_selection.json")
                        new_selection = read_json(run_path / "tasks" / task["task"] / "models" / (feature + "__clean") / f"fold_{fold['outer_fold']}" / "trained_selection.json")
                        parameters_equal.append(old_selection["selected_parameters"] == new_selection["selected_parameters"])
                    reported = task_report["clean_v2_alignment"][feature]
                    passed = error <= 2e-5 and changes == 0 and all(parameters_equal)
                    require(reported["maximum_probability_error"] == error and reported["argmax_changes"] == changes
                            and reported["passed"] == passed and passed, "Clean V2 alignment changed or was misreported")
                    alignment[feature] = {"maximum_probability_error": error, "argmax_changes": changes,
                                          "all_selected_parameters_equal": all(parameters_equal)}
            for spec in protocol["model_specs"]:
                for fold in task["folds"]:
                    folder = run_path / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold['outer_fold']}"
                    trained = read_json(folder / "trained_selection.json")
                    artifact = trained["model_records"][0]
                    metadata_path = run_path / artifact["metadata_path"]
                    require(file_hash(metadata_path) == artifact["metadata_sha256"], "Prediction model metadata changed")
                    ids = fold["test_filenames"]
                    checked_models.add(str(metadata_path))
                    for condition in conditions:
                        cache_condition = condition if stress else spec["clean_condition"]
                        values = store.get(task["dataset"], spec["feature"], cache_condition, ids,
                                           processor=spec["processor"] if stress else None)
                        replay, _ = oracle._replay_numeric_model(metadata_path, values)
                        expected_rows = [by_key[(spec["model_id"], condition, source)] for source in ids]
                        actual = np.asarray([row["probabilities"] for row in expected_rows], dtype=float)
                        require(actual.shape == replay.shape and np.isfinite(actual).all() and np.all(actual >= 0)
                                and np.allclose(actual.sum(axis=1), 1., atol=1e-12, rtol=0), "Invalid reported class probabilities")
                        error = float(np.max(np.abs(actual - replay)))
                        require(error <= 1e-10 and np.array_equal(actual.argmax(1), replay.argmax(1)), "Reported predictions differ from independent numeric model replay")
                        task_error = max(task_error, error)
                        if not stress:
                            lookup, independent_values = replay_features[(task["dataset"], spec["feature"], spec["processor"])]
                            reextracted = independent_values[[lookup[s] for s in ids]]
                            require(np.array_equal(np.isnan(reextracted), np.isnan(values)), "Clean re-extraction missing mask differs")
                            feature_error = float(np.nanmax(np.abs(reextracted - values)))
                            maximum_feature_replay_error = max(maximum_feature_replay_error, feature_error)
                            require(np.allclose(reextracted, values, atol=1e-5, rtol=1e-6, equal_nan=True), "Clean encoder re-extraction differs")
                            other, _ = oracle._replay_numeric_model(metadata_path, reextracted)
                            parity_error = float(np.max(np.abs(other - actual)))
                            require(parity_error <= 2e-5 and np.array_equal(other.argmax(1), actual.argmax(1)), "Clean re-extraction changes held-out decisions")
                            task_replay_error = max(task_replay_error, parity_error)
                        for source, row in zip(ids, expected_rows):
                            expected = {"task": task["task"], "dataset": task["dataset"], "model_id": spec["model_id"],
                                        "feature": spec["feature"], "augmentation": spec["augmentation"], "processor": spec["processor"],
                                        "condition": condition, "fold": fold["outer_fold"], "source_id": source,
                                        "true_label": task["class_order"][labels_by_id[source]], "class_order": task["class_order"],
                                        "owner_component": groups[source] if task["dataset"] == "cat" else None,
                                        "model_artifact": artifact["metadata_path"], "model_sha256": artifact["model_sha256"],
                                        "protocol_sha256": protocol_hash, "selection_freeze_sha256": freeze_hash,
                                        "evaluation_status": task["evaluation_status"]}
                            if stress:
                                expected["stress_cache_freeze_sha256"] = stress_hash
                            require(all(row[k] == value for k, value in expected.items()), "Prediction source/class/fold/model binding differs")
                            original = source_meta[task["dataset"]][source]
                            require(abs(row["original_duration_seconds"] - original["frames"] / original["sample_rate"]) <= 1e-9,
                                    "Prediction duration is not the original source duration")
                        checked_rows += len(ids)
            maximum_error = max(maximum_error, task_error)
            maximum_clean_replay_error = max(maximum_clean_replay_error, task_replay_error)
            task_checks.append({"task": task["task"], "prediction_rows": len(rows), "maximum_numeric_replay_error": task_error,
                                "maximum_clean_reextraction_prediction_error": task_replay_error if not stress else None,
                                "clean_v2_alignment": alignment if not stress else None, "prediction_sha256": file_hash(predictions_path)})
    require(checked_rows == (104706 if stress else 17451) and len(checked_models) == 189,
            "Final prediction/model count differs")
    return {"status": "passed", "phase": "stress" if stress else "clean", "prediction_rows": checked_rows, "numeric_models": len(checked_models),
            "maximum_numeric_replay_error": maximum_error, "maximum_clean_reextraction_prediction_error": maximum_clean_replay_error if not stress else None,
            "maximum_clean_reextraction_feature_error": maximum_feature_replay_error if not stress else None,
            "selection_freeze_sha256": freeze_hash, "report_sha256": file_hash(stage_root / "report.json"), "tasks": task_checks,
            "scope": "Every reported probability independently replayed from numeric LR arrays; original source, label, duration, fold and model/freeze hashes checked. Clean also checks all saved independently re-extracted features and decisions. Statistical summaries and bootstrap checked separately."}


def verify_preservation(manifest, root=ROOT):
    data = read_json(manifest)
    rows = data["files"]
    require(len(rows) == 4429 and len({row["path"] for row in rows}) == len(rows), "Prior inventory count differs")
    failures, byte_count = [], 0
    for row in rows:
        path = Path(root) / row["path"]
        if not path.is_file() or path.stat().st_size != row["bytes"] or file_hash(path) != row["sha256"]:
            failures.append(row["path"])
        byte_count += row["bytes"]
    require(not failures, "Preserved V1/V2 artifacts changed: " + repr(failures))
    return {"status": "passed", "files": len(rows), "bytes": byte_count, "all_hashes_unchanged": True,
            "manifest_sha256": file_hash(manifest), "scope": "Every file in the 4429-entry pre-V3 preservation inventory."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-features", type=Path)
    parser.add_argument("--training-run", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--global-selection", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--preservation-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(any([args.main_features, args.training_run, args.global_selection, args.predictions, args.preservation_manifest]), "Provide an audit phase")
    report = {"schema_version": "independent-affect-benchmark-review-v3", "audit_source_sha256": file_hash(__file__)}
    if args.main_features:
        report["main_features"] = verify_main_features(args.main_features)
    if args.training_run:
        report["training"] = verify_training(args.training_run, require_complete=args.require_complete)
    if args.global_selection:
        report["global_selection"] = verify_global_selection(args.global_selection)
    if args.predictions:
        report["predictions"] = verify_predictions(args.predictions, stress=args.stress)
    if args.preservation_manifest:
        report["preservation"] = verify_preservation(args.preservation_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

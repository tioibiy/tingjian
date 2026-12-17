"""Independent read-only audit helpers for the finite affect benchmark V2.

No feature fitting, model training, candidate selection or dataset mutation is
performed here. Cat targets remain elicitation contexts. Canine targets remain
human-perceived ratings, and the previously seen canine test set is exploratory.
"""
from __future__ import annotations

import hashlib
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_id_partition(train, validation, expected_ids):
    train, validation, expected = list(train), list(validation), set(expected_ids)
    require(bool(train) and bool(validation), "An empty train or validation partition is forbidden")
    require(len(set(train)) == len(train) and len(set(validation)) == len(validation), "Duplicate row IDs in partition")
    require(not set(train) & set(validation), "Train and validation overlap")
    require(set(train) | set(validation) == expected, "Partition does not cover exactly the frozen rows")


def verify_cat_splits(proposed, reference):
    """V2 must use the exact V1 memberships, including each of its 15 inner folds."""
    require(len(proposed) == len(reference) == 5, "Cat benchmark requires the five frozen outer folds")
    seen = Counter()
    checks = []
    for outer, original in zip(proposed, reference):
        require(outer["outer_fold"] == original["outer_fold"], "Cat outer fold identity changed")
        for field in ("train_filenames", "test_filenames"):
            require(len(outer[field]) == len(set(outer[field])) and set(outer[field]) == set(original[field]), f"Cat outer {field} differs from V1")
        validate_id_partition(outer["train_filenames"], outer["test_filenames"], original["train_filenames"] + original["test_filenames"])
        seen.update(outer["test_filenames"])
        require(len(outer["inner_splits"]) == len(original["inner_splits"]) == 3, "Cat inner fold count differs")
        inner_seen = Counter()
        for inner, original_inner in zip(outer["inner_splits"], original["inner_splits"]):
            require(inner["inner_fold"] == original_inner["inner_fold"], "Cat inner fold identity changed")
            for field in ("train_filenames", "test_filenames"):
                require(len(inner[field]) == len(set(inner[field])) and set(inner[field]) == set(original_inner[field]), f"Cat inner {field} differs from V1")
            validate_id_partition(inner["train_filenames"], inner["test_filenames"], outer["train_filenames"])
            inner_seen.update(inner["test_filenames"])
        require(set(inner_seen) == set(outer["train_filenames"]) and set(inner_seen.values()) == {1}, "Cat inner OOF coverage differs")
        checks.append({"outer_fold": outer["outer_fold"], "train": len(outer["train_filenames"]), "test": len(outer["test_filenames"]), "inner_folds_identical_to_v1": True})
    expected = set(reference[0]["train_filenames"]) | set(reference[0]["test_filenames"])
    require(set(seen) == expected and set(seen.values()) == {1}, "Cat outer OOF coverage differs")
    return checks


def verify_group_isolation(rows, train_ids, test_ids, *, id_field="filename"):
    by_id = {row[id_field]: row for row in rows}
    require(len(by_id) == len(rows), "Duplicate source ID")
    require(set(train_ids) | set(test_ids) <= set(by_id), "Unknown source ID in split")
    for field in ("owner_component", "cat_id", "owner_id", "recording_group", "pcm_signature"):
        require(not {by_id[name][field] for name in train_ids} & {by_id[name][field] for name in test_ids}, f"Split leaks {field}")


def verify_dog_splits(proposed, rows):
    """Expected mapping: breed -> {train, validation, test} lists of source IDs."""
    breeds = {row["breed"] for row in rows}
    require(set(proposed) == breeds, "Dog breed split inventory changed")
    checks = {}
    for breed in sorted(breeds):
        require(set(proposed[breed]) == {"train", "validation", "test"}, "Dog official split names changed")
        all_ids = []
        for split in ("train", "validation", "test"):
            expected = {row["audio_id"] for row in rows if row["breed"] == breed and row["split"] == split}
            observed = proposed[breed][split]
            require(len(observed) == len(set(observed)) and set(observed) == expected, "Dog split differs from cleaned official manifest")
            all_ids.extend(observed)
        require(len(set(all_ids)) == len(all_ids), "Dog splits overlap")
        checks[breed] = {split: len(proposed[breed][split]) for split in proposed[breed]}
    return checks


def verify_neural_seeds(seeds):
    require(isinstance(seeds, list) and len(seeds) >= 3, "At least three predeclared neural seeds are required")
    require(all(type(value) is int and 0 <= value < 2**32 for value in seeds), "Neural seeds must be finite uint32 integers")
    require(len(set(seeds)) == len(seeds), "Repeated neural seeds do not count as independent starts")
    return list(seeds)


def verify_preprocessing_fit_ids(fit_ids, current_training_ids, *, stage):
    require(stage in {"imputer", "scaler", "pca", "frame_scaler"}, "Unknown learned preprocessing stage")
    require(len(fit_ids) == len(set(fit_ids)) and set(fit_ids) == set(current_training_ids), f"{stage} was not fitted on exactly current training rows")


def verify_probability_vector(probabilities, class_order):
    import numpy as np
    values = np.asarray(probabilities, dtype=np.float64)
    require(len(class_order) == len(set(class_order)) >= 2, "Invalid class order")
    require(values.shape == (len(class_order),) and np.isfinite(values).all(), "Invalid probability shape or nonfinite values")
    require(np.all(values >= 0) and np.all(values <= 1) and abs(float(values.sum()) - 1) <= 1e-7, "Probabilities are not normalized")
    return values


def verify_seed_ensemble(records, declared_seeds, *, expected_ids=None, tolerance=1e-10):
    """Rows share task/model/fold and must include every seed plus their mean."""
    import numpy as np
    declared_seeds = verify_neural_seeds(declared_seeds)
    grouped = defaultdict(dict)
    for row in records:
        key = (row["task"], row["model_id"], row["fold"], row["source_id"])
        seed = row["seed"]
        require(seed in declared_seeds or seed == "ensemble", "Undeclared seed in predictions")
        require(seed not in grouped[key], "Duplicate prediction for a seed/source")
        verify_probability_vector(row["probabilities"], row["class_order"])
        grouped[key][seed] = row
    require(bool(grouped), "Empty seed prediction set")
    if expected_ids is not None:
        require({key[-1] for key in grouped} == set(expected_ids), "Ensemble source coverage differs")
    maximum_error = 0.
    for key, values in grouped.items():
        require(set(values) == {*declared_seeds, "ensemble"}, "A seed or predeclared ensemble is missing")
        reference = values[declared_seeds[0]]
        for row in values.values():
            require(row["class_order"] == reference["class_order"] and row["true_label"] == reference["true_label"], "Seed class order or truth differs")
        expected = np.mean([values[seed]["probabilities"] for seed in declared_seeds], axis=0)
        error = float(np.max(np.abs(expected - values["ensemble"]["probabilities"])))
        maximum_error = max(maximum_error, error)
        require(error <= tolerance, "Ensemble differs from the mean of all declared calibrated seed probabilities")
    return {"sources": len(grouped), "seeds": declared_seeds, "maximum_ensemble_probability_error": maximum_error}


def verify_sequence_payload(sequence, valid, coverage, times, duration_seconds):
    """Check common ragged sequence invariants without inventing receptive fields.

    Times are the *clipped* original-input intervals; actual receptive-field or
    patch-support metadata is checked separately for each feature backend.
    """
    import numpy as np
    values, mask = np.asarray(sequence), np.asarray(valid)
    fractions, intervals = np.asarray(coverage, dtype=float), np.asarray(times, dtype=float)
    require(values.ndim == 2 and values.shape[0] > 0 and values.shape[1] > 0, "Invalid sequence shape")
    require(np.isfinite(values).all(), "Nonfinite sequence values")
    require(mask.dtype == np.bool_ and mask.shape == (len(values),), "Validity mask must be a boolean time vector")
    require(fractions.shape == mask.shape and np.isfinite(fractions).all() and np.all(fractions >= 0) and np.all(fractions <= 1), "Invalid temporal coverage fractions")
    require(np.array_equal(mask, fractions > 0) and mask.any(), "Valid mask and positive coverage disagree")
    require(intervals.shape == (len(values), 2) and np.isfinite(intervals).all(), "Invalid time intervals")
    require(math.isfinite(duration_seconds) and duration_seconds > 0, "Invalid original duration")
    require(np.all(intervals[mask, 0] >= -1e-9) and np.all(intervals[mask, 1] <= duration_seconds + 1e-9) and np.all(intervals[mask, 1] > intervals[mask, 0]), "Valid time support extends outside original audio")
    require(np.all(np.diff(intervals[mask, 0]) >= -1e-9), "Time axis is not ordered")
    return {"frames": len(values), "valid_frames": int(mask.sum()), "partial_frames": int(((fractions > 0) & (fractions < 1)).sum()), "dimension": values.shape[1]}


def verify_padding_invariance(predict, sequence, valid, *, extra_frames=11, tolerance=1e-6):
    """Reject a temporal model whose valid prediction depends on invalid padding.

    predict accepts numpy [batch,time,feature] and a bool [batch,time] mask and
    returns [batch,class] probabilities. No training is performed.
    """
    import numpy as np
    values, mask = np.asarray(sequence, dtype=np.float64), np.asarray(valid, dtype=bool)
    require(values.ndim == 2 and mask.shape == (len(values),) and mask.any(), "Invalid padding test input")
    base = np.asarray(predict(values[None], mask[None]), dtype=float)
    require(base.ndim == 2 and base.shape[0] == 1 and np.isfinite(base).all(), "Invalid temporal predictor output")
    errors = []
    for padding in (np.zeros((extra_frames, values.shape[1])), np.random.default_rng(77211).normal(size=(extra_frames, values.shape[1]))):
        padded = np.r_[values, padding]
        padded_mask = np.r_[mask, np.zeros(extra_frames, dtype=bool)]
        prediction = np.asarray(predict(padded[None], padded_mask[None]), dtype=float)
        require(prediction.shape == base.shape and np.isfinite(prediction).all(), "Invalid padded predictor output")
        error = float(np.max(np.abs(prediction - base)))
        errors.append(error)
        require(error <= tolerance, "Invalid padding changes the valid sequence prediction")
    return {"added_invalid_frames": extra_frames, "maximum_probability_error": max(errors), "random_invalid_values_tested": True}


def paired_stability_metrics(labels, clean_probabilities, perturbed_probabilities, groups=None):
    """Finite transformation sensitivity, not evidence of realistic robustness."""
    import numpy as np
    labels = np.asarray(labels, dtype=int)
    clean, perturbed = np.asarray(clean_probabilities, dtype=float), np.asarray(perturbed_probabilities, dtype=float)
    require(clean.ndim == 2 and perturbed.shape == clean.shape and len(clean) == len(labels) > 0, "Paired prediction shapes differ")
    require(np.isfinite(clean).all() and np.isfinite(perturbed).all(), "Nonfinite paired probabilities")
    require(np.all(clean >= 0) and np.all(perturbed >= 0) and np.allclose(clean.sum(1), 1, atol=1e-7, rtol=0) and np.allclose(perturbed.sum(1), 1, atol=1e-7, rtol=0), "Unnormalized paired probabilities")
    require(np.all(labels >= 0) and np.all(labels < clean.shape[1]), "Invalid paired labels")
    if groups is None:
        weights = np.ones(len(labels), dtype=float)
    else:
        require(len(groups) == len(labels), "Stability groups are not aligned")
        counts = Counter(groups)
        weights = np.asarray([1. / counts[group] for group in groups])
    weights /= weights.sum()
    before, after = clean.argmax(1), perturbed.argmax(1)
    before_correct, after_correct = before == labels, after == labels
    def macro_f1(predictions):
        classes = clean.shape[1]
        matrix = np.bincount(labels * classes + predictions, weights=weights, minlength=classes ** 2).reshape(classes, classes)
        denominator = matrix.sum(0) + matrix.sum(1)
        return float(np.divide(2 * np.diag(matrix), denominator, out=np.zeros(classes), where=denominator > 0).mean())
    return {"count": len(labels), "weighting": "owner_equal" if groups is not None else "clip_equal",
            "flip_rate": float(weights @ (before != after)), "mean_probability_l1_sum": float(weights @ np.abs(clean - perturbed).sum(1)),
            "mean_confidence_change": float(weights @ (perturbed.max(1) - clean.max(1))),
            "clean_accuracy": float(weights @ before_correct), "perturbed_accuracy": float(weights @ after_correct),
            "accuracy_change": float(weights @ after_correct - weights @ before_correct),
            "clean_macro_f1": macro_f1(before), "perturbed_macro_f1": macro_f1(after),
            "macro_f1_change": macro_f1(after) - macro_f1(before),
            "correct_to_incorrect": int((before_correct & ~after_correct).sum()), "incorrect_to_correct": int((~before_correct & after_correct).sum()),
            "incorrect_to_other_incorrect": int((~before_correct & ~after_correct & (before != after)).sum()),
            "unchanged_prediction": int((before == after).sum()),
            "transition_mass": {"correct_to_correct": float(weights @ (before_correct & after_correct)),
                                "correct_to_wrong": float(weights @ (before_correct & ~after_correct)),
                                "wrong_to_correct": float(weights @ (~before_correct & after_correct)),
                                "wrong_to_wrong": float(weights @ (~before_correct & ~after_correct))},
            "transition_clip_counts": {"correct_to_correct": int((before_correct & after_correct).sum()),
                                       "correct_to_wrong": int((before_correct & ~after_correct).sum()),
                                       "wrong_to_correct": int((~before_correct & after_correct).sum()),
                                       "wrong_to_wrong": int((~before_correct & ~after_correct).sum())},
            "wrong_to_different_wrong_rate": float(weights @ (~before_correct & ~after_correct & (before != after))),
            "unchanged_prediction_rate": float(weights @ (before == after)),
            "interpretation": "Sensitivity to the declared digital transformation only; invariant wrong predictions are not evidence of accuracy."}


def verify_preserved_files(root, preservation_path):
    root, preservation_path = Path(root).resolve(), Path(preservation_path)
    preserved = read_json(preservation_path)
    seen = set()
    for row in preserved["files"]:
        path = (root / row["path"]).resolve()
        require(path.is_relative_to(root) and path not in seen, "Invalid duplicate/outside preservation path")
        seen.add(path)
        require(path.is_file() and path.stat().st_size == row["bytes"] and file_hash(path) == row["sha256"], f"Original V1 file changed: {row['path']}")
    return {"status": "passed", "files_verified": len(seen), "preservation_manifest_sha256": file_hash(preservation_path)}


def verify_benchmark_protocol(root, protocol_path):
    root, protocol_path = Path(root).resolve(), Path(protocol_path)
    protocol = read_json(protocol_path)
    require(protocol["status"] == "frozen_before_supervised_v2_training" and protocol["cpu_only"] is True, "Unexpected experiment status or device")
    require(canonical_hash({key: value for key, value in protocol.items() if key != "protocol_content_sha256"}) == protocol["protocol_content_sha256"], "Benchmark content hash changed")
    seeds = verify_neural_seeds(protocol["seeds"])
    require(seeds == [20261016, 20261017, 20261018], "Prespecified neural seeds changed")
    require(1 <= protocol["cpu_threads"] <= 4, "Unexpected CPU budget")
    for relative, expected_hash in protocol["source_fingerprints"].items():
        require(file_hash(root / relative) == expected_hash, f"Frozen implementation/source changed: {relative}")
    tasks = {task["task"]: task for task in protocol["tasks"]}
    expected_names = {"cat_context", "dog_husky_arousal", "dog_husky_valence", "dog_shiba_arousal", "dog_shiba_valence"}
    require(len(tasks) == len(protocol["tasks"]) and set(tasks) == expected_names, "Unexpected task inventory")
    cat_reference = read_json(root / "runs/catmeows_context_v1/protocol.json")
    cat = tasks["cat_context"]
    require(cat["ids"] == cat_reference["included_filenames"] and cat["class_order"] == ["B", "F", "I"], "Cat sample inventory/order or class order changed")
    cat_rows = {row["filename"]: row for row in read_jsonl(root / "data/catmeows_research/manifest.jsonl")}
    for name, label, group in zip(cat["ids"], cat["labels"], cat["groups"]):
        row = cat_rows[name]
        require(cat["class_order"][label] == row["context_code"] and group == row["owner_component"], "Cat truth/group differs from manifest")
    cat_checks = verify_cat_splits(cat["folds"], cat_reference["outer_folds"])
    included_rows = [cat_rows[name] for name in cat["ids"]]
    for fold in cat["folds"]:
        verify_group_isolation(included_rows, fold["train_filenames"], fold["test_filenames"])
        for inner in fold["inner_splits"]:
            verify_group_isolation(included_rows, inner["train_filenames"], inner["test_filenames"])
    dog_rows = read_jsonl(root / "data/emotionalcanines_research/clean_manifest.jsonl")
    by_dog_id = {row["audio_id"]: row for row in dog_rows}
    dog_checks = {}
    for name, task in tasks.items():
        require(len(task["ids"]) == len(task["labels"]) == len(task["groups"]), "Task vectors are not aligned")
        if name == "cat_context":
            continue
        expected_ids = sorted(row["audio_id"] for row in dog_rows if row["breed"] == task["breed"])
        require(task["ids"] == expected_ids and len(task["folds"]) == 1, "Canine task source IDs changed")
        require(task["class_order"] == (["Low", "Medium", "High"] if task["attribute"] == "arousal" else ["Negative", "Neutral", "Positive"]), "Canine class order changed")
        for source_id, label in zip(task["ids"], task["labels"]):
            require(task["class_order"][label] == by_dog_id[source_id][task["attribute"]], "Canine truth differs from source manifest")
        fold = task["folds"][0]
        splits = {split: fold[{"train": "train_filenames", "validation": "validation_filenames", "test": "test_filenames"}[split]] for split in ("train", "validation", "test")}
        checked = verify_dog_splits({task["breed"]: splits}, [row for row in dog_rows if row["breed"] == task["breed"]])
        require("seen_test_exploratory" in task["evaluation_status"], "Previously viewed canine test set is not marked exploratory")
        dog_checks[name] = checked[task["breed"]]
    expected_models = {(feature, head) for feature in ("acoustic", "panns") for head in ("linear", "svm", "mlp")} | {
        ("egemaps88", "linear"), ("egemaps88", "svm"), ("egemaps_panns", "linear"),
        ("beats_mean", "linear"), ("beats_mean", "svm"), ("beats_mean", "mlp"),
        ("panns_stats", "linear"), ("panns_sequence", "tcn")}
    require(len(protocol["model_specs"]) == 14 and {(spec["feature"], spec["head"]) for spec in protocol["model_specs"]} == expected_models, "Four finite comparison families changed")
    require(all(spec["model_id"] == spec["feature"] + "__" + spec["head"] for spec in protocol["model_specs"]), "Model IDs collide or differ from feature/head")
    require({head: len(grid) for head, grid in protocol["grids"].items()} == {"linear": 6, "svm": 3, "mlp": 2, "tcn": 2}, "Finite candidate grid sizes changed")
    require(all(candidate["epochs"] == 80 for candidate in protocol["grids"]["mlp"]) and all(candidate["epochs"] == 60 for candidate in protocol["grids"]["tcn"]), "Fixed neural epoch budget changed")
    require(protocol["bootstrap"]["repetitions"] == 2000 and protocol["bootstrap"]["seed"] == 20261019, "Frozen bootstrap settings changed")
    return {"status": "passed", "protocol_file_sha256": file_hash(protocol_path), "protocol_content_sha256": protocol["protocol_content_sha256"],
            "cat_folds": cat_checks, "dog_splits": dog_checks, "model_groups": 14, "task_fold_model_groups": 126, "neural_seeds": seeds,
            "scope": "Pretraining frozen protocol, source fingerprints and memberships; no final model/prediction validation yet."}


def verify_feature_caches(root, feature_root, dataset):
    """Check all exported frames and compare PANNs legacy means to original V1."""
    import numpy as np
    root, feature_root = Path(root).resolve(), Path(feature_root)
    require(dataset in {"cat", "dog"}, "Unknown dataset")
    manifest_path = root / ("data/catmeows_research/manifest.jsonl" if dataset == "cat" else "data/emotionalcanines_research/clean_manifest.jsonl")
    source_rows = read_jsonl(manifest_path)
    id_field = "filename" if dataset == "cat" else "audio_id"
    if dataset == "cat":
        included = set(read_json(root / "runs/catmeows_context_v1/protocol.json")["included_filenames"])
        source_rows = [row for row in source_rows if row[id_field] in included]
        with np.load(root / "runs/catmeows_context_v1/features.npz", allow_pickle=False) as original:
            v1_panns = dict(zip(original["filenames"].tolist(), original["panns"].copy()))
    else:
        old_meta = read_json(root / "data/emotionalcanines_research/features_v1/features.json")
        with np.load(root / "data/emotionalcanines_research/features_v1/features.npz", allow_pickle=False) as original:
            v1_panns = dict(zip(old_meta["audio_ids"], original["panns"].copy()))
    by_id = {row[id_field]: row for row in source_rows}
    expected_ids = sorted(by_id)
    dims = {"egemaps88": 88, "beats_mean": 768, "beats_stats": 1536, "beats_sequence": 768,
            "panns_mean": 2048, "panns_stats": 6144, "panns_sequence": 2048}
    summaries, dense, sequences = {}, {}, {}
    for family, dimension in dims.items():
        directory = feature_root / dataset / family
        metadata = read_json(directory / "metadata.json")
        require(metadata["status"] == "complete" and metadata["dataset"] == dataset and metadata["feature_family"] == family, "Feature artifact identity/status differs")
        require(metadata["uses_labels_for_features"] is False and metadata["fitted_transforms"] == [] and metadata["imputation_performed"] is False, "Feature extraction fitted transforms or used labels")
        require(metadata["source_manifest_sha256"] == file_hash(manifest_path), "Feature source manifest changed")
        if dataset == "cat":
            require(metadata["source_protocol_sha256"] == file_hash(root / "runs/catmeows_context_v1/protocol.json"), "Cat feature protocol changed")
        for field, relative in (("source_code_sha256", "src/animal_voice/affect_features_v2.py"), ("extraction_tool_sha256", "tools/extract_affect_features_v2.py"), ("config_sha256", "configs/affect_features_v2.json")):
            require(metadata[field] == file_hash(root / relative), f"Feature extractor/config changed: {relative}")
        require(file_hash(directory / "artifact.npz") == metadata["artifact_sha256"] and file_hash(directory / "source_audit.json") == metadata["audit_sha256"], "Feature artifact or source audit hash changed")
        audits = read_json(directory / "source_audit.json")
        require([row["sample_id"] for row in audits] == expected_ids, "Per-source feature audit set/order differs")
        for row in audits:
            source = by_id[row["sample_id"]]
            require(row["source_file_sha256"] == source["file_sha256"] and row["source_pcm_sha256"] == source["pcm_sha256"], "Per-source feature audio provenance differs")
            require(row["source_frames"] == row["native_samples"] == source["frames"] and row["native_rate"] == source["sample_rate"], "Per-source feature native dimensions differ")
        with np.load(directory / "artifact.npz", allow_pickle=False) as cache:
            require(cache["sample_ids"].tolist() == expected_ids and metadata["sample_count"] == len(expected_ids), "Feature source ID inventory/order differs")
            require(metadata["sample_ids_sha256"] == canonical_hash(expected_ids), "Feature source-ID hash differs")
            require(metadata["source_audio_sha256"] == canonical_hash([{"sample_id": name, "file_sha256": by_id[name]["file_sha256"]} for name in expected_ids]), "Feature source audio-list hash differs")
            require(metadata["shapes"] == {key: list(cache[key].shape) for key in cache.files}, "Declared feature array shapes differ")
            values = cache["values"].copy()
            require(values.ndim == 2 and values.shape[1] == dimension and values.dtype == np.float32, "Feature dimension/dtype changed")
            if family == "egemaps88":
                missing = cache["missing"]
                require(missing.dtype == np.bool_ and np.array_equal(missing, np.isnan(values)) and not np.isinf(values).any(), "eGeMAPS missing mask does not exactly preserve NaNs")
            else:
                require(np.isfinite(values).all(), "Nonfinite learned features")
            require(int((~np.isfinite(values)).sum()) == metadata["nonfinite_feature_count"], "Feature missing-value count differs")
            if family.endswith("_sequence"):
                offsets = cache["offsets"]
                require(np.issubdtype(offsets.dtype, np.integer) and offsets.shape == (len(expected_ids) + 1,) and offsets[0] == 0 and offsets[-1] == len(values) and np.all(np.diff(offsets) > 0), "Invalid sequence offsets")
                times, coverage = cache["times"], cache["coverage_fraction"]
                require(times.shape == (len(values), 2) and coverage.shape == (len(values),), "Temporal metadata shape differs")
                checks = []
                slices = []
                support = .175 if family.startswith("beats") else .32
                for index, name in enumerate(expected_ids):
                    first, last = offsets[index:index + 2]
                    sequence, interval, fractions = values[first:last], times[first:last], coverage[first:last]
                    check = verify_sequence_payload(sequence, np.ones(last-first, dtype=bool), fractions, interval, by_id[name]["duration_seconds"])
                    require(np.allclose((interval[:, 1] - interval[:, 0]) / support, fractions, atol=1e-7, rtol=1e-7), "Coverage fraction differs from clipped declared time support")
                    checks.append(check)
                    slices.append(sequence)
                sequences[family] = slices
                extra = {"sequence_frames": len(values), "partial_frames": sum(check["partial_frames"] for check in checks), "maximum_frames_per_clip": max(check["frames"] for check in checks), "all_times_and_coverage_checked": True}
            else:
                require(len(values) == len(expected_ids), "Dense feature sample count differs")
                dense[family] = values
                extra = {"missing_values": int(np.isnan(values).sum())}
        summaries[family] = {"samples": len(expected_ids), "dimension": dimension, "artifact_sha256": metadata["artifact_sha256"], **extra}
    ordered_v1 = np.stack([v1_panns[name] for name in expected_ids])
    require(np.array_equal(dense["panns_mean"], ordered_v1), "PANNs legacy means differ from the original V1 cache")
    for base in ("beats", "panns"):
        seqs = sequences[base + "_sequence"]
        mean = np.stack([sequence.mean(axis=0) for sequence in seqs])
        std = np.stack([sequence.std(axis=0, ddof=0) for sequence in seqs])
        if base == "beats":
            require(np.array_equal(mean, dense["beats_mean"]), "BEATs mean differs from valid temporal frames")
            require(np.array_equal(np.c_[mean, std], dense["beats_stats"]), "BEATs temporal statistics differ")
        else:
            maximum = np.stack([sequence.max(axis=0) for sequence in seqs])
            # Production intentionally retains Torch's historical mean reduction,
            # while this independent NumPy reduction may differ in last bits.
            require(np.allclose(np.c_[mean, std, maximum], dense["panns_stats"], atol=1e-5, rtol=1e-6), "PANNs temporal statistics differ beyond float32 reduction tolerance")
    return {"status": "passed", "dataset": dataset, "samples": len(expected_ids), "feature_families": summaries,
            "panns_legacy_mean_v1_bitwise_equal": True, "panns_legacy_mean_values_checked": int(ordered_v1.size),
            "source_id_provenance_and_each_temporal_support_checked": True,
            "scope": "All cache arrays and per-source provenance verified; this is not a second full backbone inference."}


def independent_metrics(labels, probabilities, weights=None):
    import numpy as np
    labels, p = np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)
    require(p.shape == (len(labels), 3) and len(labels) > 0 and np.isfinite(p).all(), "Invalid metric inputs")
    require(np.all(p >= 0) and np.all(p <= 1) and np.allclose(p.sum(1), 1, rtol=0, atol=1e-7), "Invalid metric probabilities")
    require(np.all(labels >= 0) and np.all(labels < 3), "Invalid metric labels")
    weights = np.ones(len(labels)) if weights is None else np.asarray(weights, dtype=float)
    require(weights.shape == labels.shape and np.isfinite(weights).all() and np.all(weights >= 0) and weights.sum() > 0, "Invalid metric weights")
    prediction = p.argmax(1)
    confusion = np.bincount(labels * 3 + prediction, weights=weights, minlength=9).reshape(3, 3)
    diagonal, actual, predicted = confusion.diagonal(), confusion.sum(1), confusion.sum(0)
    f1 = np.divide(2 * diagonal, actual + predicted, out=np.zeros(3), where=actual + predicted > 0)
    recall = np.divide(diagonal, actual, out=np.zeros(3), where=actual > 0)
    confidence, correct = p.max(1), prediction == labels
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=weights * (correct - confidence), minlength=10)).sum() / weights.sum()
    return {"macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()), "accuracy": float(diagonal.sum() / weights.sum()),
            "log_loss": float(np.average(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-15, 1)), weights=weights)),
            "brier_score": float(np.average(((p - np.eye(3)[labels]) ** 2).sum(1), weights=weights)), "ece": float(ece)}


def _softmax(logits, temperature=1.):
    import numpy as np
    values = np.asarray(logits, dtype=float) / float(temperature)
    values = np.exp(values - values.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def _metric_error(actual, expected):
    error = max(abs(float(actual[name]) - value) for name, value in expected.items())
    require(error <= 1e-10, "Reported metrics differ from independent arithmetic")
    return error


def _read_feature_values(root, dataset, family):
    import numpy as np
    if family == "egemaps_panns":
        ids, first = _read_feature_values(root, dataset, "egemaps88")
        other_ids, second = _read_feature_values(root, dataset, "panns")
        order = {name: index for index, name in enumerate(other_ids)}
        return ids, np.c_[first, second[[order[name] for name in ids]]]
    if family in {"acoustic", "panns"}:
        path = root / ("runs/catmeows_context_v1/features.npz" if dataset == "cat" else "data/emotionalcanines_research/features_v1/features.npz")
        with np.load(path, allow_pickle=False) as data:
            ids = data["filenames"].tolist() if dataset == "cat" else read_json(path.with_suffix(".json"))["audio_ids"]
            return ids, data[family].copy()
    path = root / "data/affect_features_v2" / dataset / family / "artifact.npz"
    with np.load(path, allow_pickle=False) as data:
        if family.endswith("_sequence"):
            values, offsets = data["values"].copy(), data["offsets"].copy()
            return data["sample_ids"].tolist(), [values[first:last].copy() for first, last in zip(offsets[:-1], offsets[1:])]
        return data["sample_ids"].tolist(), data["values"].copy()


def verify_training_artifacts(root, run_path, *, require_complete=False):
    """Check selected decisions, all candidate scores and final train-only scaling."""
    import numpy as np
    root, run_path = Path(root).resolve(), Path(run_path)
    protocol = read_json(run_path / "protocol.json")
    protocol_hash = file_hash(run_path / "protocol.json")
    checked, model_count, metric_error, preprocessing_error = [], 0, 0., 0.
    calibration_boundary_checks = []
    missing = []
    last_feature, feature_ids, feature_values = None, None, None
    for spec in protocol["model_specs"]:
        for task in protocol["tasks"]:
            labels_by_id = dict(zip(task["ids"], task["labels"]))
            group_by_id = dict(zip(task["ids"], task["groups"]))
            for fold in task["folds"]:
                directory = run_path / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold['outer_fold']}"
                if not (directory / "completed.json").is_file():
                    missing.append(str(directory.relative_to(run_path)))
                    continue
                completed = read_json(directory / "completed.json")
                for name, expected_hash in completed["artifact_hashes"].items():
                    require(file_hash(directory / name) == expected_hash, "Completed training artifact changed")
                selection = read_json(directory / "selection.json")
                expected_selection_ids = fold["train_filenames"] if task["dataset"] == "cat" else fold["validation_filenames"]
                require(selection["train_ids"] == fold["train_filenames"] and selection["selection_ids"] == expected_selection_ids and selection["test_ids"] == fold["test_filenames"], "Selected split IDs differ from frozen protocol")
                require(selection["protocol_sha256"] == protocol_hash and selection["test_logits_computed"] is False, "Selection protocol/test gate changed")
                require(selection["class_order"] == task["class_order"] and selection["feature"] == spec["feature"] and selection["head"] == spec["head"], "Selection identity differs")
                seeds = protocol["seeds"] if spec["head"] in {"mlp", "tcn"} else [protocol["deterministic_head_seed"]]
                require(selection["seeds"] == seeds and len(selection["candidates"]) == len(protocol["grids"][spec["head"]]), "Candidate/seed inventory changed")
                labels = np.array([labels_by_id[name] for name in expected_selection_ids])
                if task["dataset"] == "cat":
                    counts = Counter(group_by_id[name] for name in expected_selection_ids)
                    weights = np.array([1. / counts[group_by_id[name]] for name in expected_selection_ids])
                else:
                    weights = None
                candidate_metrics, candidate_logits = [], []
                for index, candidate in enumerate(selection["candidates"]):
                    require(candidate["candidate_index"] == index and candidate["parameters"] == protocol["grids"][spec["head"]][index], "Candidate differs from frozen finite grid")
                    require([row["seed"] for row in candidate["seed_records"]] == seeds, "Candidate seed inventory changed")
                    scores, logits_for_seeds = [], []
                    for seed_record in candidate["seed_records"]:
                        cache_path = run_path / seed_record["cache"]
                        require(file_hash(cache_path) == seed_record["logits_sha256"], "Candidate logits changed")
                        cache_metadata = read_json(cache_path.with_suffix(".json"))
                        with np.load(cache_path, allow_pickle=False) as cache:
                            require(cache["source_ids"].tolist() == expected_selection_ids and np.array_equal(cache["labels"], labels), "Candidate labels/IDs differ")
                            logits = cache["logits"].copy()
                        require(logits.shape == (len(labels), 3) and np.isfinite(logits).all(), "Invalid candidate logits")
                        score = independent_metrics(labels, _softmax(logits), weights)
                        metric_error = max(metric_error, _metric_error(seed_record["selection_metrics"], score))
                        expected_fits = fold["inner_splits"] if task["dataset"] == "cat" else [{"train_filenames": fold["train_filenames"], "test_filenames": expected_selection_ids}]
                        require(len(cache_metadata["fits"]) == len(expected_fits), "Candidate fitting fold count differs")
                        for fit, source_split in zip(cache_metadata["fits"], expected_fits):
                            require(fit["train_ids_sha256"] == canonical_hash(source_split["train_filenames"]) and fit["validation_ids_sha256"] == canonical_hash(source_split["test_filenames"]), "Candidate learned preprocessing/train IDs cross the frozen split")
                        scores.append(score)
                        logits_for_seeds.append(logits)
                    mean = {name: float(np.mean([score[name] for score in scores])) for name in ("macro_f1", "log_loss")}
                    require(abs(mean["macro_f1"] - candidate["mean_seed_macro_f1"]) <= 1e-10 and abs(mean["log_loss"] - candidate["mean_seed_log_loss"]) <= 1e-10, "Mean candidate seed metrics differ")
                    candidate_metrics.append(mean)
                    candidate_logits.append(logits_for_seeds)
                selected_index = min(range(len(candidate_metrics)), key=lambda index: (-round(candidate_metrics[index]["macro_f1"], 12), round(candidate_metrics[index]["log_loss"], 12), index))
                require(selection["selected_candidate_index"] == selected_index and selection["selected_parameters"] == protocol["grids"][spec["head"]][selected_index], "Selected candidate does not follow the frozen selection rule")
                require([row["seed"] for row in selection["calibrations"]] == seeds, "Calibration seed inventory differs")
                calibrated = []
                for logits, calibration in zip(candidate_logits[selected_index], selection["calibrations"]):
                    temperature = calibration["temperature"]
                    require(.1 <= temperature <= 10, "Calibration temperature outside frozen bounds")
                    before, after = independent_metrics(labels, _softmax(logits), weights), independent_metrics(labels, _softmax(logits, temperature), weights)
                    require(abs(before["log_loss"] - calibration["before_log_loss"]) <= 1e-10 and abs(after["log_loss"] - calibration["after_log_loss"]) <= 1e-10 and after["log_loss"] <= before["log_loss"] + 1e-10, "Calibration selection log loss differs or worsens")
                    grid = np.geomspace(.1, 10, 101)
                    grid_losses = [float(np.average(-np.log(np.clip(_softmax(logits, value)[np.arange(len(labels)), labels], 1e-15, 1)), weights=weights)) for value in grid]
                    grid_index = int(np.argmin(grid_losses))
                    grid_loss = grid_losses[grid_index]
                    if after["log_loss"] > grid_loss + 1e-8:
                        # Bounded scalar minimization approaches, but does not
                        # return, an endpoint. Accept only an explicitly verified
                        # endpoint convergence gap; never a worse interior optimum.
                        require(grid_index in {0, len(grid) - 1} and abs(temperature - grid[grid_index]) <= 1e-6 and after["log_loss"] - grid_loss <= 1e-7,
                                "Calibrated temperature is worse than an independently checked bounded grid")
                        calibration_boundary_checks.append({"task": task["task"], "model_id": spec["model_id"], "fold": fold["outer_fold"], "seed": calibration["seed"],
                                                            "temperature": temperature, "nearest_endpoint": float(grid[grid_index]), "log_loss_endpoint_gap": after["log_loss"] - grid_loss})
                    calibrated.append(_softmax(logits, temperature))
                primary = np.mean(calibrated, axis=0)
                metric_error = max(metric_error, _metric_error(selection["primary_selection_metrics"], independent_metrics(labels, primary, weights)))
                with np.load(directory / "selection_predictions.npz", allow_pickle=False) as saved:
                    require(saved["source_ids"].tolist() == expected_selection_ids and np.array_equal(saved["labels"], labels), "Saved selection prediction source IDs differ")
                    require(np.allclose(saved["seed_logits"], candidate_logits[selected_index], atol=1e-12, rtol=0) and np.allclose(saved["seed_probabilities"], calibrated, atol=1e-12, rtol=0) and np.allclose(saved["primary_probabilities"], primary, atol=1e-12, rtol=0), "Saved selected logits/probabilities differ")
                trained = read_json(directory / "trained_selection.json")
                require({name: value for name, value in trained.items() if name != "model_records"} == selection, "Trained selection changed the pretraining decision")
                require([row["seed"] for row in trained["model_records"]] == seeds, "Exported model seed inventory differs")
                feature_key = task["dataset"], spec["feature"]
                if feature_key != last_feature:
                    feature_ids, feature_values = _read_feature_values(root, *feature_key)
                    last_feature = feature_key
                index_by_id = {name: index for index, name in enumerate(feature_ids)}
                training_values = [feature_values[index_by_id[name]] for name in fold["train_filenames"]]
                if spec["head"] == "tcn":
                    pooled = []
                    for sequence in training_values:
                        if len(sequence) > 64:
                            bounds = np.linspace(0, len(sequence), 65, dtype=int)
                            sequence = np.stack([sequence[a:b].mean(0) for a, b in zip(bounds[:-1], bounds[1:])])
                        pooled.append(sequence)
                    training_values = np.concatenate(pooled)
                x = np.asarray(training_values, dtype=np.float64)
                medians = np.array([np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0. for column in x.T])
                filled = np.where(np.isnan(x), medians, x)
                scale = filled.std(0)
                scale[scale < np.finfo(float).eps] = 1.
                expected_preprocessing = {"median": medians, "mean": filled.mean(0), "scale": scale}
                for record, calibration in zip(trained["model_records"], selection["calibrations"]):
                    metadata_path = run_path / record["metadata_path"]
                    require(file_hash(metadata_path) == record["metadata_sha256"], "Model metadata changed")
                    metadata = read_json(metadata_path)
                    require(metadata["train_ids"] == fold["train_filenames"] and metadata["selection_ids"] == expected_selection_ids and metadata["test_ids"] == fold["test_filenames"], "Exported model split differs")
                    require(metadata["selection_sha256"] == file_hash(directory / "selection.json") and metadata["temperature"] == calibration["temperature"], "Model calibration/selection binding changed")
                    require(metadata["seed"] == record["seed"] and metadata["parameters"] == selection["selected_parameters"], "Model seed/parameters changed")
                    model_path = metadata_path.parent / metadata["model_file"]
                    require(file_hash(model_path) == metadata["model_sha256"] == record["model_sha256"], "Model weights changed")
                    with np.load(model_path, allow_pickle=False) as saved:
                        for name, expected_values in expected_preprocessing.items():
                            actual_values = saved["preprocessor__" + name]
                            require(actual_values.shape == expected_values.shape, "Preprocessing dimension differs")
                            error = float(np.max(np.abs(actual_values - expected_values)))
                            preprocessing_error = max(preprocessing_error, error)
                            require(error <= 1e-10, "Preprocessor was not fitted exactly on current training values")
                    if spec["head"] in {"mlp", "tcn"}:
                        history = metadata["training_history"]
                        require(history["epochs"] == selection["selected_parameters"]["epochs"] == len(history["training_loss"]) and history["early_stopping"] is False and np.isfinite(history["training_loss"]).all(), "Fixed neural training epoch/loss history differs")
                    model_count += 1
                checked.append({"task": task["task"], "model_id": spec["model_id"], "fold": fold["outer_fold"], "selected_candidate": selected_index, "seeds": seeds})
    if require_complete:
        require(not missing and len(checked) == 126, "Training audit requires all 126 frozen task/fold/model groups")
    return {"status": "passed" if not missing else "partial_completed_artifacts_passed", "completed_groups_checked": len(checked), "exported_models_checked": model_count,
            "maximum_independent_metric_error": metric_error, "maximum_train_only_preprocessing_error": preprocessing_error,
            "calibration_optimizer_endpoint_convergence_checks": calibration_boundary_checks,
            "missing_group_count": len(missing), "checked": checked, "scope": "Candidate/selection scores, seed means, split provenance and final fitted preprocessing; held-out predictions require a later audit."}


def verify_global_selection(run_path):
    run_path = Path(run_path)
    protocol, frozen = read_json(run_path / "protocol.json"), read_json(run_path / "selection_freeze.json")
    require(frozen["protocol_sha256"] == file_hash(run_path / "protocol.json") and frozen["all_model_groups"] == 14 and frozen["all_task_fold_models"] == 126, "Global selection protocol/counts changed")
    require(frozen["test_evaluated_by_v2_before_this_freeze"] is False and frozen["neural_seeds_all_retained"] == protocol["seeds"], "Global selection test/seed contract changed")
    records = {(row["task"], row["fold"], row["model_id"]): row for row in frozen["records"]}
    require(len(records) == len(frozen["records"]) == 126, "Global selection record inventory differs")
    selected = []
    for task in protocol["tasks"]:
        for fold in task["folds"]:
            candidates = []
            for order, spec in enumerate(protocol["model_specs"]):
                record = records[(task["task"], fold["outer_fold"], spec["model_id"])]
                path = run_path / record["trained_selection"]
                require(file_hash(path) == record["trained_selection_sha256"] and file_hash(path.parent / "completed.json") == record["completed_sha256"], "Global selection trained artifact changed")
                metric = read_json(path)["primary_selection_metrics"]
                candidates.append(((-round(metric["macro_f1"], 12), round(metric["log_loss"], 12), order), spec["model_id"], metric))
            _, expected_model, expected_metrics = min(candidates)
            choice = frozen["selected_primary"][task["task"]][str(fold["outer_fold"])]
            require(choice["model_id"] == expected_model and choice["selection_metrics"] == expected_metrics, "Global primary family does not follow frozen selection metrics")
            selected.append({"task": task["task"], "fold": fold["outer_fold"], "model_id": expected_model})
    for name, expected_hash in frozen["feature_freezes"].items():
        require(file_hash(run_path / "feature_freezes" / name) == expected_hash, "Global feature freeze changed")
    return {"status": "passed", "selection_freeze_sha256": file_hash(run_path / "selection_freeze.json"), "selected_primary": selected, "all_model_groups": 14, "task_fold_model_groups": 126}


def _replay_numeric_model(metadata_path, values):
    """Replay exported arrays directly, without the production model loader."""
    import numpy as np
    metadata_path = Path(metadata_path)
    metadata = read_json(metadata_path)
    weights_path = metadata_path.parent / metadata["model_file"]
    require(file_hash(weights_path) == metadata["model_sha256"], "Numeric model weight hash changed")
    with np.load(weights_path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    median, mean, scale = [arrays["preprocessor__" + name] for name in ("median", "mean", "scale")]
    def normalized(x):
        x = np.asarray(x, dtype=float)
        return (np.where(np.isnan(x), median, x) - mean) / scale
    head = metadata["head"]
    if head == "linear":
        logits = normalized(values) @ arrays["coefficients"].T + arrays["intercept"]
    elif head == "svm":
        from scipy.spatial.distance import cdist
        x = normalized(values)
        logits = np.empty((len(x), 3))
        for category in range(3):
            first, last = arrays["support_offsets"][category:category+2]
            distance = cdist(x, arrays["support_vectors"][first:last], metric="sqeuclidean")
            logits[:, category] = np.exp(-arrays["gamma"][category] * distance) @ arrays["dual_coefficients"][first:last] + arrays["intercept"][category]
    else:
        import torch
        import torch.nn.functional as fn
        torch.set_num_threads(2)
        weights = {key.removeprefix("state__"): torch.from_numpy(value) for key, value in arrays.items() if key.startswith("state__")}
        with torch.inference_mode():
            if head == "mlp":
                hidden = fn.relu(fn.linear(torch.from_numpy(normalized(values).astype(np.float32)), weights["0.weight"], weights["0.bias"]))
                logits = fn.linear(hidden, weights["3.weight"], weights["3.bias"]).numpy().astype(float)
            else:
                require(head == "tcn", "Unsupported exported head")
                result = []
                for sequence in values:
                    if len(sequence) > 64:
                        bounds = np.linspace(0, len(sequence), 65, dtype=int)
                        sequence = np.stack([sequence[a:b].mean(0) for a, b in zip(bounds[:-1], bounds[1:])])
                    x = torch.from_numpy(normalized(sequence).astype(np.float32).T[None])
                    hidden = fn.relu(fn.conv1d(x, weights["project.weight"], weights["project.bias"]))
                    for index, dilation in enumerate(metadata["parameters"]["dilations"]):
                        update = fn.relu(fn.conv1d(hidden, weights[f"blocks.{index}.weight"], weights[f"blocks.{index}.bias"], padding=dilation, dilation=dilation))
                        hidden = hidden + update
                    result.append(fn.linear(hidden.mean(2), weights["output.weight"], weights["output.bias"])[0].numpy())
                logits = np.asarray(result, dtype=float)
    require(logits.shape == (len(values), 3) and np.isfinite(logits).all(), "Independent model replay produced invalid logits")
    return _softmax(logits, metadata["temperature"]), _softmax(logits)


def _load_v1_bootstrap_auditor():
    import importlib.util
    path = ROOT / "tools/audit_context_training.py"
    spec = importlib.util.spec_from_file_location("independent_context_bootstrap_reuse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.bootstrap_from_group_sums


def verify_evaluation(root, run_path):
    import numpy as np
    from threadpoolctl import threadpool_limits
    root, run_path = Path(root).resolve(), Path(run_path)
    protocol, global_report = read_json(run_path / "protocol.json"), read_json(run_path / "report.json")
    frozen = read_json(run_path / "selection_freeze.json")
    protocol_hash, selection_hash = file_hash(run_path / "protocol.json"), file_hash(run_path / "selection_freeze.json")
    require(global_report["status"] == "complete" and global_report["protocol_sha256"] == protocol_hash and global_report["selection_freeze_sha256"] == selection_hash, "Final benchmark protocol/freeze binding changed")
    bootstrap = _load_v1_bootstrap_auditor()
    tasks_checked, total_rows, maximum_replay_error, maximum_metric_error, maximum_bootstrap_error = [], 0, 0., 0., 0.
    with threadpool_limits(limits=2):
        for task in protocol["tasks"]:
            task_name = task["task"]
            task_path = run_path / "tasks" / task_name
            report = read_json(task_path / "report.json")
            require(file_hash(task_path / "report.json") == global_report["tasks"][task_name]["sha256"] and file_hash(task_path / "predictions.jsonl") == report["prediction_sha256"], "Task report/prediction bytes changed")
            rows = read_jsonl(task_path / "predictions.jsonl")
            ids = task["ids"] if task["dataset"] == "cat" else task["folds"][0]["test_filenames"]
            task_index = {name: index for index, name in enumerate(task["ids"])}
            labels = np.array([task["labels"][task_index[name]] for name in ids])
            groups = [task["groups"][task_index[name]] for name in ids]
            id_index = {name: index for index, name in enumerate(ids)}
            by_key = {(row["model_id"], row["seed"], row["source_id"]): row for row in rows}
            require(len(by_key) == len(rows) == report["prediction_rows"] == len(ids) * 27, "Prediction row inventory/duplicates differ")
            fold_by_id = {name: fold["outer_fold"] for fold in task["folds"] for name in fold["test_filenames"]}
            for row in rows:
                require(row["source_id"] in id_index and row["fold"] == fold_by_id[row["source_id"]], "Prediction source or fold differs")
                require(row["class_order"] == task["class_order"] and row["true_label"] == task["class_order"][labels[id_index[row["source_id"]]]], "Prediction truth or class order changed")
                require(row["protocol_sha256"] == protocol_hash and row["selection_freeze_sha256"] == selection_hash, "Prediction protocol/freeze binding changed")
                verify_probability_vector(row["probabilities"], task["class_order"])
            all_predictions, primary_predictions = {}, {}
            for spec in protocol["model_specs"]:
                model_id = spec["model_id"]
                seeds = protocol["seeds"] if spec["head"] in {"mlp", "tcn"} else [protocol["deterministic_head_seed"]]
                model_rows = [row for row in rows if row["model_id"] == model_id]
                if len(seeds) > 1:
                    verify_seed_ensemble(model_rows, seeds, expected_ids=ids)
                feature_ids, feature_values = _read_feature_values(root, task["dataset"], spec["feature"])
                features_by_id = {name: index for index, name in enumerate(feature_ids)}
                for fold in task["folds"]:
                    trained_path = task_path / "models" / model_id / f"fold_{fold['outer_fold']}" / "trained_selection.json"
                    trained = read_json(trained_path)
                    test_ids = fold["test_filenames"]
                    values = [feature_values[features_by_id[name]] for name in test_ids]
                    if spec["head"] != "tcn":
                        values = np.asarray(values)
                    for record in trained["model_records"]:
                        probabilities, uncalibrated = _replay_numeric_model(run_path / record["metadata_path"], values)
                        for index, name in enumerate(test_ids):
                            row = by_key[(model_id, record["seed"], name)]
                            require(row["model_artifact"] == record["metadata_path"] and row["model_sha256"] == record["model_sha256"], "Prediction model artifact differs")
                            error = float(max(np.max(np.abs(probabilities[index] - row["probabilities"])), np.max(np.abs(uncalibrated[index] - row["uncalibrated_probabilities"])) ))
                            maximum_replay_error = max(maximum_replay_error, error)
                            tolerance = 2e-5 if spec["head"] in {"mlp", "tcn"} else 1e-9
                            require(error <= tolerance and np.argmax(probabilities[index]) == np.argmax(row["probabilities"]), "Independent numeric replay differs from exported predictions")
                for seed in seeds:
                    all_predictions[f"{model_id}__seed_{seed}"] = np.array([by_key[(model_id, seed, name)]["probabilities"] for name in ids])
                primary_seed = "ensemble" if len(seeds) > 1 else seeds[0]
                primary = np.array([by_key[(model_id, primary_seed, name)]["probabilities"] for name in ids])
                all_predictions[model_id] = primary
                primary_predictions[model_id] = primary
            selected_name = "nested_selected" if task["dataset"] == "cat" else "validation_selected"
            selected = np.array([by_key[(selected_name, "ensemble", name)]["probabilities"] for name in ids])
            for name in ids:
                expected_model = frozen["selected_primary"][task_name][str(fold_by_id[name])]["model_id"]
                row = by_key[(selected_name, "ensemble", name)]
                require(row["selected_model_id"] == expected_model and np.array_equal(selected[id_index[name]], primary_predictions[expected_model][id_index[name]]), "Frozen selected pipeline was changed after test results")
            all_predictions[selected_name] = primary_predictions[selected_name] = selected
            prior = np.empty((len(ids), 3), dtype=float)
            for fold in task["folds"]:
                counts = np.bincount([task["labels"][task_index[name]] for name in fold["train_filenames"]], minlength=3)
                probabilities = (counts + 1) / (counts.sum() + 3)
                prior[[id_index[name] for name in fold["test_filenames"]]] = probabilities
            all_predictions["training_prior"] = primary_predictions["training_prior"] = prior
            if task["dataset"] == "cat":
                original_rows = read_jsonl(root / "runs/catmeows_context_v1/oof_predictions.jsonl")
                for feature in ("acoustic", "panns"):
                    by_id = {row["filename"]: row for row in original_rows if row["model"] == feature}
                    all_predictions["v1_" + feature] = primary_predictions["v1_" + feature] = np.array([by_id[name]["probabilities"] for name in ids])
            else:
                original_rows = read_jsonl(root / "runs/dog_emotion_v1/test_predictions.jsonl")
                for feature in ("acoustic", "panns"):
                    by_id = {row["audio_id"]: row for row in original_rows if row["task"] == task["breed"] + "_" + task["attribute"] and row["family"] == feature}
                    all_predictions["v1_" + feature] = primary_predictions["v1_" + feature] = np.array([by_id[name]["probabilities"] for name in ids])
            require(set(all_predictions) == set(report["model_metrics"]), "Reported model metric inventory differs")
            counts = Counter(groups)
            owner_weights = np.array([1. / counts[group] for group in groups])
            for name, p in all_predictions.items():
                metrics = report["model_metrics"][name]
                maximum_metric_error = max(maximum_metric_error, _metric_error(metrics["clip_weighted"], independent_metrics(labels, p)))
                if task["dataset"] == "cat":
                    maximum_metric_error = max(maximum_metric_error, _metric_error(metrics["owner_equal_weighted"], independent_metrics(labels, p, owner_weights)))
                    for group in counts:
                        mask = np.array(groups) == group
                        maximum_metric_error = max(maximum_metric_error, _metric_error(metrics["by_group"][group], independent_metrics(labels[mask], p[mask])))
                    for fold in task["folds"]:
                        mask = np.isin(ids, fold["test_filenames"])
                        for weighting, weights in (("clip_weighted", None), ("owner_equal_weighted", owner_weights[mask])):
                            maximum_metric_error = max(maximum_metric_error, _metric_error(metrics["by_fold"][str(fold["outer_fold"])][weighting], independent_metrics(labels[mask], p[mask], weights)))
            independent_samples = {name: bootstrap(labels, p, groups, seed=protocol["bootstrap"]["seed"], repetitions=protocol["bootstrap"]["repetitions"]) for name, p in primary_predictions.items()}
            for weighting, uncertainty in report["uncertainty"].items():
                with np.load(task_path / f"bootstrap_{weighting}.npz", allow_pickle=False) as saved:
                    metric_names = saved["metric_names"].tolist()
                    for name, result in independent_samples.items():
                        matrix = np.column_stack([result[weighting][metric] for metric in metric_names])
                        error = float(np.max(np.abs(matrix - saved[name])))
                        maximum_bootstrap_error = max(maximum_bootstrap_error, error)
                        require(error <= 1e-10, "Independent paired bootstrap samples differ")
                        for index, metric in enumerate(metric_names):
                            expected_interval = np.quantile(matrix[:, index], [.025, .975])
                            require(np.max(np.abs(expected_interval - uncertainty["intervals"][name][metric])) <= 1e-10, "Bootstrap metric interval differs")
                    for pair, intervals in uncertainty["paired_difference_intervals"].items():
                        first, second = pair.split("_minus_")
                        for metric in metric_names:
                            expected_interval = np.quantile(independent_samples[first][weighting][metric] - independent_samples[second][weighting][metric], [.025, .975])
                            require(np.max(np.abs(expected_interval - intervals[metric])) <= 1e-10, "Paired model difference interval differs")
            for model_id, stability in report["neural_seed_stability"].items():
                require([row["seed"] for row in stability["all_seeds"]] == protocol["seeds"] and stability["test_seed_selection_performed"] is False, "Seed stability inventory/test selection differs")
                weighting = "owner_equal_weighted" if task["dataset"] == "cat" else "clip_weighted"
                for metric in ("macro_f1", "balanced_accuracy", "accuracy", "log_loss", "brier_score", "ece"):
                    scores = [report["model_metrics"][f"{model_id}__seed_{seed}"][weighting][metric] for seed in protocol["seeds"]]
                    require(abs(np.mean(scores) - stability["mean"][metric]) <= 1e-10 and abs(np.std(scores) - stability["standard_deviation_population"][metric]) <= 1e-10, "Reported seed mean/spread differs")
            total_rows += len(rows)
            tasks_checked.append({"task": task_name, "source_count": len(ids), "prediction_rows": len(rows), "metric_series_checked": len(all_predictions), "bootstrap_model_series_checked": len(primary_predictions)})
    require(total_rows == 22437, "Full V2 prediction inventory differs")
    return {"status": "passed", "prediction_rows_checked": total_rows, "tasks": tasks_checked,
            "maximum_independent_numeric_replay_probability_error": maximum_replay_error, "maximum_metric_error": maximum_metric_error,
            "maximum_bootstrap_sample_error": maximum_bootstrap_error, "scope": "All numeric model replays, predictions, selection pipeline, seed summaries, metrics and 2000-draw paired bootstrap samples/intervals."}


def verify_stability_evaluation(root, output, run_path):
    import numpy as np
    root, output, run_path = Path(root).resolve(), Path(output), Path(run_path)
    report, rows = read_json(output / "report.json"), read_jsonl(output / "predictions.jsonl")
    protocol = read_json(root / "configs/affect_stability_v2.json")
    benchmark = read_json(run_path / "protocol.json")
    selection = read_json(run_path / "selection_freeze.json")
    index = read_json(root / "data/affect_stability_v2/index.json")
    require(report["status"] == "complete" and report["all_declared_samples_retained"] is True and report["failed_feature_records"] == report["failed_inference_records"] == 0, "Stability completion/failure contract differs")
    require(report["protocol_sha256"] == file_hash(root / "configs/affect_stability_v2.json") and report["feature_index_sha256"] == file_hash(root / "data/affect_stability_v2/index.json") and report["model_selection_freeze_sha256"] == file_hash(run_path / "selection_freeze.json"), "Stability protocol/cache/model freeze changed")
    require(report["predictions_sha256"] == file_hash(output / "predictions.jsonl") and report["predictions_count"] == len(rows) == 21060 and report["fixed_source_count"] == len(protocol["rows"]) == 180, "Stability fixed row/sample inventory changed")
    by_key = {(row["task"], row["model_id"], row["seed"], row["condition"], row["source_id"]): row for row in rows}
    require(len(by_key) == len(rows), "Duplicate stability prediction")
    feature_index = {(row["species"], row["audio_id"], row["condition"]): row for row in index["records"]}
    tasks_checked, total_expected, maximum_metric_error, maximum_ensemble_error = [], 0, 0., 0.
    parity, trained_cache = {}, {}
    metric_aliases = {"prediction_flip_rate": "flip_rate", "mean_probability_l1": "mean_probability_l1_sum", "mean_confidence_change": "mean_confidence_change",
                      "clean_accuracy": "clean_accuracy", "transformed_accuracy": "perturbed_accuracy", "accuracy_change": "accuracy_change",
                      "clean_macro_f1": "clean_macro_f1", "transformed_macro_f1": "perturbed_macro_f1", "macro_f1_change": "macro_f1_change",
                      "wrong_to_different_wrong_rate": "wrong_to_different_wrong_rate", "unchanged_prediction_rate": "unchanged_prediction_rate"}
    for task in benchmark["tasks"]:
        name, dataset = task["task"], task["dataset"]
        sources = [row for row in protocol["rows"] if row["species"] == dataset and (dataset == "cat" or row["breed"] == task["breed"])]
        task_report = report["tasks"][name]
        require(task_report["fixed_source_count"] == len(sources) and task_report["fixed_source_ids"] == [row["audio_id"] for row in sources] and task_report["failed_inference_count"] == 0, "Task stability denominator or membership changed")
        source_map = {row["audio_id"]: row for row in sources}
        labels = np.array([task["class_order"].index(row["class_label"] if dataset == "cat" else row[task["attribute"]]) for row in sources])
        reference_rows = read_jsonl(run_path / "tasks" / name / "predictions.jsonl")
        references = {(row["model_id"], str(row["seed"]), row["source_id"]): row for row in reference_rows}
        expected_models = {spec["model_id"] for spec in benchmark["model_specs"]}
        selected_name = "nested_selected" if dataset == "cat" else "validation_selected"
        require(set(task_report["model_results"]) == expected_models | {selected_name}, "Stability model inventory differs")
        for spec in benchmark["model_specs"]:
            model_id = spec["model_id"]
            seeds = benchmark["seeds"] if spec["head"] in {"mlp", "tcn"} else [benchmark["deterministic_head_seed"]]
            output_seeds = [*map(str, seeds), "primary"] if len(seeds) > 1 else ["primary"]
            require(set(task_report["model_results"][model_id]) == {*map(str, seeds), "primary"}, "Reported stability seed inventory differs")
            for seed_result in task_report["model_results"][model_id].values():
                require(set(seed_result) == set(protocol["conditions"]), "Reported stability condition inventory differs")
            for condition in protocol["conditions"]:
                for seed in output_seeds:
                    observed = [by_key[(name, model_id, seed, condition, row["audio_id"])] for row in sources]
                    total_expected += len(observed)
                    clean = np.array([row["clean_probabilities"] for row in observed])
                    perturbed = np.array([row["perturbed_probabilities"] for row in observed])
                    reference_seed = ("ensemble" if len(seeds) > 1 else str(seeds[0])) if seed == "primary" else seed
                    for position, row in enumerate(observed):
                        source = source_map[row["source_id"]]
                        verify_probability_vector(row["clean_probabilities"], task["class_order"])
                        verify_probability_vector(row["perturbed_probabilities"], task["class_order"])
                        require(row["status"] == "complete" and row["source_wav_sha256"] == source["file_sha256"] and row["group"] == source["group"] and row["true_label"] == task["class_order"][labels[position]] and row["class_order"] == task["class_order"], "Stability row source/truth/status differs")
                        feature = feature_index[(dataset, row["source_id"], condition)]
                        require(row["transformed_float32_sha256"] == feature["waveform_audit"]["transformed_float32_sha256"] and row["feature_file"] == feature["features_file"], "Stability row transformed waveform binding differs")
                        fold = source["outer_fold"] if dataset == "cat" else "official"
                        model_key = name, model_id, fold
                        if model_key not in trained_cache:
                            trained_cache[model_key] = read_json(run_path / "tasks" / name / "models" / model_id / f"fold_{fold}" / "trained_selection.json")
                        trained = trained_cache[model_key]
                        expected_artifacts = [item["metadata_path"] for item in trained["model_records"] if seed == "primary" or str(item["seed"]) == seed]
                        require(row["model_artifacts"] == expected_artifacts, "Stability row used the wrong outer model or seed")
                        reference = references[(model_id, reference_seed, row["source_id"])]["probabilities"]
                        error = float(np.max(np.abs(clean[position] - reference)))
                        parity[spec["feature"]] = max(parity.get(spec["feature"], 0), error)
                        require(error <= 2e-5 and np.argmax(clean[position]) == np.argmax(reference), "Stability clean replay differs from benchmark prediction")
                        if seed == "primary" and len(seeds) > 1:
                            for field in ("clean_probabilities", "perturbed_probabilities"):
                                expected = np.mean([by_key[(name, model_id, str(value), condition, row["source_id"])][field] for value in seeds], axis=0)
                                ensemble_error = float(np.max(np.abs(expected - row[field])))
                                maximum_ensemble_error = max(maximum_ensemble_error, ensemble_error)
                                require(ensemble_error <= 1e-12, "Stability primary omitted or selected a neural seed")
                    for report_seed in ([seed, str(seeds[0])] if len(seeds) == 1 else [seed]):
                        reported_weightings = task_report["model_results"][model_id][report_seed][condition]
                        require(set(reported_weightings) == ({"clip_equal", "owner_equal"} if dataset == "cat" else {"clip_equal"}), "Stability metric weighting inventory differs")
                        for weighting, actual in reported_weightings.items():
                            expected = paired_stability_metrics(labels, clean, perturbed, [row["group"] for row in sources] if weighting == "owner_equal" else None)
                            require(actual["count"] == len(sources) and actual["weighting"] == weighting and actual["probability_l1_range"] == [0, 2], "Stability metric denominator/definition differs")
                            for field, alias in metric_aliases.items():
                                error = abs(actual[field] - expected[alias])
                                maximum_metric_error = max(maximum_metric_error, error)
                                require(error <= 1e-10, "Independent stability metric differs")
                            require(actual["transition_clip_counts"] == expected["transition_clip_counts"], "Stability error-transition counts differ")
                            require(max(abs(actual["transition_mass"][key] - value) for key, value in expected["transition_mass"].items()) <= 1e-10, "Stability weighted error-transition masses differ")
        for condition in protocol["conditions"]:
            observed = [by_key[(name, selected_name, "primary", condition, row["audio_id"])] for row in sources]
            total_expected += len(observed)
            for row in observed:
                source = source_map[row["source_id"]]
                fold = source["outer_fold"] if dataset == "cat" else "official"
                chosen = selection["selected_primary"][name][str(fold)]["model_id"]
                require(row["selected_model_id"] == chosen and row["status"] == "complete", "Stability family selection changed")
                original = by_key[(name, chosen, "primary", condition, row["source_id"])]
                require(all(row[field] == original[field] for field in ("source_wav_sha256", "group", "true_label", "class_order")), "Selected stability row metadata differs from frozen family")
                require(row["clean_probabilities"] == original["clean_probabilities"] and row["perturbed_probabilities"] == original["perturbed_probabilities"], "Stability selected-pipeline values differ from frozen family")
            clean = np.array([row["clean_probabilities"] for row in observed])
            perturbed = np.array([row["perturbed_probabilities"] for row in observed])
            reported_weightings = task_report["model_results"][selected_name]["primary"][condition]
            require(set(reported_weightings) == ({"clip_equal", "owner_equal"} if dataset == "cat" else {"clip_equal"}), "Selected stability weighting inventory differs")
            for weighting, actual in reported_weightings.items():
                expected = paired_stability_metrics(labels, clean, perturbed, [row["group"] for row in sources] if weighting == "owner_equal" else None)
                require(actual["count"] == len(sources) and actual["weighting"] == weighting and actual["probability_l1_range"] == [0, 2], "Selected stability metric denominator differs")
                for field, alias in metric_aliases.items():
                    error = abs(actual[field] - expected[alias])
                    maximum_metric_error = max(maximum_metric_error, error)
                    require(error <= 1e-10, "Selected-pipeline stability metric differs")
                require(actual["transition_clip_counts"] == expected["transition_clip_counts"], "Selected-pipeline stability transitions differ")
                require(max(abs(actual["transition_mass"][key] - value) for key, value in expected["transition_mass"].items()) <= 1e-10, "Selected stability weighted transition masses differ")
        tasks_checked.append({"task": name, "fixed_sources": len(sources), "models_including_frozen_selection": 15, "conditions": 3})
    require(total_expected == len(rows), "Stability output contains undeclared extras or omissions")
    require(set(parity) == set(report["clean_prediction_parity_max_abs_error_by_feature"]) and max(abs(value - report["clean_prediction_parity_max_abs_error_by_feature"][feature]) for feature, value in parity.items()) <= 1e-12, "Reported clean parity maximum differs")
    return {"status": "passed", "prediction_rows_checked": len(rows), "fixed_sources": 180, "tasks": tasks_checked,
            "maximum_independent_metric_error": maximum_metric_error, "maximum_all_seed_probability_mean_error": maximum_ensemble_error,
            "clean_prediction_parity_max_abs_error_by_feature": parity,
            "scope": "All fixed source/model/seed/condition rows, clean parity, artifact references, neural probability means and weighted/unweighted sensitivity metrics; transformed waveform construction audited separately."}


def verify_stability_protocol(root, protocol_path):
    """Recompute frozen hash selection and original audio hashes independently."""
    root, protocol_path = Path(root).resolve(), Path(protocol_path)
    protocol = read_json(protocol_path)
    payload = {key: value for key, value in protocol.items() if key not in {"frozen_at_utc", "content_sha256"}}
    actual_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    require(actual_hash == protocol["content_sha256"], "Frozen stability content hash changed")
    require(protocol["selection_salt"] == "affect-v2-sensitivity-20261016", "Stability selection salt changed")
    require(protocol["per_cat_owner_group"] == 10 and protocol["per_dog_breed_test"] == 40, "Stability sample budget changed")
    require(protocol["conditions"] == ["gain_half", "white_noise_snr25", "silence_100ms_each_side"], "Stability transformation inventory changed")
    policy = protocol["policy"]
    require(policy["fit_or_select_on_perturbations"] is False and policy["replace_failed_sample"] is False, "Stability outcomes can influence model/sample selection")
    require(policy["gain"] == .5 and policy["noise_snr_db"] == 25 and policy["silence_seconds_each_side"] == .1, "Stability transformation parameters changed")
    sources = {"cat_protocol": root / "runs/catmeows_context_v1/protocol.json",
               "cat_manifest": root / "data/catmeows_research/manifest.jsonl",
               "dog_manifest": root / "data/emotionalcanines_research/clean_manifest.jsonl"}
    for name, path in sources.items():
        require(file_hash(path) == protocol["source_sha256"][name], f"Stability source changed: {name}")
    cat_protocol = read_json(sources["cat_protocol"])
    included = set(cat_protocol["included_filenames"])
    cats = [row for row in read_jsonl(sources["cat_manifest"]) if row["filename"] in included]
    dogs = [row for row in read_jsonl(sources["dog_manifest"]) if row["split"] == "test"]
    expected = {}
    cat_folds = {name: fold["outer_fold"] for fold in cat_protocol["outer_folds"] for name in fold["test_filenames"]}
    for species, rows, group_field, id_field, limit in (("cat", cats, "owner_component", "filename", 10), ("dog", dogs, "breed", "audio_id", 40)):
        groups = defaultdict(list)
        for row in rows:
            groups[row[group_field]].append(row)
        for group, members in groups.items():
            ranked = sorted(members, key=lambda row: (hashlib.sha256((protocol["selection_salt"] + "|" + row[id_field]).encode()).hexdigest(), row[id_field]))
            for row in ranked[:limit]:
                expected[(species, row[id_field])] = (row, group)
    observed = {(row["species"], row["audio_id"]): row for row in protocol["rows"]}
    require(len(observed) == len(protocol["rows"]), "Duplicate stability sample")
    require(set(observed) == set(expected), "Frozen stability sample differs from label-independent hash ranking")
    for key, (source, group) in expected.items():
        row = observed[key]
        require(row["group"] == group and row["file_sha256"] == source["file_sha256"], "Stability source/group metadata differs")
        path = root / row["path"]
        if key[0] == "cat":
            require(row["outer_fold"] == cat_folds[key[1]] and row["class_label"] == source["context_code"], "Stability cat fold or target changed")
            require(row["archive_member"] == source["archive_member"], "Stability cat archive member changed")
            with zipfile.ZipFile(path) as archive:
                actual_source_hash = hashlib.sha256(archive.read(row["archive_member"])).hexdigest()
        else:
            require(row["arousal"] == source["arousal"] and row["valence"] == source["valence"] and row["breed"] == source["breed"], "Stability canine labels or breed changed")
            require(path.resolve() == Path(source["local_path"]).resolve(), "Stability canine source path changed")
            actual_source_hash = file_hash(path)
        require(actual_source_hash == row["file_sha256"], "Original stability source audio hash changed")
    counts = {"cat": sum(key[0] == "cat" for key in expected), "dog": sum(key[0] == "dog" for key in expected), "cat_groups": len({group for (species, _), (_, group) in expected.items() if species == "cat"})}
    require(protocol["counts"] == counts, "Stability declared sample counts differ")
    return {"status": "passed", "protocol_content_sha256": actual_hash, "protocol_file_sha256": file_hash(protocol_path), "counts": counts,
            "original_audio_files_verified": len(expected), "independent_hash_selection_identical": True, "cat_outer_models_match_v1_test_folds": True,
            "scope": "Frozen protocol and source files; no transformed inference or final failure-denominator audit yet."}


def main():
    import argparse
    from datetime import datetime, timezone
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stability-protocol", type=Path)
    parser.add_argument("--preservation-manifest", type=Path)
    parser.add_argument("--benchmark-protocol", type=Path)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--dataset", choices=("cat", "dog", "all"), default="all")
    parser.add_argument("--training-run", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--global-selection", type=Path)
    parser.add_argument("--evaluation-run", type=Path)
    parser.add_argument("--stability-evaluation", type=Path)
    parser.add_argument("--stability-model-run", type=Path, default=ROOT / "runs/affect_benchmark_v2")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if all(value is None for value in (args.stability_protocol, args.preservation_manifest, args.benchmark_protocol, args.feature_root, args.training_run, args.global_selection, args.evaluation_run, args.stability_evaluation)):
        parser.error("Provide a protocol, preservation manifest or feature root")
    result = {"audit_provenance": {"schema_version": "independent-affect-benchmark-review-v2", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "audit_tool_sha256": file_hash(__file__), "audit_tests_sha256": file_hash(ROOT / "tests/test_affect_benchmark_review_v2.py"),
              "independent_v1_bootstrap_tool_sha256": file_hash(ROOT / "tools/audit_context_training.py"),
              "python_version": sys.version.split()[0], "read_only_sources": True}}
    if args.stability_protocol:
        result["stability_protocol"] = verify_stability_protocol(args.root, args.stability_protocol)
    if args.preservation_manifest:
        result["v1_preservation"] = verify_preserved_files(args.root, args.preservation_manifest)
    if args.benchmark_protocol:
        result["benchmark_protocol"] = verify_benchmark_protocol(args.root, args.benchmark_protocol)
    if args.feature_root:
        result["feature_caches"] = {dataset: verify_feature_caches(args.root, args.feature_root, dataset) for dataset in (("cat", "dog") if args.dataset == "all" else (args.dataset,))}
    if args.training_run:
        result["training_artifacts"] = verify_training_artifacts(args.root, args.training_run, require_complete=args.require_complete)
    if args.global_selection:
        result["global_selection"] = verify_global_selection(args.global_selection)
    if args.evaluation_run:
        result["evaluation"] = verify_evaluation(args.root, args.evaluation_run)
    if args.stability_evaluation:
        result["stability_evaluation"] = verify_stability_evaluation(args.root, args.stability_evaluation, args.stability_model_run)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()

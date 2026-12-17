"""Train/validate/select first; test is an explicit, single final evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from .features import FeatureConfig, FeatureExtractor, PROJECT_ROOT, file_sha256, load_audio, object_sha256, pcm_sha256
from .model import BirdClassifier, ModelConfig, select_rejection_threshold, inference_source_hashes
from .labels import CANONICAL_TYPES
from .splitting import audit_split, core_type, grouped_split, leakage_groups, split_digest, TYPE_POLICY


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_manifest(path, *, project_root=PROJECT_ROOT):
    """Verify real audio identity before splitting, then deduplicate exact PCM."""
    rows, skipped, seen_ids, seen_audio = [], [], set(), {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("id", "species", "types", "audio_path"):
            if key not in row:
                raise ValueError(f"Manifest line {line_number} missing {key}")
        row["id"] = str(row["id"])
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate recording ID: {row['id']}")
        seen_ids.add(row["id"])
        if not isinstance(row["types"], list) or any(not isinstance(x, str) for x in row["types"]):
            raise ValueError("types must be a list of canonical strings")
        if set(row["types"]) - set(CANONICAL_TYPES):
            raise ValueError(f"Unknown canonical type for {row['id']}; preserve it in unmapped_types")
        if not isinstance(row.get("negative_types", []), list):
            raise ValueError("negative_types must be a list")
        if set(row["types"]) & set(row.get("negative_types", [])):
            raise ValueError(f"Conflicting positive/negative types for {row['id']}")
        if not isinstance(row["species"], str) or not row["species"].strip():
            raise ValueError("species must be a nonempty scientific-name string")
        row["types"] = sorted(set(row["types"]))
        audio_path = Path(row["audio_path"])
        if not audio_path.is_absolute():
            audio_path = Path(project_root) / audio_path
        audio_path = audio_path.resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Missing audio for {row['id']}: {audio_path}")
        actual_sha = file_sha256(audio_path)
        if row.get("sha256") and row["sha256"] != actual_sha:
            raise ValueError(f"Audio SHA256 mismatch for {row['id']}")
        waveform, rate = load_audio(audio_path)
        row["sha256"] = actual_sha
        if row.get("pcm_sha256"):
            row["source_pcm_sha256"] = row["pcm_sha256"]
        row["pcm_sha256"] = pcm_sha256(waveform, rate)
        row["pcm_hash_policy"] = "sha256(native sample rate + NUL + decoded mono little-endian float32)"
        row["_resolved_audio_path"] = str(audio_path)
        # Keep duplicate recorder/source edges before dedup: otherwise a duplicate
        # uploaded by another recorder could lose a transitive split constraint.
        rows.append(row)
    if not rows:
        raise ValueError("Manifest contains no audio recordings")
    all_groups = leakage_groups(rows)
    unique = []
    for row, group in zip(rows, all_groups):
        row["source_group"] = group
        key = row["pcm_sha256"]
        if key in seen_audio:
            previous = seen_audio[key]
            if previous["species"] != row["species"] or previous["types"] != row["types"]:
                raise ValueError(f"Exact duplicate has conflicting labels: {previous['id']} and {row['id']}")
            skipped.append({"id": row["id"], "duplicate_of": previous["id"], "reason": "exact decoded mono PCM"})
        else:
            seen_audio[key] = row
            unique.append(row)
    return unique, {"input_recordings": len(rows), "unique_recordings": len(unique), "duplicates_removed": skipped,
                    "source_manifest_sha256": file_sha256(path)}


def manifest_identity(records):
    return object_sha256([{k: r.get(k) for k in ("id", "species", "types", "unmapped_types", "negative_types", "types_complete",
                                               "recorder", "source_group", "sha256", "pcm_sha256", "parent_id",
                                               "parent_sha256", "parent_pcm_sha256")}
                          for r in sorted(records, key=lambda row: row["id"])])


def _metrics(truth, prediction, classes):
    if not len(truth):
        return {"status": "not_evaluable", "count": 0}
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    present = sorted(set(truth.tolist()))
    all_labels = sorted(set(classes) | set(present) | set(prediction.tolist()))
    supported_mask = np.isin(truth, classes)
    result = {"status": "evaluated", "count": len(truth),
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1_present_truth_classes": float(f1_score(truth, prediction, labels=present, average="macro", zero_division=0)),
        "balanced_accuracy_present_truth_classes": float(balanced_accuracy_score(truth, prediction)),
        "present_truth_classes": present, "missing_trained_classes": sorted(set(classes) - set(present)),
        "unsupported_truth_count": int((~supported_mask).sum()),
        "supported_truth_accuracy": float(accuracy_score(truth[supported_mask], prediction[supported_mask])) if supported_mask.any() else None,
        "confusion_labels": all_labels, "confusion_matrix": confusion_matrix(truth, prediction, labels=all_labels).tolist()}
    if len(classes) < 2:
        result["limitation"] = "Fewer than two trained classes; apparent accuracy does not establish recognition capability"
    return result


def _decode(scores, classes):
    if not classes:
        return np.full(len(scores), "unknown", dtype=object), np.zeros(len(scores))
    return np.asarray(classes)[scores.argmax(axis=1)], scores.max(axis=1)


def evaluate(model, x, records, *, include_oracle=True, priors=None):
    scores = model.scores(x)
    species_pred, species_confidence = _decode(scores["species"], model.species_classes)
    type_pred, type_confidence = _decode(scores["type"], model.type_classes)
    species_truth = [r["species"] for r in records]
    types = [core_type(r) for r in records]
    labeled = np.asarray([t is not None for t in types])
    type_truth = np.asarray(types, dtype=object)[labeled].tolist()
    result = {"species": _metrics(species_truth, species_pred, model.species_classes),
              "type": _metrics(type_truth, type_pred[labeled], model.type_classes),
              "type_excluded_mixed_or_missing": int((~labeled).sum()),
              "joint_species_and_type_accuracy": float(np.mean((species_pred[labeled] == np.asarray(species_truth)[labeled]) &
                                                                 (type_pred[labeled] == np.asarray(type_truth)))) if labeled.any() else None}
    for task, labels, predicted, confidence, threshold in (
        ("species", species_truth, species_pred, species_confidence, model.thresholds["species"]),
        ("type", type_truth, type_pred[labeled], type_confidence[labeled], model.thresholds["type"])):
        accepted = confidence >= threshold
        result[task]["rejection"] = {"threshold": threshold, "accepted_count": int(accepted.sum()),
            "coverage": float(accepted.mean()) if len(accepted) else None,
            "accepted_accuracy": float(np.mean(predicted[accepted] == np.asarray(labels)[accepted])) if accepted.any() else None,
            "all_count": len(labels)}
    # Per-species results are descriptive, with a separate minimum-support gate.
    group_ids = leakage_groups(records)
    result["type_by_species"] = {}
    for species in sorted(set(species_truth)):
        mask = np.asarray([r["species"] == species and core_type(r) is not None for r in records])
        if not mask.any():
            continue
        selected_records = [r for r, keep in zip(records, mask) if keep]
        count, independent = int(mask.sum()), len({g for g, keep in zip(group_ids, mask) if keep})
        metrics = _metrics([core_type(r) for r in selected_records], type_pred[mask], model.type_classes)
        metrics.update(independent_groups=independent, sufficient_for_report=count >= 10 and independent >= 3)
        if not metrics["sufficient_for_report"]:
            metrics["reporting_warning"] = "Exploratory only: fewer than 10 recordings or 3 independent groups"
        result["type_by_species"][species] = metrics
    result["species_type_cells"] = []
    for species, kind in sorted({(r["species"], core_type(r)) for r in records if core_type(r)}):
        mask = np.asarray([r["species"] == species and core_type(r) == kind for r in records])
        count, independent = int(mask.sum()), len({g for g, keep in zip(group_ids, mask) if keep})
        result["species_type_cells"].append({"species": species, "type": kind, "count": count,
            "independent_groups": independent, "correct_type_count": int(np.sum(type_pred[mask] == kind)),
            "accuracy": float(np.mean(type_pred[mask] == kind)) if count >= 10 and independent >= 3 else None,
            "status": "reportable" if count >= 10 and independent >= 3 else "insufficient_test_support"})
    if include_oracle and labeled.any():
        oracle = model.scores(x, species_override=species_truth)
        oracle_types, _ = _decode(oracle["type"], model.type_classes)
        result["type_with_ground_truth_species_diagnostic"] = _metrics(type_truth, oracle_types[labeled], model.type_classes)
        result["type_with_ground_truth_species_diagnostic"]["usage"] = "Oracle diagnostic only, unavailable at ordinary inference"
    if priors and labeled.any():
        majority = priors["global_type"]
        prior_pred = [priors["species_type"].get(sp, majority) for sp in species_pred[labeled]]
        prior_oracle = [priors["species_type"].get(sp, majority) for sp in np.asarray(species_truth)[labeled]]
        result["type_prior_using_predicted_species"] = _metrics(type_truth, prior_pred, model.type_classes)
        result["type_prior_using_ground_truth_species"] = _metrics(type_truth, prior_oracle, model.type_classes)
        result["global_majority_type_baseline"] = _metrics(type_truth, [majority] * len(type_truth), model.type_classes)
    return result


def validation_objective(metrics, model):
    # No class absent in validation is silently treated as evaluated. A run with
    # missing class coverage is explicitly marked exploratory in the report.
    values = [metrics[task]["macro_f1_present_truth_classes"] for task in ("species", "type")
              if len(getattr(model, task + "_classes")) >= 2 and metrics[task]["count"] > 0]
    return float(np.mean(values)) if values else -1.0


def _training_priors(records):
    global_types = Counter(core_type(r) for r in records if core_type(r))
    species_types = defaultdict(Counter)
    for r in records:
        if core_type(r):
            species_types[r["species"]][core_type(r)] += 1
    choose = lambda counts: sorted(counts, key=lambda label: (-counts[label], label))[0] if counts else "unknown"
    return {"global_type": choose(global_types), "species_type": {sp: choose(counts) for sp, counts in species_types.items()}}


def train(manifest, output, *, project_root=PROJECT_ROOT, feature_config=None, device="cpu", split_file=None,
          regularizations=(.01, .1, 1.0, 10.0), classifiers=("linear",), seed=20261020,
          min_train_count=5, min_train_groups=2, target_accuracy=.85, min_accepted=5,
          evaluate_test=False, progress=print):
    output = Path(output)
    if (output / "model.joblib").exists() or (output / "report.json").exists():
        raise FileExistsError("Run already exists; use a new output directory to preserve the selected model/test record")
    output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    records, data_audit = load_manifest(manifest, project_root=project_root)
    identity = manifest_identity(records)
    (output / "effective_manifest.jsonl").write_text("".join(json.dumps(
        {k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False, sort_keys=True) + "\n"
        for r in records), encoding="utf-8")
    if split_file:
        saved = json.loads(Path(split_file).read_text(encoding="utf-8"))
        if saved.get("dataset_identity") != identity:
            raise ValueError("Fixed split belongs to another dataset/content/label version")
        assignment = saved["assignment"]
        split_audit = audit_split(records, assignment)
    else:
        assignment, split_audit = grouped_split(records, seed=seed)
    split_payload = {"dataset_identity": identity, "assignment": assignment,
                     "assignment_sha256": split_digest(assignment), "audit": split_audit}
    write_json(output / "split.json", split_payload)
    extractor = FeatureExtractor(feature_config, device=device)
    vectors, feature_audit = [], []
    for index, record in enumerate(records):
        vector, audit = extractor.extract_file(record["_resolved_audio_path"], cache_directory=Path(project_root) / "data/feature_cache")
        vectors.append(vector)
        feature_audit.append({"id": record["id"], **audit})
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(records):
            progress(f"features {index+1}/{len(records)} id={record['id']} windows={audit['window_count']}")
    x = np.stack(vectors)
    subsets = {name: np.asarray([assignment[r["id"]] == name for r in records]) for name in ("train", "validation", "test")}
    train_rows = [r for r, keep in zip(records, subsets["train"]) if keep]
    validation_rows = [r for r, keep in zip(records, subsets["validation"]) if keep]
    priors, candidates, best = _training_priors(train_rows), [], None
    for classifier in classifiers:
        for regularization in regularizations:
            config = ModelConfig(classifier=classifier, regularization=float(regularization), condition_on_species=True,
                                 min_train_count=min_train_count, min_train_groups=min_train_groups, seed=seed)
            model = BirdClassifier(config).fit(x[subsets["train"]], train_rows)
            for conditional in (False, True) if model.conditional_heads else (False,):
                model.config.condition_on_species = conditional
                metrics = evaluate(model, x[subsets["validation"]], validation_rows, include_oracle=False, priors=priors)
                objective = validation_objective(metrics, model)
                candidates.append({"config": asdict(model.config), "selection_score": objective, "validation": metrics})
                progress(f"validation {classifier} C={regularization:g} conditional={conditional} macro_f1={objective:.6f}")
                if best is None or objective > best[0] + 1e-12:
                    # Persist the chosen model configuration separately because
                    # conditional selection mutates only a prediction switch.
                    best = (objective, joblib.hash(model), model, conditional, len(candidates) - 1)
    if best is None:
        raise ValueError("No candidate models requested")
    model, conditional = best[2], best[3]
    model.config.condition_on_species = conditional
    scores = model.scores(x[subsets["validation"]])
    thresholds = {}
    for task in ("species", "type"):
        targets = [r["species"] if task == "species" else core_type(r) for r in validation_rows]
        known = np.asarray([value is not None for value in targets])
        threshold, audit = select_rejection_threshold(scores[task][known], [value for value in targets if value is not None],
                                                      getattr(model, task + "_classes"), target_accuracy=target_accuracy,
                                                      min_accepted=min_accepted)
        model.thresholds[task], thresholds[task] = threshold, audit
    model.training_policy["config"] = asdict(model.config)
    model_path = output / "model.joblib"
    artifact = {"schema": "birdcall-model-v1", "model": model, "feature_config": asdict(extractor.config),
                "feature_signature": extractor.signature, "feature_provenance": extractor.provenance,
                "dataset_identity": identity, "split_sha256": split_digest(assignment), "priors": priors,
                "selected_candidate_index": best[4], "inference_source_hashes": inference_source_hashes()}
    joblib.dump(artifact, model_path, compress=3)
    report = {"schema": "birdcall-training-report-v1", "status": "trained_validation_selected",
        "data": data_audit, "dataset_identity": identity, "split": split_payload, "feature_provenance": extractor.provenance,
        "feature_dimension": x.shape[1], "training_support": model.support, "training_policy": model.training_policy,
        "inference_source_hashes": artifact["inference_source_hashes"], "training_source_sha256": file_sha256(__file__),
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "soundfile", "joblib")},
        "selection": {"criterion": "mean validation macro-F1 over evaluable species/type tasks; earliest candidate breaks ties",
                      "selected_candidate_index": best[4], "selected_score": best[0], "candidates": candidates},
        "threshold_selection": thresholds, "validation": evaluate(model, x[subsets["validation"]], validation_rows, priors=priors),
        "test": {"status": "not_evaluated", "reason": "Select feature family/run by validation before finalizing test"},
        "model_sha256": file_sha256(model_path), "elapsed_seconds": time.time() - start,
        "limitations": ["Annotation type recognition is not translation of bird intent, emotional state, or causal behavior.",
                        TYPE_POLICY, "Scores are not calibrated probabilities; OOD rejection is not yet validated.",
                        "Class coverage, sample counts and recorder groups bound any accuracy claim.",
                        "Validation is reused for configuration and rejection threshold selection; test is held out.",
                        "Frozen pretrained encoder data overlap is unknown."]}
    write_json(output / "feature_audit.json", feature_audit)
    write_json(output / "report.json", report)
    if evaluate_test:
        finalize_test(manifest, output, project_root=project_root, device=device, progress=progress)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    return report


def finalize_test(manifest, output, *, project_root=PROJECT_ROOT, device="cpu", progress=print,
                  beats_checkpoint=None, beats_source=None, birdnet_checkpoint=None):
    """Evaluate an already frozen run once; do not refit or choose a threshold."""
    output = Path(output)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    if report["test"]["status"] != "not_evaluated":
        raise RuntimeError("This run already has a final test result; do not retune against that test")
    if file_sha256(output / "model.joblib") != report["model_sha256"]:
        raise ValueError("Selected model artifact changed after validation")
    artifact = joblib.load(output / "model.joblib")
    if artifact.get("inference_source_hashes") != inference_source_hashes():
        raise ValueError("Executable model implementation changed after validation selection")
    records, _ = load_manifest(manifest, project_root=project_root)
    if manifest_identity(records) != artifact["dataset_identity"]:
        raise ValueError("Dataset changed since validation selection")
    assignment = report["split"]["assignment"]
    audit_split(records, assignment)
    if split_digest(assignment) != artifact["split_sha256"]:
        raise ValueError("Saved split changed after validation selection")
    test_rows = [r for r in records if assignment[r["id"]] == "test"]
    config, defaults = dict(artifact["feature_config"]), asdict(FeatureConfig())
    for key, override in (("beats_checkpoint", beats_checkpoint), ("beats_source", beats_source),
                          ("birdnet_checkpoint", birdnet_checkpoint)):
        if override is not None:
            config[key] = str(override)
        elif not Path(config[key]).exists() and Path(defaults[key]).exists():
            config[key] = defaults[key]
    extractor = FeatureExtractor(config, device=device)
    if extractor.signature != artifact["feature_signature"]:
        raise ValueError("Feature extractor differs from the frozen selected model")
    vectors = [extractor.extract_file(r["_resolved_audio_path"], cache_directory=Path(project_root) / "data/feature_cache")[0]
               for r in test_rows]
    test_x, model = np.stack(vectors), artifact["model"]
    scores = model.scores(test_x)
    species_pred, species_conf = _decode(scores["species"], model.species_classes)
    type_pred, type_conf = _decode(scores["type"], model.type_classes)
    groups = leakage_groups(test_rows)
    predictions = [{"id": row["id"], "group": groups[i], "truth_species": row["species"], "truth_type": core_type(row),
                    "predicted_species": str(species_pred[i]), "predicted_type": str(type_pred[i]),
                    "species_score": float(species_conf[i]), "type_score": float(type_conf[i]),
                    "species_accepted": bool(species_conf[i] >= model.thresholds["species"]),
                    "type_accepted": bool(type_conf[i] >= model.thresholds["type"])} for i, row in enumerate(test_rows)]
    prediction_path = output / "test_predictions.jsonl"
    prediction_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in predictions), encoding="utf-8")
    report["test"] = {"status": "final_evaluation_complete", "selection_uses_test": False,
                      "predictions_file": prediction_path.name, "predictions_sha256": file_sha256(prediction_path),
                      **evaluate(model, test_x, test_rows, priors=artifact["priors"])}
    report["status"] = "trained_and_tested_once"
    write_json(output / "report.json", report)
    progress(f"Final test evaluated on {len(test_rows)} recordings. Model and thresholds were not refit.")
    return report["test"]

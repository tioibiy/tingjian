"""Frozen-split research of human-perceived canine affect labels.

Official test labels never enter fitting, scaling, selection or calibration.
The author's HF train/validation/test split is used after excluding every exact
duplicate group. Public dog identities are unavailable for independent audit.
The exported linear models contain numeric arrays only, never pickled objects.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import math
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def context_feature_fingerprint():
    """Hash the feature contract without coupling it to unrelated training code."""
    from . import context_training as context
    source = json.dumps(context.ACOUSTIC_SCHEMA, sort_keys=True, ensure_ascii=False)
    for name in ("_mono_waveform", "acoustic_features", "load_panns_embedding_model", "panns_embedding"):
        source += "\n" + inspect.getsource(getattr(context, name))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def probabilities(logits, temperature=1.0):
    from scipy.special import softmax
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive")
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 3 or not np.isfinite(logits).all():
        raise ValueError("Expected finite three-class logits")
    return softmax(logits / temperature, axis=1)


def metric_summary(y, probs):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss, precision_recall_fscore_support
    y, probs = np.asarray(y, dtype=int), np.asarray(probs, dtype=np.float64)
    if probs.shape != (len(y), 3) or not len(y) or not np.isin(y, [0, 1, 2]).all() or not np.isfinite(probs).all() or np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("Invalid probability table")
    predicted = probs.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=[0, 1, 2], zero_division=0)
    accuracy = float(accuracy_score(y, predicted))
    confidence, correct = probs.max(axis=1), predicted == y
    bins, ece = [], 0.0
    bin_indices = np.minimum((confidence * 10).astype(int), 9)
    for bin_index in range(10):
        lower = bin_index / 10
        mask = bin_indices == bin_index
        count = int(mask.sum())
        row = {"lower": float(lower), "upper": float(lower + .1), "count": count}
        if count:
            row.update(mean_confidence=float(confidence[mask].mean()), accuracy=float(correct[mask].mean()))
            ece += count / len(y) * abs(row["mean_confidence"] - row["accuracy"])
        bins.append(row)
    # A clip-level interval conditional on this fixed set of source recordings.
    # Unknown dogs/videos prevent an identity-cluster uncertainty estimate.
    z, n = 1.959963984540054, len(y)
    center = (accuracy + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"count": n, "accuracy": accuracy, "macro_f1": float(f1_score(y, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicted)), "log_loss": float(log_loss(y, probs, labels=[0, 1, 2])),
            "brier_multiclass": float(np.mean(np.sum((probs - np.eye(3)[y]) ** 2, axis=1))), "ece_10_bins": float(ece),
            "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1, 2]).tolist(), "precision": precision.tolist(),
            "recall": recall.tolist(), "f1": f1.tolist(), "support": support.tolist(), "calibration_bins": bins,
            "accuracy_wilson95_clip_assumption": [center - radius, center + radius],
            "interval_limit": "conditional clip-level interval; not a dog/video-cluster confidence interval"}


def confidence_summary(y, probs, threshold):
    mask = probs.max(axis=1) >= threshold
    return {"threshold": threshold, "accepted": int(mask.sum()), "total": len(y), "coverage": float(mask.mean()),
            "accepted_accuracy": float((probs[mask].argmax(axis=1) == np.asarray(y)[mask]).mean()) if mask.any() else None,
            "meaning": "fixed low-confidence reporting rule, not an open-set detector"}


def fit_linear(x, y, c, class_weight, seed, max_iter):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if len(np.unique(y)) != 3:
        raise ValueError("Every fitting subset must contain all three classes")
    scaler = StandardScaler().fit(x)
    estimator = LogisticRegression(C=c, class_weight=class_weight, max_iter=max_iter, solver="lbfgs", random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(scaler.transform(x), y)
    if any(issubclass(row.category, ConvergenceWarning) for row in caught):
        raise RuntimeError("Logistic regression failed to converge; do not silently score it")
    if estimator.classes_.tolist() != [0, 1, 2]:
        raise ValueError("Unexpected class order")
    return {"mean": scaler.mean_, "scale": scaler.scale_, "coef": estimator.coef_, "intercept": estimator.intercept_}


def linear_logits(model, x):
    result = ((np.asarray(x, dtype=np.float64) - model["mean"]) / model["scale"]) @ model["coef"].T + model["intercept"]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite model output")
    return result


def tune_and_fit(x_train, y_train, folds, config):
    from sklearn.metrics import f1_score, log_loss
    candidates = []
    best_score, best_logits, best_setting = -1.0, None, None
    for c in config["C_grid"]:
        for class_weight in config["class_weight_grid"]:
            oof = np.full((len(y_train), 3), np.nan)
            scores = []
            for training, validation in folds:
                model = fit_linear(x_train[training], y_train[training], c, class_weight, config["seed"], config["max_iter"])
                oof[validation] = linear_logits(model, x_train[validation])
                scores.append(float(f1_score(y_train[validation], oof[validation].argmax(axis=1), labels=[0, 1, 2], average="macro", zero_division=0)))
            if not np.isfinite(oof).all():
                raise ValueError("Inner OOF table has holes")
            score = float(np.mean(scores))
            candidates.append({"C": c, "class_weight": class_weight, "fold_macro_f1": scores, "mean_macro_f1": score})
            if score > best_score + 1e-12:
                best_score, best_logits, best_setting = score, oof.copy(), {"C": c, "class_weight": class_weight}
    temperature_scores = [{"temperature": t, "log_loss": float(log_loss(y_train, probabilities(best_logits, t), labels=[0, 1, 2]))} for t in config["temperature_grid"]]
    temperature = min(temperature_scores, key=lambda row: row["log_loss"])["temperature"]
    model = fit_linear(x_train, y_train, best_setting["C"], best_setting["class_weight"], config["seed"], config["max_iter"])
    selection = {"selected": best_setting, "selection_score": best_score, "candidates": candidates,
                 "temperature": temperature, "temperature_scores": temperature_scores,
                 "selection_data": "official_train_only", "calibration_data": "selected-setting inner OOF only",
                 "inner_oof_metrics_are_selection_data_not_generalization_estimates": True}
    return model, selection, best_logits


def select_on_validation(x_train, y_train, x_validation, y_validation, config):
    """Keep the model fitted only on train; validation controls all selection."""
    from sklearn.metrics import f1_score, log_loss
    candidates, selected_model, selected_logits, selected_setting = [], None, None, None
    best_score = -1.0
    for c in config["C_grid"]:
        for class_weight in config["class_weight_grid"]:
            model = fit_linear(x_train, y_train, c, class_weight, config["seed"], config["max_iter"])
            logits = linear_logits(model, x_validation)
            score = float(f1_score(y_validation, logits.argmax(axis=1), labels=[0, 1, 2], average="macro", zero_division=0))
            candidates.append({"C": c, "class_weight": class_weight, "validation_macro_f1": score})
            if score > best_score + 1e-12:
                best_score, selected_model, selected_logits = score, model, logits
                selected_setting = {"C": c, "class_weight": class_weight}
    temperatures = [{"temperature": t, "log_loss": float(log_loss(y_validation, probabilities(selected_logits, t), labels=[0, 1, 2]))} for t in config["temperature_grid"]]
    temperature = min(temperatures, key=lambda row: row["log_loss"])["temperature"]
    return selected_model, {"selected": selected_setting, "selection_score": best_score, "candidates": candidates,
                            "temperature": temperature, "temperature_scores": temperatures,
                            "selection_data": "official_validation_only", "fitting_data": "official_train_only",
                            "calibration_data": "official_validation_only", "validation_was_refitted": False,
                            "validation_metrics_are_selection_data_not_generalization_estimates": True}, selected_logits


def load_dataset(manifest_path, config):
    if digest(manifest_path) != config["clean_manifest_sha256"]:
        raise ValueError("Clean manifest hash differs from frozen protocol")
    rows = [json.loads(line) for line in Path(manifest_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_counts = config["expected_clean_counts"]
    expected_total = sum(sum(counts.values()) for counts in expected_counts.values())
    if len(rows) != expected_total or len({row["audio_id"] for row in rows}) != expected_total:
        raise ValueError("Clean manifest count differs from frozen duplicate-exclusion audit")
    rows.sort(key=lambda row: row["audio_id"])
    for breed in config["breeds"]:
        for split, expected in expected_counts[breed].items():
            if sum(row["breed"] == breed and row["split"] == split for row in rows) != expected:
                raise ValueError("Official split counts differ")
    by_pcm = {}
    for row in rows:
        if row["source_commit"] != config["source_commit"] or row["hf_commit"] != config["hf_split_commit"]:
            raise ValueError("Dataset commit changed")
        path = Path(row["local_path"])
        if not path.is_absolute():
            path = ROOT / path
        if digest(path) != row["file_sha256"]:
            raise ValueError(f"Audio hash mismatch: {row['audio_id']}")
        for attribute in config["tasks"]:
            if row[attribute] not in config["labels"][attribute]:
                raise ValueError("Unknown label")
        by_pcm.setdefault(row["pcm_sha256"], []).append(row)
    if any(len(items) > 1 for items in by_pcm.values()):
        raise ValueError("Exact duplicate PCM remains in cleaned dataset")
    return rows


def extract_features(rows, manifest_path, cache_dir, threads=4):
    import soundfile as sf
    from animal_voice.context_training import acoustic_features, load_panns_embedding_model, panns_embedding
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    features_path, metadata_path = cache_dir / "features.npz", cache_dir / "features.json"
    provenance = {"manifest_sha256": digest(manifest_path), "audio_ids": [row["audio_id"] for row in rows],
                  "context_feature_code_sha256": context_feature_fingerprint(),
                  "dog_training_code_sha256": digest(__file__),
                  "annotation_code_sha256": digest(ROOT / "src/animal_voice/annotation.py"),
                  "annotation_config_sha256": digest(ROOT / "configs/annotation_panns_calibrated_v1.json"),
                  "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "torch", "soundfile")},
                  "panns_checkpoint_sha256": digest(ROOT / "models/panns/Cnn14_DecisionLevelMax.pth")}
    if metadata_path.exists() and features_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get(key) != value for key, value in provenance.items()) or digest(features_path) != metadata["features_sha256"]:
            raise ValueError("Feature cache provenance changed; use a new directory")
        with np.load(features_path, allow_pickle=False) as cached:
            values = {key: cached[key] for key in ("acoustic", "panns", "duration_rms")}
        if any(len(value) != len(rows) or not np.isfinite(value).all() for value in values.values()):
            raise ValueError("Invalid cached features")
        return values, metadata
    embedding_model, embedding_provenance = load_panns_embedding_model(cpu_threads=threads)
    acoustic, panns, nuisance, padding = [], [], [], []
    started = time.monotonic()
    for index, row in enumerate(rows):
        path = Path(row["local_path"])
        path = path if path.is_absolute() else ROOT / path
        wave, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError("Invalid decoded wave")
        acoustic.append(acoustic_features(wave, rate))
        pad = max(0, math.ceil(.32 * rate) - len(wave))
        if pad:
            padding.append({"audio_id": row["audio_id"], "original_frames": len(wave), "sample_rate": rate, "zero_padding_frames": pad})
        panns.append(panns_embedding(np.pad(wave, (0, pad)), rate, embedding_model))
        nuisance.append([math.log(len(wave) / rate), math.log(max(1e-12, float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))))])
        if index % 50 == 0 or index + 1 == len(rows):
            print(f"features {index + 1}/{len(rows)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    values = {"acoustic": np.asarray(acoustic), "panns": np.asarray(panns), "duration_rms": np.asarray(nuisance)}
    if any(not np.isfinite(value).all() for value in values.values()):
        raise ValueError("Nonfinite features")
    np.savez_compressed(features_path, **values)
    metadata = {**provenance, "features_sha256": digest(features_path), "shapes": {key: list(value.shape) for key, value in values.items()},
                "elapsed_seconds": time.monotonic() - started, "device": "cpu", "uses_labels_for_features": False,
                "embedding_provenance": embedding_provenance,
                "context_feature_hash_scope": "ACOUSTIC_SCHEMA and exact source of waveform validation, acoustic extraction, model loading and embedding functions",
                "short_clip_padding_for_panns_only": padding,
                "padding_policy": "Only for PANNs input, shorter than 0.32s receives trailing zeros to 0.32s; original audio and acoustic features are unchanged."}
    write_json(metadata_path, metadata)
    return values, metadata


def run_experiment(manifest_path, config_path, cache_dir, output_dir):
    from threadpoolctl import threadpool_limits
    output_dir = Path(output_dir)
    if (output_dir / "report.json").exists() or (output_dir / "frozen_selection.json").exists():
        raise ValueError("Existing experiment is immutable; use a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    rows = load_dataset(manifest_path, config)
    started = time.monotonic()
    write_json(output_dir / "protocol.json", {"created_at": datetime.now(timezone.utc).isoformat(), "config": config,
               "manifest_sha256": digest(manifest_path), "config_sha256": digest(config_path), "training_code_sha256": digest(__file__),
               "status": "frozen_before_feature_extraction_or_test_scoring"})
    features, feature_info = extract_features(rows, manifest_path, cache_dir, config["cpu_threads"])
    tasks, fitted = {}, {}
    with threadpool_limits(limits=config["cpu_threads"]):
        # This entire loop operates exclusively on official training records.
        for breed in config["breeds"]:
            train_indices = np.array([i for i, row in enumerate(rows) if row["breed"] == breed and row["split"] == "train"])
            validation_indices = np.array([i for i, row in enumerate(rows) if row["breed"] == breed and row["split"] == "validation"])
            for attribute in config["tasks"]:
                key = f"{breed}_{attribute}"
                labels = config["labels"][attribute]
                y = np.array([labels.index(rows[i][attribute]) for i in train_indices])
                y_validation = np.array([labels.index(rows[i][attribute]) for i in validation_indices])
                entry = {"breed": breed, "attribute": attribute, "labels": labels,
                         "train_ids": [rows[i]["audio_id"] for i in train_indices],
                         "validation_ids": [rows[i]["audio_id"] for i in validation_indices], "families": {}}
                for family in config["feature_families"]:
                    model, selection, validation_logits = select_on_validation(features[family][train_indices], y, features[family][validation_indices], y_validation, config)
                    fitted[(key, family)] = model
                    model_dir = output_dir / "models" / f"{key}_{family}"
                    model_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(model_dir / "weights.npz", **model)
                    write_json(model_dir / "model.json", {"schema_version": "animal-voice-dog-linear-model-v1", "task": key, "breed": breed,
                               "attribute": attribute, "labels": labels, "feature_family": family, "temperature": selection["temperature"],
                               "weights_sha256": digest(model_dir / "weights.npz"), "features_provenance": feature_info,
                               "trained_on": f"Classifier/scaler fitted on {len(y)} cleaned official training clips only; temperature fitted on validation; test never fitted", "config": config,
                               "selection": selection, "input_feature_count": features[family].shape[1]})
                    np.savez_compressed(model_dir / "validation_predictions.npz", logits=validation_logits, y=y_validation, audio_ids=np.asarray([rows[i]["audio_id"] for i in validation_indices]))
                    entry["families"][family] = {**selection, "model_directory": str(model_dir.relative_to(output_dir))}
                    print(f"fit {key}/{family} validation_macro_f1={selection['selection_score']:.4f}", flush=True)
                entry["selected_primary_family"] = max(config["primary_candidate_families"], key=lambda family: entry["families"][family]["selection_score"])
                entry["training_prior"] = (np.bincount(y, minlength=3) / len(y)).tolist()
                tasks[key] = entry
        # Persist every selection before reading any test label for scoring.
        frozen_selection = {"created_at": datetime.now(timezone.utc).isoformat(), "tasks": tasks, "official_test_used_for_selection": False}
        write_json(output_dir / "frozen_selection.json", frozen_selection)
        predictions, results = [], {}
        for key, entry in tasks.items():
            indices = np.array([i for i, row in enumerate(rows) if row["breed"] == entry["breed"] and row["split"] == "test"])
            y = np.array([entry["labels"].index(rows[i][entry["attribute"]]) for i in indices])
            candidates = {"prior": np.tile(entry["training_prior"], (len(y), 1))}
            for family, selection in entry["families"].items():
                candidates[family] = probabilities(linear_logits(fitted[(key, family)], features[family][indices]), selection["temperature"])
            result = {"labels": entry["labels"], "primary_family_selected_without_test": entry["selected_primary_family"], "models": {}}
            for family, probs in candidates.items():
                result["models"][family] = {**metric_summary(y, probs), "confidence_rule": confidence_summary(y, probs, config["low_confidence_threshold"])}
                for offset, i in enumerate(indices):
                    predictions.append({"audio_id": rows[i]["audio_id"], "task": key, "family": family, "true_label": entry["labels"][y[offset]],
                                        "predicted_label": entry["labels"][int(probs[offset].argmax())], "probabilities": probs[offset].tolist(),
                                        "file_sha256": rows[i]["file_sha256"], "split": "official_test", "primary": family == entry["selected_primary_family"]})
            results[key] = result
    prediction_path = output_dir / "test_predictions.jsonl"
    prediction_path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in predictions), encoding="utf-8")
    report = {"schema_version": "animal-voice-dog-emotion-experiment-v1", "status": "complete", "created_at": datetime.now(timezone.utc).isoformat(),
              "config": config, "manifest_sha256": digest(manifest_path), "features": feature_info, "results": results,
              "selection_sha256": digest(output_dir / "frozen_selection.json"), "test_predictions_sha256": digest(prediction_path),
              "elapsed_seconds": time.monotonic() - started, "device": "cpu",
              "split_counts": {split: sum(row["split"] == split for row in rows) for split in ("train", "validation", "test")},
              "model_artifact_count": len(fitted), "test_evaluation_triggered_after_selection_saved": True,
              "limitations": [config["emotion_meaning"], config["identity_limit"], config["test_identity_claim"],
                  "No human intention labels are available; these classifiers cannot infer animal intention.",
                  "Two dog breeds only; mixed sounds, other species, long recordings and other breeds were not validated.",
                  "PANNs pretraining source overlap with these public web clips could not be audited.",
                  "Validation metrics and temperature fitting reuse selection data and are not independent performance estimates.",
                  "Test metrics describe the official split; no test-driven retraining or primary-model switching occurred."]}
    write_json(output_dir / "report.json", report)
    return report

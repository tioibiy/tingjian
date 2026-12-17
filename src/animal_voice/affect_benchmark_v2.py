"""Frozen, resumable CPU comparisons of audio representations and supervised heads.

The CatMeows target is recorded collection context. EmotionalCanines targets
are human-perceived arousal/valence labels. Neither establishes animal intent.
All V1 data, feature code, protocols and reports are read-only dependencies.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .common import file_hash, object_hash, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "runs/affect_benchmark_v2"
SEEDS = (20261016, 20261017, 20261018)
MODEL_SPECS = tuple(
    [{"model_id": f"{feature}__{head}", "feature": feature, "head": head, "stage": "heads"}
     for feature in ("acoustic", "panns") for head in ("linear", "svm", "mlp")]
    + [{"model_id": "egemaps88__linear", "feature": "egemaps88", "head": "linear", "stage": "egemaps"},
       {"model_id": "egemaps88__svm", "feature": "egemaps88", "head": "svm", "stage": "egemaps"},
       {"model_id": "egemaps_panns__linear", "feature": "egemaps_panns", "head": "linear", "stage": "egemaps"}]
    + [{"model_id": f"beats_mean__{head}", "feature": "beats_mean", "head": head, "stage": "beats"}
       for head in ("linear", "svm", "mlp")]
    + [{"model_id": "panns_stats__linear", "feature": "panns_stats", "head": "linear", "stage": "temporal"},
       {"model_id": "panns_sequence__tcn", "feature": "panns_sequence", "head": "tcn", "stage": "temporal"}]
)
SCALAR_METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "log_loss", "brier_score", "ece")


def finite_grid(head):
    if head == "linear":
        return [{"C": c, "class_weight": weight, "solver": "lbfgs", "max_iter": 2000, "tol": 1e-6}
                for c in (0.01, 0.1, 1.0) for weight in (None, "balanced")]
    if head == "svm":
        return [{"C": c, "kernel": "rbf", "gamma": "scale", "class_weight": "balanced", "probability": False,
                 "multiclass": "three independently trained binary one-vs-rest margins", "tol": 1e-4}
                for c in (0.1, 1.0, 10.0)]
    if head == "mlp":
        return [{"hidden": 64, "dropout": 0.2, "learning_rate": 0.001, "weight_decay": weight_decay,
                 "epochs": 80, "batch_size": 64, "class_weight": "balanced", "optimizer": "Adam"}
                for weight_decay in (1e-4, 1e-2)]
    if head == "tcn":
        return [{"channels": channels, "kernel_size": 3, "dilations": [1, 2], "dropout": 0.2,
                 "learning_rate": 0.001, "weight_decay": 0.001, "epochs": 60, "batch_size": 64,
                 "class_weight": "balanced", "optimizer": "Adam", "max_sequence_frames": 64,
                 "pooling": "masked arithmetic mean of valid frames", "normalization": "train-valid-frames only"}
                for channels in (16, 32)]
    raise ValueError(f"Unknown head: {head}")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def _npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def source_fingerprints():
    paths = [Path(__file__), ROOT / "tools/train_affect_benchmark_v2.py",
             ROOT / "runs/catmeows_context_v1/protocol.json", ROOT / "runs/catmeows_context_v1/report.json",
             ROOT / "configs/dog_emotion_training_v1.json", ROOT / "runs/dog_emotion_v1/report.json",
             ROOT / "data/catmeows_research/manifest.jsonl", ROOT / "data/emotionalcanines_research/clean_manifest.jsonl",
             ROOT / "src/animal_voice/context_training.py", ROOT / "src/animal_voice/dog_training.py"]
    return {str(path.relative_to(ROOT)).replace("\\", "/"): file_hash(path) for path in paths}


def load_tasks():
    """Labels come only from audited manifests, never feature-cache metadata."""
    cat_protocol = _read_json(ROOT / "runs/catmeows_context_v1/protocol.json")
    cat_source = {row["filename"]: row for row in read_jsonl(ROOT / "data/catmeows_research/manifest.jsonl")}
    cat_rows = [cat_source[name] for name in cat_protocol["included_filenames"]]
    if len(cat_rows) != 439 or file_hash(ROOT / "data/catmeows_research/manifest.jsonl") != cat_protocol["source_manifest_sha256"]:
        raise ValueError("Cat V1 source manifest or included set changed")
    class_order = ["B", "F", "I"]
    tasks = [{"task": "cat_context", "dataset": "cat", "class_order": class_order, "rows": cat_rows,
              "ids": [row["filename"] for row in cat_rows], "labels": [class_order.index(row["context_code"]) for row in cat_rows],
              "groups": [row["owner_component"] for row in cat_rows], "folds": cat_protocol["outer_folds"],
              "target_interpretation": "recorded collection context only; not validated emotion or intent",
              "evaluation_status": "V1 owner-disjoint folds reused for development comparisons; prior V1 outcomes have been seen"}]
    dog_config = _read_json(ROOT / "configs/dog_emotion_training_v1.json")
    dog_manifest = ROOT / "data/emotionalcanines_research/clean_manifest.jsonl"
    if file_hash(dog_manifest) != dog_config["clean_manifest_sha256"]:
        raise ValueError("Canine clean manifest changed")
    dog_rows = sorted(read_jsonl(dog_manifest), key=lambda row: row["audio_id"])
    if len(dog_rows) != 1390 or len({row["audio_id"] for row in dog_rows}) != 1390:
        raise ValueError("Canine sample set changed")
    for breed in ("husky", "shiba"):
        breed_rows = [row for row in dog_rows if row["breed"] == breed]
        for split, count in dog_config["expected_clean_counts"][breed].items():
            if sum(row["split"] == split for row in breed_rows) != count:
                raise ValueError("Canine official split count changed")
        for attribute in ("arousal", "valence"):
            labels = dog_config["labels"][attribute]
            tasks.append({"task": f"dog_{breed}_{attribute}", "dataset": "dog", "breed": breed, "attribute": attribute,
                          "class_order": labels, "rows": breed_rows, "ids": [row["audio_id"] for row in breed_rows],
                          "labels": [labels.index(row[attribute]) for row in breed_rows],
                          "groups": [row["audio_id"] for row in breed_rows],
                          "folds": [{"outer_fold": "official", "train_filenames": [row["audio_id"] for row in breed_rows if row["split"] == "train"],
                                     "validation_filenames": [row["audio_id"] for row in breed_rows if row["split"] == "validation"],
                                     "test_filenames": [row["audio_id"] for row in breed_rows if row["split"] == "test"]}],
                          "target_interpretation": "human-perceived arousal or valence from audio/video; not verified subjective state or intention",
                          "evaluation_status": "seen_test_exploratory: official test outcomes were previously inspected in V1; never an untouched confirmation set",
                          "identity_limitation": "Dog, owner and source-video IDs are not released; clip intervals cannot establish identity-disjoint uncertainty"})
    return tasks


def _public_task(task):
    return {key: value for key, value in task.items() if key != "rows"}


def freeze_protocol(output_directory=DEFAULT_OUTPUT, *, cpu_threads=2):
    import importlib.metadata
    if not 1 <= cpu_threads <= 4:
        raise ValueError("CPU thread budget must be 1..4")
    output = Path(output_directory)
    path = output / "protocol.json"
    if path.exists():
        return validate_protocol(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("New protocol requires an empty output directory")
    tasks = load_tasks()
    protocol = {"schema_version": "animal-affect-benchmark-protocol-v2", "status": "frozen_before_supervised_v2_training", "created_at_utc": _now(),
                "cpu_only": True, "cpu_threads": cpu_threads, "seeds": list(SEEDS), "deterministic_head_seed": SEEDS[0],
                "model_specs": list(MODEL_SPECS), "grids": {head: finite_grid(head) for head in ("linear", "svm", "mlp", "tcn")},
                "tasks": [_public_task(task) for task in tasks], "source_fingerprints": source_fingerprints(),
                "external_feature_root": "data/affect_features_v2/{cat,dog}/{egemaps88,beats_mean,panns_stats,panns_sequence}",
                "external_feature_contract": {"files": ["artifact.npz", "metadata.json"], "dense_keys": ["sample_ids", "values"],
                    "sequence_keys": ["sample_ids", "values", "offsets"], "source_id_alignment": "exact expected set, reindexed by source ID; cache labels ignored",
                    "missing_values": "eGeMAPS NaN retained in cache; median fit only to current training rows, all-missing training columns imputed as zero",
                    "feature_activation": "Each immutable external artifact and metadata hash is frozen on first use before any supervised fit for that family"},
                "feature_fusion": "egemaps_panns concatenates 88 eGeMAPS values then 2048 frozen PANNs values; imputer/scaler fit to current training only",
                "feature_standardization": "dense: train clip rows only; sequence: train valid frames only after fixed max64 temporal pooling; no global scaling/PCA",
                "sequence_policy": "If T>64 average contiguous near-equal time bins to 64; otherwise retain T. Batch right-padding is masked after projection and every temporal convolution, then masked mean. No batch normalization. Coverage fractions are audited but not used as weights.",
                "svm_contract": "Three independent binary SVC RBF one-vs-rest models, probability=False; positive-class signed margins are the three logits. Prediction is argmax of these margins, never multiclass SVC voting. Each binary scaler/support vectors/dual coefficients/intercept/gamma are exported numerically.",
                "neural_epoch_policy": "Fixed 80 MLP or 60 TCN epochs. No early stopping, validation-selected epoch or best-test seed. All three initialization/shuffle/dropout seeds retained.",
                "candidate_selection": "Maximum mean across seeds of uncalibrated selection macro-F1; tie within 1e-12 by lower mean log loss then candidate grid order. Cat uses pooled inner OOF with equal owner-component total weight; dog uses official validation clip weights.",
                "calibration": {"type": "one positive scalar temperature per selected seed", "bounds": [0.1, 10.0],
                    "data": "cat: selected-candidate inner OOF logits only; dog: official validation logits only", "objective": "selection-weighted log loss", "fallback": "T=1 if optimized objective is worse"},
                "primary_seed_aggregation": "For neural heads, arithmetic mean of independently calibrated probabilities from all three prespecified seeds. Deterministic heads use their only seed. All individual-seed results are also reported.",
                "family_selection": "After all 14 groups are fitted, choose a model group separately per cat outer fold using that fold's calibrated primary inner OOF macro-F1, then log loss, then protocol order; stitch its held-out predictions as nested_selected. For each dog task choose by calibrated primary validation metrics with the same rule.",
                "test_gate": "No outer/test logits are computed by training. Every model/fold selection, temperature and artifact is completed and the global selection_freeze.json written before evaluate phase predicts any Cat outer or Dog official test row.",
                "bootstrap": {"repetitions": 2000, "seed": 20261019, "confidence": 0.95,
                    "cat": "paired owner-component cluster resampling of fixed OOF predictions, primary owner-equal and secondary clip-weighted metrics",
                    "dog": "paired individual-clip bootstrap conditional on released test clips; no dog/video identity information, not an identity-cluster confidence interval",
                    "limits": "No refits inside bootstrap; intervals omit model-fitting variability and prior experiment selection effects"},
                "v1_reference": "Read-only V1 baseline probabilities may be displayed separately. V2 unified linear grid differs from V1 and is not claimed to reproduce V1 predictions.",
                "resume_contract": "Atomic per-candidate/per-seed selection logits and selected-model artifacts; completed files verified by SHA256 and immutable protocol/feature hashes on resume. An interrupted individual fit restarts, completed fits are reused.",
                "model_export": "JSON plus numeric/unicode NPZ, allow_pickle=False; no arbitrary-object model deserialization",
                "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "torch", "soundfile")}}
    protocol["protocol_content_sha256"] = object_hash(protocol)
    output.mkdir(parents=True, exist_ok=True)
    write_json(path, protocol)
    return protocol


def validate_protocol(output_directory):
    path = Path(output_directory) / "protocol.json"
    protocol = _read_json(path)
    stored = protocol["protocol_content_sha256"]
    if object_hash({key: value for key, value in protocol.items() if key != "protocol_content_sha256"}) != stored:
        raise ValueError("Frozen protocol content changed")
    if protocol["source_fingerprints"] != source_fingerprints():
        raise ValueError("Source fingerprint changed after freeze; use an explicitly new experiment directory")
    if protocol["model_specs"] != list(MODEL_SPECS) or protocol["grids"] != {head: finite_grid(head) for head in ("linear", "svm", "mlp", "tcn")}:
        raise ValueError("Frozen model grid differs from implementation")
    return protocol


def _weights(groups):
    counts = Counter(groups)
    return np.asarray([1.0 / counts[group] for group in groups], dtype=np.float64)


def probabilities(logits, temperature=1.0):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    values = np.asarray(logits, dtype=np.float64) / temperature
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected finite three-class logits")
    values -= values.max(axis=1, keepdims=True)
    result = np.exp(values)
    return result / result.sum(axis=1, keepdims=True)


def metrics(labels, scores, class_order, weights=None):
    # Reuse the already independently verified fixed-three-class arithmetic.
    from .context_training import classification_metrics
    result = classification_metrics(labels, scores, sample_weight=weights)
    original = result["per_class"]
    result["per_class"] = {label: original[code] for label, code in zip(class_order, ("B", "F", "I"))}
    result["absent_true_classes"] = [class_order[("B", "F", "I").index(code)] for code in result["absent_true_classes"]]
    result["class_order"] = list(class_order)
    return result


def temperature_fit(logits, labels, weights=None):
    from scipy.optimize import minimize_scalar
    labels = np.asarray(labels, dtype=np.int64)
    def objective(log_temperature):
        scores = probabilities(logits, math.exp(float(log_temperature)))
        return float(np.average(-np.log(np.clip(scores[np.arange(len(labels)), labels], 1e-15, 1)), weights=weights))
    result = minimize_scalar(objective, method="bounded", bounds=(math.log(0.1), math.log(10.0)), options={"xatol": 1e-9})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError("Temperature calibration failed")
    temperature = math.exp(float(result.x)) if result.fun <= objective(0) else 1.0
    return temperature, {"temperature": temperature, "before_log_loss": objective(0), "after_log_loss": objective(math.log(temperature)), "selection_clips": len(labels)}


def fit_preprocessor(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not len(x) or np.isinf(x).any():
        raise ValueError("Expected finite-or-NaN 2D training values")
    all_missing = np.isnan(x).all(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(x, axis=0)
    median[all_missing] = 0
    filled = np.where(np.isnan(x), median, x)
    mean, scale = filled.mean(axis=0), filled.std(axis=0)
    scale[scale < np.finfo(np.float64).eps] = 1.0
    return {"median": median, "mean": mean, "scale": scale, "all_missing_columns": np.flatnonzero(all_missing)}


def transform(values, preprocessor):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(preprocessor["mean"]) or np.isinf(x).any():
        raise ValueError("Invalid feature shape or infinity")
    return (np.where(np.isnan(x), preprocessor["median"], x) - preprocessor["mean"]) / preprocessor["scale"]


def pool_sequence(sequence, max_frames=64):
    values = np.asarray(sequence, dtype=np.float32)
    if values.ndim != 2 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite valid-frame sequence")
    if len(values) <= max_frames:
        return values
    boundaries = np.linspace(0, len(values), max_frames + 1, dtype=np.int64)
    return np.stack([values[boundaries[i]:boundaries[i + 1]].mean(axis=0) for i in range(max_frames)])


def _torch_network(head, dimension, parameters):
    import torch
    from torch import nn
    if head == "mlp":
        return nn.Sequential(nn.Linear(dimension, parameters["hidden"]), nn.ReLU(), nn.Dropout(parameters["dropout"]), nn.Linear(parameters["hidden"], 3))
    if head != "tcn":
        raise ValueError("Expected neural head")
    class MaskedTCN(nn.Module):
        def __init__(self):
            super().__init__()
            channels = parameters["channels"]
            self.project = nn.Conv1d(dimension, channels, kernel_size=1)
            self.blocks = nn.ModuleList([nn.Conv1d(channels, channels, kernel_size=parameters["kernel_size"],
                padding=dilation * (parameters["kernel_size"] // 2), dilation=dilation) for dilation in parameters["dilations"]])
            self.dropout = nn.Dropout(parameters["dropout"])
            self.output = nn.Linear(channels, 3)
        def forward(self, values, mask):
            valid = mask[:, None, :].to(values.dtype)
            hidden = torch.relu(self.project(values.transpose(1, 2))) * valid
            for block in self.blocks:
                update = self.dropout(torch.relu(block(hidden))) * valid
                hidden = (hidden + update) * valid
            pooled = hidden.sum(dim=2) / valid.sum(dim=2).clamp_min(1)
            return self.output(pooled)
    return MaskedTCN()


def _sequence_batch(sequences, indices, *, padding_to=None):
    import torch
    chosen = [sequences[int(index)] for index in indices]
    length = max(len(values) for values in chosen)
    if padding_to is not None:
        if padding_to < length:
            raise ValueError("Explicit padding cannot truncate valid frames")
        length = padding_to
    values = np.zeros((len(chosen), length, chosen[0].shape[1]), dtype=np.float32)
    mask = np.zeros((len(chosen), length), dtype=bool)
    for index, sequence in enumerate(chosen):
        values[index, :len(sequence)] = sequence
        mask[index, :len(sequence)] = True
    return torch.from_numpy(values), torch.from_numpy(mask)


def fit_model(head, values, labels, parameters, seed, *, cpu_threads=2):
    """Fit to supplied training values only; this API receives no held-out labels."""
    started = time.perf_counter()
    y = np.asarray(labels, dtype=np.int64)
    if set(y) != {0, 1, 2}:
        raise ValueError("Training requires all three classes")
    if head == "tcn":
        sequences = [pool_sequence(item, parameters["max_sequence_frames"]) for item in values]
        preprocessor = fit_preprocessor(np.concatenate(sequences))
        normalized = [transform(item, preprocessor).astype(np.float32) for item in sequences]
        dimension = normalized[0].shape[1]
    else:
        preprocessor = fit_preprocessor(values)
        normalized = transform(values, preprocessor)
        dimension = normalized.shape[1]
    model = {"head": head, "parameters": parameters, "seed": int(seed), "dimension": dimension, "preprocessor": preprocessor}
    if head == "linear":
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        estimator = LogisticRegression(C=parameters["C"], class_weight=parameters["class_weight"], solver=parameters["solver"],
            max_iter=parameters["max_iter"], tol=parameters["tol"], random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(normalized, y)
        model["arrays"] = {"coefficients": estimator.coef_, "intercept": estimator.intercept_}
        expected_logits = estimator.decision_function(normalized)
    elif head == "svm":
        from sklearn.svm import SVC
        supports, coefficients, intercepts, gammas, counts, expected = [], [], [], [], [], []
        for category in range(3):
            estimator = SVC(C=parameters["C"], kernel="rbf", gamma=parameters["gamma"], class_weight=parameters["class_weight"],
                            probability=False, tol=parameters["tol"], random_state=seed, cache_size=256)
            estimator.fit(normalized, (y == category).astype(int))
            if estimator.classes_.tolist() != [0, 1]:
                raise ValueError("Binary SVM class ordering changed")
            supports.append(estimator.support_vectors_)
            coefficients.append(estimator.dual_coef_[0])
            intercepts.append(float(estimator.intercept_[0]))
            gammas.append(float(estimator._gamma))
            counts.append(len(estimator.support_vectors_))
            expected.append(estimator.decision_function(normalized))
        model["arrays"] = {"support_vectors": np.concatenate(supports), "dual_coefficients": np.concatenate(coefficients),
            "support_offsets": np.r_[0, np.cumsum(counts)].astype(np.int64), "intercept": np.array(intercepts), "gamma": np.array(gammas)}
        expected_logits = np.column_stack(expected)
    elif head in {"mlp", "tcn"}:
        import torch
        torch.set_num_threads(cpu_threads)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        network = _torch_network(head, dimension, parameters)
        optimizer = torch.optim.Adam(network.parameters(), lr=parameters["learning_rate"], weight_decay=parameters["weight_decay"])
        class_weights = len(y) / (3 * np.bincount(y, minlength=3))
        loss_function = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
        targets = torch.from_numpy(y)
        tensor_values = torch.from_numpy(normalized.astype(np.float32)) if head == "mlp" else None
        generator = torch.Generator().manual_seed(seed + 1)
        losses = []
        network.train()
        for _ in range(parameters["epochs"]):
            order = torch.randperm(len(y), generator=generator)
            total_loss = 0.0
            for start in range(0, len(y), parameters["batch_size"]):
                indices = order[start:start + parameters["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                if head == "tcn":
                    batch, mask = _sequence_batch(normalized, indices)
                    logits = network(batch, mask)
                else:
                    logits = network(tensor_values[indices])
                loss = loss_function(logits, targets[indices])
                if not torch.isfinite(loss):
                    raise RuntimeError("Neural training produced nonfinite loss")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(indices)
            losses.append(total_loss / len(y))
        network.eval()
        model["arrays"] = {"state__" + key: tensor.detach().cpu().numpy() for key, tensor in network.state_dict().items()}
        model["training_history"] = {"epochs": parameters["epochs"], "training_loss": losses, "early_stopping": False}
        model["_network"] = network
        expected_logits = None
    else:
        raise ValueError(f"Unknown head: {head}")
    model["fit_seconds"] = time.perf_counter() - started
    if expected_logits is not None:
        exported_logits = model_logits(model, values)
        if not np.allclose(exported_logits, expected_logits, rtol=1e-9, atol=1e-9) or not np.array_equal(exported_logits.argmax(1), expected_logits.argmax(1)):
            raise RuntimeError("Numeric model export changed margins or class decisions")
    return model


def model_logits(model, values, *, explicit_padding=None):
    head, preprocessor = model["head"], model["preprocessor"]
    if head == "tcn":
        normalized = [transform(pool_sequence(item, model["parameters"]["max_sequence_frames"]), preprocessor).astype(np.float32) for item in values]
    else:
        normalized = transform(values, preprocessor)
    if head == "linear":
        return normalized @ model["arrays"]["coefficients"].T + model["arrays"]["intercept"]
    if head == "svm":
        from scipy.spatial.distance import cdist
        arrays, result = model["arrays"], np.empty((len(normalized), 3), dtype=np.float64)
        for category in range(3):
            first, last = arrays["support_offsets"][category:category + 2]
            support = arrays["support_vectors"][first:last]
            for start in range(0, len(normalized), 128):
                distances = cdist(normalized[start:start + 128], support, metric="sqeuclidean")
                result[start:start + 128, category] = np.exp(-arrays["gamma"][category] * distances) @ arrays["dual_coefficients"][first:last] + arrays["intercept"][category]
        return result
    import torch
    network = model.get("_network")
    if network is None:
        network = _torch_network(head, model["dimension"], model["parameters"])
        network.load_state_dict({key.removeprefix("state__"): torch.from_numpy(value) for key, value in model["arrays"].items()}, strict=True)
        network.eval()
        model["_network"] = network
    results = []
    with torch.inference_mode():
        for start in range(0, len(normalized), 64):
            if head == "tcn":
                batch, mask = _sequence_batch(normalized, range(start, min(start + 64, len(normalized))), padding_to=explicit_padding)
                logits = network(batch, mask)
            else:
                logits = network(torch.from_numpy(normalized[start:start + 64].astype(np.float32)))
            results.append(logits.cpu().numpy())
    result = np.concatenate(results).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite exported neural output")
    return result


def save_model(directory, model, *, temperature, provenance):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {"preprocessor__" + key: value for key, value in model["preprocessor"].items()}
    arrays.update(model["arrays"])
    _npz(directory / "model.npz", **arrays)
    metadata = {"schema_version": "animal-affect-model-v2", "head": model["head"], "parameters": model["parameters"], "seed": model["seed"],
                "dimension": model["dimension"], "temperature": float(temperature), "model_file": "model.npz", "model_sha256": file_hash(directory / "model.npz"),
                "fit_seconds": model["fit_seconds"], "training_history": model.get("training_history"), **provenance}
    write_json(directory / "model.json", metadata)
    return metadata


def load_exported(metadata_path):
    metadata_path = Path(metadata_path)
    if metadata_path.is_dir():
        metadata_path = metadata_path / "model.json"
    metadata = _read_json(metadata_path)
    weights = metadata_path.parent / metadata["model_file"]
    if weights.resolve().parent != metadata_path.resolve().parent or file_hash(weights) != metadata["model_sha256"]:
        raise ValueError("Model artifact hash/path mismatch")
    with np.load(weights, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    preprocessor = {key.removeprefix("preprocessor__"): value for key, value in arrays.items() if key.startswith("preprocessor__")}
    model = {key: metadata[key] for key in ("head", "parameters", "seed", "dimension")}
    model.update(preprocessor=preprocessor, arrays={key: value for key, value in arrays.items() if not key.startswith("preprocessor__")})
    if model["head"] in {"mlp", "tcn"}:
        import torch
        torch.set_num_threads(metadata.get("cpu_threads", 2))
    return model, metadata


def predict_exported(metadata_path, values, *, return_logits=False, explicit_padding=None):
    """Public replay/perturbation API: numeric features or a list of valid-frame sequences."""
    model, metadata = load_exported(metadata_path)
    logits = model_logits(model, values, explicit_padding=explicit_padding)
    scores = probabilities(logits, metadata["temperature"])
    return (scores, logits) if return_logits else scores


class FeatureStore:
    """Read-only, source-ID-aligned V1 and V2 audio features with activation hashes."""
    def __init__(self, output_directory, protocol):
        self.output = Path(output_directory)
        self.protocol = protocol
        self._cache = {}
        self._ids = {"cat": _read_json(ROOT / "runs/catmeows_context_v1/protocol.json")["included_filenames"],
                     "dog": sorted(row["audio_id"] for row in read_jsonl(ROOT / "data/emotionalcanines_research/clean_manifest.jsonl"))}

    def _freeze(self, dataset, family, provenance):
        path = self.output / "feature_freezes" / f"{dataset}__{family}.json"
        if path.exists():
            if _read_json(path) != provenance:
                raise ValueError(f"Feature cache changed: {dataset}/{family}")
        else:
            write_json(path, provenance)
        return file_hash(path)

    def load(self, dataset, family):
        key = (dataset, family)
        if key in self._cache:
            return self._cache[key]
        expected_ids = self._ids[dataset]
        if family == "egemaps_panns":
            first, first_hash = self.load(dataset, "egemaps88")
            second, second_hash = self.load(dataset, "panns")
            values = np.concatenate([first, second], axis=1)
            provenance = {"dataset": dataset, "feature_family": family, "dependencies": {"egemaps88": first_hash, "panns": second_hash},
                          "sample_ids_sha256": object_hash(expected_ids), "dimension": values.shape[1]}
        elif family in {"acoustic", "panns"}:
            if dataset == "cat":
                path = ROOT / "runs/catmeows_context_v1/features.npz"
                metadata_path = ROOT / "runs/catmeows_context_v1/feature_provenance.json"
                metadata = _read_json(metadata_path)
                if file_hash(path) != metadata["feature_file_sha256"]:
                    raise ValueError("Cat V1 feature cache hash mismatch")
                with np.load(path, allow_pickle=False) as data:
                    if data["filenames"].tolist() != expected_ids:
                        raise ValueError("Cat V1 feature ordering changed")
                    values = data[family].copy()
            else:
                path = ROOT / "data/emotionalcanines_research/features_v1/features.npz"
                metadata_path = path.with_suffix(".json")
                metadata = _read_json(metadata_path)
                if file_hash(path) != metadata["features_sha256"] or metadata["audio_ids"] != expected_ids:
                    raise ValueError("Dog V1 feature cache hash/order mismatch")
                with np.load(path, allow_pickle=False) as data:
                    values = data[family].copy()
            provenance = {"dataset": dataset, "feature_family": family, "artifact": str(path.relative_to(ROOT)).replace("\\", "/"),
                          "artifact_sha256": file_hash(path), "metadata_sha256": file_hash(metadata_path), "sample_ids_sha256": object_hash(expected_ids)}
        else:
            directory = ROOT / "data/affect_features_v2" / dataset / family
            path, metadata_path = directory / "artifact.npz", directory / "metadata.json"
            metadata = _read_json(metadata_path)
            if file_hash(path) != metadata["artifact_sha256"] or metadata["feature_family"] != family:
                raise ValueError("External feature artifact hash/family mismatch")
            expected_manifest = file_hash(ROOT / ("data/catmeows_research/manifest.jsonl" if dataset == "cat" else "data/emotionalcanines_research/clean_manifest.jsonl"))
            if metadata["source_manifest_sha256"] != expected_manifest:
                raise ValueError("External feature source manifest mismatch")
            if dataset == "cat" and metadata.get("source_protocol_sha256") != file_hash(ROOT / "runs/catmeows_context_v1/protocol.json"):
                raise ValueError("External Cat feature source protocol mismatch")
            with np.load(path, allow_pickle=False) as data:
                ids = data["sample_ids"].tolist()
                if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
                    raise ValueError("External feature sample set mismatch")
                by_id = {value: index for index, value in enumerate(ids)}
                if family == "panns_sequence":
                    offsets = data["offsets"]
                    if offsets.shape != (len(ids) + 1,) or offsets[0] != 0 or offsets[-1] != len(data["values"]) or np.any(np.diff(offsets) <= 0):
                        raise ValueError("Invalid valid-frame ragged sequence offsets")
                    values = [data["values"][offsets[by_id[name]]:offsets[by_id[name] + 1]].copy() for name in expected_ids]
                else:
                    values = data["values"][[by_id[name] for name in expected_ids]].copy()
            provenance = {"dataset": dataset, "feature_family": family, "artifact": str(path.relative_to(ROOT)).replace("\\", "/"),
                          "artifact_sha256": file_hash(path), "metadata_sha256": file_hash(metadata_path), "sample_ids_sha256": object_hash(expected_ids)}
        arrays = values if isinstance(values, list) else [values]
        if any(np.isinf(array).any() or (family != "egemaps88" and family != "egemaps_panns" and np.isnan(array).any()) for array in arrays):
            raise ValueError("Invalid feature values")
        freeze_hash = self._freeze(dataset, family, provenance)
        self._cache[key] = values, freeze_hash
        return values, freeze_hash

    def for_task(self, task, family):
        values, freeze_hash = self.load(task["dataset"], family)
        indices_by_id = {source_id: index for index, source_id in enumerate(self._ids[task["dataset"]])}
        indices = [indices_by_id[source_id] for source_id in task["ids"]]
        return _subset(values, indices), freeze_hash


def _subset(values, indices):
    return [values[int(index)] for index in indices] if isinstance(values, list) else values[np.asarray(indices, dtype=int)]


def _indices(task, ids):
    lookup = {source_id: index for index, source_id in enumerate(task["ids"])}
    return np.asarray([lookup[source_id] for source_id in ids], dtype=int)


def _selection_inputs(task, fold):
    if task["dataset"] == "cat":
        ids = fold["train_filenames"]
        lookup = {source_id: index for index, source_id in enumerate(ids)}
        splits = [(np.array([lookup[name] for name in inner["train_filenames"]]), np.array([lookup[name] for name in inner["test_filenames"]])) for inner in fold["inner_splits"]]
        indices = _indices(task, ids)
        return ids, indices, splits, _weights([task["groups"][index] for index in indices])
    ids = fold["validation_filenames"]
    return ids, _indices(task, ids), None, None


def _candidate_cached(path, expected):
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        return None
    metadata = _read_json(metadata_path)
    if metadata["contract"] != expected or file_hash(path) != metadata["logits_sha256"]:
        raise ValueError("Completed tuning cache provenance changed")
    with np.load(path, allow_pickle=False) as data:
        logits = data["logits"].copy()
    return logits, metadata


def _selection_rank(record, index):
    # Rounding implements the declared 1e-12 numerical tie band deterministically.
    return (-round(record["mean_seed_macro_f1"], 12), round(record["mean_seed_log_loss"], 12), index)


def train_one(task, spec, fold, values, feature_hash, output, protocol):
    output = Path(output)
    fold_id = str(fold["outer_fold"])
    directory = output / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold_id}"
    completed_path = directory / "completed.json"
    protocol_hash = file_hash(output / "protocol.json")
    contract = {"protocol_sha256": protocol_hash, "feature_freeze_sha256": feature_hash, "task": task["task"], "model_id": spec["model_id"], "fold": fold["outer_fold"]}
    if completed_path.exists():
        completed = _read_json(completed_path)
        if completed["contract"] != contract or any(file_hash(directory / name) != digest for name, digest in completed["artifact_hashes"].items()):
            raise ValueError("Completed model record changed")
        print(json.dumps({"phase": "resume_model", **contract}), flush=True)
        return _read_json(directory / "selection.json")
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    y = np.asarray(task["labels"], dtype=int)
    training_indices = _indices(task, fold["train_filenames"])
    selection_ids, selection_indices, inner_splits, selection_weights = _selection_inputs(task, fold)
    selection_labels = y[selection_indices]
    seeds = protocol["seeds"] if spec["head"] in {"mlp", "tcn"} else [protocol["deterministic_head_seed"]]
    candidates, logits_by_candidate, total_fit_seconds, reused_fit_count = [], [], 0.0, 0
    for candidate_index, parameters in enumerate(protocol["grids"][spec["head"]]):
        seed_logits, seed_records = [], []
        for seed in seeds:
            cache = directory / "tuning" / f"candidate_{candidate_index}_seed_{seed}.npz"
            expected = {**contract, "parameters": parameters, "seed": seed, "selection_ids_sha256": object_hash(selection_ids)}
            cached = _candidate_cached(cache, expected)
            if cached:
                logits, metadata = cached
                reused_fit_count += len(metadata["fits"])
            else:
                fits = []
                if task["dataset"] == "cat":
                    logits = np.full((len(selection_ids), 3), np.nan)
                    for inner_index, (local_train, local_validation) in enumerate(inner_splits):
                        fit_indices, validation_indices = selection_indices[local_train], selection_indices[local_validation]
                        fitted = fit_model(spec["head"], _subset(values, fit_indices), y[fit_indices], parameters, seed, cpu_threads=protocol["cpu_threads"])
                        logits[local_validation] = model_logits(fitted, _subset(values, validation_indices))
                        fits.append({"inner_fold": inner_index, "train_ids_sha256": object_hash([task["ids"][i] for i in fit_indices]),
                                     "validation_ids_sha256": object_hash([task["ids"][i] for i in validation_indices]), "fit_seconds": fitted["fit_seconds"],
                                     "all_missing_feature_columns": fitted["preprocessor"]["all_missing_columns"].tolist()})
                else:
                    fitted = fit_model(spec["head"], _subset(values, training_indices), y[training_indices], parameters, seed, cpu_threads=protocol["cpu_threads"])
                    logits = model_logits(fitted, _subset(values, selection_indices))
                    fits.append({"train_ids_sha256": object_hash(fold["train_filenames"]), "validation_ids_sha256": object_hash(selection_ids),
                                 "fit_seconds": fitted["fit_seconds"], "all_missing_feature_columns": fitted["preprocessor"]["all_missing_columns"].tolist()})
                if not np.isfinite(logits).all():
                    raise RuntimeError("Tuning predictions contain holes or nonfinite values")
                _npz(cache, logits=logits, source_ids=np.array(selection_ids), labels=selection_labels)
                metadata = {"contract": expected, "logits_sha256": file_hash(cache), "fits": fits, "created_at_utc": _now()}
                write_json(cache.with_suffix(".json"), metadata)
            total_fit_seconds += sum(fit["fit_seconds"] for fit in metadata["fits"])
            score = metrics(selection_labels, probabilities(logits), task["class_order"], selection_weights)
            seed_logits.append(logits)
            seed_records.append({"seed": seed, "selection_metrics": score, "cache": str(cache.relative_to(output)).replace("\\", "/"), "logits_sha256": metadata["logits_sha256"]})
        candidate = {"candidate_index": candidate_index, "parameters": parameters, "seed_records": seed_records,
                     "mean_seed_macro_f1": float(np.mean([row["selection_metrics"]["macro_f1"] for row in seed_records])),
                     "mean_seed_log_loss": float(np.mean([row["selection_metrics"]["log_loss"] for row in seed_records]))}
        candidates.append(candidate)
        logits_by_candidate.append(seed_logits)
        print(json.dumps({"phase": "candidate_complete", "task": task["task"], "model_id": spec["model_id"], "fold": fold_id, "candidate": candidate_index}), flush=True)
    selected_index = min(range(len(candidates)), key=lambda i: _selection_rank(candidates[i], i))
    selected_parameters = candidates[selected_index]["parameters"]
    selected_logits = logits_by_candidate[selected_index]
    calibrations, calibrated = [], []
    for seed, logits in zip(seeds, selected_logits):
        temperature, calibration = temperature_fit(logits, selection_labels, selection_weights)
        calibrations.append({"seed": seed, **calibration})
        calibrated.append(probabilities(logits, temperature))
    primary_selection = np.mean(calibrated, axis=0)
    selection = {"schema_version": "animal-affect-selection-v2", **contract, "feature": spec["feature"], "head": spec["head"],
                 "created_at_utc": _now(), "selected_candidate_index": selected_index, "selected_parameters": selected_parameters,
                 "seeds": seeds, "candidates": candidates, "calibrations": calibrations,
                 "primary_selection_metrics": metrics(selection_labels, primary_selection, task["class_order"], selection_weights),
                 "train_ids": fold["train_filenames"], "selection_ids": selection_ids, "test_ids": fold["test_filenames"],
                 "selection_scope": "inner_oof_of_outer_training" if task["dataset"] == "cat" else "official_validation_only",
                 "test_logits_computed": False, "class_order": task["class_order"], "target_interpretation": task["target_interpretation"]}
    # This selection record precedes every final-model fit and all test prediction.
    write_json(directory / "selection.json", selection)
    _npz(directory / "selection_predictions.npz", source_ids=np.array(selection_ids), labels=selection_labels,
         seed_logits=np.stack(selected_logits), seed_probabilities=np.stack(calibrated), primary_probabilities=primary_selection)
    model_records = []
    for seed_index, (seed, calibration) in enumerate(zip(seeds, calibrations)):
        fitted = fit_model(spec["head"], _subset(values, training_indices), y[training_indices], selected_parameters, seed, cpu_threads=protocol["cpu_threads"])
        total_fit_seconds += fitted["fit_seconds"]
        model_directory = directory / f"seed_{seed}"
        metadata = save_model(model_directory, fitted, temperature=calibration["temperature"], provenance={**contract,
            "feature": spec["feature"], "class_order": task["class_order"], "train_ids": fold["train_filenames"],
            "selection_ids": selection_ids, "test_ids": fold["test_filenames"], "temperature_fit_scope": selection["selection_scope"],
            "selection_sha256": file_hash(directory / "selection.json"), "all_missing_feature_columns": fitted["preprocessor"]["all_missing_columns"].tolist(),
            "cpu_threads": protocol["cpu_threads"], "evaluation_status": task["evaluation_status"]})
        # Verify saved numeric parameters on training rows, never held-out rows.
        probe_indices = training_indices[:min(7, len(training_indices))]
        expected = model_logits(fitted, _subset(values, probe_indices))
        actual, actual_logits = predict_exported(model_directory, _subset(values, probe_indices), return_logits=True)
        tolerance = 1e-6 if spec["head"] in {"mlp", "tcn"} else 1e-9
        if not np.allclose(actual_logits, expected, rtol=tolerance, atol=tolerance) or not np.array_equal(actual_logits.argmax(1), expected.argmax(1)):
            raise RuntimeError("Saved selected model replay changed logits or decisions")
        if task["dataset"] == "dog":
            replay_selection = model_logits(fitted, _subset(values, selection_indices))
            if not np.allclose(replay_selection, selected_logits[seed_index], rtol=tolerance, atol=tolerance):
                raise RuntimeError("Deterministic final refit disagrees with candidate validation logits")
        model_records.append({"seed": seed, "metadata_path": str((model_directory / "model.json").relative_to(output)).replace("\\", "/"),
                              "metadata_sha256": file_hash(model_directory / "model.json"), "model_sha256": metadata["model_sha256"]})
    selection["model_records"] = model_records
    # Preserve the original selection decision separately; this manifest adds only artifact references.
    write_json(directory / "trained_selection.json", selection)
    artifacts = {str(path.relative_to(directory)).replace("\\", "/"): file_hash(path) for path in directory.rglob("*") if path.is_file() and path.name != "completed.json"}
    write_json(completed_path, {"contract": contract, "artifact_hashes": artifacts, "fit_seconds_including_reused_work": total_fit_seconds,
                               "wall_seconds_this_invocation": time.perf_counter() - started, "reused_fit_count": reused_fit_count, "completed_at_utc": _now()})
    print(json.dumps({"phase": "model_complete", "task": task["task"], "model_id": spec["model_id"], "fold": fold_id,
                      "wall_seconds": time.perf_counter() - started, "test_evaluated": False}), flush=True)
    return selection


def train_stage(output_directory=DEFAULT_OUTPUT, *, stage="heads", task_filter=None):
    from threadpoolctl import threadpool_limits
    output = Path(output_directory)
    protocol = validate_protocol(output)
    tasks, store = load_tasks(), FeatureStore(output, protocol)
    specs = [spec for spec in MODEL_SPECS if stage == "all" or spec["stage"] == stage]
    if not specs:
        raise ValueError("Unknown training stage")
    if task_filter:
        tasks = [task for task in tasks if task["task"] in set(task_filter)]
    started = time.perf_counter()
    with threadpool_limits(limits=protocol["cpu_threads"]):
        for spec in specs:
            for task in tasks:
                values, feature_hash = store.for_task(task, spec["feature"])
                for fold in task["folds"]:
                    train_one(task, spec, fold, values, feature_hash, output, protocol)
    print(json.dumps({"phase": "stage_complete", "stage": stage, "wall_seconds": time.perf_counter() - started, "test_evaluated": False}), flush=True)


def freeze_selections(output_directory=DEFAULT_OUTPUT):
    output = Path(output_directory)
    protocol = validate_protocol(output)
    selected, records = {}, []
    for task in load_tasks():
        selected[task["task"]] = {}
        for fold in task["folds"]:
            choices = []
            for order, spec in enumerate(MODEL_SPECS):
                directory = output / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold['outer_fold']}"
                completed = _read_json(directory / "completed.json")
                if any(file_hash(directory / name) != digest for name, digest in completed["artifact_hashes"].items()):
                    raise ValueError("Completed training artifact changed before global selection freeze")
                selection = _read_json(directory / "trained_selection.json")
                metric = selection["primary_selection_metrics"]
                choices.append(((-round(metric["macro_f1"], 12), round(metric["log_loss"], 12), order), spec["model_id"], metric))
                records.append({"task": task["task"], "fold": fold["outer_fold"], "model_id": spec["model_id"],
                                "trained_selection": str((directory / "trained_selection.json").relative_to(output)).replace("\\", "/"),
                                "trained_selection_sha256": file_hash(directory / "trained_selection.json"),
                                "completed_sha256": file_hash(directory / "completed.json")})
            _, chosen, selection_metric = min(choices, key=lambda item: item[0])
            selected[task["task"]][str(fold["outer_fold"])] = {"model_id": chosen, "selection_metrics": selection_metric}
    freeze = {"schema_version": "animal-affect-global-selection-freeze-v2", "protocol_sha256": file_hash(output / "protocol.json"),
              "created_at_utc": _now(), "all_model_groups": len(MODEL_SPECS), "all_task_fold_models": len(records),
              "records": records, "selected_primary": selected, "test_evaluated_by_v2_before_this_freeze": False,
              "dog_test_status": "seen_test_exploratory_from_v1", "neural_seeds_all_retained": list(SEEDS),
              "feature_freezes": {path.name: file_hash(path) for path in sorted((output / "feature_freezes").glob("*.json"))}}
    path = output / "selection_freeze.json"
    if path.exists():
        old = _read_json(path)
        if {key: value for key, value in old.items() if key != "created_at_utc"} != {key: value for key, value in freeze.items() if key != "created_at_utc"}:
            raise ValueError("Existing global selection freeze differs")
        return old
    write_json(path, freeze)
    return freeze


def _bootstrap_observations(labels, scores):
    prediction, confidence = scores.argmax(axis=1), scores.max(axis=1)
    correct = (prediction == labels).astype(float)
    confusion = np.eye(9)[labels * 3 + prediction]
    loss = -np.log(np.clip(scores[np.arange(len(labels)), labels], 1e-15, 1))
    brier = np.sum((scores - np.eye(3)[labels]) ** 2, axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    bin_diff = np.eye(10)[bins] * (correct - confidence)[:, None]
    return np.column_stack([confusion, loss, brier, bin_diff])


def _metrics_from_observation_sums(sums, mass):
    normalized = sums / mass[:, None]
    confusion = normalized[:, :9].reshape(-1, 3, 3)
    diagonal = np.diagonal(confusion, axis1=1, axis2=2)
    true, predicted = confusion.sum(axis=2), confusion.sum(axis=1)
    f1 = np.divide(2 * diagonal, true + predicted, out=np.zeros_like(diagonal), where=true + predicted > 0).mean(axis=1)
    recall = np.divide(diagonal, true, out=np.zeros_like(diagonal), where=true > 0).mean(axis=1)
    return np.column_stack([f1, recall, diagonal.sum(axis=1), normalized[:, 9], normalized[:, 10], np.abs(normalized[:, 11:]).sum(axis=1)])


def paired_bootstrap(labels, predictions, groups, *, repetitions=2000, seed=20261019, owner_equal=False):
    """Vectorized paired resampling of fixed predictions, with no hidden model refits."""
    labels = np.asarray(labels, dtype=int)
    unique = sorted(set(groups))
    lookup = {group: index for index, group in enumerate(unique)}
    group_index = np.array([lookup[group] for group in groups])
    counts = np.bincount(group_index, minlength=len(unique))
    rng = np.random.default_rng(seed)
    multiplicities = np.zeros((repetitions, len(unique)), dtype=np.int64)
    for row in multiplicities:
        row[:] = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
    samples, intervals = {}, {}
    for name, scores in predictions.items():
        observations = _bootstrap_observations(labels, np.asarray(scores, dtype=np.float64))
        aggregates = np.zeros((len(unique), observations.shape[1]))
        np.add.at(aggregates, group_index, observations)
        mass = counts.astype(float)
        if owner_equal:
            aggregates /= counts[:, None]
            mass = np.ones(len(unique))
        values = _metrics_from_observation_sums(multiplicities @ aggregates, multiplicities @ mass)
        samples[name] = values
        intervals[name] = {metric: np.quantile(values[:, index], [0.025, 0.975]).tolist() for index, metric in enumerate(SCALAR_METRICS)}
    differences = {}
    for first in predictions:
        for second in predictions:
            if first == second or second not in {"panns__linear", "acoustic__linear", "v1_panns", "v1_acoustic"}:
                continue
            differences[f"{first}_minus_{second}"] = {metric: np.quantile(samples[first][:, index] - samples[second][:, index], [0.025, 0.975]).tolist()
                                                       for index, metric in enumerate(SCALAR_METRICS)}
    return {"intervals": intervals, "paired_difference_intervals": differences, "repetitions": repetitions, "seed": seed, "units": len(unique)}, samples


def _v1_reference(task):
    if task["dataset"] == "cat":
        rows = read_jsonl(ROOT / "runs/catmeows_context_v1/oof_predictions.jsonl")
        result = {}
        for feature in ("acoustic", "panns"):
            selected = {row["filename"]: row for row in rows if row["model"] == feature}
            if set(selected) != set(task["ids"]):
                raise ValueError("V1 Cat reference sample set mismatch")
            result[f"v1_{feature}"] = np.array([selected[source_id]["probabilities"] for source_id in task["ids"]])
        return task["ids"], result
    # Canine reference schema is read through the authoritative V1 prediction rows below.
    path = ROOT / "runs/dog_emotion_v1/test_predictions.jsonl"
    if not path.exists():
        return None
    rows = read_jsonl(path)
    ids = task["folds"][0]["test_filenames"]
    result = {}
    for feature in ("acoustic", "panns"):
        selected = {row["audio_id"]: row for row in rows if row.get("task") == f"{task['breed']}_{task['attribute']}" and row.get("family") == feature}
        if set(selected) == set(ids):
            result[f"v1_{feature}"] = np.array([selected[source_id]["probabilities"] for source_id in ids])
    return (ids, result) if result else None


def evaluate(output_directory=DEFAULT_OUTPUT):
    from threadpoolctl import threadpool_limits
    output = Path(output_directory)
    protocol = validate_protocol(output)
    freeze = freeze_selections(output)
    freeze_hash = file_hash(output / "selection_freeze.json")
    store, reports = FeatureStore(output, protocol), {}
    started = time.perf_counter()
    with threadpool_limits(limits=protocol["cpu_threads"]):
        for task in load_tasks():
            all_predictions, prediction_rows, primary_by_model = {}, [], {}
            evaluation_ids = task["ids"] if task["dataset"] == "cat" else task["folds"][0]["test_filenames"]
            result_index = {source_id: index for index, source_id in enumerate(evaluation_ids)}
            y = np.asarray(task["labels"], dtype=int)[_indices(task, evaluation_ids)]
            groups = [task["groups"][i] for i in _indices(task, evaluation_ids)]
            for spec in MODEL_SPECS:
                values, feature_hash = store.for_task(task, spec["feature"])
                seeds = protocol["seeds"] if spec["head"] in {"mlp", "tcn"} else [protocol["deterministic_head_seed"]]
                per_seed = {seed: np.full((len(evaluation_ids), 3), np.nan) for seed in seeds}
                primary = np.full((len(evaluation_ids), 3), np.nan)
                for fold in task["folds"]:
                    directory = output / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold['outer_fold']}"
                    selection = _read_json(directory / "trained_selection.json")
                    test_indices = _indices(task, fold["test_filenames"])
                    destination = [result_index[source_id] for source_id in fold["test_filenames"]]
                    fold_scores = []
                    for model_record in selection["model_records"]:
                        metadata_path = output / model_record["metadata_path"]
                        if file_hash(metadata_path) != model_record["metadata_sha256"]:
                            raise ValueError("Selected model metadata changed")
                        scores, logits = predict_exported(metadata_path, _subset(values, test_indices), return_logits=True)
                        seed = model_record["seed"]
                        per_seed[seed][destination] = scores
                        fold_scores.append(scores)
                        for position, task_index in enumerate(test_indices):
                            prediction_rows.append({"dataset": task["dataset"], "task": task["task"], "model_id": spec["model_id"], "head": spec["head"],
                                "feature": spec["feature"], "seed": seed, "fold": fold["outer_fold"], "source_id": task["ids"][task_index],
                                "true_label": task["class_order"][task["labels"][task_index]], "class_order": task["class_order"],
                                "probabilities": scores[position].tolist(), "uncalibrated_probabilities": probabilities(logits[position:position + 1])[0].tolist(),
                                "owner_component": task["groups"][task_index] if task["dataset"] == "cat" else None,
                                "model_artifact": model_record["metadata_path"], "model_sha256": model_record["model_sha256"],
                                "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash,
                                "evaluation_status": task["evaluation_status"]})
                    aggregate = np.mean(fold_scores, axis=0)
                    primary[destination] = aggregate
                    if len(seeds) > 1:
                        for position, task_index in enumerate(test_indices):
                            prediction_rows.append({"dataset": task["dataset"], "task": task["task"], "model_id": spec["model_id"], "head": spec["head"],
                                "feature": spec["feature"], "seed": "ensemble", "fold": fold["outer_fold"], "source_id": task["ids"][task_index],
                                "true_label": task["class_order"][task["labels"][task_index]], "class_order": task["class_order"], "probabilities": aggregate[position].tolist(),
                                "owner_component": task["groups"][task_index] if task["dataset"] == "cat" else None,
                                "model_artifacts": [record["metadata_path"] for record in selection["model_records"]],
                                "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash, "evaluation_status": task["evaluation_status"]})
                if not np.isfinite(primary).all():
                    raise RuntimeError("Incomplete held-out predictions")
                primary_by_model[spec["model_id"]] = primary
                for seed, scores in per_seed.items():
                    all_predictions[f"{spec['model_id']}__seed_{seed}"] = scores
                all_predictions[spec["model_id"]] = primary
                print(json.dumps({"phase": "evaluation_model", "task": task["task"], "model_id": spec["model_id"]}), flush=True)
            selected_scores = np.full((len(evaluation_ids), 3), np.nan)
            for fold in task["folds"]:
                chosen = freeze["selected_primary"][task["task"]][str(fold["outer_fold"])]["model_id"]
                destinations = [result_index[source_id] for source_id in fold["test_filenames"]]
                selected_scores[destinations] = primary_by_model[chosen][destinations]
                for position in destinations:
                    source_id = evaluation_ids[position]
                    prediction_rows.append({"dataset": task["dataset"], "task": task["task"], "model_id": "nested_selected" if task["dataset"] == "cat" else "validation_selected",
                        "selected_model_id": chosen, "head": "selection_pipeline", "feature": "inner_or_validation_selected", "seed": "ensemble",
                        "fold": fold["outer_fold"], "source_id": source_id, "true_label": task["class_order"][y[position]],
                        "class_order": task["class_order"], "probabilities": selected_scores[position].tolist(),
                        "owner_component": groups[position] if task["dataset"] == "cat" else None,
                        "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash, "evaluation_status": task["evaluation_status"]})
            selected_name = "nested_selected" if task["dataset"] == "cat" else "validation_selected"
            all_predictions[selected_name] = selected_scores
            primary_by_model[selected_name] = selected_scores
            prior = np.full((len(evaluation_ids), 3), np.nan)
            for fold in task["folds"]:
                counts = np.bincount(np.asarray(task["labels"])[_indices(task, fold["train_filenames"])], minlength=3)
                prior[[result_index[source_id] for source_id in fold["test_filenames"]]] = (counts + 1) / (counts.sum() + 3)
            all_predictions["training_prior"] = prior
            primary_by_model["training_prior"] = prior
            reference = _v1_reference(task)
            if reference:
                reference_ids, reference_predictions = reference
                if reference_ids != evaluation_ids:
                    raise ValueError("V1 reference order differs")
                primary_by_model.update(reference_predictions)
                all_predictions.update(reference_predictions)
            task_directory = output / "tasks" / task["task"]
            _jsonl(task_directory / "predictions.jsonl", prediction_rows)
            summary = {name: {"clip_weighted": metrics(y, scores, task["class_order"])} for name, scores in all_predictions.items()}
            if task["dataset"] == "cat":
                owner_weights = _weights(groups)
                for name, scores in all_predictions.items():
                    summary[name]["owner_equal_weighted"] = metrics(y, scores, task["class_order"], owner_weights)
                    summary[name]["by_group"] = {group: metrics(y[np.array(groups) == group], scores[np.array(groups) == group], task["class_order"]) for group in sorted(set(groups))}
                    summary[name]["by_fold"] = {}
                    for fold in task["folds"]:
                        mask = np.isin(evaluation_ids, fold["test_filenames"])
                        fold_groups = np.array(groups)[mask].tolist()
                        summary[name]["by_fold"][str(fold["outer_fold"])] = {"clip_weighted": metrics(y[mask], scores[mask], task["class_order"]),
                            "owner_equal_weighted": metrics(y[mask], scores[mask], task["class_order"], _weights(fold_groups))}
            uncertainty = {}
            weightings = [False, True] if task["dataset"] == "cat" else [False]
            for owner_equal in weightings:
                weighting = "owner_equal_weighted" if owner_equal else "clip_weighted"
                result, samples = paired_bootstrap(y, primary_by_model, groups, repetitions=protocol["bootstrap"]["repetitions"], seed=protocol["bootstrap"]["seed"], owner_equal=owner_equal)
                result["interpretation"] = protocol["bootstrap"]["cat" if task["dataset"] == "cat" else "dog"]
                uncertainty[weighting] = result
                _npz(task_directory / f"bootstrap_{weighting}.npz", metric_names=np.array(SCALAR_METRICS), **samples)
            stability = {}
            primary_weighting = "owner_equal_weighted" if task["dataset"] == "cat" else "clip_weighted"
            for spec in MODEL_SPECS:
                if spec["head"] not in {"mlp", "tcn"}:
                    continue
                seed_metrics = [{"seed": seed, **{metric: summary[f"{spec['model_id']}__seed_{seed}"][primary_weighting][metric] for metric in SCALAR_METRICS}} for seed in SEEDS]
                stability[spec["model_id"]] = {"all_seeds": seed_metrics, "mean": {metric: float(np.mean([row[metric] for row in seed_metrics])) for metric in SCALAR_METRICS},
                    "standard_deviation_population": {metric: float(np.std([row[metric] for row in seed_metrics])) for metric in SCALAR_METRICS},
                    "test_seed_selection_performed": False, "primary_output": "all-three-calibrated-probability mean"}
            report = {"schema_version": "animal-affect-task-report-v2", "task": task["task"], "dataset": task["dataset"],
                      "evaluation_status": task["evaluation_status"], "target_interpretation": task["target_interpretation"], "class_order": task["class_order"],
                      "evaluation_clips": len(y), "prediction_rows": len(prediction_rows), "model_metrics": summary, "uncertainty": uncertainty,
                      "neural_seed_stability": stability, "selected_primary_by_fold": freeze["selected_primary"][task["task"]],
                      "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash,
                      "prediction_sha256": file_hash(task_directory / "predictions.jsonl"),
                      "limitations": ["Fixed-development comparisons, not an untouched external confirmation study.",
                          "Confidence intervals are conditional on fixed predictions and omit fitting and earlier experiment selection uncertainty.",
                          task.get("identity_limitation", "Only 11 owner components; household/breed confounding and uneven inner group sizes remain."),
                          "No validated animal-intention ground truth; Cat context and human-perceived Dog labels have different meanings."]}
            write_json(task_directory / "report.json", report)
            reports[task["task"]] = {"path": str((task_directory / "report.json").relative_to(output)).replace("\\", "/"), "sha256": file_hash(task_directory / "report.json"),
                                      "evaluation_clips": len(y), "model_groups": len(MODEL_SPECS)}
    report = {"schema_version": "animal-affect-benchmark-report-v2", "status": "complete", "completed_at_utc": _now(),
              "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash,
              "tasks": reports, "evaluation_wall_seconds": time.perf_counter() - started,
              "all_neural_seeds_reported": list(SEEDS), "v1_files_modified": False, "gpu_used": False}
    write_json(output / "report.json", report)
    return report

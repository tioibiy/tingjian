"""Source-grouped input-augmentation comparisons with frozen audio encoders.

V1/V2 protocols, modules and artifacts are read-only dependencies.  Each
original recording contributes one unit of training mass, regardless of its
number of augmented copies.  The experiment runner is added only after the
transformation/cache contract and finite comparison budget are approved.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np

from . import affect_benchmark_v2 as v2
from .common import file_hash, object_hash, write_json

ROOT = v2.ROOT
DEFAULT_OUTPUT = ROOT / "runs/affect_augmentation_v3"
DEFAULT_CACHE = ROOT / "data/affect_features_v3"
FEATURES = ("egemaps88", "panns_mean", "beats_mean")
DIMENSIONS = {"egemaps88": 88, "panns_mean": 2048, "beats_mean": 768}
TRAIN_CONDITIONS = {"clean": ["clean"], "gain": ["clean", "gain"],
                    "noise": ["clean", "noise"], "silence": ["clean", "silence"],
                    "combined": ["clean", "gain", "noise", "silence"]}
BOUNDARIES = ("center_uniform", "right_coverage", "center_coverage")
STRESS_CONDITIONS = ("gain_low", "gain_high", "noise20", "noise30", "silence", "composite")
SEED = 20261016
MODEL_SPECS = tuple(
    [{"model_id": f"{feature}__{regime}", "feature": feature, "augmentation": regime,
      "processor": "right_uniform", "training_conditions": conditions,
      "clean_condition": "clean", "stage": "augmentation"}
     for feature in FEATURES for regime, conditions in TRAIN_CONDITIONS.items()]
    + [{"model_id": f"{feature}__{boundary}", "feature": feature, "augmentation": "clean",
        "processor": boundary, "training_conditions": [boundary],
        "clean_condition": boundary, "stage": "boundary"}
       for feature in ("panns_mean", "beats_mean") for boundary in BOUNDARIES]
)


def protocol_blueprint():
    """Reviewable finite design; this is not a fitted experiment or freeze."""
    return {"schema_version": "animal-affect-augmentation-design-v3", "cpu_only": True,
            "model_specs": list(MODEL_SPECS), "grid": v2.finite_grid("linear"), "seed": SEED,
            "source_weighting": "Each original recording has unit base mass; its K_i copies have weight 1/K_i. Balanced loss factors use original-source class counts N/(3*n_c). No owner weights in training.",
            "preprocessing": "Current training rows only; source-equal weighted median over nonmissing values, midpoint at exactly half mass, all-missing=0; then impute and source-equal weighted mean/population std. No class-balanced preprocessing.",
            "source_group_boundary": "Split original sources first. Every augmented copy follows its original source. Preserve V1 Cat outer/inner owner-disjoint folds and Dog official source splits exactly.",
            "combined_training": "A set of four independently represented copies: clean, gain, noise, silence. It is not a sequential composition.",
            "candidate_selection": "Clean inner-OOF macro-F1 (Cat owner-equal) or clean official-validation macro-F1 (Dog clip-equal); ties to 1e-12 by lower uncalibrated log loss then finite grid order.",
            "calibration": "One scalar T in [0.1,10], fit only on selected candidate's clean inner-OOF/official-validation logits. Compare bounded optimizer candidate plus exact T=1,0.1,10 by actual weighted clean NLL, deterministic candidate order for exact ties; retain every candidate. No augmented/stress validation labels.",
            "primary_selection": "After all 21 groups complete, choose separately per outer fold/task by clean calibrated selection macro-F1, log loss, then protocol order. Freeze all 189 decisions before any held-out prediction.",
            "test_gate": "Training computes no Cat outer or Dog official-test logits. Main and stress evaluation require immutable global selection freeze. Stress is never used to tune or choose any model.",
            "main_cache_files": 36, "stress_cache_files": 108, "final_model_decisions": 189,
            "expected_fit_calls": 2583, "stress_conditions": list(STRESS_CONDITIONS),
            "evaluation_metrics": list(v2.SCALAR_METRICS),
            "stability_metrics": ["prediction_flip_rate", "mean_total_variation", "mean_absolute_confidence_change", "accuracy_change", "correct_to_wrong_rate", "wrong_to_correct_rate", "macro_f1_change"],
            "bootstrap": {"repetitions": 2000, "seed": 20261023, "confidence": 0.95,
                "cat": "paired original owner-component resampling; owner-equal primary, clip-weighted secondary",
                "dog": "paired original test-recording resampling; no released dog/video identity groups",
                "limits": "Fixed-prediction intervals omit fitting and experiment-selection uncertainty; all reused V1/V2 test outcomes are development comparisons."},
            "encoder_finetuning": False, "training_augmentation_seed_namespace": "affect-v3-train-20261016",
            "stress_waveforms": "New fixed stress transformations, disjoint from training perturbation draws; clean uses the original main-cache features.",
            "cache_schema": {"npz_keys": ["sample_ids", "values"], "metadata_suffix": ".metadata.json",
                "index_entries": "artifacts list containing relative_path, artifact_sha256, metadata_path, metadata_sha256",
                "labels": "Read only from immutable authoritative source manifests, never from cache metadata."}}


def source_equal_weights(source_ids, labels, *, class_weight=None):
    """Return source-equal preprocessing weights and explicit loss weights.

    Class balancing uses counts of *original recordings*, never augmented
    rows.  It does not affect imputation or scaling.  The total base and loss
    mass both equal the number of original recordings.
    """
    sources = [str(value) for value in source_ids]
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) != len(sources) or not len(sources):
        raise ValueError("Expected one source ID and label per training row")
    if any(not value for value in sources) or not set(y).issubset({0, 1, 2}):
        raise ValueError("Invalid source IDs or three-class labels")
    if class_weight not in (None, "balanced"):
        raise ValueError("Unsupported class weighting")
    source_labels = {}
    for source, label in zip(sources, y):
        if source in source_labels and source_labels[source] != int(label):
            raise ValueError("Augmented copies of one source have conflicting labels")
        source_labels[source] = int(label)
    copies = Counter(sources)
    base = np.array([1.0 / copies[source] for source in sources], dtype=np.float64)
    original_counts = np.bincount(list(source_labels.values()), minlength=3)
    if set(source_labels.values()) != {0, 1, 2}:
        raise ValueError("Training requires all three original-source classes")
    factors = (len(source_labels) / (3 * original_counts)
               if class_weight == "balanced" else np.ones(3, dtype=np.float64))
    loss = base * factors[y]
    _, source_indices = np.unique(sources, return_inverse=True)
    source_mass = np.bincount(source_indices, weights=base)
    if not np.allclose(source_mass, 1.0, rtol=0, atol=1e-12):
        raise RuntimeError("Original recording lost unit preprocessing mass")
    if not np.isclose(base.sum(), len(source_labels), rtol=0, atol=1e-10):
        raise RuntimeError("Base training mass changed")
    if not np.isclose(loss.sum(), len(source_labels), rtol=0, atol=1e-10):
        raise RuntimeError("Loss training mass changed")
    metadata = {
        "policy": "one unit per original recording; each of K_i copies has base weight 1/K_i",
        "original_recordings": len(source_labels), "training_rows": len(sources),
        "original_class_counts": original_counts.tolist(), "class_weight": class_weight,
        "class_loss_factors": factors.tolist(), "base_weight_sum": float(base.sum()),
        "loss_weight_sum": float(loss.sum()), "copies_per_source": dict(sorted(copies.items())),
        "source_label_pairs_sha256": object_hash(sorted(source_labels.items())),
        "base_weights_sha256": hashlib.sha256(base.astype("<f8").tobytes()).hexdigest(),
        "loss_weights_sha256": hashlib.sha256(loss.astype("<f8").tobytes()).hexdigest(),
        "preprocessor_class_weighted": False,
    }
    return base, loss, metadata


def validate_source_partition(source_ids, *, allowed_source_ids, forbidden_source_ids=(),
                              variant_ids=None, source_groups=None, forbidden_groups=()):
    """Reject leakage before indexing rows or fitting any preprocessing.

    Original fold membership is authoritative.  Optional group checks protect
    Cat owner components and any future verified dog/recording identities.
    """
    sources = [str(value) for value in source_ids]
    allowed = set(allowed_source_ids)
    forbidden = set(forbidden_source_ids)
    if allowed & forbidden:
        raise ValueError("Allowed and forbidden original source sets overlap")
    if not sources or set(sources) != allowed:
        raise ValueError("Training copies must cover exactly the allowed original sources")
    if set(sources) & forbidden:
        raise ValueError("Held-out original source entered training")
    if variant_ids is not None:
        variants = [str(value) for value in variant_ids]
        if len(variants) != len(sources) or any(not value for value in variants):
            raise ValueError("Invalid variant IDs")
        if len(set(zip(sources, variants))) != len(sources):
            raise ValueError("Duplicate source/variant row")
    if source_groups is not None:
        if not allowed.issubset(source_groups):
            raise ValueError("Missing authoritative source-group mapping")
        if {source_groups[source] for source in sources} & set(forbidden_groups):
            raise ValueError("Held-out identity group entered training")
    return {"original_source_ids_sha256": object_hash(sorted(allowed)),
            "training_rows": len(sources), "original_recordings": len(allowed)}


def weighted_median(values, weights):
    """Weighted median with midpoint at exactly half mass, ignoring NaNs.

    Equal-valued entries are combined first, so splitting their weight across
    identical copies cannot move the median.  Uniform weights match np.median.
    """
    values, weights = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or weights.shape != values.shape or not len(values):
        raise ValueError("Expected aligned nonempty weighted values")
    if np.isinf(values).any() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Expected finite-or-NaN values and positive finite weights")
    mask = ~np.isnan(values)
    if not mask.any():
        return 0.0
    unique, inverse = np.unique(values[mask], return_inverse=True)
    mass = np.bincount(inverse, weights=weights[mask], minlength=len(unique))
    cumulative = np.cumsum(mass)
    half = cumulative[-1] / 2
    index = int(np.searchsorted(cumulative, half, side="left"))
    tolerance = 8 * np.finfo(np.float64).eps * cumulative[-1]
    if index > 0 and abs(cumulative[index - 1] - half) <= tolerance:
        index -= 1
    if index + 1 < len(unique) and abs(cumulative[index] - half) <= tolerance:
        return float(unique[index] / 2 + unique[index + 1] / 2)
    return float(unique[index])


def fit_weighted_preprocessor(values, sample_weight):
    """Fit impute-then-scale on current training rows and source-equal mass."""
    x, weights = np.asarray(values, dtype=np.float64), np.asarray(sample_weight, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not x.shape[1] or weights.shape != (len(x),) or np.isinf(x).any():
        raise ValueError("Expected weighted finite-or-NaN training matrix")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Preprocessing weights must be positive and finite")
    missing = np.isnan(x).all(axis=0)
    medians = np.array([weighted_median(x[:, column], weights) for column in range(x.shape[1])])
    filled = np.where(np.isnan(x), medians, x)
    mean = np.average(filled, axis=0, weights=weights)
    scale = np.sqrt(np.average((filled - mean) ** 2, axis=0, weights=weights))
    scale[scale < np.finfo(np.float64).eps] = 1.0
    if not all(np.isfinite(array).all() for array in (medians, mean, scale)):
        raise ValueError("Nonfinite fitted preprocessing statistics")
    return {"median": medians, "mean": mean, "scale": scale,
            "all_missing_columns": np.flatnonzero(missing)}


def fit_weighted_linear(values, labels, source_ids, parameters, seed):
    """Fit frozen-feature LR with conserved source mass; accepts no eval data."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    started = time.perf_counter()
    y = np.asarray(labels, dtype=np.int64)
    base, loss, weighting = source_equal_weights(source_ids, y, class_weight=parameters["class_weight"])
    preprocessor = fit_weighted_preprocessor(values, base)
    normalized = v2.transform(values, preprocessor)
    estimator = LogisticRegression(C=parameters["C"], class_weight=None, solver=parameters["solver"],
        max_iter=parameters["max_iter"], tol=parameters["tol"], random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(normalized, y, sample_weight=loss)
    if estimator.classes_.tolist() != [0, 1, 2]:
        raise ValueError("Unexpected trained class order")
    model = {"head": "linear", "parameters": dict(parameters), "seed": int(seed),
             "dimension": normalized.shape[1], "preprocessor": preprocessor,
             "arrays": {"coefficients": estimator.coef_, "intercept": estimator.intercept_},
             "source_weighting": weighting, "fit_seconds": time.perf_counter() - started}
    expected = estimator.decision_function(normalized)
    exported = v2.model_logits(model, values)
    if not np.allclose(expected, exported, atol=1e-10, rtol=1e-10) or not np.array_equal(expected.argmax(1), exported.argmax(1)):
        raise RuntimeError("Numeric weighted-LR export changed margins or decisions")
    return model


def fit_temperature(logits, labels, weights=None):
    """Clean-only calibration with explicit exact-boundary candidates."""
    from scipy.optimize import minimize_scalar
    y = np.asarray(labels, dtype=int)
    def objective(temperature):
        scores = v2.probabilities(logits, temperature)
        return float(np.average(-np.log(np.clip(scores[np.arange(len(y)), y], 1e-15, 1)), weights=weights))
    optimized = minimize_scalar(lambda value: objective(math.exp(float(value))), method="bounded",
        bounds=(math.log(.1), math.log(10.)), options={"xatol": 1e-9})
    if not optimized.success or not np.isfinite(optimized.fun):
        raise RuntimeError("Temperature optimization failed")
    candidates = [{"name": name, "temperature": temperature, "log_loss": objective(temperature)}
                  for name, temperature in [("identity", 1.), ("lower_endpoint", .1), ("upper_endpoint", 10.),
                                            ("bounded_optimizer", math.exp(float(optimized.x)))]]
    selected = min(range(len(candidates)), key=lambda index: (candidates[index]["log_loss"], index))
    choice = candidates[selected]
    return choice["temperature"], {"temperature": choice["temperature"], "before_log_loss": candidates[0]["log_loss"],
        "after_log_loss": choice["log_loss"], "selection_clips": len(y), "candidates": candidates,
        "selected_candidate": choice["name"], "scope": "clean selection logits only"}


def _relative(path, root=ROOT):
    return str(Path(path).resolve().relative_to(Path(root).resolve())).replace("\\", "/")


def source_fingerprints(feature_protocol_path):
    result = v2.source_fingerprints()
    paths = [Path(__file__), ROOT / "tools/train_affect_augmentation_v3.py",
             ROOT / "runs/affect_benchmark_v2/protocol.json",
             ROOT / "runs/affect_benchmark_v2/selection_freeze.json",
             ROOT / "runs/affect_benchmark_v2/report.json", Path(feature_protocol_path),
             ROOT / "src/animal_voice/affect_features_v2.py",
             ROOT / "src/animal_voice/affect_features_v3.py",
             ROOT / "tools/extract_affect_features_v3.py", ROOT / "configs/affect_features_v2.json",
             ROOT / "configs/affect_augmentation_analysis_v3.json"]
    for path in paths:
        result[_relative(path)] = file_hash(path)
    feature_protocol = v2._read_json(feature_protocol_path)
    for name, digest in feature_protocol.get("source_fingerprints", {}).items():
        path = ROOT / name
        if file_hash(path) != digest:
            raise ValueError("Feature transformation source differs from its protocol")
        result[_relative(path)] = digest
    return result


def expected_cache_paths(*, stress=False):
    if stress:
        processors = [(feature, "right_uniform") for feature in FEATURES]
        processors += [(feature, boundary) for feature in ("panns_mean", "beats_mean") for boundary in BOUNDARIES]
        return [f"stress/{dataset}/{feature}/{processor}/{condition}.npz"
                for dataset in ("cat", "dog") for feature, processor in processors for condition in STRESS_CONDITIONS]
    pairs = [(feature, condition) for feature in FEATURES for condition in ("clean", "gain", "noise", "silence")]
    pairs += [(feature, condition) for feature in ("panns_mean", "beats_mean") for condition in BOUNDARIES]
    return [f"{dataset}/{feature}/{condition}.npz" for dataset in ("cat", "dog") for feature, condition in pairs]


def _inside_cache(cache_root, relative_path):
    root = Path(cache_root).resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Cache path escapes its declared directory")
    return path


def _index_entries(cache_root, *, stress=False):
    index = v2._read_json(Path(cache_root) / ("stress_index.json" if stress else "main_index.json"))
    rows = index["artifacts"]
    if not isinstance(rows, list) or len({row["relative_path"] for row in rows}) != len(rows):
        raise ValueError("Cache index contains duplicate or malformed artifact entries")
    return {row["relative_path"]: row for row in rows}


def snapshot_cache(cache_root, *, feature_protocol_sha256, stress=False):
    entries = _index_entries(cache_root, stress=stress)
    provenance_sha256 = file_hash(Path(cache_root) / "provenance.json")
    index = v2._read_json(Path(cache_root) / ("stress_index.json" if stress else "main_index.json"))
    if index["transform_protocol_sha256"] != feature_protocol_sha256 or index["provenance_sha256"] != provenance_sha256:
        raise ValueError("Feature index protocol/provenance mismatch")
    snapshot = []
    for name in sorted(expected_cache_paths(stress=stress)):
        if name not in entries:
            raise ValueError(f"Required cache artifact is not ready: {name}")
        entry = dict(entries[name])
        path = _inside_cache(cache_root, name)
        metadata_path = _inside_cache(cache_root, entry["metadata_path"])
        if metadata_path != path.with_suffix(".metadata.json"):
            raise ValueError("Cache metadata does not match artifact filename")
        if file_hash(path) != entry["artifact_sha256"] or file_hash(metadata_path) != entry["metadata_sha256"]:
            raise ValueError("Cache artifact or metadata SHA256 mismatch")
        metadata = v2._read_json(metadata_path)
        if metadata["transform_protocol_sha256"] != feature_protocol_sha256:
            raise ValueError("Cache transform protocol differs from frozen transformation protocol")
        if metadata["provenance_sha256"] != provenance_sha256:
            raise ValueError("Cache extractor provenance mismatch")
        if metadata.get("artifact_sha256", entry["artifact_sha256"]) != entry["artifact_sha256"]:
            raise ValueError("Cache metadata artifact SHA256 mismatch")
        snapshot.append(entry)
    return snapshot


def freeze_protocol(output_directory=DEFAULT_OUTPUT, *, cache_root=DEFAULT_CACHE,
                    feature_protocol_path, cpu_threads=2):
    if not 1 <= cpu_threads <= 4:
        raise ValueError("CPU thread budget must be 1..4")
    output = Path(output_directory)
    if (output / "protocol.json").exists():
        return validate_protocol(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Protocol freeze needs an empty output directory")
    feature_protocol_path = Path(feature_protocol_path).resolve()
    snapshot = snapshot_cache(cache_root, feature_protocol_sha256=file_hash(feature_protocol_path))
    tasks = v2.load_tasks()
    protocol = {**protocol_blueprint(), "schema_version": "animal-affect-augmentation-protocol-v3",
        "status": "frozen_before_supervised_v3_training", "created_at_utc": v2._now(),
        "cpu_threads": cpu_threads, "cache_root": _relative(cache_root),
        "feature_protocol_path": _relative(feature_protocol_path),
        "feature_protocol_sha256": file_hash(feature_protocol_path),
        "source_fingerprints": source_fingerprints(feature_protocol_path),
        "tasks": [v2._public_task(task) for task in tasks],
        "main_cache_snapshot": snapshot, "main_cache_snapshot_sha256": object_hash(snapshot),
        "main_index_sha256": file_hash(Path(cache_root) / "main_index.json"),
        "feature_provenance_sha256": file_hash(Path(cache_root) / "provenance.json"),
        "cache_append_policy": "Main and stress use separate immutable main_index.json/stress_index.json. Every frozen entry and its artifact/metadata must remain identical.",
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "soundfile")}}
    protocol["protocol_content_sha256"] = object_hash(protocol)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", protocol)
    return protocol


def validate_protocol(output_directory, *, verify_cache=True):
    protocol = v2._read_json(Path(output_directory) / "protocol.json")
    if object_hash({key: value for key, value in protocol.items() if key != "protocol_content_sha256"}) != protocol["protocol_content_sha256"]:
        raise ValueError("Frozen V3 protocol content changed")
    if protocol["source_fingerprints"] != source_fingerprints(ROOT / protocol["feature_protocol_path"]):
        raise ValueError("Source fingerprint changed after V3 freeze")
    if protocol["model_specs"] != list(MODEL_SPECS) or protocol["grid"] != v2.finite_grid("linear"):
        raise ValueError("Frozen V3 matrix/grid changed")
    if protocol["tasks"] != [v2._public_task(task) for task in v2.load_tasks()]:
        raise ValueError("Authoritative original-source tasks changed")
    if verify_cache:
        if file_hash(ROOT / protocol["cache_root"] / "main_index.json") != protocol["main_index_sha256"] or file_hash(ROOT / protocol["cache_root"] / "provenance.json") != protocol["feature_provenance_sha256"]:
            raise ValueError("Frozen main index or extractor provenance changed")
        snapshot = snapshot_cache(ROOT / protocol["cache_root"], feature_protocol_sha256=protocol["feature_protocol_sha256"])
        if snapshot != protocol["main_cache_snapshot"] or object_hash(snapshot) != protocol["main_cache_snapshot_sha256"]:
            raise ValueError("Frozen main cache entries changed")
    return protocol


class FeatureStore:
    """Load each dense NPZ once, validating original IDs before fold indexing."""
    def __init__(self, protocol, *, stress_snapshot=None):
        self.protocol = protocol
        self.root = ROOT / protocol["cache_root"]
        self.entries = {row["relative_path"]: row for row in protocol["main_cache_snapshot"]}
        if stress_snapshot:
            self.entries.update({row["relative_path"]: row for row in stress_snapshot})
        self.cache = {}
        tasks = v2.load_tasks()
        self.all_ids = {dataset: sorted({source for task in tasks if task["dataset"] == dataset for source in task["ids"]}) for dataset in ("cat", "dog")}
        self.dog_train = sorted({source for task in tasks if task["dataset"] == "dog" for source in task["folds"][0]["train_filenames"]})
        self.dog_test = sorted({source for task in tasks if task["dataset"] == "dog" for source in task["folds"][0]["test_filenames"]})

    def get(self, dataset, feature, condition, source_ids, *, processor=None, stress=False):
        name = (f"stress/{dataset}/{feature}/{processor}/{condition}.npz" if stress
                else f"{dataset}/{feature}/{condition}.npz")
        if name not in self.entries:
            raise ValueError(f"Cache was not frozen for this evaluation: {name}")
        if name not in self.cache:
            entry = self.entries[name]
            path = _inside_cache(self.root, name)
            metadata_path = _inside_cache(self.root, entry["metadata_path"])
            if file_hash(path) != entry["artifact_sha256"] or file_hash(metadata_path) != entry["metadata_sha256"]:
                raise ValueError("Frozen feature artifact or metadata changed")
            metadata = v2._read_json(metadata_path)
            if metadata["dataset"] != dataset or metadata["feature"] != feature or metadata["condition"] != condition:
                raise ValueError("Feature cache semantic identity mismatch")
            if stress and metadata["processor"] != processor:
                raise ValueError("Stress cache preprocessing mismatch")
            manifest = ROOT / ("data/catmeows_research/manifest.jsonl" if dataset == "cat" else "data/emotionalcanines_research/clean_manifest.jsonl")
            if metadata["source_manifest_sha256"] != file_hash(manifest) or metadata["transform_protocol_sha256"] != self.protocol["feature_protocol_sha256"]:
                raise ValueError("Feature source manifest or transformation protocol changed")
            with np.load(path, allow_pickle=False) as data:
                if set(data.files) != {"sample_ids", "values"}:
                    raise ValueError("Unexpected feature NPZ keys")
                ids, values = data["sample_ids"].tolist(), data["values"].copy()
            expected = self.all_ids[dataset]
            if dataset == "dog" and stress:
                expected = self.dog_test
            elif dataset == "dog" and condition in {"gain", "noise", "silence"}:
                expected = self.dog_train
            if len(ids) != len(set(ids)) or set(ids) != set(expected):
                raise ValueError("Feature cache original-source set mismatch")
            if values.shape != (len(ids), DIMENSIONS[feature]) or not np.issubdtype(values.dtype, np.number):
                raise ValueError("Feature cache shape or dtype mismatch")
            if np.isinf(values).any() or (feature != "egemaps88" and np.isnan(values).any()):
                raise ValueError("Invalid feature values")
            self.cache[name] = values, {source: index for index, source in enumerate(ids)}
        values, lookup = self.cache[name]
        if any(source not in lookup for source in source_ids):
            raise ValueError("Required original source absent from cached condition")
        return values[[lookup[source] for source in source_ids]].copy()


def training_bundle(task, spec, source_ids, store, *, forbidden_ids):
    ids = list(source_ids)
    authoritative = {source: (label, group) for source, label, group in zip(task["ids"], task["labels"], task["groups"])}
    conditions = spec["training_conditions"]
    expanded = ids * len(conditions)
    variants = [condition for condition in conditions for _ in ids]
    validate_source_partition(expanded, allowed_source_ids=ids, forbidden_source_ids=forbidden_ids,
        variant_ids=variants, source_groups={source: group for source, (_, group) in authoritative.items()},
        forbidden_groups={authoritative[source][1] for source in forbidden_ids})
    rows = np.concatenate([store.get(task["dataset"], spec["feature"], condition, ids) for condition in conditions])
    labels = np.array([authoritative[source][0] for source in expanded], dtype=int)
    provenance = {"train_ids_sha256": object_hash(ids), "expanded_source_condition_sha256": object_hash(list(zip(expanded, variants))),
                  "training_rows": len(expanded), "original_recordings": len(ids), "training_conditions": conditions}
    return rows, labels, expanded, provenance


def _fit_task_sources(task, spec, ids, forbidden_ids, store, parameters, seed):
    values, labels, sources, provenance = training_bundle(task, spec, ids, store, forbidden_ids=forbidden_ids)
    model = fit_weighted_linear(values, labels, sources, parameters, seed)
    return model, {**provenance, "fit_seconds": model["fit_seconds"],
                   "base_weight_sum": model["source_weighting"]["base_weight_sum"],
                   "loss_weight_sum": model["source_weighting"]["loss_weight_sum"],
                   "all_missing_feature_columns": model["preprocessor"]["all_missing_columns"].tolist()}


def train_one(task, spec, fold, store, output, protocol):
    output = Path(output)
    directory = output / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold['outer_fold']}"
    contract = {"protocol_sha256": file_hash(output / "protocol.json"),
                "main_cache_snapshot_sha256": protocol["main_cache_snapshot_sha256"],
                "task": task["task"], "model_id": spec["model_id"], "fold": fold["outer_fold"]}
    completed_path = directory / "completed.json"
    if completed_path.exists():
        completed = v2._read_json(completed_path)
        if completed["contract"] != contract or any(file_hash(directory / name) != digest for name, digest in completed["artifact_hashes"].items()):
            raise ValueError("Completed V3 training artifact changed")
        print(json.dumps({"phase": "resume_model", **contract}), flush=True)
        return v2._read_json(directory / "trained_selection.json")
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    selection_ids, selection_indices, inner_splits, selection_weights = v2._selection_inputs(task, fold)
    labels = np.asarray(task["labels"], dtype=int)[selection_indices]
    all_ids = set(task["ids"])
    candidates, all_logits, total_fit_seconds, reused = [], [], 0.0, 0
    for candidate_index, parameters in enumerate(protocol["grid"]):
        cache = directory / "tuning" / f"candidate_{candidate_index}_seed_{protocol['seed']}.npz"
        expected = {**contract, "parameters": parameters, "seed": protocol["seed"],
                    "selection_ids_sha256": object_hash(selection_ids), "selection_condition": spec["clean_condition"]}
        cached = v2._candidate_cached(cache, expected)
        if cached:
            logits, metadata = cached
            reused += len(metadata["fits"])
        else:
            fits = []
            if task["dataset"] == "cat":
                logits = np.full((len(selection_ids), 3), np.nan)
                for inner_index, (local_train, local_validation) in enumerate(inner_splits):
                    train_ids = [selection_ids[index] for index in local_train]
                    validation_ids = [selection_ids[index] for index in local_validation]
                    fitted, fit_record = _fit_task_sources(task, spec, train_ids, all_ids - set(train_ids), store, parameters, protocol["seed"])
                    clean_values = store.get(task["dataset"], spec["feature"], spec["clean_condition"], validation_ids)
                    logits[local_validation] = v2.model_logits(fitted, clean_values)
                    fits.append({**fit_record, "inner_fold": inner_index, "validation_ids_sha256": object_hash(validation_ids),
                                 "validation_condition": spec["clean_condition"]})
            else:
                train_ids = fold["train_filenames"]
                fitted, fit_record = _fit_task_sources(task, spec, train_ids, all_ids - set(train_ids), store, parameters, protocol["seed"])
                clean_values = store.get(task["dataset"], spec["feature"], spec["clean_condition"], selection_ids)
                logits = v2.model_logits(fitted, clean_values)
                fits.append({**fit_record, "validation_ids_sha256": object_hash(selection_ids), "validation_condition": spec["clean_condition"]})
            if logits.shape != (len(selection_ids), 3) or not np.isfinite(logits).all():
                raise RuntimeError("Clean selection logits contain holes or invalid values")
            v2._npz(cache, logits=logits, source_ids=np.array(selection_ids), labels=labels)
            metadata = {"contract": expected, "logits_sha256": file_hash(cache), "fits": fits, "created_at_utc": v2._now()}
            write_json(cache.with_suffix(".json"), metadata)
        total_fit_seconds += sum(row["fit_seconds"] for row in metadata["fits"])
        score = v2.metrics(labels, v2.probabilities(logits), task["class_order"], selection_weights)
        candidates.append({"candidate_index": candidate_index, "parameters": parameters, "selection_metrics": score,
                           "logits_sha256": metadata["logits_sha256"], "cache": _relative(cache, output)})
        all_logits.append(logits)
    selected_index = min(range(len(candidates)), key=lambda index: (-round(candidates[index]["selection_metrics"]["macro_f1"], 12),
                         round(candidates[index]["selection_metrics"]["log_loss"], 12), index))
    parameters = candidates[selected_index]["parameters"]
    selected_logits = all_logits[selected_index]
    temperature, calibration = fit_temperature(selected_logits, labels, selection_weights)
    calibrated = v2.probabilities(selected_logits, temperature)
    selection = {"schema_version": "animal-affect-augmentation-selection-v3", **contract, **spec,
        "created_at_utc": v2._now(), "selected_candidate_index": selected_index,
        "selected_parameters": parameters, "seed": protocol["seed"], "candidates": candidates,
        "calibration": calibration, "primary_selection_metrics": v2.metrics(labels, calibrated, task["class_order"], selection_weights),
        "train_ids": fold["train_filenames"], "selection_ids": selection_ids, "test_ids": fold["test_filenames"],
        "selection_scope": "clean_inner_oof_of_outer_training" if task["dataset"] == "cat" else "clean_official_validation_only",
        "test_logits_computed": False, "class_order": task["class_order"], "target_interpretation": task["target_interpretation"]}
    write_json(directory / "selection.json", selection)
    v2._npz(directory / "selection_predictions.npz", source_ids=np.array(selection_ids), labels=labels,
            logits=selected_logits, probabilities=calibrated)
    train_ids = fold["train_filenames"]
    fitted, fit_record = _fit_task_sources(task, spec, train_ids, all_ids - set(train_ids), store, parameters, protocol["seed"])
    total_fit_seconds += fitted["fit_seconds"]
    model_directory = directory / f"seed_{protocol['seed']}"
    metadata = v2.save_model(model_directory, fitted, temperature=temperature, provenance={**contract, **spec,
        "schema_version": "animal-affect-model-v3", "class_order": task["class_order"],
        "train_ids": train_ids, "selection_ids": selection_ids, "test_ids": fold["test_filenames"],
        "temperature_fit_scope": selection["selection_scope"], "selection_sha256": file_hash(directory / "selection.json"),
        "source_weighting": fitted["source_weighting"], "training_input_contract": fit_record,
        "cpu_threads": protocol["cpu_threads"], "evaluation_status": task["evaluation_status"]})
    probe_ids = train_ids[:min(7, len(train_ids))]
    probe = store.get(task["dataset"], spec["feature"], spec["clean_condition"], probe_ids)
    expected = v2.model_logits(fitted, probe)
    _, replay = v2.predict_exported(model_directory, probe, return_logits=True)
    if not np.allclose(expected, replay, atol=1e-10, rtol=1e-10) or not np.array_equal(expected.argmax(1), replay.argmax(1)):
        raise RuntimeError("Saved weighted LR changed numeric predictions")
    if task["dataset"] == "dog":
        validation = store.get(task["dataset"], spec["feature"], spec["clean_condition"], selection_ids)
        if not np.allclose(v2.model_logits(fitted, validation), selected_logits, atol=1e-10, rtol=1e-10):
            raise RuntimeError("Final deterministic refit differs from selected validation model")
    selection["model_records"] = [{"seed": protocol["seed"], "metadata_path": _relative(model_directory / "model.json", output),
        "metadata_sha256": file_hash(model_directory / "model.json"), "model_sha256": metadata["model_sha256"]}]
    write_json(directory / "trained_selection.json", selection)
    artifacts = {_relative(path, directory): file_hash(path) for path in directory.rglob("*") if path.is_file() and path.name != "completed.json"}
    write_json(completed_path, {"contract": contract, "artifact_hashes": artifacts,
        "fit_seconds_including_reused_work": total_fit_seconds, "wall_seconds_this_invocation": time.perf_counter() - started,
        "reused_fit_count": reused, "completed_at_utc": v2._now()})
    print(json.dumps({"phase": "model_complete", "task": task["task"], "model_id": spec["model_id"],
                     "fold": fold["outer_fold"], "wall_seconds": time.perf_counter() - started, "test_evaluated": False}), flush=True)
    return selection


def train_stage(output_directory=DEFAULT_OUTPUT, *, stage="all", task_filter=None):
    from threadpoolctl import threadpool_limits
    output = Path(output_directory)
    protocol = validate_protocol(output)
    store, tasks = FeatureStore(protocol), v2.load_tasks()
    specs = [row for row in MODEL_SPECS if stage == "all" or row["stage"] == stage]
    if not specs:
        raise ValueError("Unknown V3 training stage")
    if task_filter:
        tasks = [task for task in tasks if task["task"] in set(task_filter)]
        if len(tasks) != len(set(task_filter)):
            raise ValueError("Unknown V3 task filter")
    started = time.perf_counter()
    with threadpool_limits(limits=protocol["cpu_threads"]):
        for spec in specs:
            for task in tasks:
                for fold in task["folds"]:
                    train_one(task, spec, fold, store, output, protocol)
    print(json.dumps({"phase": "stage_complete", "stage": stage, "wall_seconds": time.perf_counter() - started,
                     "test_evaluated": False}), flush=True)


def freeze_selections(output_directory=DEFAULT_OUTPUT):
    output = Path(output_directory)
    protocol = validate_protocol(output)
    selected, records = {}, []
    for task in v2.load_tasks():
        selected[task["task"]] = {}
        for fold in task["folds"]:
            choices = []
            for order, spec in enumerate(MODEL_SPECS):
                directory = output / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold['outer_fold']}"
                complete = v2._read_json(directory / "completed.json")
                if any(file_hash(directory / name) != digest for name, digest in complete["artifact_hashes"].items()):
                    raise ValueError("Completed V3 training artifact changed before global freeze")
                selection = v2._read_json(directory / "trained_selection.json")
                metric = selection["primary_selection_metrics"]
                choices.append(((-round(metric["macro_f1"], 12), round(metric["log_loss"], 12), order), spec["model_id"], metric))
                records.append({"task": task["task"], "fold": fold["outer_fold"], "model_id": spec["model_id"],
                    "trained_selection": _relative(directory / "trained_selection.json", output),
                    "trained_selection_sha256": file_hash(directory / "trained_selection.json"),
                    "completed_sha256": file_hash(directory / "completed.json")})
            _, model_id, metric = min(choices, key=lambda value: value[0])
            selected[task["task"]][str(fold["outer_fold"])] = {"model_id": model_id, "selection_metrics": metric}
    freeze = {"schema_version": "animal-affect-augmentation-selection-freeze-v3", "created_at_utc": v2._now(),
        "protocol_sha256": file_hash(output / "protocol.json"), "all_model_groups": len(MODEL_SPECS),
        "all_task_fold_models": len(records), "records": records, "selected_primary": selected,
        "test_evaluated_by_v3_before_this_freeze": False, "stress_used_for_selection": False,
        "main_cache_snapshot_sha256": protocol["main_cache_snapshot_sha256"]}
    path = output / "selection_freeze.json"
    if path.exists():
        old = v2._read_json(path)
        if {k: v for k, v in old.items() if k != "created_at_utc"} != {k: v for k, v in freeze.items() if k != "created_at_utc"}:
            raise ValueError("Existing V3 selection freeze differs")
        return old
    write_json(path, freeze)
    return freeze


def _evaluation_population(task):
    ids = task["ids"] if task["dataset"] == "cat" else task["folds"][0]["test_filenames"]
    indices = v2._indices(task, ids)
    labels = np.asarray(task["labels"], dtype=int)[indices]
    groups = [task["groups"][index] for index in indices]
    durations = np.array([task["rows"][index]["duration_seconds"] for index in indices], dtype=float)
    return ids, labels, groups, durations


def _predict_task(task, spec, store, output, freeze_hash, *, stress_condition=None):
    ids, labels, groups, durations = _evaluation_population(task)
    destination = {source: index for index, source in enumerate(ids)}
    scores = np.full((len(ids), 3), np.nan)
    rows = []
    for fold in task["folds"]:
        directory = output / "tasks" / task["task"] / "models" / spec["model_id"] / f"fold_{fold['outer_fold']}"
        selected = v2._read_json(directory / "trained_selection.json")
        record = selected["model_records"][0]
        metadata = output / record["metadata_path"]
        if file_hash(metadata) != record["metadata_sha256"]:
            raise ValueError("Frozen selected model metadata changed")
        test_ids = fold["test_filenames"]
        condition = stress_condition or spec["clean_condition"]
        values = store.get(task["dataset"], spec["feature"], condition, test_ids,
                           processor=spec["processor"], stress=stress_condition is not None)
        probabilities = v2.predict_exported(metadata, values)
        for source, probability in zip(test_ids, probabilities):
            index = destination[source]
            scores[index] = probability
            rows.append({"task": task["task"], "dataset": task["dataset"], "model_id": spec["model_id"],
                "feature": spec["feature"], "augmentation": spec["augmentation"], "processor": spec["processor"],
                "condition": stress_condition or "clean", "fold": fold["outer_fold"], "source_id": source,
                "true_label": task["class_order"][labels[index]], "class_order": task["class_order"],
                "probabilities": probability.tolist(), "owner_component": groups[index] if task["dataset"] == "cat" else None,
                "original_duration_seconds": float(durations[index]), "model_artifact": record["metadata_path"],
                "model_sha256": record["model_sha256"], "protocol_sha256": file_hash(output / "protocol.json"),
                "selection_freeze_sha256": freeze_hash, "evaluation_status": task["evaluation_status"]})
    if not np.isfinite(scores).all():
        raise RuntimeError("Incomplete held-out predictions")
    return scores, rows


def _selected_scores(task, predictions, selected):
    ids, _, _, _ = _evaluation_population(task)
    lookup = {source: index for index, source in enumerate(ids)}
    scores = np.full((len(ids), 3), np.nan)
    for fold in task["folds"]:
        model_id = selected[str(fold["outer_fold"])]["model_id"]
        positions = [lookup[source] for source in fold["test_filenames"]]
        scores[positions] = predictions[model_id][positions]
    if not np.isfinite(scores).all():
        raise RuntimeError("Incomplete selected-pipeline predictions")
    return scores


def _metric_summary(task, scores):
    _, labels, groups, durations = _evaluation_population(task)
    result = {"clip_weighted": v2.metrics(labels, scores, task["class_order"])}
    if task["dataset"] == "cat":
        result["owner_equal_weighted"] = v2.metrics(labels, scores, task["class_order"], v2._weights(groups))
    strata = {}
    bounds = [(0.0, 0.175), (0.175, 0.32), (0.32, 0.64), (0.64, None)]
    for lower, upper in bounds:
        mask = (durations >= lower) & ((durations < upper) if upper is not None else True)
        name = f"[{lower},{upper if upper is not None else 'inf'})"
        entry = {"original_recordings": int(mask.sum()), "labels": np.bincount(labels[mask], minlength=3).tolist(),
                 "clip_weighted": v2.metrics(labels[mask], scores[mask], task["class_order"]) if mask.any() else None}
        if task["dataset"] == "cat":
            subgroups = np.asarray(groups)[mask].tolist()
            entry["owner_equal_weighted"] = v2.metrics(labels[mask], scores[mask], task["class_order"], v2._weights(subgroups)) if mask.any() else None
        strata[name] = entry
    result["original_duration_strata"] = strata
    return result


def _paired_intervals(samples, comparisons):
    return {f"{first}_minus_{second}": {metric: np.quantile(samples[first][:, index] - samples[second][:, index], [.025, .975]).tolist()
            for index, metric in enumerate(v2.SCALAR_METRICS)} for first, second in comparisons}


def controlled_pairs():
    pairs = [(spec["model_id"], f"{spec['feature']}__clean") for spec in MODEL_SPECS
             if spec["model_id"] != f"{spec['feature']}__clean"]
    pairs += [(f"{feature}__center_coverage", f"{feature}__{reference}")
              for feature in ("panns_mean", "beats_mean") for reference in ("right_coverage", "center_uniform")]
    return pairs


def _main_bootstrap(task, predictions, protocol, directory):
    _, labels, groups, _ = _evaluation_population(task)
    result = {}
    comparisons = controlled_pairs()
    selected = "nested_selected" if task["dataset"] == "cat" else "validation_selected"
    comparisons += [(selected, f"{feature}__clean") for feature in FEATURES]
    for owner_equal in ([False, True] if task["dataset"] == "cat" else [False]):
        weighting = "owner_equal_weighted" if owner_equal else "clip_weighted"
        interval, samples = v2.paired_bootstrap(labels, predictions, groups,
            repetitions=protocol["bootstrap"]["repetitions"], seed=protocol["bootstrap"]["seed"], owner_equal=owner_equal)
        interval["paired_difference_intervals"] = _paired_intervals(samples, comparisons)
        interval["interpretation"] = protocol["bootstrap"][task["dataset"]]
        result[weighting] = interval
        v2._npz(directory / f"bootstrap_{weighting}.npz", metric_names=np.array(v2.SCALAR_METRICS), **samples)
    return result


def clean_v2_alignment(task, predictions, output):
    ids, _, _, _ = _evaluation_population(task)
    reference_root = ROOT / "runs/affect_benchmark_v2" / "tasks" / task["task"]
    rows = [json.loads(line) for line in (reference_root / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    names = {"egemaps88": "egemaps88__linear", "panns_mean": "panns__linear", "beats_mean": "beats_mean__linear"}
    result = {}
    for feature, old_model in names.items():
        source = {row["source_id"]: row for row in rows if row["model_id"] == old_model and row["seed"] == SEED}
        if set(source) != set(ids):
            raise ValueError("V2 clean-reference source coverage differs")
        reference = np.array([source[name]["probabilities"] for name in ids])
        actual = predictions[f"{feature}__clean"]
        choices = []
        for fold in task["folds"]:
            old = v2._read_json(reference_root / "models" / old_model / f"fold_{fold['outer_fold']}" / "trained_selection.json")
            new = v2._read_json(output / "tasks" / task["task"] / "models" / f"{feature}__clean" / f"fold_{fold['outer_fold']}" / "trained_selection.json")
            choices.append({"fold": fold["outer_fold"], "selected_parameters_equal": old["selected_parameters"] == new["selected_parameters"],
                "v2_parameters": old["selected_parameters"], "v3_parameters": new["selected_parameters"],
                "v2_temperature": old["calibrations"][0]["temperature"], "v3_temperature": new["calibration"]["temperature"]})
        error = float(np.max(np.abs(actual - reference)))
        changes = int(np.count_nonzero(actual.argmax(1) != reference.argmax(1)))
        result[feature] = {"maximum_probability_error": error, "argmax_changes": changes,
            "probability_abs_tolerance": 2e-5, "passed": error <= 2e-5 and changes == 0 and all(row["selected_parameters_equal"] for row in choices),
            "selection_comparisons": choices, "v2_predictions_sha256": file_hash(reference_root / "predictions.jsonl")}
    return result


def evaluate(output_directory=DEFAULT_OUTPUT):
    from threadpoolctl import threadpool_limits
    output = Path(output_directory)
    protocol = validate_protocol(output)
    freeze = freeze_selections(output)
    freeze_hash = file_hash(output / "selection_freeze.json")
    store, reports, started = FeatureStore(protocol), {}, time.perf_counter()
    with threadpool_limits(limits=protocol["cpu_threads"]):
        for task in v2.load_tasks():
            predictions, rows = {}, []
            for spec in MODEL_SPECS:
                scores, model_rows = _predict_task(task, spec, store, output, freeze_hash)
                predictions[spec["model_id"]] = scores
                rows.extend(model_rows)
            selected = "nested_selected" if task["dataset"] == "cat" else "validation_selected"
            predictions[selected] = _selected_scores(task, predictions, freeze["selected_primary"][task["task"]])
            directory = output / "tasks" / task["task"]
            v2._jsonl(directory / "predictions.jsonl", rows)
            ids, _, _, _ = _evaluation_population(task)
            report = {"schema_version": "animal-affect-augmentation-task-report-v3", "task": task["task"], "dataset": task["dataset"],
                "evaluation_status": task["evaluation_status"], "target_interpretation": task["target_interpretation"],
                "class_order": task["class_order"], "evaluation_clips": len(ids), "prediction_rows": len(rows),
                "model_metrics": {name: _metric_summary(task, scores) for name, scores in predictions.items()},
                "uncertainty": _main_bootstrap(task, predictions, protocol, directory),
                "selected_primary_by_fold": freeze["selected_primary"][task["task"]],
                "clean_v2_alignment": clean_v2_alignment(task, predictions, output),
                "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash,
                "prediction_sha256": file_hash(directory / "predictions.jsonl"),
                "limitations": ["Previously inspected V1/V2 splits are development comparisons, not new confirmation data.",
                    "Frozen encoders and fixed LR isolate specified input processing and augmentation; no encoder fine-tuning.",
                    "Duration strata use original audio duration and fixed three-class metrics; empty strata remain explicit.",
                    task.get("identity_limitation", "Only 11 Cat owner components; household and breed confounding remain.")]}
            write_json(directory / "report.json", report)
            reports[task["task"]] = {"path": _relative(directory / "report.json", output), "sha256": file_hash(directory / "report.json"),
                                      "evaluation_clips": len(ids), "model_groups": len(MODEL_SPECS)}
            print(json.dumps({"phase": "task_evaluated", "task": task["task"], "prediction_rows": len(rows)}), flush=True)
    report = {"schema_version": "animal-affect-augmentation-report-v3", "status": "complete", "completed_at_utc": v2._now(),
        "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash,
        "tasks": reports, "evaluation_wall_seconds": time.perf_counter() - started, "encoder_finetuning_performed": False, "gpu_used": False}
    write_json(output / "report.json", report)
    return report


def predict_exported(metadata_path, values, *, return_logits=False):
    """Public V3 inference interface for the same safe numeric LR artifacts."""
    return v2.predict_exported(metadata_path, values, return_logits=return_logits)


def freeze_stress_cache(output_directory=DEFAULT_OUTPUT):
    output = Path(output_directory)
    protocol = validate_protocol(output)
    main = v2._read_json(output / "report.json")
    if main["status"] != "complete" or main["protocol_sha256"] != file_hash(output / "protocol.json"):
        raise ValueError("Stress evaluation requires completed frozen main evaluation")
    snapshot = snapshot_cache(ROOT / protocol["cache_root"], feature_protocol_sha256=protocol["feature_protocol_sha256"], stress=True)
    freeze = {"schema_version": "animal-affect-stress-cache-freeze-v3", "created_at_utc": v2._now(),
        "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": file_hash(output / "selection_freeze.json"),
        "main_report_sha256": file_hash(output / "report.json"), "stress_index_sha256": file_hash(ROOT / protocol["cache_root"] / "stress_index.json"),
        "feature_provenance_sha256": protocol["feature_provenance_sha256"], "artifacts": snapshot, "artifacts_sha256": object_hash(snapshot),
        "stress_used_for_selection": False}
    path = output / "stress_cache_freeze.json"
    if path.exists():
        old = v2._read_json(path)
        if {k: v for k, v in old.items() if k != "created_at_utc"} != {k: v for k, v in freeze.items() if k != "created_at_utc"}:
            raise ValueError("Existing stress freeze differs")
        return old
    write_json(path, freeze)
    return freeze


STABILITY_METRICS = ("prediction_flip_rate", "mean_total_variation", "mean_absolute_confidence_change", "accuracy_change",
                     "correct_to_wrong_rate", "wrong_to_correct_rate")


def stability_observations(labels, clean, changed):
    labels = np.asarray(labels, dtype=int)
    clean, changed = np.asarray(clean, dtype=float), np.asarray(changed, dtype=float)
    if clean.shape != changed.shape or clean.shape != (len(labels), 3) or not np.isfinite(clean).all() or not np.isfinite(changed).all():
        raise ValueError("Invalid aligned stability predictions")
    clean_correct, changed_correct = clean.argmax(1) == labels, changed.argmax(1) == labels
    return np.column_stack([(clean.argmax(1) != changed.argmax(1)).astype(float),
        np.abs(clean - changed).sum(axis=1) / 2, np.abs(clean.max(1) - changed.max(1)),
        changed_correct.astype(float) - clean_correct.astype(float),
        (clean_correct & ~changed_correct).astype(float), (~clean_correct & changed_correct).astype(float)])


def _resampling(groups, repetitions, seed):
    unique = sorted(set(groups))
    lookup = {group: index for index, group in enumerate(unique)}
    indices = np.array([lookup[group] for group in groups], dtype=int)
    counts = np.bincount(indices, minlength=len(unique))
    rng = np.random.default_rng(seed)
    multiplicities = np.zeros((repetitions, len(unique)), dtype=np.int64)
    for row in multiplicities:
        row[:] = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
    return indices, counts, multiplicities


def _stability_summary(task, predictions, protocol, directory, classification_samples):
    _, labels, groups, _ = _evaluation_population(task)
    indices, counts, multiplicities = _resampling(groups, protocol["bootstrap"]["repetitions"], protocol["bootstrap"]["seed"])
    result = {}
    for owner_equal in ([False, True] if task["dataset"] == "cat" else [False]):
        weighting = "owner_equal_weighted" if owner_equal else "clip_weighted"
        weights = v2._weights(groups) if owner_equal else np.ones(len(labels))
        summaries, samples = {}, {}
        for model_id, conditions in predictions.items():
            summaries[model_id] = {}
            clean = conditions["clean"]
            for condition in STRESS_CONDITIONS:
                observations = stability_observations(labels, clean, conditions[condition])
                mean = np.average(observations, axis=0, weights=weights)
                aggregates = np.zeros((len(counts), len(STABILITY_METRICS)))
                np.add.at(aggregates, indices, observations)
                mass = counts.astype(float)
                if owner_equal:
                    aggregates /= counts[:, None]
                    mass = np.ones(len(counts))
                values = (multiplicities @ aggregates) / (multiplicities @ mass)[:, None]
                key = f"{model_id}___{condition}"
                samples[key] = values
                entry = {name: float(mean[index]) for index, name in enumerate(STABILITY_METRICS)}
                entry["intervals"] = {name: np.quantile(values[:, index], [.025, .975]).tolist() for index, name in enumerate(STABILITY_METRICS)}
                clean_metric = v2.metrics(labels, clean, task["class_order"], weights)
                changed_metric = v2.metrics(labels, conditions[condition], task["class_order"], weights)
                entry["macro_f1_change"] = changed_metric["macro_f1"] - clean_metric["macro_f1"]
                metric_samples = classification_samples[weighting]
                entry["intervals"]["macro_f1_change"] = np.quantile(metric_samples[key][:, 0] - metric_samples[f"{model_id}___clean"][:, 0], [.025, .975]).tolist()
                summaries[model_id][condition] = entry
        comparisons = [(f"{first}___{condition}", f"{second}___{condition}")
                       for first, second in controlled_pairs() for condition in STRESS_CONDITIONS]
        differences = {f"{first}_minus_{second}": {metric: np.quantile(samples[first][:, index] - samples[second][:, index], [.025, .975]).tolist()
                       for index, metric in enumerate(STABILITY_METRICS)} for first, second in comparisons}
        result[weighting] = {"models": summaries, "paired_difference_intervals": differences,
            "interpretation": "Lower flips/TV/confidence change means prediction consistency, not necessarily greater correctness; inspect accuracy and macro-F1 together. Transition rates use all original-recording weights as denominator, not only initially correct/incorrect subsets."}
        v2._npz(directory / f"stability_bootstrap_{weighting}.npz", metric_names=np.array(STABILITY_METRICS), **samples)
    return result


def evaluate_stress(output_directory=DEFAULT_OUTPUT):
    from threadpoolctl import threadpool_limits
    output = Path(output_directory)
    protocol = validate_protocol(output)
    freeze = freeze_selections(output)
    freeze_hash = file_hash(output / "selection_freeze.json")
    stress_freeze = freeze_stress_cache(output)
    main_report = v2._read_json(output / "report.json")
    store = FeatureStore(protocol, stress_snapshot=stress_freeze["artifacts"])
    reports, started = {}, time.perf_counter()
    with threadpool_limits(limits=protocol["cpu_threads"]):
        for task in v2.load_tasks():
            main_path = output / main_report["tasks"][task["task"]]["path"]
            if file_hash(main_path) != main_report["tasks"][task["task"]]["sha256"]:
                raise ValueError("Main task report changed before stress evaluation")
            main = v2._read_json(main_path)
            clean_path = main_path.parent / "predictions.jsonl"
            if file_hash(clean_path) != main["prediction_sha256"]:
                raise ValueError("Main clean predictions changed before stress evaluation")
            clean_rows = [json.loads(line) for line in clean_path.read_text(encoding="utf-8").splitlines()]
            ids, labels, groups, _ = _evaluation_population(task)
            predictions, rows = {}, []
            for spec in MODEL_SPECS:
                original = {row["source_id"]: row for row in clean_rows if row["model_id"] == spec["model_id"]}
                if set(original) != set(ids):
                    raise ValueError("Main clean prediction coverage changed")
                predictions[spec["model_id"]] = {"clean": np.array([original[source]["probabilities"] for source in ids])}
                for condition in STRESS_CONDITIONS:
                    scores, model_rows = _predict_task(task, spec, store, output, freeze_hash, stress_condition=condition)
                    for row in model_rows:
                        row["stress_cache_freeze_sha256"] = file_hash(output / "stress_cache_freeze.json")
                    predictions[spec["model_id"]][condition] = scores
                    rows.extend(model_rows)
            selected = "nested_selected" if task["dataset"] == "cat" else "validation_selected"
            predictions[selected] = {condition: _selected_scores(task, {name: values[condition] for name, values in predictions.items()},
                freeze["selected_primary"][task["task"]]) for condition in ("clean", *STRESS_CONDITIONS)}
            directory = output / "stress" / "tasks" / task["task"]
            v2._jsonl(directory / "predictions.jsonl", rows)
            flat = {f"{name}___{condition}": scores for name, conditions in predictions.items() for condition, scores in conditions.items()}
            uncertainty, all_samples = {}, {}
            comparisons = [(f"{name}___{condition}", f"{name}___clean") for name in predictions for condition in STRESS_CONDITIONS]
            comparisons += [(f"{first}___{condition}", f"{second}___{condition}")
                            for first, second in controlled_pairs() for condition in ("clean", *STRESS_CONDITIONS)]
            for owner_equal in ([False, True] if task["dataset"] == "cat" else [False]):
                weighting = "owner_equal_weighted" if owner_equal else "clip_weighted"
                intervals, samples = v2.paired_bootstrap(labels, flat, groups, repetitions=protocol["bootstrap"]["repetitions"],
                    seed=protocol["bootstrap"]["seed"], owner_equal=owner_equal)
                intervals["paired_difference_intervals"] = _paired_intervals(samples, comparisons)
                intervals["interpretation"] = protocol["bootstrap"][task["dataset"]]
                uncertainty[weighting], all_samples[weighting] = intervals, samples
                v2._npz(directory / f"bootstrap_{weighting}.npz", metric_names=np.array(v2.SCALAR_METRICS), **samples)
            report = {"schema_version": "animal-affect-augmentation-stress-task-report-v3", "task": task["task"], "dataset": task["dataset"],
                "evaluation_status": task["evaluation_status"], "class_order": task["class_order"], "evaluation_clips": len(ids),
                "prediction_rows": len(rows), "conditions": list(STRESS_CONDITIONS),
                "model_metrics": {name: {condition: _metric_summary(task, scores) for condition, scores in conditions.items()} for name, conditions in predictions.items()},
                "uncertainty": uncertainty, "stability": _stability_summary(task, predictions, protocol, directory, all_samples),
                "selected_primary_by_fold": freeze["selected_primary"][task["task"]],
                "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash,
                "stress_cache_freeze_sha256": file_hash(output / "stress_cache_freeze.json"),
                "prediction_sha256": file_hash(directory / "predictions.jsonl"), "stress_used_for_selection": False,
                "limitations": ["All perturbed copies follow the same original held-out recordings and are not independent new observations.",
                    "Accuracy and stability must be considered together; a consistently incorrect classifier can have low flip rate.",
                    "These are previously inspected development splits, not unseen animal-identity confirmation data."]}
            write_json(directory / "report.json", report)
            reports[task["task"]] = {"path": _relative(directory / "report.json", output), "sha256": file_hash(directory / "report.json"),
                                      "evaluation_clips": len(ids), "model_groups": len(MODEL_SPECS)}
            print(json.dumps({"phase": "stress_task_evaluated", "task": task["task"], "prediction_rows": len(rows)}), flush=True)
    report = {"schema_version": "animal-affect-augmentation-stress-report-v3", "status": "complete", "completed_at_utc": v2._now(),
        "protocol_sha256": file_hash(output / "protocol.json"), "selection_freeze_sha256": freeze_hash,
        "stress_cache_freeze_sha256": file_hash(output / "stress_cache_freeze.json"), "tasks": reports,
        "evaluation_wall_seconds": time.perf_counter() - started, "stress_used_for_selection": False, "gpu_used": False}
    write_json(output / "stress" / "report.json", report)
    return report

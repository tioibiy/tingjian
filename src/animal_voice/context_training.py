"""Audio-only features and leakage-controlled supervised recording-context experiments.

CatMeows B/F/I are collection contexts, not verified emotions or intentions.
Heavy numeric packages are imported lazily. No GPU or network is used here.
"""
from __future__ import annotations

import math
import hashlib
import io
import json
import time
import warnings
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .common import file_hash, object_hash, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
CLASS_ORDER = ("B", "F", "I")
ACOUSTIC_FEATURE_NAMES = tuple(
    [f"mfcc_{coefficient:02d}_{stat}" for stat in ("mean", "std", "p10", "p90") for coefficient in range(13)]
    + [f"mfcc_{coefficient:02d}_absolute_delta_mean" for coefficient in range(13)]
    + [f"{feature}_{stat}" for feature in ("log_rms", "zero_crossing_rate", "centroid_hz", "bandwidth_hz", "rolloff85_hz", "spectral_flatness", "spectral_flux") for stat in ("mean", "std")]
    + ["duration_seconds", "absolute_peak", "rms", "crest_factor"]
)
ACOUSTIC_SCHEMA = {
    "version": "animal-context-acoustic-83-v1", "dimension": 83,
    "input": "decoded waveform only; native sample rate; channel mean; no amplitude normalization",
    "window_seconds": 0.032, "hop_seconds": 0.010, "window": "numpy symmetric Hann",
    "fft": "next power of two at or above window length", "mel_bands": 40,
    "mel_frequency_range": "20 Hz to native Nyquist; triangular filters normalized to unit sum",
    "mfcc": "orthonormal type-II DCT of natural-log mel power, first 13 coefficients",
    "tail": "last analysis frame zero-padded only for feature calculation; original samples unchanged",
    "feature_names": list(ACOUSTIC_FEATURE_NAMES),
    "forbidden_inputs": ["filename", "cat_id", "owner_id", "recording_group", "context_code", "split", "breed_code", "sex_code"],
}


def _mono_waveform(waveform, sample_rate):
    import numpy as np
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)) or sample_rate < 1000:
        raise ValueError("Expected a valid native sample rate")
    values = np.asarray(waveform, dtype=np.float32)
    if values.ndim == 2:
        values = values.mean(axis=1)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Features require a nonempty finite mono or [frames,channels] waveform")
    return np.ascontiguousarray(values)


def acoustic_features(waveform, sample_rate):
    """Return 83 waveform-derived features, respecting the input's actual sample rate."""
    import numpy as np
    from scipy.fft import dct
    values = _mono_waveform(waveform, sample_rate).astype(np.float64)
    window = max(16, round(sample_rate * 0.032))
    hop = max(1, round(sample_rate * 0.010))
    frame_count = max(1, math.ceil(max(0, len(values) - window) / hop) + 1)
    padded = np.pad(values, (0, max(0, (frame_count - 1) * hop + window - len(values))))
    frames = np.lib.stride_tricks.sliding_window_view(padded, window)[::hop][:frame_count]
    n_fft = 1 << (window - 1).bit_length()
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(window), n=n_fft)) ** 2
    frequencies = np.fft.rfftfreq(n_fft, 1 / sample_rate)
    epsilon = 1e-12
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    edges = 700 * (10 ** (np.linspace(mel(20), mel(sample_rate / 2), 42) / 2595) - 1)
    filters = np.array([np.maximum(0, np.minimum((frequencies - edges[k]) / (edges[k+1] - edges[k]),
        (edges[k+2] - frequencies) / (edges[k+2] - edges[k+1]))) for k in range(40)])
    filters /= np.maximum(filters.sum(axis=1, keepdims=True), epsilon)
    mfcc = dct(np.log(np.maximum(spectrum @ filters.T, epsilon)), type=2, norm="ortho", axis=1)[:, :13]
    features = [mfcc.mean(axis=0), mfcc.std(axis=0), np.quantile(mfcc, 0.1, axis=0), np.quantile(mfcc, 0.9, axis=0),
                np.abs(np.diff(mfcc, axis=0)).mean(axis=0) if len(mfcc) > 1 else np.zeros(13)]
    total_power = np.maximum(spectrum.sum(axis=1), epsilon)
    normalized = spectrum / total_power[:, None]
    centroid = (normalized * frequencies).sum(axis=1)
    bandwidth = np.sqrt((normalized * (frequencies[None, :] - centroid[:, None]) ** 2).sum(axis=1))
    rolloff = frequencies[(np.cumsum(normalized, axis=1) >= 0.85).argmax(axis=1)]
    flux = np.r_[0., np.sqrt(np.sum(np.diff(normalized, axis=0) ** 2, axis=1))]
    series = [np.log(np.maximum(np.sqrt(np.mean(frames ** 2, axis=1)), epsilon)),
              np.mean(np.diff(np.signbit(frames), axis=1), axis=1), centroid, bandwidth, rolloff,
              np.exp(np.log(np.maximum(spectrum, epsilon)).mean(axis=1)) / np.maximum(spectrum.mean(axis=1), epsilon), flux]
    features.extend(np.array([item.mean(), item.std()]) for item in series)
    peak, rms = float(np.abs(values).max()), float(np.sqrt(np.mean(values ** 2)))
    features.append(np.array([len(values) / sample_rate, peak, rms, peak / max(rms, epsilon)]))
    result = np.concatenate(features).astype(np.float32)
    if result.shape != (83,) or not np.isfinite(result).all():
        raise ValueError("Acoustic extraction returned invalid features")
    return result


def load_panns_embedding_model(config_path=None, *, cpu_threads=4):
    """Return (frozen CPU model, provenance), reusing the verified local PANNs weights."""
    from . import annotation
    config = annotation.load_config(config_path)
    config["cpu_threads"] = int(cpu_threads)
    model, _, provenance = annotation.load_model(config)
    provenance = {**provenance, "embedding_schema": "post-ReLU fc1 segment features, temporal mean, 2048 dimensions",
                  "embedding_input": "whole waveform, channel mean, scipy resample_poly to 32000 Hz, no normalization",
                  "annotation_source_sha256": file_hash(annotation.__file__),
                  "pretraining_overlap": "AudioSet pretraining overlap with these recordings has not been independently excluded",
                  "resampling_limitation": "Upsampling adapts the input rate; it does not restore frequencies absent from the original recording"}
    return model, provenance


def panns_embedding(waveform, sample_rate, model):
    """Return a frozen 2048-vector; inputs are audio samples and their sample rate only."""
    import numpy as np
    from scipy.signal import resample_poly
    import torch
    if next(model.parameters()).device.type != "cpu" or model.training:
        raise ValueError("PANNs feature extraction requires a frozen CPU model in eval mode")
    values = _mono_waveform(waveform, sample_rate)
    divisor = math.gcd(int(sample_rate), 32000)
    if sample_rate != 32000:
        values = resample_poly(values, 32000 // divisor, int(sample_rate) // divisor).astype(np.float32)
    if len(values) < 10240:
        raise ValueError("PANNs full-clip embedding requires at least 0.32 seconds")
    captured = []
    def capture(_module, inputs):
        captured.append(inputs[0].detach().mean(dim=1).clone())
    hook = model.fc_audioset.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            model(torch.from_numpy(np.ascontiguousarray(values[None, :])))
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("Unexpected PANNs classifier invocation count")
    result = captured[0][0].cpu().numpy().astype(np.float32)
    if result.shape != (2048,) or not np.isfinite(result).all():
        raise ValueError("PANNs returned invalid embeddings")
    return result


def owner_equal_weights(groups):
    """Each independent owner component has equal total weight, regardless of clip count."""
    import numpy as np
    counts = Counter(groups)
    return np.asarray([1.0 / counts[group] for group in groups], dtype=np.float64)


def probabilities_from_logits(logits, temperature=1.0):
    import numpy as np
    values = np.asarray(logits, dtype=np.float64) / float(temperature)
    if values.ndim != 2 or values.shape[1] != len(CLASS_ORDER) or not np.isfinite(values).all() or temperature <= 0:
        raise ValueError("Invalid logits or temperature")
    values -= values.max(axis=1, keepdims=True)
    result = np.exp(values)
    return result / result.sum(axis=1, keepdims=True)


def classification_metrics(labels, probabilities, *, sample_weight=None, ece_bins=10):
    """Fixed-three-class metrics; an absent true class contributes zero recall/F1."""
    import numpy as np
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.shape != (len(y), len(CLASS_ORDER)) or not len(y):
        raise ValueError("Invalid label/probability shape")
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1, atol=1e-8):
        raise ValueError("Expected finite normalized class probabilities")
    if (y < 0).any() or (y >= len(CLASS_ORDER)).any():
        raise ValueError("Invalid class label")
    weights = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weights.shape != y.shape or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid sample weights")
    weights = weights / weights.sum()
    prediction = p.argmax(axis=1)
    confusion = np.bincount(y * 3 + prediction, weights=weights, minlength=9).reshape(3, 3)
    true_mass, predicted_mass = confusion.sum(axis=1), confusion.sum(axis=0)
    diagonal = np.diag(confusion)
    recall = np.divide(diagonal, true_mass, out=np.zeros(3), where=true_mass > 0)
    precision = np.divide(diagonal, predicted_mass, out=np.zeros(3), where=predicted_mass > 0)
    f1 = np.divide(2 * diagonal, true_mass + predicted_mass, out=np.zeros(3), where=true_mass + predicted_mass > 0)
    confidence, correct = p.max(axis=1), (prediction == y).astype(np.float64)
    bin_ids = np.minimum((confidence * ece_bins).astype(np.int64), ece_bins - 1)
    ece = 0.0
    for index in range(ece_bins):
        mask = bin_ids == index
        mass = weights[mask].sum()
        if mass > 0:
            ece += abs(float(np.dot(weights[mask], correct[mask] - confidence[mask])))
    one_hot = np.eye(3)[y]
    return {"macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
            "accuracy": float(np.dot(weights, correct)),
            "log_loss": float(-np.dot(weights, np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0)))),
            "brier_score": float(np.dot(weights, np.sum((p - one_hot) ** 2, axis=1))),
            "ece": float(ece), "class_order": list(CLASS_ORDER),
            "confusion_probability_mass": confusion.tolist(),
            "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "true_weight": float(true_mass[i]), "support_clips": int((y == i).sum())}
                for i, name in enumerate(CLASS_ORDER)},
            "absent_true_classes": [CLASS_ORDER[i] for i in range(3) if true_mass[i] == 0]}


def fit_temperature(logits, labels, groups, bounds=(0.1, 10.0)):
    """Fit only to cross-fitted inner-training logits, never outer-test labels."""
    import numpy as np
    from scipy.optimize import minimize_scalar
    weights = owner_equal_weights(groups)
    y = np.asarray(labels, dtype=np.int64)
    def objective(log_temperature):
        p = probabilities_from_logits(logits, math.exp(float(log_temperature)))
        return float(-np.average(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)), weights=weights))
    result = minimize_scalar(objective, method="bounded", bounds=(math.log(bounds[0]), math.log(bounds[1])), options={"xatol": 1e-9})
    if not result.success or not math.isfinite(result.fun):
        raise RuntimeError("Temperature optimization failed")
    # T=1 is always a valid fallback if bounded optimization's numerical result is worse.
    temperature = math.exp(float(result.x)) if result.fun <= objective(0.0) else 1.0
    return temperature, {"objective": "owner_equal_weight_inner_oof_log_loss", "temperature": temperature,
                         "before_log_loss": objective(0.0), "after_log_loss": objective(math.log(temperature)),
                         "fit_clips": len(y), "fit_groups": len(set(groups)), "bounds": list(bounds)}


def validate_group_splits(rows, splits, *, expected_folds=None):
    """Validate exact validation coverage and group/cat/owner separation before any fit."""
    import numpy as np
    if expected_folds is not None and len(splits) != expected_folds:
        raise ValueError("Unexpected split count")
    seen = np.zeros(len(rows), dtype=np.int64)
    universe = set(range(len(rows)))
    for train, test in splits:
        train, test = list(map(int, train)), list(map(int, test))
        if not train or not test or len(set(train)) != len(train) or len(set(test)) != len(test):
            raise ValueError("Empty or duplicate split indices")
        if set(train) & set(test) or set(train) | set(test) != universe:
            raise ValueError("Each split must partition all supplied rows")
        for field in ("owner_component", "cat_id", "owner_id"):
            if {rows[i][field] for i in train} & {rows[i][field] for i in test}:
                raise ValueError(f"Split leaks {field}")
        for indices in (train, test):
            if {rows[i]["context_code"] for i in indices} != set(CLASS_ORDER):
                raise ValueError("Every train/validation partition must contain all three contexts")
        seen[test] += 1
    if not np.all(seen == 1):
        raise ValueError("Each row must be validation exactly once")


def _split_description(rows, train, test):
    return {"train_filenames": [rows[i]["filename"] for i in train],
            "test_filenames": [rows[i]["filename"] for i in test],
            "train_groups": sorted({rows[i]["owner_component"] for i in train}),
            "test_groups": sorted({rows[i]["owner_component"] for i in test}),
            "train_class_counts": dict(Counter(rows[i]["context_code"] for i in train)),
            "test_class_counts": dict(Counter(rows[i]["context_code"] for i in test))}


def build_protocol(config_path, output_directory):
    """Freeze inputs and every split before extracting features or viewing outer outcomes."""
    import numpy as np
    import sklearn
    import scipy
    from sklearn.model_selection import StratifiedGroupKFold
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["class_order"] != list(CLASS_ORDER):
        raise ValueError("Context class order differs from supported schema")
    data_directory = ROOT / config["dataset_directory"]
    manifest_path = data_directory / "manifest.jsonl"
    archive_path = data_directory / "dataset.zip"
    if file_hash(manifest_path) != config["manifest_expected_sha256"] or file_hash(archive_path) != config["archive_expected_sha256"]:
        raise ValueError("Source manifest/archive changed before protocol freeze")
    review = config["near_duplicate_review"]
    if file_hash(ROOT / review["path"]) != review["expected_sha256"]:
        raise ValueError("Independent duplicate review changed")
    source_rows = read_jsonl(manifest_path)
    if len({row["filename"] for row in source_rows}) != len(source_rows):
        raise ValueError("Duplicate manifest filenames")
    excluded = {entry["filename"] for entry in config["exclusions"]}
    if not excluded <= {row["filename"] for row in source_rows}:
        raise ValueError("Unknown exclusion")
    rows = [row for row in source_rows if row["filename"] not in excluded]
    if len(rows) != config["expected_included_clips"]:
        raise ValueError("Unexpected included clip count")
    labels = np.array([CLASS_ORDER.index(row["context_code"]) for row in rows])
    groups = np.array([row["owner_component"] for row in rows])
    outer_ids = np.array([row["suggested_owner_component_fold"] for row in rows])
    splits = [(np.flatnonzero(outer_ids != k), np.flatnonzero(outer_ids == k)) for k in range(config["outer_folds"])]
    validate_group_splits(rows, splits, expected_folds=config["outer_folds"])
    outer = []
    for index, (train, test) in enumerate(splits):
        train_rows = [rows[i] for i in train]
        for attempt in range(1000):
            inner_seed = config["split_seed"] + index + attempt
            splitter = StratifiedGroupKFold(n_splits=config["inner_folds"], shuffle=True, random_state=inner_seed)
            inner = list(splitter.split(np.zeros(len(train)), labels[train], groups[train]))
            if all(set(labels[train][indices]) == {0, 1, 2} for pair in inner for indices in pair):
                break
        else:
            raise ValueError("No three-class group-disjoint inner split found in prespecified 1000-seed search")
        validate_group_splits(train_rows, inner, expected_folds=config["inner_folds"])
        outer.append({"outer_fold": index, "inner_split_seed": inner_seed, "inner_split_attempt": attempt, **_split_description(rows, train, test),
                      "inner_splits": [{"inner_fold": k, **_split_description(train_rows, a, b)} for k, (a, b) in enumerate(inner)]})
    protocol = {"schema_version": "animal-context-training-protocol-v1", "status": "frozen_before_training",
                "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "config": config,
                "config_path": str(config_path.resolve()), "config_sha256": file_hash(config_path),
                "training_source_sha256": file_hash(__file__), "source_manifest_sha256": file_hash(manifest_path),
                "source_archive_sha256": file_hash(archive_path), "independent_review_sha256": review["expected_sha256"],
                "source_clip_count": len(source_rows), "included_clip_count": len(rows),
                "included_filenames": [row["filename"] for row in rows], "excluded": config["exclusions"],
                "class_order": list(CLASS_ORDER), "class_counts": dict(Counter(row["context_code"] for row in rows)),
                "group_count": len(set(groups)), "outer_folds": outer, "final_refit_splits": [_split_description(rows, a, b) for a, b in splits],
                "acoustic_feature_schema": ACOUSTIC_SCHEMA,
                "panns_feature_schema": {"dimension": 2048, "weights": "verified annotation checkpoint", "frozen": True,
                    "input": "whole mono waveform, resampled 32000 Hz without amplitude normalization",
                    "pooling": "post-ReLU fc1 segment features, temporal mean", "no_metadata_features": True},
                "metric_definitions": {"primary_weighting": "each owner component equal total weight; each clip within component equal",
                    "macro_f1": "fixed B/F/I class arithmetic mean, undefined class F1=0",
                    "balanced_accuracy": "fixed B/F/I mean recall; absent true class recall=0, explicitly flagged",
                    "brier_score": "sum of three squared probability errors, then weighted mean",
                    "ece": f"confidence ECE, {config['ece_bins']} equal-width bins over [0,1]",
                    "confidence_intervals": "95% percentile owner-component cluster bootstrap of fixed nested OOF predictions; no refits"},
                "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}}
    protocol["protocol_content_sha256"] = object_hash(protocol)
    output = Path(output_directory)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Training output must be new/empty; existing evidence will not be overwritten")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", protocol)
    return config, rows, protocol


def extract_feature_matrices(rows, config, output_directory):
    import numpy as np
    import soundfile as sf
    matrices = {"acoustic": [], "panns": []}
    model, provenance = load_panns_embedding_model(ROOT / config["annotation_config"], cpu_threads=config["cpu_threads"])
    started = time.perf_counter()
    with zipfile.ZipFile(ROOT / config["dataset_directory"] / "dataset.zip") as archive:
        for index, row in enumerate(rows):
            raw = archive.read(row["archive_member"])
            if hashlib.sha256(raw).hexdigest() != row["file_sha256"]:
                raise ValueError(f"Audio hash mismatch: {row['filename']}")
            samples, sample_rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            if sample_rate != row["sample_rate"] or samples.shape != (row["frames"], row["channels"]):
                raise ValueError(f"Audio shape mismatch: {row['filename']}")
            matrices["acoustic"].append(acoustic_features(samples, sample_rate))
            matrices["panns"].append(panns_embedding(samples, sample_rate, model))
            if (index + 1) % 50 == 0 or index + 1 == len(rows):
                print(json.dumps({"phase": "features", "completed": index + 1, "total": len(rows), "elapsed_seconds": time.perf_counter() - started}), flush=True)
    result = {name: np.stack(values) for name, values in matrices.items()}
    result["duration_rms"] = result["acoustic"][:, [-4, -2]].copy()
    if any(not np.isfinite(matrix).all() for matrix in result.values()):
        raise ValueError("Nonfinite feature matrix")
    output = Path(output_directory)
    np.savez_compressed(output / "features.npz", filenames=np.array([row["filename"] for row in rows]), **result)
    metadata = {"feature_file": "features.npz", "feature_file_sha256": file_hash(output / "features.npz"),
                "extraction_seconds": time.perf_counter() - started, "panns_provenance": provenance,
                "shapes": {name: list(matrix.shape) for name, matrix in result.items()},
                "feature_input_policy": "Only waveform and native rate; labels, filenames, identities and folds never passed to feature functions"}
    write_json(output / "feature_provenance.json", metadata)
    del model
    return result, metadata


def fit_head(features, labels, candidate, config):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    features = np.asarray(features, dtype=np.float64)
    scaler = StandardScaler().fit(features)
    estimator = LogisticRegression(C=candidate["C"], class_weight=candidate["class_weight"], solver=config["classifier"]["solver"],
        max_iter=config["classifier"]["max_iter"], tol=config["classifier"]["tol"], random_state=config["optimizer_seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(scaler.transform(features), labels)
    if not np.array_equal(estimator.classes_, np.arange(3)):
        raise ValueError("Head did not learn all three class columns")
    return scaler, estimator


def head_logits(scaler, estimator, features):
    import numpy as np
    return estimator.decision_function(scaler.transform(np.asarray(features, dtype=np.float64)))


def _candidate_grid(config):
    return [{"C": float(c), "class_weight": weight} for c in config["regularization_C"] for weight in config["class_weights"]]


def select_head(features, labels, groups, splits, config):
    import numpy as np
    results, logits_by_candidate = [], []
    for candidate in _candidate_grid(config):
        oof = np.full((len(labels), 3), np.nan, dtype=np.float64)
        for train, validation in splits:
            scaler, estimator = fit_head(features[train], labels[train], candidate, config)
            oof[validation] = head_logits(scaler, estimator, features[validation])
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete inner OOF logits")
        metrics = classification_metrics(labels, probabilities_from_logits(oof), sample_weight=owner_equal_weights(groups), ece_bins=config["ece_bins"])
        results.append({"candidate": candidate, "inner_owner_equal_metrics": metrics})
        logits_by_candidate.append(oof)
    selected = min(range(len(results)), key=lambda k: (-results[k]["inner_owner_equal_metrics"]["macro_f1"],
        results[k]["inner_owner_equal_metrics"]["log_loss"], results[k]["candidate"]["C"], results[k]["candidate"]["class_weight"] is not None))
    temperature, calibration = fit_temperature(logits_by_candidate[selected], labels, groups, config["calibration"]["temperature_bounds"])
    return results[selected]["candidate"], temperature, {"candidates": results, "selected_index": selected, "calibration": calibration}, logits_by_candidate[selected]


def save_head(directory, name, scaler, estimator, temperature, metadata):
    import numpy as np
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npz"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError("Model evidence already exists")
    np.savez_compressed(path, mean=scaler.mean_, scale=scaler.scale_, coefficients=estimator.coef_, intercept=estimator.intercept_, temperature=np.array([temperature]), class_order=np.array(CLASS_ORDER))
    record = {"schema_version": "animal-context-linear-head-v1", "model_file": path.name, "model_sha256": file_hash(path),
              "class_order": list(CLASS_ORDER), "temperature": float(temperature), "feature_dimension": int(estimator.coef_.shape[1]),
              "target": "CatMeows recorded context; not validated emotion or intention", **metadata}
    write_json(path.with_suffix(".json"), record)
    return record


def predict_saved_head(model_path, features):
    """CPU-only deployable head with explicit class order; no pickle/deserialization code."""
    import numpy as np
    path = Path(model_path)
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if file_hash(path) != metadata["model_sha256"]:
        raise ValueError("Saved head hash mismatch")
    with np.load(path, allow_pickle=False) as data:
        if tuple(data["class_order"].tolist()) != CLASS_ORDER:
            raise ValueError("Saved head class order mismatch")
        values = np.asarray(features, dtype=np.float64)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != len(data["mean"]) or not np.isfinite(values).all():
            raise ValueError("Feature dimension or values invalid")
        logits = ((values - data["mean"]) / data["scale"]) @ data["coefficients"].T + data["intercept"]
        return probabilities_from_logits(logits, float(data["temperature"][0]))


def _index_splits(rows, descriptions):
    import numpy as np
    index = {row["filename"]: k for k, row in enumerate(rows)}
    return [(np.array([index[name] for name in split["train_filenames"]]), np.array([index[name] for name in split["test_filenames"]])) for split in descriptions]


def evaluate_oof(rows, all_probabilities, config):
    import numpy as np
    labels = np.array([CLASS_ORDER.index(row["context_code"]) for row in rows])
    groups = np.array([row["owner_component"] for row in rows])
    outer_ids = np.array([row["suggested_owner_component_fold"] for row in rows])
    report = {}
    for name, probabilities in all_probabilities.items():
        report[name] = {"clip_weighted": classification_metrics(labels, probabilities, ece_bins=config["ece_bins"]),
                       "owner_equal_weighted": classification_metrics(labels, probabilities, sample_weight=owner_equal_weights(groups), ece_bins=config["ece_bins"]),
                       "by_outer_fold": {}, "by_owner_component": {}}
        for fold in sorted(set(outer_ids)):
            mask = outer_ids == fold
            report[name]["by_outer_fold"][str(fold)] = {"clips": int(mask.sum()), "groups": sorted(set(groups[mask])),
                "clip_weighted": classification_metrics(labels[mask], probabilities[mask], ece_bins=config["ece_bins"]),
                "owner_equal_weighted": classification_metrics(labels[mask], probabilities[mask], sample_weight=owner_equal_weights(groups[mask]), ece_bins=config["ece_bins"])}
        for group in sorted(set(groups)):
            mask = groups == group
            report[name]["by_owner_component"][group] = {"clips": int(mask.sum()), "cats": sorted({rows[k]["cat_id"] for k in np.flatnonzero(mask)}),
                "breeds": sorted({rows[k]["breed_code"] for k in np.flatnonzero(mask)}),
                "metrics": classification_metrics(labels[mask], probabilities[mask], ece_bins=config["ece_bins"])}
    scalar_metrics = ("macro_f1", "balanced_accuracy", "accuracy", "log_loss", "brier_score", "ece")
    unique_groups = sorted(set(groups))
    group_indices = np.array([unique_groups.index(group) for group in groups])
    group_sizes = np.bincount(group_indices)
    rng = np.random.default_rng(config["bootstrap_seed"])
    boot = {name: {weighting: {metric: [] for metric in scalar_metrics} for weighting in ("clip_weighted", "owner_equal_weighted")} for name in all_probabilities}
    for _ in range(config["bootstrap_repetitions"]):
        multiplicity = np.bincount(rng.integers(0, len(unique_groups), size=len(unique_groups)), minlength=len(unique_groups))
        repeated_weights = multiplicity[group_indices].astype(np.float64)
        for weighting, weights in (("clip_weighted", repeated_weights), ("owner_equal_weighted", repeated_weights / group_sizes[group_indices])):
            for name, probabilities in all_probabilities.items():
                result = classification_metrics(labels, probabilities, sample_weight=weights, ece_bins=config["ece_bins"])
                for metric in scalar_metrics:
                    boot[name][weighting][metric].append(result[metric])
    for name in all_probabilities:
        report[name]["bootstrap_95_percentile"] = {weighting: {metric: np.quantile(values, [0.025, 0.975]).tolist() for metric, values in metric_values.items()} for weighting, metric_values in boot[name].items()}
    comparisons = {}
    pairs = [(name, "majority") for name in all_probabilities if name != "majority"]
    if "panns" in all_probabilities and "acoustic" in all_probabilities:
        pairs.append(("panns", "acoustic"))
    for first, second in pairs:
        comparisons[f"{first}_minus_{second}"] = {weighting: {metric: {"difference": report[first][weighting][metric] - report[second][weighting][metric],
            "bootstrap_95_percentile": np.quantile(np.array(boot[first][weighting][metric]) - np.array(boot[second][weighting][metric]), [0.025, 0.975]).tolist()}
            for metric in scalar_metrics} for weighting in ("clip_weighted", "owner_equal_weighted")}
    return {"models": report, "paired_model_differences": comparisons, "bootstrap_repetitions": config["bootstrap_repetitions"],
            "bootstrap_seed": config["bootstrap_seed"], "independent_groups": len(unique_groups)}


def train_context_experiment(config_path, output_directory):
    import numpy as np
    from threadpoolctl import threadpool_limits
    started = time.perf_counter()
    config, rows, protocol = build_protocol(config_path, output_directory)
    output = Path(output_directory)
    protocol_hash = file_hash(output / "protocol.json")
    print(json.dumps({"phase": "protocol_frozen", "path": str(output / "protocol.json"), "sha256": protocol_hash, "clips": len(rows)}), flush=True)
    labels = np.array([CLASS_ORDER.index(row["context_code"]) for row in rows])
    groups = np.array([row["owner_component"] for row in rows])
    matrices, feature_provenance = extract_feature_matrices(rows, config, output)
    probabilities = {name: np.full((len(rows), 3), np.nan) for name in ["majority", *config["features"]]}
    uncalibrated = {name: np.full((len(rows), 3), np.nan) for name in config["features"]}
    selection_records, prediction_rows = [], []
    outer_splits = _index_splits(rows, protocol["outer_folds"])
    with threadpool_limits(limits=config["cpu_threads"]):
        for fold_index, (train, test) in enumerate(outer_splits):
            train_rows = [rows[i] for i in train]
            inner = _index_splits(train_rows, protocol["outer_folds"][fold_index]["inner_splits"])
            counts = np.bincount(labels[train], minlength=3)
            prior = (counts + 1) / (counts.sum() + 3)
            probabilities["majority"][test] = prior
            fold_record = {"outer_fold": fold_index, "training_clips": len(train), "test_clips": len(test), "majority_training_counts": counts.tolist(), "majority_probabilities": prior.tolist(), "models": {}}
            for feature in config["features"]:
                matrix = matrices[feature]
                candidate, temperature, selection, inner_logits = select_head(matrix[train], labels[train], groups[train], inner, config)
                scaler, estimator = fit_head(matrix[train], labels[train], candidate, config)
                logits = head_logits(scaler, estimator, matrix[test])
                probabilities[feature][test] = probabilities_from_logits(logits, temperature)
                uncalibrated[feature][test] = probabilities_from_logits(logits)
                name = f"{feature}_outer_{fold_index}"
                model_record = save_head(output / "models", name, scaler, estimator, temperature,
                    {"feature_family": feature, "outer_fold": fold_index, "selected_parameters": candidate,
                     "protocol_sha256": protocol_hash, "train_filenames": [rows[i]["filename"] for i in train],
                     "test_filenames": [rows[i]["filename"] for i in test], "fitted_on_outer_test": False})
                # Reopened NPZ must produce exactly the same class probabilities within double precision.
                if not np.allclose(predict_saved_head(output / "models" / f"{name}.npz", matrix[test]), probabilities[feature][test], rtol=1e-12, atol=1e-12):
                    raise RuntimeError("Exported head inference differs from fitted estimator")
                np.savez_compressed(output / "models" / f"{name}_inner_oof.npz", logits=inner_logits, labels=labels[train], filenames=np.array([rows[i]["filename"] for i in train]))
                fold_record["models"][feature] = {**selection, "selected_parameters": candidate, "saved_model": model_record}
                print(json.dumps({"phase": "outer_fit", "fold": fold_index, "feature": feature, "selected_parameters": candidate, "temperature": temperature}), flush=True)
            selection_records.append(fold_record)
    for name, values in probabilities.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"Incomplete OOF predictions: {name}")
        for index, row in enumerate(rows):
            prediction_rows.append({"model": name, "filename": row["filename"], "file_sha256": row["file_sha256"],
                "context_code": row["context_code"], "owner_component": row["owner_component"], "cat_id": row["cat_id"],
                "outer_fold": row["suggested_owner_component_fold"], "y_pred": CLASS_ORDER[int(values[index].argmax())],
                "probabilities": values[index].tolist(), "class_order": list(CLASS_ORDER),
                "uncalibrated_probabilities": uncalibrated[name][index].tolist() if name in uncalibrated else None,
                "protocol_sha256": protocol_hash})
    prediction_path = output / "oof_predictions.jsonl"
    prediction_path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in prediction_rows), encoding="utf-8")
    write_json(output / "selection.json", selection_records)
    evaluation = evaluate_oof(rows, probabilities, config)
    evaluation["uncalibrated_diagnostics"] = {name: {"clip_weighted": classification_metrics(labels, values), "owner_equal_weighted": classification_metrics(labels, values, sample_weight=owner_equal_weights(groups))} for name, values in uncalibrated.items()}
    report = {"schema_version": "animal-context-training-report-v1", "status": "nested_evaluation_complete_final_refit_pending",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": protocol_hash,
              "prediction_sha256": file_hash(prediction_path), "included_clips": len(rows), "prediction_rows": len(prediction_rows),
              "source_clips": protocol["source_clip_count"], "excluded": protocol["excluded"], "class_order": list(CLASS_ORDER),
              "feature_provenance": feature_provenance, "evaluation": evaluation, "limitations": config["limitations"],
              "dataset_use_scope": "scientific research and noncommercial use only; original source acknowledgement/citation required",
              "outer_test_reuse_for_tuning": False, "final_refit_performance_claim": None}
    write_json(output / "report.json", report)
    # Fit deployable heads only after nested OOF evidence is already persisted, per frozen policy.
    final_models = {}
    with threadpool_limits(limits=config["cpu_threads"]):
        for feature in config["features"]:
            candidate, temperature, selection, final_logits = select_head(matrices[feature], labels, groups, outer_splits, config)
            scaler, estimator = fit_head(matrices[feature], labels, candidate, config)
            final_models[feature] = save_head(output / "models", f"{feature}_final", scaler, estimator, temperature,
                {"feature_family": feature, "outer_fold": None, "selected_parameters": candidate, "protocol_sha256": protocol_hash,
                 "train_filenames": [row["filename"] for row in rows], "test_filenames": [], "independent_performance_estimate": False,
                 "selection": selection, "panns_provenance": feature_provenance["panns_provenance"] if feature == "panns" else None,
                 "acoustic_schema": ACOUSTIC_SCHEMA if feature == "acoustic" else None})
            np.savez_compressed(output / "models" / f"{feature}_final_calibration_oof.npz", logits=final_logits, labels=labels, filenames=np.array([row["filename"] for row in rows]))
            print(json.dumps({"phase": "final_refit", "feature": feature, "selected_parameters": candidate, "temperature": temperature}), flush=True)
    report.update(status="complete", final_models=final_models, total_elapsed_seconds=time.perf_counter() - started,
                  completed_at_utc=datetime.now(timezone.utc).isoformat())
    report["artifact_hashes"] = {str(path.relative_to(output)): file_hash(path) for path in sorted(output.rglob("*")) if path.is_file() and path.name != "report.json"}
    write_json(output / "report.json", report)
    print(json.dumps({"phase": "complete", "output": str(output), "elapsed_seconds": report["total_elapsed_seconds"],
                      "owner_equal_macro_f1": {name: metrics["owner_equal_weighted"]["macro_f1"] for name, metrics in evaluation["models"].items()}}), flush=True)
    return report

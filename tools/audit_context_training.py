"""Independent CPU audit of CatMeows grouping, near duplicates and OOF results.

The B/F/I target is recording context, never emotion or communicative intent.
The archive is read in memory and is not extracted or modified.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import wave
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("B", "F", "I")
GROUP_FIELDS = ("cat_id", "owner_id", "recording_group", "pcm_signature", "owner_component")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({row["filename"] for row in rows}) != len(rows):
        raise ValueError("Manifest is empty or has duplicate filenames")
    for row in rows:
        if row["context_code"] not in CLASSES or row.get("emotion_label") is not None or row.get("intent_label") is not None:
            raise ValueError("Unexpected target or unsupported emotion/intent labels")
        if row["filename"][0] != row["context_code"]:
            raise ValueError("Context does not match source filename")
    return rows


def crossings(rows, fold_field):
    result = {}
    for field in GROUP_FIELDS:
        values = defaultdict(set)
        for row in rows:
            values[row[field]].add(row[fold_field])
        result[field] = {str(key): sorted(value) for key, value in values.items() if len(value) > 1}
    return result


def verify_partition(rows, train_files, test_files, *, require_complete=True):
    """Reject duplicated/missing IDs and related identities crossing a split."""
    by_file = {row["filename"]: row for row in rows}
    train, test = set(train_files), set(test_files)
    if len(train) != len(train_files) or len(test) != len(test_files):
        raise ValueError("Duplicate row ID within a partition")
    if not train or not test or train & test or (train | test) - by_file.keys():
        raise ValueError("Empty, overlapping or unknown split IDs")
    if require_complete and train | test != by_file.keys():
        raise ValueError("Partition does not cover expected rows")
    for field in GROUP_FIELDS:
        overlap = {by_file[name][field] for name in train} & {by_file[name][field] for name in test}
        if overlap:
            raise ValueError(f"{field} crosses train/test: {sorted(overlap)}")
    return {"train_count": len(train), "test_count": len(test), "group_isolation": True}


def validate_oof(rows, predictions, class_order):
    if tuple(class_order) != CLASSES:
        raise ValueError("OOF class_order must explicitly be B,F,I")
    by_file = {row["filename"]: row for row in rows}
    seen, aligned = set(), []
    for pred in predictions:
        name = pred["filename"]
        if name not in by_file or name in seen:
            raise ValueError("Unknown or duplicate OOF filename")
        row = by_file[name]
        seen.add(name)
        if pred["context_code"] != row["context_code"] or pred["owner_component"] != row["owner_component"]:
            raise ValueError("OOF truth/group differs from source manifest")
        if pred["outer_fold"] != row["suggested_owner_component_fold"]:
            raise ValueError("OOF outer fold differs from frozen manifest")
        probabilities = np.asarray(pred["probabilities"], dtype=float)
        if probabilities.shape != (3,) or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError("Invalid OOF probabilities")
        if not np.isclose(probabilities.sum(), 1., rtol=0, atol=1e-6):
            raise ValueError("OOF probabilities do not sum to one")
        if pred["y_pred"] != CLASSES[int(np.argmax(probabilities))]:
            raise ValueError("OOF prediction disagrees with probability argmax")
        aligned.append((name, CLASSES.index(row["context_code"]), probabilities, row["owner_component"]))
    if seen != by_file.keys():
        raise ValueError("OOF output does not cover every source row exactly once")
    aligned.sort()
    return aligned


def classification_metrics(y_true, probabilities, weights=None):
    y = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or probabilities.shape != (len(y), 3) or not len(y):
        raise ValueError("Metric input dimensions are invalid")
    if np.any(y < 0) or np.any(y > 2) or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1) or not np.allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError("Metric input values are invalid")
    weight = np.ones(len(y), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if weight.shape != y.shape or not np.isfinite(weight).all() or np.any(weight < 0) or weight.sum() <= 0:
        raise ValueError("Metric weights are invalid")
    predicted = probabilities.argmax(1)
    confusion = np.bincount(3 * y + predicted, weights=weight, minlength=9).reshape(3, 3)
    true_count, pred_count = confusion.sum(1), confusion.sum(0)
    diagonal = np.diag(confusion)
    f1 = np.divide(2 * diagonal, true_count + pred_count, out=np.zeros(3), where=true_count + pred_count > 0)
    recall = np.divide(diagonal, true_count, out=np.zeros(3), where=true_count > 0)
    one_hot = np.eye(3)[y]
    return {"accuracy": float(diagonal.sum() / weight.sum()), "macro_f1_fixed_three_classes": float(f1.mean()),
            "balanced_accuracy_fixed_three_classes": float(recall.mean()), "confusion_matrix": confusion.tolist(),
            "class_order": list(CLASSES), "class_support": true_count.tolist(), "per_class_f1": f1.tolist(),
            "per_class_recall": recall.tolist(), "multiclass_brier": float(np.average(np.sum((probabilities - one_hot) ** 2, axis=1), weights=weight)),
            "negative_log_likelihood": float(np.average(-np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1)), weights=weight)),
            "absent_true_classes": [CLASSES[index] for index in range(3) if true_count[index] == 0],
            "absent_class_policy": "fixed B/F/I; undefined class recall and F1 are recorded as zero"}


def summarize_oof(aligned):
    y = np.array([item[1] for item in aligned])
    probabilities = np.array([item[2] for item in aligned])
    groups = [item[3] for item in aligned]
    counts = Counter(groups)
    weights = [1 / counts[group] for group in groups]
    return {"pooled": classification_metrics(y, probabilities), "equal_owner_component_weight": classification_metrics(y, probabilities, weights),
            "per_owner_component": {group: classification_metrics(y[[value == group for value in groups]], probabilities[[value == group for value in groups]]) for group in sorted(counts)}}


def read_verified_audio(rows, archive_path):
    archive_digest = sha256(archive_path)
    audio = []
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC failure")
        expected = {row["archive_member"] for row in rows}
        observed = {item.filename for item in archive.infolist() if not item.is_dir()}
        if observed != expected:
            raise ValueError("Archive members do not match manifest")
        for row in rows:
            if row["archive_sha256"] != archive_digest:
                raise ValueError("Archive SHA differs from manifest")
            raw = archive.read(row["archive_member"])
            if hashlib.sha256(raw).hexdigest() != row["file_sha256"]:
                raise ValueError("Source WAV SHA differs from manifest")
            with wave.open(io.BytesIO(raw), "rb") as handle:
                if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth(), handle.getnframes()) != (row["sample_rate"], row["channels"], row["sample_width_bytes"], row["frames"]):
                    raise ValueError("Source WAV dimensions differ from manifest")
                if handle.getnchannels() != 1 or handle.getsampwidth() != 2 or handle.getframerate() != 8000:
                    raise ValueError("Near duplicate audit requires source 8 kHz mono PCM16")
                pcm = handle.readframes(handle.getnframes())
            if hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
                raise ValueError("PCM SHA differs from manifest")
            audio.append(np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768)
    return audio


def maximal_overlap_correlation(left, right, sample_rate, minimum_overlap_fraction=.8, minimum_overlap_seconds=.8):
    """Maximum absolute Pearson correlation over sufficiently long overlaps.

    Unlike full-vector normalization, both mean and energy use only the overlap.
    Silence/zero-variance regions do not count as duplicates. Time stretch and
    smaller fragments are deliberately outside this screen's guarantee.
    """
    from scipy.signal import correlate, correlation_lags
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.ndim != 1 or right.ndim != 1 or not len(left) or not len(right) or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Correlation expects nonempty finite mono arrays")
    if not 0 < minimum_overlap_fraction <= 1 or minimum_overlap_seconds <= 0 or sample_rate <= 0:
        raise ValueError("Invalid correlation overlap constraint")
    minimum = max(math.ceil(min(len(left), len(right)) * minimum_overlap_fraction), math.ceil(sample_rate * minimum_overlap_seconds))
    if minimum > min(len(left), len(right)):
        return {"absolute_correlation": 0., "lag_samples": 0, "overlap_samples": 0}
    lags = correlation_lags(len(left), len(right))
    left_start, right_start = np.maximum(lags, 0), np.maximum(-lags, 0)
    lengths = np.minimum(len(left) - left_start, len(right) - right_start)
    valid = lengths >= minimum
    lags, left_start, right_start, lengths = lags[valid], left_start[valid], right_start[valid], lengths[valid]
    products = correlate(left, right, method="fft")[valid]
    def interval_sums(values, start):
        prefix = np.r_[0., np.cumsum(values)]
        return prefix[start + lengths] - prefix[start]
    left_sum, right_sum = interval_sums(left, left_start), interval_sums(right, right_start)
    numerator = products - left_sum * right_sum / lengths
    left_energy = np.maximum(interval_sums(left ** 2, left_start) - left_sum ** 2 / lengths, 0)
    right_energy = np.maximum(interval_sums(right ** 2, right_start) - right_sum ** 2 / lengths, 0)
    denominator = np.sqrt(left_energy * right_energy)
    result = np.divide(np.abs(numerator), denominator, out=np.zeros_like(numerator), where=denominator > 1e-12)
    index = int(result.argmax())
    return {"absolute_correlation": float(min(1., result[index])), "lag_samples": int(lags[index]), "overlap_samples": int(lengths[index])}


def near_duplicate_audit(rows, audio):
    from scipy.signal import resample_poly
    reduced = [resample_poly(value, 1, 4) for value in audio]
    candidates = []
    scores = []
    pairs = len(rows) * (len(rows) - 1) // 2
    processed = 0
    for first in range(len(rows)):
        for second in range(first + 1, len(rows)):
            screening = maximal_overlap_correlation(reduced[first], reduced[second], 2000)
            score = screening["absolute_correlation"]
            scores.append(score)
            candidates.append((score, first, second))
            processed += 1
        if first % 50 == 0:
            print(f"Near-duplicate screen: {processed}/{pairs} pairs", flush=True)
    candidates.sort(reverse=True)
    selected = [item for index, item in enumerate(candidates) if item[0] >= .95 or index < 20]
    verified = []
    for screening, first, second in selected:
        full = maximal_overlap_correlation(audio[first], audio[second], 8000)
        left, right = rows[first], rows[second]
        start_left, start_right = max(full["lag_samples"], 0), max(-full["lag_samples"], 0)
        overlap = full["overlap_samples"]
        identical = bool(overlap and np.array_equal(audio[first][start_left:start_left + overlap], audio[second][start_right:start_right + overlap]))
        verified.append({"left": left["filename"], "right": right["filename"], "screen_2khz_correlation": screening,
                         "native_8khz": full, "candidate_near_duplicate": full["absolute_correlation"] >= .98,
                         "overlap_pcm_identical": identical, "shorter_fully_contained_pcm_identical": identical and overlap == min(len(audio[first]), len(audio[second])),
                         "overlap_start_samples": [start_left, start_right], "overlap_fraction_of_shorter": overlap / min(len(audio[first]), len(audio[second])),
                         "same_cat": left["cat_id"] == right["cat_id"], "same_owner_component": left["owner_component"] == right["owner_component"],
                         "same_recording_group": left["recording_group"] == right["recording_group"], "same_context": left["context_code"] == right["context_code"],
                         "crosses_owner_fold": left["suggested_owner_component_fold"] != right["suggested_owner_component_fold"]})
    suspected = [item for item in verified if item["candidate_near_duplicate"]]
    return {"method": "all pairs low-pass resampled 2 kHz maximal absolute overlap Pearson; all >=0.95 plus top 20 rechecked at native 8 kHz; native >=0.98 flags candidate",
            "pairs_screened": pairs, "minimum_overlap_fraction_of_shorter": .8, "minimum_overlap_seconds": .8,
            "screen_quantiles": {str(q): float(np.quantile(scores, q)) for q in (0., .5, .9, .99, 1.)},
            "native_pairs_checked": len(verified), "candidate_count": len(suspected), "cross_owner_fold_candidate_count": sum(item["crosses_owner_fold"] for item in suspected),
            "native_checked_pairs": verified,
            "limitations": ["Screening cannot prove absence of all near duplicates.", "Time stretch, nonlinear edits, noisy copies and fragments shorter than 80% of the shorter clip or 0.8 seconds can be missed.", "High correlation is a review candidate, not an automatic deletion instruction."]}


def dataset_audit(rows, audio, manifest_path, archive_path, *, run_near_duplicates=True):
    groups = defaultdict(list)
    cats = defaultdict(list)
    sessions = defaultdict(list)
    for row in rows:
        groups[row["owner_component"]].append(row)
        cats[row["cat_id"]].append(row)
        sessions[row["recording_group"]].append(row)
    def table(grouped):
        return [{"group": key, "clips": len(value), "contexts": dict(sorted(Counter(item["context_code"] for item in value).items())),
                 "cats": sorted({item["cat_id"] for item in value}), "owners": sorted({item["owner_id"] for item in value}),
                 "breeds": dict(Counter(item["breed_code"] for item in value))} for key, value in sorted(grouped.items())]
    folds = []
    for fold in sorted({row["suggested_owner_component_fold"] for row in rows}):
        train = [row["filename"] for row in rows if row["suggested_owner_component_fold"] != fold]
        test = [row["filename"] for row in rows if row["suggested_owner_component_fold"] == fold]
        folds.append({"fold": fold, **verify_partition(rows, train, test), "test_contexts": dict(Counter(row["context_code"] for row in rows if row["filename"] in test)),
                      "test_owner_components": sorted({row["owner_component"] for row in rows if row["filename"] in test})})
    return {"schema_version": "animal-voice-context-independent-audit-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "completed", "source_manifest_sha256": sha256(manifest_path), "source_archive_sha256": sha256(archive_path),
            "clips": len(rows), "class_counts": dict(Counter(row["context_code"] for row in rows)),
            "source_files_and_pcm_sha_verified": True, "target": "recording_context_B_F_I", "emotion_or_intent_ground_truth": False,
            "owner_components": table(groups), "cat_groups": table(cats), "recording_groups": table(sessions), "outer_folds": folds,
            "cat_only_fold_crossings": crossings(rows, "suggested_cat_only_fold"), "owner_fold_crossings": crossings(rows, "suggested_owner_component_fold"),
            "near_duplicates": near_duplicate_audit(rows, audio) if run_near_duplicates else {"status": "not_run"},
            "audio_constraints": {"sample_rate": 8000, "nyquist_hz": 4000, "channels": 1, "minimum_seconds": min(len(value) / 8000 for value in audio),
                                  "maximum_seconds": max(len(value) / 8000 for value in audio), "upsampling_restores_missing_bandwidth": False},
            "review_constraints": ["B/F/I indicate elicitation contexts, not measured emotion or intent.",
                 "All trainable preprocessing and hyperparameter selection must use only the current outer training set.",
                 "Feature extraction must consume waveform only; source filename prefix already contains the answer.",
                 "Original row IDs, owner/cat/session IDs, class names and folds are audit metadata only, never model inputs.",
                 "Frozen external pretrained features may be cached once, but no fitted normalization/PCA/calibration may use outer test data.",
                 "The 188-clip MC component and owner/breed confounding limit breed-independent claims.",
                 "Pooled OOF, per-fold and equal-owner-component metrics must all be retained.",
                 "A bootstrap uses 11 owner components as clusters, not 440 independent clips; intervals are exploratory.",
                 "The PANNs pretrained AudioSet/source-domain overlap with CatMeows is not established by this audit.",
                 "Short 8 kHz clips are a domain shift for the existing 32 kHz PANNs front end.",
                 "Training on these three contexts does not establish recognition of arbitrary cat emotions, unseen situations or communicative intent."],
            "references": ["https://zenodo.org/records/4008297", "https://github.com/qiuqiangkong/audioset_tagging_cnn"]}


def bootstrap_from_group_sums(y, probabilities, groups, *, seed, repetitions, bins=10):
    """Vectorized independent implementation of fixed-prediction cluster bootstrap."""
    y, probabilities = np.asarray(y, dtype=int), np.asarray(probabilities, dtype=float)
    group_names = sorted(set(groups))
    group_indices = np.array([group_names.index(group) for group in groups])
    sizes = np.bincount(group_indices)
    multiplicities = np.eye(len(group_names))[np.random.default_rng(seed).integers(0, len(group_names), size=(repetitions, len(group_names)))].sum(axis=1)
    predicted = probabilities.argmax(1)
    confidence = probabilities.max(1)
    correct = (predicted == y).astype(float)
    bin_indices = np.minimum((confidence * bins).astype(int), bins - 1)
    losses = -np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1))
    brier = np.sum((probabilities - np.eye(3)[y]) ** 2, axis=1)
    confusion, loss_sum, brier_sum, calibration = [], [], [], []
    for group_index in range(len(group_names)):
        mask = group_indices == group_index
        confusion.append(np.bincount(y[mask] * 3 + predicted[mask], minlength=9))
        loss_sum.append(losses[mask].sum())
        brier_sum.append(brier[mask].sum())
        calibration.append(np.bincount(bin_indices[mask], weights=correct[mask] - confidence[mask], minlength=bins))
    confusion, calibration = np.asarray(confusion), np.asarray(calibration)
    result = {}
    for name, group_weights in (("clip_weighted", multiplicities), ("owner_equal_weighted", multiplicities / sizes)):
        total_weight = group_weights @ sizes
        matrix = (group_weights @ confusion).reshape(-1, 3, 3)
        true_counts, predicted_counts = matrix.sum(2), matrix.sum(1)
        diagonal = np.diagonal(matrix, axis1=1, axis2=2)
        f1 = np.divide(2 * diagonal, true_counts + predicted_counts, out=np.zeros_like(diagonal), where=true_counts + predicted_counts > 0)
        recall = np.divide(diagonal, true_counts, out=np.zeros_like(diagonal), where=true_counts > 0)
        result[name] = {"accuracy": diagonal.sum(1) / total_weight, "macro_f1": f1.mean(1), "balanced_accuracy": recall.mean(1),
                        "log_loss": (group_weights @ np.asarray(loss_sum)) / total_weight,
                        "brier_score": (group_weights @ np.asarray(brier_sum)) / total_weight,
                        "ece": np.abs(group_weights @ calibration).sum(1) / total_weight}
    return result


def audit_cat_experiment(run_directory, manifest_path):
    """Verify frozen nested splits, saved heads, all OOF metrics and cluster CIs."""
    run = Path(run_directory).resolve()
    def read_json(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    report, protocol = read_json(run / "report.json"), read_json(run / "protocol.json")
    require(report["status"] == "complete", "Cat experiment not complete")
    require(report["protocol_sha256"] == sha256(run / "protocol.json"), "Protocol hash changed")
    require(report["prediction_sha256"] == sha256(run / "oof_predictions.jsonl"), "OOF hash changed")
    require(protocol["source_manifest_sha256"] == sha256(manifest_path), "Original source manifest changed")
    for filename, expected in report["artifact_hashes"].items():
        artifact = (run / filename).resolve()
        require(artifact.is_relative_to(run) and sha256(artifact) == expected, "Saved artifact hash/path mismatch")
    source = read_rows(manifest_path)
    by_name = {row["filename"]: row for row in source}
    included, excluded = protocol["included_filenames"], {row["filename"] for row in protocol["excluded"]}
    require(excluded == {"I_BAC01_MC_MN_SIM01_102.wav"}, "Exclusions differ from approved duplicate review")
    require(len(included) == len(set(included)) == 439 and set(included) | excluded == set(by_name) and not set(included) & excluded, "Source inclusion partition differs")
    rows = [by_name[name] for name in included]
    indices_by_name = {name: index for index, name in enumerate(included)}
    config = protocol["config"]
    all_predictions = [json.loads(line) for line in (run / "oof_predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    models = ["majority", *config["features"]]
    require(set(row["model"] for row in all_predictions) == set(models), "Unexpected OOF model family")
    predictions, independent_metrics, bootstraps = {}, {}, {}
    for model in models:
        selected = [row for row in all_predictions if row["model"] == model]
        aligned = validate_oof(rows, selected, CLASSES)
        predictions[model] = {row["filename"]: row for row in selected}
        require(all(row["file_sha256"] == by_name[row["filename"]]["file_sha256"] and row["protocol_sha256"] == report["protocol_sha256"] and row["class_order"] == list(CLASSES) for row in selected), "OOF provenance differs")
        independent_metrics[model] = summarize_oof(aligned)
        bootstraps[model] = bootstrap_from_group_sums([row[1] for row in aligned], [row[2] for row in aligned], [row[3] for row in aligned], seed=config["bootstrap_seed"], repetitions=config["bootstrap_repetitions"], bins=config["ece_bins"])
    with np.load(run / "features.npz", allow_pickle=False) as archive:
        require(archive["filenames"].tolist() == included, "Feature order differs from protocol")
        features = {name: archive[name].astype(np.float64) for name in config["features"]}
    require(all(value.shape[0] == 439 and np.isfinite(value).all() for value in features.values()), "Invalid frozen features")
    selection_records = read_json(run / "selection.json")
    require([row["outer_fold"] for row in selection_records] == list(range(5)), "Wrong selection fold coverage")
    maximum_probability_error, maximum_scaler_mean_error = 0., 0.
    reviewed_heads, outer_test_counter = [], Counter()
    def softmax(logits, temperature):
        values = logits / temperature
        values -= values.max(1, keepdims=True)
        exponents = np.exp(values)
        return exponents / exponents.sum(1, keepdims=True)
    for outer, selection in zip(protocol["outer_folds"], selection_records):
        verify_partition(rows, outer["train_filenames"], outer["test_filenames"])
        outer_test_counter.update(outer["test_filenames"])
        training_rows = [by_name[name] for name in outer["train_filenames"]]
        inner_seen = Counter()
        for inner in outer["inner_splits"]:
            verify_partition(training_rows, inner["train_filenames"], inner["test_filenames"])
            inner_seen.update(inner["test_filenames"])
        require(set(inner_seen) == set(outer["train_filenames"]) and set(inner_seen.values()) == {1}, "Inner OOF coverage differs")
        train = np.array([indices_by_name[name] for name in outer["train_filenames"]])
        test = np.array([indices_by_name[name] for name in outer["test_filenames"]])
        y_train = np.array([CLASSES.index(row["context_code"]) for row in training_rows])
        counts = np.bincount(y_train, minlength=3)
        prior = (counts + 1) / (len(train) + 3)
        require(np.array_equal(np.asarray(selection["majority_training_counts"]), counts), "Majority baseline read non-training counts")
        require(all(np.array_equal(np.asarray(predictions["majority"][name]["probabilities"]), prior) for name in outer["test_filenames"]), "Majority OOF is not training-only smoothed prior")
        for model in config["features"]:
            stem = f"{model}_outer_{outer['outer_fold']}"
            metadata = read_json(run / "models" / (stem + ".json"))
            require(metadata["train_filenames"] == outer["train_filenames"] and metadata["test_filenames"] == outer["test_filenames"] and metadata["fitted_on_outer_test"] is False, "Head partition provenance differs")
            with np.load(run / "models" / (stem + ".npz"), allow_pickle=False) as archive:
                weights = {key: archive[key] for key in archive.files}
            require(weights["class_order"].tolist() == list(CLASSES) and np.all(weights["scale"] > 0), "Invalid head order/scale")
            mean_error = float(np.max(np.abs(weights["mean"] - features[model][train].mean(0))))
            maximum_scaler_mean_error = max(maximum_scaler_mean_error, mean_error)
            require(mean_error <= 1e-9, "Head scaler mean includes non-training features")
            logits = ((features[model][test] - weights["mean"]) / weights["scale"]) @ weights["coefficients"].T + weights["intercept"]
            temperature = float(weights["temperature"][0])
            recalculated = softmax(logits, temperature)
            observed = np.array([predictions[model][name]["probabilities"] for name in outer["test_filenames"]])
            error = float(np.max(np.abs(recalculated - observed)))
            maximum_probability_error = max(maximum_probability_error, error)
            require(error <= 1e-12, "Exported head does not reproduce OOF probabilities")
            uncalibrated = np.array([predictions[model][name]["uncalibrated_probabilities"] for name in outer["test_filenames"]])
            require(np.allclose(softmax(logits, 1.), uncalibrated, atol=1e-12, rtol=0), "Uncalibrated diagnostic probabilities differ")
            selected = selection["models"][model]
            expected_candidate_index = min(range(len(selected["candidates"])), key=lambda index: (-selected["candidates"][index]["inner_owner_equal_metrics"]["macro_f1"], selected["candidates"][index]["inner_owner_equal_metrics"]["log_loss"], selected["candidates"][index]["candidate"]["C"], selected["candidates"][index]["candidate"]["class_weight"] is not None))
            require(selected["selected_index"] == expected_candidate_index and selected["selected_parameters"] == selected["candidates"][expected_candidate_index]["candidate"], "Candidate selection differs from frozen rule")
            with np.load(run / "models" / (stem + "_inner_oof.npz"), allow_pickle=False) as archive:
                require(archive["filenames"].tolist() == outer["train_filenames"] and np.array_equal(archive["labels"], y_train), "Calibration labels/IDs differ from outer training")
                inner_logits = archive["logits"]
            component_counts = Counter(row["owner_component"] for row in training_rows)
            calibration_weights = [1 / component_counts[row["owner_component"]] for row in training_rows]
            calibration = selected["calibration"]
            for temp, field in ((1., "before_log_loss"), (temperature, "after_log_loss")):
                loss = classification_metrics(y_train, softmax(inner_logits, temp), calibration_weights)["negative_log_likelihood"]
                require(abs(loss - calibration[field]) <= 1e-11, "Calibration objective differs from training-only inner OOF")
            reviewed_heads.append({"model": model, "outer_fold": outer["outer_fold"], "probability_error": error, "scaler_mean_error": mean_error})
    require(set(outer_test_counter) == set(included) and set(outer_test_counter.values()) == {1}, "Outer OOF coverage differs")
    metric_map = {"accuracy": "accuracy", "macro_f1_fixed_three_classes": "macro_f1", "balanced_accuracy_fixed_three_classes": "balanced_accuracy", "negative_log_likelihood": "log_loss", "multiclass_brier": "brier_score"}
    maximum_metric_error, maximum_ci_error = 0., 0.
    for name in models:
        for independent_weighting, published_weighting in (("pooled", "clip_weighted"), ("equal_owner_component_weight", "owner_equal_weighted")):
            for independent_metric, published_metric in metric_map.items():
                error = abs(independent_metrics[name][independent_weighting][independent_metric] - report["evaluation"]["models"][name][published_weighting][published_metric])
                maximum_metric_error = max(maximum_metric_error, error)
                require(error <= 1e-11, "OOF summary metric differs")
        for group, metrics in independent_metrics[name]["per_owner_component"].items():
            published = report["evaluation"]["models"][name]["by_owner_component"][group]["metrics"]
            require(metrics["absent_true_classes"] == published["absent_true_classes"], "Absent class convention differs")
            for independent_metric, published_metric in metric_map.items():
                require(abs(metrics[independent_metric] - published[published_metric]) <= 1e-11, "Per-component metric differs")
        for weighting, metrics in bootstraps[name].items():
            for metric, values in metrics.items():
                limits = np.quantile(values, [.025, .975])
                published = report["evaluation"]["models"][name]["bootstrap_95_percentile"][weighting][metric]
                error = float(np.max(np.abs(limits - published)))
                maximum_ci_error = max(maximum_ci_error, error)
                require(error <= 1e-10, "Cluster bootstrap CI differs")
    for key, comparison in report["evaluation"]["paired_model_differences"].items():
        first, second = key.split("_minus_", 1)
        for weighting, metrics in comparison.items():
            for metric, values in metrics.items():
                limits = np.quantile(bootstraps[first][weighting][metric] - bootstraps[second][weighting][metric], [.025, .975])
                error = float(np.max(np.abs(limits - values["bootstrap_95_percentile"])))
                maximum_ci_error = max(maximum_ci_error, error)
                require(error <= 1e-10, "Paired cluster bootstrap CI differs")
    final_heads = []
    require(set(report["final_models"]) == set(config["features"]) and report["final_refit_performance_claim"] is None, "Final head coverage or performance claim differs")
    for name, final_metadata in report["final_models"].items():
        path = run / "models" / final_metadata["model_file"]
        require(read_json(path.with_suffix(".json")) == final_metadata and sha256(path) == final_metadata["model_sha256"], "Final metadata or weights differ")
        require(final_metadata["train_filenames"] == included and final_metadata["test_filenames"] == [] and final_metadata["independent_performance_estimate"] is False, "Final refit partition/claim differs")
        with np.load(path, allow_pickle=False) as archive:
            weights = {key: archive[key] for key in archive.files}
        require(weights["class_order"].tolist() == list(CLASSES) and np.all(weights["scale"] > 0), "Invalid final head scale/order")
        dimension = features[name].shape[1]
        require(weights["mean"].shape == weights["scale"].shape == (dimension,) and weights["coefficients"].shape == (3, dimension) and weights["intercept"].shape == (3,), "Final head dimensions differ")
        require(all(np.isfinite(weights[key]).all() for key in ("mean", "scale", "coefficients", "intercept", "temperature")), "Nonfinite final model arrays")
        require(np.allclose(weights["mean"], features[name].mean(0), atol=1e-10, rtol=1e-10), "Final scaler was not fitted on all included rows")
        with np.load(run / "models" / f"{name}_final_calibration_oof.npz", allow_pickle=False) as archive:
            require(archive["filenames"].tolist() == included and np.array_equal(archive["labels"], [CLASSES.index(row["context_code"]) for row in rows]), "Final calibration row/label set differs")
            inner_logits = archive["logits"]
        owner_counts = Counter(row["owner_component"] for row in rows)
        owner_weights = [1 / owner_counts[row["owner_component"]] for row in rows]
        labels = [CLASSES.index(row["context_code"]) for row in rows]
        temperature = float(weights["temperature"][0])
        calibration = final_metadata["selection"]["calibration"]
        for value, field in ((1., "before_log_loss"), (temperature, "after_log_loss")):
            loss = classification_metrics(labels, softmax(inner_logits, value), owner_weights)["negative_log_likelihood"]
            require(abs(loss - calibration[field]) <= 1e-11, "Final calibration objective differs from full-data OOF")
        final_heads.append({"model": name, "file": str(path.relative_to(run)), "model_sha256": final_metadata["model_sha256"], "training_rows": 439, "independent_performance_estimate": False})
    return {"schema_version": "animal-voice-cat-independent-model-review-v1", "status": "passed", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": sha256(run / "protocol.json"), "report_sha256": sha256(run / "report.json"), "prediction_sha256": sha256(run / "oof_predictions.jsonl"),
            "review_source_sha256": sha256(__file__), "included_rows": 439, "prediction_rows": len(all_predictions), "outer_heads_reviewed": reviewed_heads, "final_heads_reviewed": final_heads,
            "artifact_hashes_verified": len(report["artifact_hashes"]), "maximum_probability_error": maximum_probability_error,
            "maximum_scaler_mean_error": maximum_scaler_mean_error, "maximum_metric_error": maximum_metric_error, "maximum_bootstrap_ci_error": maximum_ci_error,
            "independent_metrics": independent_metrics, "bootstrap_repetitions_verified": config["bootstrap_repetitions"],
            "review_performed_training_or_model_selection": False,
            "limitations": ["All estimates describe 11 owner components and the B/F/I collection-context task, not emotion or intent.",
                            "Some inner validation partitions contain only five clips; candidate/temperature selection can be unstable.",
                            "Final full-data heads have no independent final-model test estimate; nested OOF evaluates the training procedure.",
                            "Near-duplicate screening does not exclude every edited/noisy related recording."]}


def audit_dog_experiment(run_directory, manifest_path, feature_directory):
    """Independently reload exported arrays and recompute all test predictions.

    This does not refit or select a model. The audited source dataset remains
    frozen, and all reported primary choices are checked against saved
    validation choices before any test score is inspected here.
    """
    run, feature_directory = Path(run_directory).resolve(), Path(feature_directory).resolve()
    def read_json(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    report, protocol, frozen = [read_json(run / name) for name in ("report.json", "protocol.json", "frozen_selection.json")]
    config = protocol["config"]
    require(report["status"] == "complete", "Dog experiment did not complete")
    require(report["config"] == config, "Run and frozen protocol configs differ")
    require(report["selection_sha256"] == sha256(run / "frozen_selection.json"), "Frozen selection hash changed")
    require(report["test_predictions_sha256"] == sha256(run / "test_predictions.jsonl"), "Test prediction hash changed")
    require(config["clean_manifest_sha256"] == report["manifest_sha256"] == protocol["manifest_sha256"] == sha256(manifest_path), "Clean source manifest changed")
    rows = [json.loads(line) for line in Path(manifest_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda row: row["audio_id"])
    by_id = {row["audio_id"]: row for row in rows}
    require(len(by_id) == len(rows), "Duplicate dataset ID")
    features_meta = read_json(feature_directory / "features.json")
    require(features_meta["manifest_sha256"] == sha256(manifest_path), "Features belong to another manifest")
    require(features_meta["features_sha256"] == sha256(feature_directory / "features.npz"), "Feature arrays changed")
    require(features_meta["audio_ids"] == [row["audio_id"] for row in rows], "Feature row order differs from source")
    require(report["features"] == features_meta, "Report feature provenance differs from saved cache")
    with np.load(feature_directory / "features.npz", allow_pickle=False) as archive:
        features = {key: archive[key].astype(np.float64) for key in config["feature_families"]}
    expected_dimensions = {"acoustic": 83, "panns": 2048, "duration_rms": 2}
    for family, value in features.items():
        require(value.shape == (len(rows), expected_dimensions[family]) and np.isfinite(value).all(), "Invalid feature shape/value")
    saved_predictions = [json.loads(line) for line in (run / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    predictions = {(row["task"], row["family"], row["audio_id"]): row for row in saved_predictions}
    require(len(predictions) == len(saved_predictions), "Duplicate test prediction row")
    expected_keys, reviewed_models, result_summaries = set(), [], {}
    maximum_probability_error, maximum_validation_logit_error = 0., 0.
    require(frozen["official_test_used_for_selection"] is False, "Test data was reported as selection data")
    expected_tasks = {f"{breed}_{attribute}" for breed in config["breeds"] for attribute in config["tasks"]}
    require(set(frozen["tasks"]) == set(report["results"]) == expected_tasks, "Unexpected tasks in experiment")
    for task, entry in frozen["tasks"].items():
        breed, attribute, labels = entry["breed"], entry["attribute"], entry["labels"]
        require(labels == config["labels"][attribute] and task == f"{breed}_{attribute}", "Task label interpretation changed")
        indices = {split: np.array([i for i, row in enumerate(rows) if row["breed"] == breed and row["split"] == split], dtype=int) for split in ("train", "validation", "test")}
        ids = {split: [rows[i]["audio_id"] for i in values] for split, values in indices.items()}
        require(entry["train_ids"] == ids["train"] and entry["validation_ids"] == ids["validation"], "Selection uses wrong split rows")
        require(not set(ids["train"]) & set(ids["validation"]) and not (set(ids["train"]) | set(ids["validation"])) & set(ids["test"]), "Split IDs overlap")
        y_train = np.array([labels.index(rows[i][attribute]) for i in indices["train"]])
        y_validation = np.array([labels.index(rows[i][attribute]) for i in indices["validation"]])
        y_test = np.array([labels.index(rows[i][attribute]) for i in indices["test"]])
        prior = np.bincount(y_train, minlength=3) / len(y_train)
        require(np.array_equal(np.asarray(entry["training_prior"]), prior), "Majority prior was not computed on training rows")
        require(set(entry["families"]) == set(config["feature_families"]), "Model families differ from frozen protocol")
        selected_primary = max(config["primary_candidate_families"], key=lambda name: entry["families"][name]["selection_score"])
        require(entry["selected_primary_family"] == selected_primary == report["results"][task]["primary_family_selected_without_test"], "Primary family differs from validation selection")
        all_probabilities = {"prior": np.tile(prior, (len(y_test), 1))}
        for family, selection in entry["families"].items():
            directory = (run / selection["model_directory"]).resolve()
            require(directory.is_relative_to(run), "Model path escapes experiment")
            metadata = read_json(directory / "model.json")
            require(metadata["weights_sha256"] == sha256(directory / "weights.npz"), "Model weight hash changed")
            require(metadata["labels"] == labels and metadata["feature_family"] == family, "Model label/family differs")
            require(metadata["features_provenance"] == features_meta, "Model refers to a different feature cache")
            with np.load(directory / "weights.npz", allow_pickle=False) as weights:
                require(set(weights.files) == {"mean", "scale", "coef", "intercept"}, "Unexpected model arrays")
                model = {key: weights[key].astype(np.float64) for key in weights.files}
            dimension = features[family].shape[1]
            require(model["mean"].shape == model["scale"].shape == (dimension,) and model["coef"].shape == (3, dimension) and model["intercept"].shape == (3,), "Invalid exported model dimensions")
            require(all(np.isfinite(value).all() for value in model.values()) and np.all(model["scale"] > 0), "Invalid exported model values")
            training_features = features[family][indices["train"]]
            train_mean = training_features.mean(0)
            train_variance = np.mean((training_features - train_mean) ** 2, axis=0)
            epsilon = np.finfo(np.float64).eps
            constant = train_variance <= len(training_features) * epsilon * train_variance + (len(training_features) * train_mean * epsilon) ** 2
            expected_scale = np.sqrt(train_variance)
            expected_scale[constant] = 1.
            require(np.allclose(model["mean"], train_mean, atol=1e-11, rtol=1e-10) and np.allclose(model["scale"], expected_scale, atol=1e-11, rtol=1e-10), "Saved scaler differs from training-only statistics")
            def logits(split):
                return ((features[family][indices[split]] - model["mean"]) / model["scale"]) @ model["coef"].T + model["intercept"]
            validation_logits = logits("validation")
            with np.load(directory / "validation_predictions.npz", allow_pickle=False) as saved:
                require(saved["audio_ids"].tolist() == ids["validation"] and np.array_equal(saved["y"], y_validation), "Saved validation row/label table differs")
                error = float(np.abs(saved["logits"] - validation_logits).max())
                maximum_validation_logit_error = max(maximum_validation_logit_error, error)
                require(np.allclose(saved["logits"], validation_logits, atol=1e-10, rtol=1e-10), "Reloaded model does not reproduce validation logits")
            candidates = selection["candidates"]
            chosen = max(candidates, key=lambda value: value["validation_macro_f1"])
            require(selection["selected"] == {"C": chosen["C"], "class_weight": chosen["class_weight"]}, "Selected hyperparameters differ from validation grid")
            def softmax(values, temperature):
                shifted = values / temperature
                shifted -= shifted.max(axis=1, keepdims=True)
                exponent = np.exp(shifted)
                return exponent / exponent.sum(axis=1, keepdims=True)
            recalculated_temperature_losses = [(temperature, classification_metrics(y_validation, softmax(validation_logits, temperature))["negative_log_likelihood"]) for temperature in config["temperature_grid"]]
            expected_temperature = min(recalculated_temperature_losses, key=lambda item: item[1])[0]
            require(selection["temperature"] == metadata["temperature"] == expected_temperature, "Temperature was not selected by validation NLL")
            validation_metrics = classification_metrics(y_validation, softmax(validation_logits, expected_temperature))
            require(abs(validation_metrics["macro_f1_fixed_three_classes"] - selection["selection_score"]) <= 1e-12, "Saved validation selection score differs")
            all_probabilities[family] = softmax(logits("test"), expected_temperature)
            reviewed_models.append({"task": task, "family": family, "temperature": expected_temperature,
                                    "training_scaler_verified": True, "weights_sha256": metadata["weights_sha256"]})
        summaries = {}
        for family, probabilities in all_probabilities.items():
            expected_keys.update((task, family, name) for name in ids["test"])
            for position, name in enumerate(ids["test"]):
                key = (task, family, name)
                require(key in predictions, "Missing test prediction")
                row = predictions[key]
                require(row["true_label"] == by_id[name][attribute] and row["file_sha256"] == by_id[name]["file_sha256"] and row["split"] == "official_test", "Prediction source or true label differs")
                require(row["predicted_label"] == labels[int(probabilities[position].argmax())] and row["primary"] == (family == selected_primary), "Prediction class/primary marker differs")
                observed = np.asarray(row["probabilities"], dtype=float)
                require(observed.shape == (3,) and np.isfinite(observed).all(), "Invalid saved probabilities")
                error = float(np.abs(observed - probabilities[position]).max())
                maximum_probability_error = max(maximum_probability_error, error)
                require(error <= 1e-10, "Exported arrays do not reproduce test probabilities")
            independently_computed = classification_metrics(y_test, probabilities)
            published = report["results"][task]["models"][family]
            for independent_name, published_name in (("accuracy", "accuracy"), ("macro_f1_fixed_three_classes", "macro_f1"), ("balanced_accuracy_fixed_three_classes", "balanced_accuracy"), ("multiclass_brier", "brier_multiclass"), ("negative_log_likelihood", "log_loss")):
                require(abs(independently_computed[independent_name] - published[published_name]) <= 1e-10, f"Test metric differs: {task}/{family}/{published_name}")
            require(independently_computed["confusion_matrix"] == published["confusion_matrix"], "Test confusion matrix differs")
            summaries[family] = {"accuracy": independently_computed["accuracy"], "macro_f1": independently_computed["macro_f1_fixed_three_classes"], "test_count": len(y_test)}
        result_summaries[task] = {"primary_family": selected_primary, "models": summaries}
    require(set(predictions) == expected_keys, "Extra or missing predictions outside frozen test sets")
    return {"schema_version": "animal-voice-dog-independent-model-review-v1", "status": "passed", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_directory": str(run), "manifest_sha256": sha256(manifest_path), "selection_sha256": sha256(run / "frozen_selection.json"),
            "report_sha256": sha256(run / "report.json"), "features_sha256": sha256(feature_directory / "features.npz"),
            "review_source_sha256": sha256(__file__), "models_reviewed": reviewed_models, "prediction_rows_verified": len(predictions),
            "maximum_validation_logit_error": maximum_validation_logit_error, "maximum_test_probability_error": maximum_probability_error,
            "results": result_summaries, "review_performed_training_or_model_selection": False,
            "limitations": ["Numerical export and split integrity are verified; unknown dog/source-video identity is not.",
                            "Validation labels were used for configuration and temperature selection, so validation scores are not independent estimates.",
                            "Test results describe cleaned official splits and human rating labels, not subjective animal states or intent."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/catmeows_research/manifest.jsonl")
    parser.add_argument("--archive", type=Path, default=ROOT / "data/catmeows_research/dataset.zip")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/context_training_review_v1")
    parser.add_argument("--skip-near-duplicates", action="store_true")
    parser.add_argument("--oof", type=Path)
    parser.add_argument("--dog-run", type=Path)
    parser.add_argument("--cat-run", type=Path)
    parser.add_argument("--dog-manifest", type=Path, default=ROOT / "data/emotionalcanines_research/clean_manifest.jsonl")
    parser.add_argument("--dog-features", type=Path, default=ROOT / "data/emotionalcanines_research/features_v1")
    args = parser.parse_args()
    if args.cat_run:
        report = audit_cat_experiment(args.cat_run, args.manifest)
        save_json(args.output_dir / "oof_review.json", report)
        print(json.dumps({"status": report["status"], "heads": len(report["outer_heads_reviewed"]), "prediction_rows": report["prediction_rows"], "maximum_bootstrap_ci_error": report["maximum_bootstrap_ci_error"]}))
        return
    if args.dog_run:
        report = audit_dog_experiment(args.dog_run, args.dog_manifest, args.dog_features)
        save_json(args.output_dir / "dog_model_review.json", report)
        print(json.dumps({"status": report["status"], "models": len(report["models_reviewed"]), "prediction_rows": report["prediction_rows_verified"]}))
        return
    rows = read_rows(args.manifest)
    audio = read_verified_audio(rows, args.archive)
    report = dataset_audit(rows, audio, args.manifest, args.archive, run_near_duplicates=not args.skip_near_duplicates)
    if args.oof:
        predictions = [json.loads(line) for line in args.oof.read_text(encoding="utf-8").splitlines() if line.strip()]
        report["oof_review"] = {"path": str(args.oof), "sha256": sha256(args.oof), **summarize_oof(validate_oof(rows, predictions, CLASSES))}
    save_json(args.output_dir / "audit.json", report)
    print(json.dumps({"status": report["status"], "clips": report["clips"], "near_duplicates": {key: value for key, value in report["near_duplicates"].items() if key != "native_checked_pairs"}, "output": str(args.output_dir / "audit.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

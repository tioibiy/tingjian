"""Fixed, label-independent waveform sensitivity diagnostics for affect V2.

This is a development stress test, not evidence of real-world invariance.
No transformed recording is added to a training or selection set.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

SALT = "affect-v2-sensitivity-20261016"
CONDITIONS = ("gain_half", "white_noise_snr25", "silence_100ms_each_side")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_key(identifier):
    return hashlib.sha256((SALT + "|" + str(identifier)).encode()).hexdigest()


def choose_subset(rows, group_field, id_field, per_group):
    """Only group/identifier fields influence selection; labels are never read."""
    if per_group < 1:
        raise ValueError("per_group must be positive")
    by_group = defaultdict(list)
    identifiers = set()
    for row in rows:
        identifier = str(row[id_field])
        if identifier in identifiers:
            raise ValueError("Repeated audio identifier")
        identifiers.add(identifier)
        by_group[str(row[group_field])].append(row)
    return [row for group in sorted(by_group)
            for row in sorted(by_group[group], key=lambda item: (stable_key(item[id_field]), str(item[id_field])))[:per_group]]


def wave_sha256(waveform):
    return hashlib.sha256(np.ascontiguousarray(waveform, dtype="<f4").tobytes()).hexdigest()


def perturb_wave(waveform, sample_rate, condition, identifier):
    values = np.asarray(waveform, dtype=np.float32)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite mono waveform")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate < 1000:
        raise ValueError("Invalid sample rate")
    if condition not in CONDITIONS:
        raise ValueError("Unknown frozen condition")
    source = values.astype(np.float64)
    rms = float(np.sqrt(np.mean(source ** 2)))
    audit = {"condition": condition, "audio_id": str(identifier), "sample_rate": int(sample_rate),
             "original_samples": len(values), "original_rms": rms,
             "original_float32_sha256": wave_sha256(values), "clipping_applied": False,
             "snr_undefined": False, "extra_model_padding_is_separate": True}
    if condition == "gain_half":
        result = source * 0.5
        audit["gain"] = 0.5
    elif condition == "white_noise_snr25":
        seed = int(hashlib.sha256((SALT + "|noise|" + str(identifier)).encode()).hexdigest()[:16], 16)
        audit.update(seed=seed, requested_snr_db=25.0)
        if rms <= 1e-12:
            result = source.copy()
            audit.update(snr_undefined=True, actual_snr_db=None, no_op_reason="near-silent original")
        else:
            noise = np.random.default_rng(seed).normal(size=len(values))
            noise -= noise.mean()
            noise *= rms / (10 ** (25 / 20)) / np.sqrt(np.mean(noise ** 2))
            result = source + noise
    else:
        pad = round(int(sample_rate) * 0.1)
        result = np.pad(source, (pad, pad))
        audit.update(leading_samples=pad, trailing_samples=pad,
                     added_silence_is_valid_input_audio=True)
    result = np.ascontiguousarray(result, dtype=np.float32)
    if condition == "white_noise_snr25" and not audit["snr_undefined"]:
        actual_noise_rms = float(np.sqrt(np.mean((result.astype(np.float64) - source) ** 2)))
        audit["actual_snr_db"] = float(20 * np.log10(rms / actual_noise_rms))
    audit.update(transformed_samples=len(result), transformed_peak=float(np.abs(result).max()),
                 transformed_rms=float(np.sqrt(np.mean(result.astype(np.float64) ** 2))),
                 transformed_float32_sha256=wave_sha256(result),
                 peak_exceeds_one=bool(np.abs(result).max() > 1))
    return result, audit


def sensitivity_metrics(labels, clean_probabilities, transformed_probabilities, groups=None):
    """Report flips alongside clean accuracy; a constant wrong model is not useful."""
    from .context_training import classification_metrics, owner_equal_weights
    labels = np.asarray(labels, dtype=int)
    clean, changed = np.asarray(clean_probabilities, dtype=float), np.asarray(transformed_probabilities, dtype=float)
    if clean.shape != changed.shape or clean.shape != (len(labels), 3):
        raise ValueError("Unaligned clean/transformed probability rows")
    weights = owner_equal_weights(groups) if groups is not None else np.ones(len(labels), dtype=float)
    weights /= weights.sum()
    original = classification_metrics(labels, clean, sample_weight=weights)
    transformed = classification_metrics(labels, changed, sample_weight=weights)
    c, t = clean.argmax(axis=1), changed.argmax(axis=1)
    before, after = c == labels, t == labels
    transitions = {
        "correct_to_correct": before & after,
        "correct_to_wrong": before & ~after,
        "wrong_to_correct": ~before & after,
        "wrong_to_wrong": ~before & ~after,
    }
    return {"count": len(labels), "weighting": "owner_equal" if groups is not None else "clip_equal",
            "prediction_flip_rate": float(np.dot(weights, c != t)),
            "mean_probability_l1": float(np.dot(weights, np.abs(clean - changed).sum(axis=1))),
            "probability_l1_range": [0, 2],
            "mean_confidence_change": float(np.dot(weights, changed.max(axis=1) - clean.max(axis=1))),
            "clean_accuracy": original["accuracy"], "transformed_accuracy": transformed["accuracy"],
            "accuracy_change": transformed["accuracy"] - original["accuracy"],
            "clean_macro_f1": original["macro_f1"], "transformed_macro_f1": transformed["macro_f1"],
            "macro_f1_change": transformed["macro_f1"] - original["macro_f1"],
            "transition_mass": {key: float(np.dot(weights, mask)) for key, mask in transitions.items()},
            "transition_clip_counts": {key: int(mask.sum()) for key, mask in transitions.items()},
            "wrong_to_different_wrong_rate": float(np.dot(weights, ~before & ~after & (c != t))),
            "unchanged_prediction_rate": float(np.dot(weights, c == t))}


def freeze_protocol(root, destination):
    from datetime import datetime, timezone
    root, destination = Path(root), Path(destination)
    sources = {"cat_protocol": root / "runs/catmeows_context_v1/protocol.json",
               "cat_manifest": root / "data/catmeows_research/manifest.jsonl",
               "dog_manifest": root / "data/emotionalcanines_research/clean_manifest.jsonl"}
    cat_protocol = json.loads(sources["cat_protocol"].read_text(encoding="utf-8"))
    included = set(cat_protocol["included_filenames"])
    cats = [json.loads(line) for line in sources["cat_manifest"].read_text(encoding="utf-8").splitlines() if line]
    cats = [row for row in cats if row["filename"] in included]
    dogs = [json.loads(line) for line in sources["dog_manifest"].read_text(encoding="utf-8").splitlines() if line]
    dogs = [row for row in dogs if row["split"] == "test"]
    selected_cats = choose_subset(cats, "owner_component", "filename", 10)
    selected_dogs = choose_subset(dogs, "breed", "audio_id", 40)
    rows = []
    for species, selected in (("cat", selected_cats), ("dog", selected_dogs)):
        for row in selected:
            if species == "cat":
                filename, group = row["filename"], row["owner_component"]
                path = root / "data/catmeows_research/dataset.zip"
                extra = {"outer_fold": row["suggested_owner_component_fold"], "class_label": row["context_code"],
                         "archive_member": row["archive_member"]}
                with zipfile.ZipFile(path) as archive:
                    source_hash = hashlib.sha256(archive.read(row["archive_member"])).hexdigest()
            else:
                filename, group = row["audio_id"], row["breed"]
                path = Path(row["local_path"])
                extra = {"breed": row["breed"], "arousal": row["arousal"], "valence": row["valence"]}
                source_hash = sha256_file(path)
            if source_hash != row["file_sha256"]:
                raise ValueError("Original source audio hash changed")
            rows.append({"species": species, "audio_id": filename, "group": group,
                         "path": str(path.relative_to(root)), "file_sha256": row["file_sha256"], **extra})
    content = {"schema_version": "affect-wave-sensitivity-protocol-v2", "selection_salt": SALT,
               "selection": "sha256(salt|identifier) ascending within group, no labels or model outcomes",
               "per_cat_owner_group": 10, "per_dog_breed_test": 40,
               "conditions": list(CONDITIONS), "rows": rows,
               "counts": {"cat": len(selected_cats), "dog": len(selected_dogs), "cat_groups": len({r['group'] for r in rows if r['species']=='cat'})},
               "source_sha256": {key: sha256_file(path) for key, path in sources.items()},
               "policy": {"fit_or_select_on_perturbations": False, "replace_failed_sample": False,
                          "failures": "report explicitly; never remove from declared denominator",
                          "cat_primary_weighting": "owner equal, also clip equal",
                          "dog_weighting": "breed and task separately, clip equal; identities unknown",
                          "claims": "sensitivity to three fixed digital transforms on a fixed subset only",
                          "gain": 0.5, "noise_snr_db": 25, "silence_seconds_each_side": 0.1,
                          "test_status": "previously viewed development comparison; no new external validation"}}
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        comparable = {k: v for k, v in existing.items() if k not in ("frozen_at_utc", "content_sha256")}
        if comparable != content:
            raise ValueError("Existing sensitivity protocol differs; do not overwrite")
        return existing
    content_hash = hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    content.update(frozen_at_utc=datetime.now(timezone.utc).isoformat(), content_sha256=content_hash)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return content

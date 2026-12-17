"""Local inference for the explicitly limited canine affect-label experiment."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .dog_training import ROOT, context_feature_fingerprint, digest, linear_logits, probabilities


def load_linear_artifact(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != "animal-voice-dog-linear-model-v1":
        raise ValueError("Unsupported classifier artifact")
    if digest(directory / "weights.npz") != metadata["weights_sha256"]:
        raise ValueError("Classifier weight hash mismatch")
    with np.load(directory / "weights.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"mean", "scale", "coef", "intercept"}:
            raise ValueError("Unexpected weight fields")
        model = {key: archive[key] for key in archive.files}
    size = metadata["input_feature_count"]
    expected = {"mean": (size,), "scale": (size,), "coef": (3, size), "intercept": (3,)}
    if any(model[key].shape != shape or not np.isfinite(model[key]).all() for key, shape in expected.items()) or np.any(model["scale"] <= 0):
        raise ValueError("Invalid exported linear model")
    return metadata, model


def predict_dog_audio(audio_path, experiment_dir, breed):
    import soundfile as sf
    from .context_training import acoustic_features, load_panns_embedding_model, panns_embedding
    if breed not in ("husky", "shiba"):
        raise ValueError("This experiment only supports explicitly specified husky or shiba")
    experiment_dir = Path(experiment_dir).resolve()
    report = json.loads((experiment_dir / "report.json").read_text(encoding="utf-8"))
    if report.get("status") != "complete" or digest(experiment_dir / "frozen_selection.json") != report["selection_sha256"]:
        raise ValueError("Experiment is incomplete or selection record changed")
    frozen = json.loads((experiment_dir / "frozen_selection.json").read_text(encoding="utf-8"))
    wave, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if len(wave) < 2 or not np.isfinite(wave).all():
        raise ValueError("Audio must contain finite samples")
    if len(wave) / rate > 31:
        raise ValueError("Select a single vocalization clip of at most 31 seconds; long/mixed-recording affect inference is unvalidated")
    audio_features, embedding_model, padding = {}, None, max(0, math.ceil(.32 * rate) - len(wave))
    outputs = {}
    for attribute in ("arousal", "valence"):
        task = frozen["tasks"][f"{breed}_{attribute}"]
        family = task["selected_primary_family"]
        directory = (experiment_dir / task["families"][family]["model_directory"]).resolve()
        if not directory.is_relative_to(experiment_dir):
            raise ValueError("Model path escapes experiment directory")
        metadata, model = load_linear_artifact(directory)
        if metadata["breed"] != breed or metadata["attribute"] != attribute or metadata["feature_family"] != family:
            raise ValueError("Classifier task metadata mismatch")
        provenance = metadata["features_provenance"]
        code_checks = {"annotation_code_sha256": ROOT / "src/animal_voice/annotation.py",
                       "annotation_config_sha256": ROOT / "configs/annotation_panns_calibrated_v1.json",
                       "panns_checkpoint_sha256": ROOT / "models/panns/Cnn14_DecisionLevelMax.pth"}
        if context_feature_fingerprint() != provenance["context_feature_code_sha256"] or any(digest(path) != provenance[key] for key, path in code_checks.items()):
            raise ValueError("Feature extraction source/config/checkpoint differs from trained model")
        if family not in audio_features:
            if family == "acoustic":
                audio_features[family] = acoustic_features(wave, rate)
            elif family == "panns":
                if embedding_model is None:
                    embedding_model, _ = load_panns_embedding_model(cpu_threads=4)
                audio_features[family] = panns_embedding(np.pad(wave, (0, padding)), rate, embedding_model)
            else:
                raise ValueError("Unexpected primary feature family")
        scores = probabilities(linear_logits(model, audio_features[family][None]), metadata["temperature"])[0]
        prediction = int(scores.argmax())
        outputs[attribute] = {"label": metadata["labels"][prediction], "class_scores": dict(zip(metadata["labels"], scores.tolist())),
                              "low_confidence": bool(scores[prediction] < metadata["config"]["low_confidence_threshold"]),
                              "model": str(directory), "feature_family": family,
                              "score_meaning": "temperature-scaled classifier distribution; not verified probability of an animal's subjective emotion"}
    return {"schema_version": "animal-voice-dog-affect-inference-v1", "audio_sha256": digest(audio_path), "duration_seconds": len(wave)/rate,
            "sample_rate": rate, "breed_supplied_by_user": breed, "predictions": outputs,
            "panns_only_zero_padding_frames": padding if "panns" in audio_features else 0,
            "limitations": report["limitations"], "intention_prediction": None,
            "usage": "Research only. Input species, breed, isolated vocalization and recording conditions are not automatically verified."}

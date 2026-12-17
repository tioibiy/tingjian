"""Regularized species/type heads over frozen recording representations.

The type task matches one explicit annotation, and does not infer intent or
absence of unannotated behavior. Scores are not calibrated probabilities.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .splitting import core_type, leakage_groups, TYPE_POLICY


def inference_source_hashes():
    """Freeze executable inference definitions as well as serialized weights."""
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("model.py", "features.py", "labels.py", "splitting.py", "inference.py")}


@dataclass
class ModelConfig:
    classifier: str = "linear"
    regularization: float = 1.0
    condition_on_species: bool = True
    min_train_count: int = 5
    min_train_groups: int = 2
    min_conditional_count: int = 5
    seed: int = 20261020


class ConstantClassifier:
    """Explicitly identifiable one-class fallback, never a recognition claim."""
    def __init__(self, label):
        self.classes_ = np.asarray([label])

    def predict_proba(self, x):
        return np.ones((len(x), 1), dtype=float)


def _fit_head(x, labels, config):
    if len(set(labels)) == 1:
        return ConstantClassifier(labels[0])
    if config.classifier == "linear":
        clf = LogisticRegression(C=config.regularization, class_weight="balanced",
                                 max_iter=2500, random_state=config.seed)
    elif config.classifier == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(128,), alpha=1.0 / config.regularization,
                            max_iter=350, batch_size=min(64, len(labels)), early_stopping=False,
                            random_state=config.seed)
    else:
        raise ValueError("Classifier must be linear or mlp")
    head = make_pipeline(StandardScaler(), clf)
    if config.classifier == "mlp":
        head.fit(x, labels, mlpclassifier__sample_weight=compute_sample_weight("balanced", labels))
    else:
        head.fit(x, labels)
    return head


def _support(labels, groups, min_count, min_groups):
    counts, group_sets = Counter(), defaultdict(set)
    for label, group in zip(labels, groups):
        if label is not None:
            counts[label] += 1
            group_sets[label].add(group)
    return {label: {"recordings": count, "independent_groups": len(group_sets[label]),
                    "supported": count >= min_count and len(group_sets[label]) >= min_groups}
            for label, count in sorted(counts.items())}


class BirdClassifier:
    def __init__(self, config=None):
        self.config = config if isinstance(config, ModelConfig) else ModelConfig(**(config or {}))
        if self.config.regularization <= 0 or self.config.min_train_count < 1 or self.config.min_train_groups < 1:
            raise ValueError("Invalid model regularization or support thresholds")
        self.species_head = self.type_head = None
        self.conditional_heads = {}
        self.species_classes = self.type_classes = []
        self.support = {}
        self.thresholds = {"species": 1.000001, "type": 1.000001}

    def fit(self, x, records):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or len(x) != len(records) or not np.isfinite(x).all():
            raise ValueError("Feature matrix and training records must match and be finite")
        groups = leakage_groups(records)
        species = [r["species"] for r in records]
        types = [core_type(r) for r in records]
        for task, labels in (("species", species), ("type", types)):
            support = _support(labels, groups, self.config.min_train_count, self.config.min_train_groups)
            self.support[task] = support
            allowed = {label for label, value in support.items() if value["supported"]}
            mask = np.asarray([label in allowed for label in labels])
            if mask.any():
                head = _fit_head(x[mask], [label for label, keep in zip(labels, mask) if keep], self.config)
                setattr(self, task + "_head", head)
                setattr(self, task + "_classes", head.classes_.tolist())
        if self.species_head is None and self.type_head is None:
            raise ValueError("No class meets training recording/group support thresholds")
        self.support["conditional"] = {}
        if self.config.condition_on_species and len(self.type_classes) >= 2:
            for species_label in self.species_classes:
                idx = [i for i, (sp, ty) in enumerate(zip(species, types)) if sp == species_label and ty in self.type_classes]
                support = _support([types[i] for i in idx], [groups[i] for i in idx],
                                   self.config.min_conditional_count, self.config.min_train_groups)
                self.support["conditional"][species_label] = support
                allowed = {label for label, value in support.items() if value["supported"]}
                selected = [i for i in idx if types[i] in allowed]
                if len(allowed) >= 2:
                    self.conditional_heads[species_label] = _fit_head(x[selected], [types[i] for i in selected], self.config)
        self.input_dimension = x.shape[1]
        self.training_policy = {"type_label_policy": TYPE_POLICY,
            "type_excluded_count": sum(t is None for t in types),
            "missing_label_policy": "Missing/mixed annotation not supervised as a negative class",
            "single_label_assumption": "Explicit annotation is the target category; annotation is not exhaustive",
            "species_input_to_type": "Predicted species only; never ground-truth test species",
            "score_interpretation": "Normalized classifier scores, not calibrated probabilities",
            "config": asdict(self.config)}
        return self

    def scores(self, x, *, conditioned=None, species_override=None):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.input_dimension or not np.isfinite(x).all():
            raise ValueError("Unexpected inference feature shape or non-finite values")
        species = self.species_head.predict_proba(x) if self.species_head else np.empty((len(x), 0))
        kinds = self.type_head.predict_proba(x) if self.type_head else np.empty((len(x), 0))
        use_conditional = self.config.condition_on_species if conditioned is None else conditioned
        if use_conditional and species.shape[1] and kinds.shape[1]:
            species_pred = (np.asarray(self.species_classes)[species.argmax(axis=1)]
                            if species_override is None else np.asarray(species_override))
            if species_pred.shape != (len(x),):
                raise ValueError("species_override must have one label per recording")
            type_index = {kind: i for i, kind in enumerate(self.type_classes)}
            for label, head in self.conditional_heads.items():
                rows = np.flatnonzero(species_pred == label)
                if not len(rows):
                    continue
                local = head.predict_proba(x[rows])
                mapped = np.zeros((len(rows), len(self.type_classes)))
                for j, kind in enumerate(head.classes_):
                    mapped[:, type_index[kind]] = local[:, j]
                kinds[rows] = .25 * kinds[rows] + .75 * mapped
        return {"species": species, "type": kinds}


def select_rejection_threshold(scores, truth, classes, *, target_accuracy=.85, min_accepted=5, minimum_score=.55):
    """Validation-only coverage selection; no guarantee for unseen/OOD audio."""
    scores = np.asarray(scores, dtype=float)
    if not 0 < target_accuracy <= 1 or min_accepted < 1 or not 0 <= minimum_score <= 1:
        raise ValueError("Invalid rejection target")
    if scores.shape != (len(truth), len(classes)):
        raise ValueError("Scores/truth/classes shape mismatch")
    if len(classes) < 2 or len(truth) == 0:
        return 1.000001, {"status": "not_calibratable", "reason": "fewer than 2 trained classes or no labeled validation rows"}
    confidence = scores.max(axis=1)
    prediction = np.asarray(classes)[scores.argmax(axis=1)]
    correct = prediction == np.asarray(truth)
    selected = None
    # Class scores are not calibrated probabilities. Validation accuracy here is
    # an empirical operating-point criterion, not a confidence interval guarantee.
    for threshold in sorted({minimum_score} | {float(x) for x in confidence if x >= minimum_score}):
        accepted = confidence >= threshold
        count = int(accepted.sum())
        accuracy = float(correct[accepted].mean()) if count else 0.0
        if count >= min_accepted and accuracy >= target_accuracy:
            selected = (float(threshold), count, accuracy)
            break
    if selected is None:
        return 1.000001, {"status": "reject_all", "validation_count": len(truth),
                          "reason": "No validation threshold met accuracy and sample-count requirements",
                          "target_accuracy": target_accuracy, "min_accepted": min_accepted}
    threshold, count, accuracy = selected
    return threshold, {"status": "selected", "validation_count": len(truth), "accepted_count": count,
                       "coverage": count / len(truth), "accepted_accuracy": accuracy,
                       "target_accuracy": target_accuracy, "min_accepted": min_accepted, "minimum_score": minimum_score,
                       "limitation": "Empirical validation operating point; not calibrated confidence or OOD validation"}

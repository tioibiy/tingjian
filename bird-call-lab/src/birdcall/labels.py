"""Conservative normalization of xeno-canto sound-type annotations.

These are recording-level annotations, not translations of bird language.
Unlisted sound types are UNKNOWN, never automatic negative labels.
"""
from __future__ import annotations

import re

CORE_TYPES = ("call", "song")
CANONICAL_TYPES = (
    "song", "call", "alarm call", "begging call", "distress call",
    "flight call", "nocturnal flight call", "social call", "courtship song",
    "dawn song", "female song", "flight song", "rivalry song", "subsong",
    "drumming", "duet", "imitation", "aberrant", "fight", "contact call",
    "aggressive call", "attack call", "ground alarm call", "air alarm call",
    "excitement call", "interaction call", "secondary song", "pecking",
    "bill snapping (series)", "call in hand", "whistle",
    "feather/air (with wingbeat)", "feather/air (with wingbeat) (display)",
)
# Only spelling/format aliases. Semantic categories are never inferred from remarks.
ALIASES = {"songs": "song", "calls": "call", "alarm-call": "alarm call",
           "flight-call": "flight call", "begging-call": "begging call", "sub song": "subsong"}


def normalize_types(raw_type: str | list[str] | None) -> tuple[list[str], list[str]]:
    """Return explicit canonical labels and untouched unmatched type fragments."""
    if raw_type is None:
        return [], []
    fragments = raw_type if isinstance(raw_type, list) else re.split(r"[,;]", raw_type)
    known, unknown = [], []
    for fragment in fragments:
        fragment = str(fragment).strip()
        key = " ".join(fragment.casefold().split())
        key = ALIASES.get(key, key)
        if key in CANONICAL_TYPES:
            if key not in known:
                known.append(key)
        elif fragment and key not in {"not specified", "unknown", "unspecified", "?"}:
            unknown.append(fragment)
    return known, unknown


def core_type_label(types: list[str]) -> str | None:
    """Exclusive song/call label; mixed and unspecified recordings are unsupervised."""
    present = set(types).intersection(CORE_TYPES)
    return next(iter(present)) if len(present) == 1 else None


def single_type_label(types: list[str]) -> str | None:
    """One explicit type for an annotation-matching baseline, otherwise unknown."""
    values = set(types)
    return next(iter(values)) if len(values) == 1 and values <= set(CANONICAL_TYPES) else None


def masked_type_targets(record: dict, vocabulary: list[str]) -> tuple[list[int], list[int]]:
    """Only explicit positives/negatives or human-verified complete labels are scored.

    XC type lists are not exhaustive. An absent specialized call is not a negative.
    Human annotation can set ``types_complete=true`` or provide ``negative_types``.
    """
    positive = set(record.get("types", []))
    negative = set(record.get("negative_types", []))
    if positive & negative:
        raise ValueError("A type cannot be both positive and negative")
    complete = record.get("types_complete") is True
    target = [int(label in positive) for label in vocabulary]
    mask = [int(complete or label in positive or label in negative) for label in vocabulary]
    return target, mask

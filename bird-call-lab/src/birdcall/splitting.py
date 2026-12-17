"""Recording-level splits joined transitively by recorder and audio identity.

The split is made before feature extraction. Chunks never become independent
examples. Label counts may guide the split, but audio and model scores may not.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import unicodedata

import numpy as np

from .labels import CANONICAL_TYPES

SPLIT_NAMES = ("train", "validation", "test")
TYPE_POLICY = "Exactly one explicit canonical recording type; mixed/missing types are not supervised"


def core_type(record):
    """An explicit single recording type; not verified absence of other behavior.

    Historical function name retained, but all canonical types are eligible,
    including alarm_call, flight_call and aggressive_call when data support them.
    """
    values = record.get("types", [])
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise ValueError("types must be a list of canonical strings")
    if record.get("unmapped_types"):
        return None
    labels = set(values)
    if not labels <= set(CANONICAL_TYPES):
        return None
    return next(iter(labels)) if len(labels) == 1 else None


def normalize_recorder(value):
    value = unicodedata.normalize("NFKC", str(value or ""))
    value = " ".join(value.casefold().split())
    return "" if value in {"", "unknown", "unknown recorder", "anonymous", "n/a", "none"} else value


def leakage_groups(records):
    """Use connected components: A shares recorder with B, B shares PCM with C."""
    ids = [str(r["id"]) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Manifest recording IDs must be unique")
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen = {}
    for i, record in enumerate(records):
        recorder = normalize_recorder(record.get("recorder"))
        keys = [("recording_identity", str(record["id"]))]
        if recorder:
            keys.append(("recorder", recorder))
        namespaces = {"parent_id": "recording_identity", "parent_sha256": "sha256", "parent_pcm_sha256": "pcm_sha256"}
        for field in ("source_group", "sha256", "pcm_sha256", "parent_id", "parent_sha256", "parent_pcm_sha256"):
            value = str(record.get(field) or "").strip()
            if value and value.casefold() not in {"unknown", "none", "n/a"}:
                keys.append((namespaces.get(field, field), value))
        for key in keys:
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    members = defaultdict(list)
    for i, record_id in enumerate(ids):
        members[find(i)].append(record_id)
    group_names = {root: "g-" + hashlib.sha256("\n".join(sorted(group)).encode()).hexdigest()[:20]
                   for root, group in members.items()}
    return [group_names[find(i)] for i in range(len(records))]


def _strata(record):
    species = str(record["species"])
    labels = ["species:" + species]
    kind = core_type(record)
    if kind:
        labels.extend(["type:" + kind, "pair:" + species + ":" + kind])
    return labels


def grouped_split(records, *, seed=20261020, fractions=(0.7, 0.15, 0.15), attempts=2048):
    """Choose a seeded group split using counts only; report infeasible coverage.

    A deterministic search minimizes missing training labels first, then missing
    held-out labels and size/stratum imbalance. It never splits a component to
    improve apparent coverage. All independent groups must be assigned once.
    """
    fractions = np.asarray(fractions, dtype=float)
    if fractions.shape != (3,) or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1):
        raise ValueError("Need three positive split fractions summing to one")
    if not records:
        raise ValueError("Cannot split an empty manifest")
    groups = leakage_groups(records)
    unique = sorted(set(groups))
    if len(unique) < 3:
        raise ValueError(f"Need at least 3 independent recorder/audio groups, found {len(unique)}")
    labels = sorted({label for record in records for label in _strata(record)})
    group_idx, label_idx = {g: i for i, g in enumerate(unique)}, {s: i for i, s in enumerate(labels)}
    counts = np.zeros((len(unique), len(labels)), dtype=float)
    sizes = np.zeros(len(unique), dtype=float)
    for record, group in zip(records, groups):
        gi = group_idx[group]
        sizes[gi] += 1
        for label in _strata(record):
            counts[gi, label_idx[label]] += 1
    totals = counts.sum(axis=0)
    support_groups = (counts > 0).sum(axis=0)
    rng, best = np.random.default_rng(seed), None
    for _ in range(max(1, attempts)):
        allocation = rng.choice(3, len(unique), p=fractions)
        if len(set(allocation.tolist())) < 3:
            continue
        actual = np.stack([counts[allocation == s].sum(axis=0) for s in range(3)])
        actual_sizes = np.array([sizes[allocation == s].sum() for s in range(3)])
        missing_train = float((actual[0] == 0).sum())
        missing_heldout = float(((actual[1:] == 0) & (support_groups[None, :] >= 3)).sum())
        size_error = np.square(actual_sizes / len(records) - fractions).sum()
        balance_error = np.square(actual / np.maximum(totals, 1)[None, :] - fractions[:, None]).mean()
        score = 1000 * missing_train + 10 * missing_heldout + 3 * size_error + balance_error
        if best is None or score < best[0]:
            best = (score, allocation.copy())
    if best is None:
        raise ValueError("No three-way group split found; increase attempts or supply more independent groups")
    assignment = {group: SPLIT_NAMES[int(best[1][i])] for i, group in enumerate(unique)}
    record_split = {str(r["id"]): assignment[g] for r, g in zip(records, groups)}
    audit = audit_split(records, record_split)
    audit.update(seed=int(seed), fractions=fractions.tolist(), search_attempts=int(attempts),
                 selection_uses="metadata label counts only; no audio/model performance",
                 strata_independent_groups={s: int(support_groups[i]) for i, s in enumerate(labels)},
                 split_objective=float(best[0]))
    return record_split, audit


def audit_split(records, assignment):
    expected = {str(r["id"]) for r in records}
    if set(assignment) != expected or set(assignment.values()) - set(SPLIT_NAMES):
        raise ValueError("Saved split must assign every manifest ID exactly once to train/validation/test")
    groups = leakage_groups(records)
    by_group = defaultdict(set)
    for record, group in zip(records, groups):
        by_group[group].add(assignment[str(record["id"])])
    if any(len(values) != 1 for values in by_group.values()):
        raise ValueError("Recorder/source/audio duplicate leakage across splits")
    all_species = sorted({r["species"] for r in records})
    all_types = sorted({core_type(r) for r in records if core_type(r)})
    result = {"policy": "recording-level union(recorder, source_group, sha256, pcm_sha256, parent identities)",
              "recordings": len(records), "independent_groups": len(by_group),
              "missing_recorder_count": sum(not normalize_recorder(r.get("recorder")) for r in records),
              "missing_content_hash_count": sum(not r.get("sha256") and not r.get("pcm_sha256") for r in records),
              "leakage_detected": False, "splits": {},
              "limitations": ["Recorder spelling aliases and near duplicates are not resolved automatically.",
                              "Shared site/time and BEATs pretraining overlap are not excluded."]}
    for name in SPLIT_NAMES:
        rows = [r for r in records if assignment[str(r["id"])] == name]
        if not rows:
            raise ValueError(f"Empty {name} split")
        species, types = Counter(r["species"] for r in rows), Counter(core_type(r) for r in rows if core_type(r))
        result["splits"][name] = {"recordings": len(rows), "groups": len({g for r, g in zip(records, groups)
                                    if assignment[str(r["id"])] == name}),
            "species_counts": dict(sorted(species.items())), "type_counts": dict(sorted(types.items())),
            "missing_species": sorted(set(all_species) - set(species)),
            "missing_types": sorted(set(all_types) - set(types)),
            "type_unlabeled_or_ambiguous": sum(core_type(r) is None for r in rows)}
    return result


def split_digest(assignment):
    return hashlib.sha256(json.dumps(assignment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

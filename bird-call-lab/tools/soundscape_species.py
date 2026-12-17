"""Fit paired species heads on cached BirdNET vectors, then freeze before scoring test.

The released encoder averages 1024-dimensional embeddings and appends window
standard deviations. The native dense classifier is linear, so its scores on
the first half give the exact average of the window logits up to float error.
All deployment transforms use ordinary sklearn objects understood by Predictor.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from birdcall.features import FeatureConfig, FeatureExtractor, file_sha256, object_sha256
from birdcall.model import inference_source_hashes
from birdcall.splitting import audit_split, core_type, split_digest
from birdcall.training import write_json, manifest_identity

PLAN = ROOT / "configs/soundscape_species_v1.json"
DATA = ROOT / "data/ceb_soundscape_v1"
OLD = ROOT / "runs/ceb_full_birdnet_v2"
DEFAULT_RUN = ROOT / "runs/ceb_soundscape_species_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_artifact(path, expected_sha):
    require(file_sha256(path) == expected_sha, f"Model hash mismatch: {path}")
    artifact = joblib.load(path)
    require(artifact["inference_source_hashes"] == inference_source_hashes(), "Inference source changed")
    require(artifact["schema"] == "birdcall-model-v1", "Unknown model format")
    return artifact


def validate_roles(rows, roles, original_roles):
    for r in rows:
        key = r["id"]
        require(r["split"] == roles[key], f"Role mismatch for {key}")
        if key.startswith("CEB-SC-"):
            require(r["types"] == [] and r["annotation_quality"] == "weak", "Weak type supervision")
            require(r["source_group"] == r["source_relative_path"].split("/")[0], "Project mismatch")
            require(r["species_labels"] == [r["species"]], "Ambiguous target")
        else:
            require(original_roles[key] == roles[key] and roles[key] != "test", "XC role changed")
    require({r["id"] for r in rows if not r["id"].startswith("CEB-SC-")} ==
            {k for k, v in original_roles.items() if v != "test"}, "XC population changed")
    return audit_split(rows, roles)


def get_data(plan, reference):
    # The first pass has already decoded and hashed all audio. Bind this pass
    # to that manifest, the immutable CSV preparation, and the fixed split.
    manifest = DATA / "combined_manifest.jsonl"
    require(file_sha256(manifest) == plan["combined_manifest_sha256"], "Combined input changed")
    raw = lines(manifest)
    fixed = read(DATA / "combined_split.json")
    original = read(OLD / "split.json")
    require(reference["split_sha256"] == split_digest(original["assignment"]), "Release split mismatch")
    audit = validate_roles(raw, fixed["assignment"], original["assignment"])
    counts = Counter(("sc" if r["id"].startswith("CEB-SC-") else "xc") + "_" + r["split"] for r in raw)
    require(dict(counts) == plan["expected_splits"], "Split sizes changed")
    return raw, fixed, audit


def vectors(rows, signature, *, check_files=True):
    features = []
    for r in rows:
        if check_files:
            require(file_sha256(ROOT / r["audio_path"]) == r["sha256"], f"Audio mismatch {r['id']}")
        key = object_sha256({"audio_sha256": r["sha256"], "extractor": signature})
        with np.load(ROOT / "data/feature_cache" / (key + ".npz"), allow_pickle=False) as item:
            v, audit = item["feature"], json.loads(str(item["audit"]))
        require(audit["audio_sha256"] == r["sha256"] and audit["extractor_signature"] == signature,
                "Feature source mismatch")
        require(v.shape == (2048,) and np.isfinite(v).all(), "Invalid feature")
        features.append(v)
    return np.asarray(features, dtype=np.float64)


def native_projection(extractor, classes, plan):
    labels_path = ROOT / "models/birdnet_v24/labels/en_us.txt"
    require(file_sha256(labels_path) == plan["labels_sha256"], "Species label map changed")
    labels = [s.split("_", 1)[0] for s in labels_path.read_text(encoding="utf-8-sig").splitlines()]
    require(len(labels) == 6522 and all(labels.count(c) == 1 for c in classes), "Ambiguous native class map")
    idx = [labels.index(c) for c in classes]
    engine = extractor.birdnet
    weights = engine.get_tensor(164)[idx].astype(float)
    bias = engine.get_tensor(142)[idx].astype(float)
    require(weights.shape == (len(classes), 1024), "Unexpected dense layer")
    rng = np.random.default_rng(plan["seed"])
    errors = []
    for scale in (0.0, .01, .20):
        z = extractor._birdnet_features(rng.normal(0, scale, 144000).astype("float32"))
        y = engine.get_tensor(546)[0, idx]
        errors.append(float(np.max(abs(weights @ z + bias - y))))
    require(max(errors) < 1e-4, "Native logit identity check failed")
    return weights, bias, {"native_indices": dict(zip(classes, idx)), "max_abs_error": max(errors)}


def compile_head(x, classes, fitted, dims, prior, weight):
    """Represent LR(normalize(x)) + weight * native(mean(x)) as one affine head."""
    transform = ColumnTransformer([
        ("unit", Normalizer(), slice(0, dims)),
        ("mean", "passthrough", slice(0, prior[0].shape[1]))
    ]).fit(x[:1])
    if fitted is None:
        out = LogisticRegression()
        out.classes_ = np.asarray(classes)
        out.coef_ = np.zeros((len(classes), dims))
        out.intercept_ = np.zeros(len(classes))
        out.n_iter_ = np.array([0])
    else:
        out = copy.deepcopy(fitted)
        require(list(out.classes_) == list(classes), "Classifier order changed")
    out.coef_ = np.hstack([out.coef_, weight * prior[0]])
    out.intercept_ += weight * prior[1]
    out.n_features_in_ = out.coef_.shape[1]
    return make_pipeline(transform, out)


def metrics(truth, pred, conf=None, threshold=None):
    truth, pred = np.asarray(truth), np.asarray(pred)
    require(len(truth) and truth.shape == pred.shape, "Invalid evaluation rows")
    correct = truth == pred
    result = {"n": len(truth), "correct": int(correct.sum()), "accuracy": float(correct.mean()),
              "species_present": len(set(truth)), "macro_f1": float(f1_score(
                  truth, pred, labels=sorted(set(truth)), average="macro", zero_division=0))}
    if threshold is not None:
        keep = np.asarray(conf) >= threshold
        result.update(threshold=float(threshold), accepted=int(keep.sum()),
                      accepted_correct=int(correct[keep].sum()), coverage=float(keep.mean()),
                      accepted_accuracy=float(correct[keep].mean()) if keep.any() else None)
    return result


def domain_threshold(scores, truth, classes, domains, policy):
    confidence = scores.max(axis=1)
    correct = np.asarray(classes)[scores.argmax(axis=1)] == np.asarray(truth)
    masks = [domains == domain for domain in sorted(set(domains))]
    # Use midpoints to avoid flips from batch vs single-vector arithmetic.
    floor = policy["minimum_score"]
    values = np.unique(confidence[confidence >= floor])
    candidates = [floor] + ((values[:-1] + values[1:]) / 2).tolist()
    for t in candidates:
        selections = [mask & (confidence >= t) for mask in masks]
        if all(s.sum() >= policy["min_accepted"] and correct[s].mean() >= policy["target_accuracy"]
               for s in selections):
            return float(t)
    return 1.000001


def summarize(rows, truth, predictions, confidence, threshold):
    groups = np.array([r.get("source_relative_path", "XC").split("/")[0] for r in rows])
    masks = {"all": np.ones(len(groups), dtype=bool), "xc": groups == "XC", "sc": groups != "XC"}
    masks.update({g: groups == g for g in sorted(set(groups) - {"XC"})})
    return {str(name): metrics(truth[mask], predictions[mask], confidence[mask], threshold)
            for name, mask in masks.items() if mask.any()}


def compare(rows, x, base, new, dest):
    truth = np.array([r["species"] for r in rows])
    result, predictions = {}, []
    details = {}
    for name, model in [("release", base), ("selected", new)]:
        scores = model.scores(x)
        s = scores["species"]
        pred = np.asarray(model.species_classes)[s.argmax(axis=1)]
        threshold = model.thresholds["species"]
        conf = s.max(axis=1)
        result[name] = summarize(rows, truth, pred, conf, threshold)
        details[name] = (pred, conf, threshold, scores["type"])
    require(np.array_equal(details["release"][3], details["selected"][3]), "Type head output changed")
    require(base.thresholds["type"] == new.thresholds["type"], "Type threshold changed")
    for i, r in enumerate(rows):
        p = {"id": r["id"], "parent": r["parent_id"], "species": r["species"],
             "project": r.get("source_relative_path", "XC").split("/")[0]}
        for name, (pred, conf, threshold, _) in details.items():
            p[name] = {"label": str(pred[i]), "score": float(conf[i]), "accepted": bool(conf[i] >= threshold)}
        predictions.append(p)
    result["transitions"] = {}
    for key in result["release"]:
        mask = np.array([key == "all" or p["project"] == key or
                         (key == "xc" and p["project"] == "XC") or
                         (key == "sc" and p["project"] != "XC") for p in predictions])
        old = details["release"][0][mask] == truth[mask]
        updated = details["selected"][0][mask] == truth[mask]
        result["transitions"][key] = {"fixed": int((~old & updated).sum()), "lost": int((old & ~updated).sum()),
                                       "parents": len({p["parent"] for p, m in zip(predictions, mask) if m})}
    labeled = [i for i, r in enumerate(rows) if core_type(r)]
    if labeled:
        type_pred = np.asarray(new.type_classes)[details["selected"][3][labeled].argmax(axis=1)]
        type_truth = [core_type(rows[i]) for i in labeled]
        result["type_identical"] = metrics(type_truth, type_pred)
        for name in details:
            result[name]["xc"]["joint_correct"] = int(((details[name][0][labeled] == truth[labeled])
                                                       & (type_pred == type_truth)).sum())
    dest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8")
    result["predictions_sha256"] = file_sha256(dest)
    return result


def rank_candidate(item, release, tolerance):
    if item["xc"]["macro_f1"] < release["xc"]["macro_f1"] - tolerance:
        return -1.
    return (item["xc"]["macro_f1"] + item["sc"]["macro_f1"]) / 2


def fit(output, first_pass):
    plan = read(PLAN)
    base = verified_artifact(OLD / "model.joblib", plan["release_sha256"])
    rows, fixed, audit = get_data(plan, base)
    verified = lines(first_pass / "effective_manifest.jsonl")
    require(manifest_identity(verified) == fixed["dataset_identity"], "Audio identities differ from fixed split")
    require(read(first_pass / "split.json")["assignment"] == fixed["assignment"], "First pass split mismatch")
    if output.exists():
        raise FileExistsError("Use a new candidate directory")
    output.mkdir(parents=True)
    write_json(output / "plan.json", plan)
    extractor = FeatureExtractor(FeatureConfig(kind="birdnet"))
    require(extractor.signature == base["feature_signature"], "BirdNET configuration changed")
    old = base["model"]
    require(not old.config.condition_on_species, "Expected a global type head")
    classes = old.species_classes
    w, b, projection = native_projection(extractor, classes, plan)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    x, v = vectors(train, extractor.signature), vectors(val, extractor.signature)
    y, truth = np.array([r["species"] for r in train]), np.array([r["species"] for r in val])
    train_xc = np.array([r["annotation_quality"] == "strong" for r in train])
    domains = np.array(["xc" if r["annotation_quality"] == "strong" else "sc" for r in val])
    require(sorted(set(y[train_xc])) == sorted(set(y)) == list(classes), "Supported species changed")
    prior = v[:, :1024] @ w.T + b
    candidates = []
    best = None

    def add(spec, scores, head=None):
        nonlocal best
        pred = np.array(classes)[scores.argmax(axis=1)]
        stats = {name: metrics(truth[domains == name], pred[domains == name]) for name in ("xc", "sc")}
        item = {"config": spec, **stats}
        item["objective"] = rank_candidate(item, candidates[0] if candidates else item, plan["xc_f1_tolerance"])
        candidates.append(item)
        if best is None or item["objective"] > best[0] + 1e-12:
            best = (item["objective"], len(candidates) - 1, head, scores)
        print(spec, "XC/SC macro-F1", round(stats["xc"]["macro_f1"], 4), round(stats["sc"]["macro_f1"], 4),
              flush=True)

    add({"source": "release"}, old.species_head.predict_proba(v), old.species_head)
    add({"source": "native"}, softmax(prior, axis=1), compile_head(x, classes, None, 1024, (w, b), 1.))
    for dims in plan["dimensions"]:
        unit_train, unit_val = normalize(x[:, :dims]), normalize(v[:, :dims])
        for c in plan["regularizations"]:
            for source in plan["training_sources"]:
                mask = train_xc if source == "xc" else np.ones(len(y), dtype=bool)
                lr = LogisticRegression(C=c, class_weight="balanced", random_state=plan["seed"], max_iter=1000,
                                        tol=1e-5).fit(unit_train[mask], y[mask])
                require(lr.n_iter_.max() < lr.max_iter, "Head did not converge")
                logits = lr.decision_function(unit_val)
                for weight in plan["native_logit_weights"]:
                    spec = {"source": source, "dims": dims, "C": c, "native_weight": weight}
                    add(spec, softmax(logits + weight * prior, axis=1),
                        compile_head(x, classes, lr, dims, (w, b), weight))
    _, idx, head, scores = best
    spec = candidates[idx]["config"]
    require(np.allclose(head.predict_proba(v), scores, atol=1e-10, rtol=1e-10), "Fused head mismatch")
    threshold = domain_threshold(scores, truth, classes, domains, plan["threshold"])
    model = copy.copy(old)
    model.thresholds = dict(old.thresholds, species=threshold)
    model.species_head = head
    model.conditional_heads = {}
    model.support = copy.deepcopy(old.support)
    model.support["conditional"] = {}
    if spec["source"] == "combined":
        from birdcall.splitting import leakage_groups
        groups = leakage_groups(train)
        for label in classes:
            hits = [i for i, s in enumerate(y) if s == label]
            model.support["species"][label].update(recordings=len(hits), independent_groups=len({groups[i] for i in hits}))
    model.training_policy = {"species": spec, "type": plan["type_policy"], "type_excluded_count": int((~train_xc).sum()),
                             "validation": plan["selection"]}
    artifact = dict(base, model=model, dataset_identity=fixed["dataset_identity"],
                    split_sha256=split_digest(fixed["assignment"]), selected_candidate_index=idx,
                    training_policy=model.training_policy)
    path = output / "model.joblib"
    joblib.dump(artifact, path, compress=3)
    reloaded = verified_artifact(path, file_sha256(path))["model"]
    val_eval = compare(val, v, old, reloaded, output / "validation_predictions.jsonl")
    report = {"selected": candidates[idx], "selected_index": idx, "candidates": candidates, "validation": val_eval,
              "model_sha256": file_sha256(path), "plan_sha256": file_sha256(PLAN), "projection": projection,
              "training_source_sha256": file_sha256(__file__), "split_sha256": artifact["split_sha256"],
              "dataset_identity": artifact["dataset_identity"], "audit": audit, "test_used_for_selection": False}
    write_json(output / "selection.json", report)
    print("Frozen", report["selected"], "threshold", threshold, flush=True)


def confirm(output):
    """Score the two frozen models once, keeping historical regression separate."""
    report = read(output / "selection.json")
    plan = read(PLAN)
    require(file_sha256(PLAN) == report["plan_sha256"] and read(output / "plan.json") == plan, "Plan changed")
    require(file_sha256(__file__) == report["training_source_sha256"], "Experiment source changed")
    reference = verified_artifact(OLD / "model.joblib", plan["release_sha256"])
    selected = verified_artifact(output / "model.joblib", report["model_sha256"])
    rows, fixed, _ = get_data(plan, reference)
    require(selected["split_sha256"] == report["split_sha256"] == split_digest(fixed["assignment"]), "Split changed")
    require(selected["dataset_identity"] == fixed["dataset_identity"], "Data changed")
    require(selected["feature_signature"] == reference["feature_signature"], "Feature signature changed")
    test = [r for r in rows if r["split"] == "test"]
    require({r["source_group"] for r in test} == {"TR011", "TR016"}, "Unexpected test projects")
    previous = read(OLD / "report.json")
    original = ROOT / "data/ceb_manifest.jsonl"
    require(file_sha256(original) == previous["data"]["source_manifest_sha256"], "Historical corpus changed")
    assignment = read(OLD / "split.json")["assignment"]
    history = [r for r in lines(original) if assignment[r["id"]] == "test"]
    audit_split(rows + history, dict(fixed["assignment"], **{r["id"]: "test" for r in history}))
    result = {"selection_sha256": file_sha256(output / "selection.json")}
    x_test, x_history = (vectors(part, reference["feature_signature"]) for part in (test, history))
    require(not (output / "confirmation.json").exists(), "Confirmation already complete")
    with (output / "confirmation.lock").open("x", encoding="utf-8") as lock:
        lock.write(result["selection_sha256"])
    for key, subset, x in [("soundscape", test, x_test), ("historical_xc", history, x_history)]:
        result[key] = compare(subset, x, reference["model"], selected["model"], output / (key + "_predictions.jsonl"))
    write_json(output / "confirmation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "confirm"])
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--first-pass", type=Path, default=ROOT / "runs/ceb_soundscape_birdnet_v1")
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.output, args.first_pass)
    else:
        confirm(args.output)

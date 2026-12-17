"""Independently audit V3 selection, prediction statistics and paired analyses.

Never imports production metric/task/selection helpers. Authoritative labels
and groups are reconstructed from the original manifests and V1 split files.
AST-extracted pure production functions are used only in explicit code-review
test cases, alongside independently calculated expectations. No model fitting
or audio inference is performed. Only this audit report is written.
"""
from __future__ import annotations

import argparse
import os
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/affect_augmentation_v3"
ANALYSIS = ROOT / "reports/affect_augmentation_v3"
OUTPUT = ROOT / "reports/affect_augmentation_v3_data_check.json"
FEATURES = ("egemaps88", "panns_mean", "beats_mean")
REGIMES = ("clean", "gain", "noise", "silence", "combined")
BOUNDARIES = ("center_uniform", "right_coverage", "center_coverage")
STRESS = ("gain_low", "gain_high", "noise20", "noise30", "silence", "composite")
CONDITIONS = ("clean",) + STRESS
MODELS = tuple(f"{f}__{r}" for f in FEATURES for r in REGIMES) + tuple(f"{f}__{b}" for f in FEATURES[1:] for b in BOUNDARIES)
PIPELINES = ("selected_primary", "clean_selected")
METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "log_loss", "brier_score", "ece")
STABILITY = ("prediction_flip_rate", "mean_total_variation", "correct_to_wrong_rate", "wrong_to_correct_rate", "mean_absolute_confidence_change")
STRATA = ((0., .175), (.175, .32), (.32, .64), (.64, None))
BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED = 2000, 20261023
TOLERANCE = 2e-12


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact(path):
    path = Path(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path), "bytes": path.stat().st_size}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inside(root, name):
    path = (Path(root) / name).resolve()
    data = ROOT / "data"
    if (Path(root) == ROOT and Path(name).is_relative_to("data") and hasattr(data, "is_junction") and data.is_junction()
            and os.environ.get("TINGJIAN_DATABASE")
            and data.resolve() == Path(os.environ["TINGJIAN_DATABASE"]).expanduser().absolute() / "AnimalVoiceLab/data"):
        require(path.is_relative_to(data.resolve()), "Artifact path leaves declared data root")
        return path
    require(path.is_relative_to(Path(root).resolve()), "Artifact path leaves declared root")
    return path


def close(actual, expected, description):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), description + ": shape or nonfinite mismatch")
    maximum = float(np.max(np.abs(a-b))) if a.size else 0.
    require(maximum <= TOLERANCE, f"{description}: maximum difference {maximum} > {TOLERANCE}")
    return maximum


def normalized_weights(groups, owner_equal):
    counts = Counter(groups)
    raw = np.array([1. / counts[g] if owner_equal else 1. for g in groups], dtype=float)
    return raw / raw.sum()


def validate_scores(y, p):
    p = np.asarray(p, dtype=float)
    require(p.shape == (len(y), 3), "Probability matrix shape mismatch")
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), "Invalid probability")
    require(np.max(np.abs(p.sum(1)-1.)) <= 1e-12, "Probability rows not normalized")
    return p


def statistics(y, p, weights):
    """Explicit weighted 3x3 confusion arithmetic, independent of production."""
    y, p, weights = np.asarray(y, dtype=int), validate_scores(y, p), np.asarray(weights, dtype=float)
    require(len(y) > 0 and weights.shape == y.shape and (weights >= 0).all() and weights.sum() > 0, "Invalid metric population")
    weights = weights / weights.sum()
    predicted = np.argmax(p, axis=1)
    table = np.array([[weights[(y == truth) & (predicted == guess)].sum() for guess in range(3)] for truth in range(3)])
    f1, recalls = [], []
    for c in range(3):
        tp, true, guessed = table[c,c], table[c,:].sum(), table[:,c].sum()
        f1.append(2*tp/(true+guessed) if true+guessed else 0.)
        recalls.append(tp/true if true else 0.)
    confidence = p.max(axis=1)
    correct = (y == predicted).astype(float)
    ece = 0.
    for index in range(10):
        mask = np.minimum(np.floor(confidence*10).astype(int), 9) == index
        ece += abs(float(weights[mask] @ (correct[mask]-confidence[mask])))
    values = {"macro_f1": float(sum(f1)/3), "balanced_accuracy": float(sum(recalls)/3),
        "accuracy": float(weights @ correct),
        "log_loss": float(weights @ -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.))),
        "brier_score": float(weights @ ((p-np.eye(3)[y])**2).sum(axis=1)), "ece": ece,
        "confusion_probability_mass": table.tolist(), "raw_correct": int(correct.sum()),
        "raw_count": len(y), "absent_true_class_indices": [c for c in range(3) if not (y == c).any()]}
    return values


def transitions(y, p, q, weights):
    before, after = p.argmax(axis=1), q.argmax(axis=1)
    flips = before != after
    cw = (before == y) & (after != y)
    wc = (before != y) & (after == y)
    ww = (before != y) & (after != y) & flips
    require(np.array_equal(flips, cw | wc | ww), "Transition decomposition failed")
    columns = np.array([flips, .5*np.abs(p-q).sum(axis=1), cw, wc, np.abs(q.max(axis=1)-p.max(axis=1))],dtype=float).T
    values = {name: float(weights @ columns[:,i]) for i,name in enumerate(STABILITY)}
    values["clip_counts"] = {"flipped": int(flips.sum()), "correct_to_wrong": int(cw.sum()),
        "wrong_to_correct": int(wc.sum()), "wrong_to_different_wrong": int(ww.sum())}
    return values, columns


def draw_weights(groups, owner_equal, repetitions=BOOTSTRAP_REPETITIONS, seed=BOOTSTRAP_SEED):
    """Resample group names, then assign draw mass to their member recordings."""
    unique = sorted(set(groups))
    positions = {g: np.flatnonzero(np.asarray(groups) == g) for g in unique}
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(unique), size=(repetitions, len(unique)), replace=True)
    weights = np.zeros((repetitions, len(groups)))
    for group_index, group in enumerate(unique):
        copies = (draws == group_index).sum(axis=1)
        indices = positions[group]
        weights[:,indices] = copies[:,None] / (len(indices) if owner_equal else 1)
    weights /= weights.sum(axis=1)[:,None]
    return weights


def bootstrap_statistics(y, p, weights):
    """Use recording-level draw weights, without production group aggregates."""
    guess = p.argmax(axis=1)
    table = np.stack([weights @ ((y == truth) & (guess == prediction)).astype(float)
        for truth in range(3) for prediction in range(3)],axis=1).reshape(len(weights),3,3)
    true, guessed = table.sum(axis=2), table.sum(axis=1)
    tp = np.diagonal(table,axis1=1,axis2=2)
    f1 = np.divide(2*tp,true+guessed,out=np.zeros_like(tp),where=true+guessed>0).sum(axis=1)/3
    recall = np.divide(tp,true,out=np.zeros_like(tp),where=true>0).sum(axis=1)/3
    accuracy = weights @ (guess == y).astype(float)
    loss = weights @ -np.log(np.clip(p[np.arange(len(y)),y],1e-15,1.))
    brier = weights @ ((p-np.eye(3)[y])**2).sum(axis=1)
    confidence = p.max(axis=1)
    bin_id = np.minimum(np.floor(confidence*10).astype(int),9)
    ece = sum(np.abs(weights @ ((bin_id == k)*((guess == y)-confidence))) for k in range(10))
    return np.column_stack([f1,recall,accuracy,loss,brier,ece])


def expected_pairs():
    return [(f"{f}__{r}",f"{f}__clean") for f in FEATURES for r in REGIMES[1:]] + [pair
        for f in FEATURES[1:] for pair in
        ([(f"{f}__{b}",f"{f}__clean") for b in BOUNDARIES] +
         [(f"{f}__center_coverage",f"{f}__{b}") for b in ("right_coverage","center_uniform")])]


def duration_masks(durations):
    return [(durations >= lower) & ((durations < upper) if upper is not None else True) for lower,upper in STRATA]


def extract_functions(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
    require({n.name for n in nodes} == set(names), "Reviewed pure function missing")
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),namespace)
    return namespace


def review_code():
    path = ROOT / "tools/analyze_affect_augmentation_v3.py"
    contract = load(ROOT / "configs/affect_augmentation_analysis_v3.json")
    require(contract["bootstrap"]["seed"] == BOOTSTRAP_SEED and contract["bootstrap"]["repetitions"] == BOOTSTRAP_REPETITIONS, "Bootstrap contract changed")
    require(contract["short_duration_strata_seconds"] == [list(x) for x in STRATA], "Duration contract changed")
    namespace = {"np":np,"v3":SimpleNamespace(FEATURES=FEATURES,BOUNDARIES=BOUNDARIES),"STABILITY_NAMES":STABILITY}
    functions = extract_functions(path, ["resampling","stability","declared_pairs","difference"], namespace)
    pairs = functions["declared_pairs"]()
    require(pairs == expected_pairs()+[("selected_primary","clean_selected")], "Fixed pair membership/order/direction differs")
    require(len(set(MODELS)) == 21 and len(set(pairs[:-1])) == 22, "Model/pair count differs")
    tests = ["21 actual groups + 2 derived pipelines = 23 views", "22 unique fixed treatment-minus-reference pairs + 1 pipeline comparison"]
    y = np.array([0,1,2,0,1,2,2])
    p = np.array([[.8,.1,.1],[.1,.7,.2],[.1,.2,.7],[.1,.3,.6],[.2,.7,.1],[.5,.3,.2],[.2,.6,.2]])
    q = np.array([[.1,.8,.1],[.1,.6,.3],[.5,.3,.2],[.6,.2,.2],[.2,.1,.7],[.2,.7,.1],[.3,.2,.5]])
    for owner,groups in [(True,["a","a","b","c","c","c","c"]),(False,[str(i) for i in range(len(y))]),(False,["a","a","b","c","c","c","c"])]:
        w = normalized_weights(groups, owner)
        independent = draw_weights(groups,owner)
        actual,draws = functions["stability"](y,p,q,w,functions["resampling"](groups,owner),owner)
        expected,columns = transitions(y,p,q,w)
        close([actual[n] for n in STABILITY],[expected[n] for n in STABILITY],"Pure stability point")
        close(draws,independent @ columns,"Pure paired stability draws")
        require(actual["clip_counts"] == expected["clip_counts"],"Pure transition counts differ")
        for name in STABILITY:
            close(actual["intervals"][name],np.quantile((independent @ columns)[:,STABILITY.index(name)],[.025,.975]),"Pure stability interval")
    tests.append("Unequal-size owner groups, individual clips and unequal-size clip-weighted groups match independent 2000-draw arithmetic")
    # Exercise the production classification bootstrap only as the system under test.
    funcs = extract_functions(ROOT/"src/animal_voice/affect_benchmark_v2.py",
        ["_bootstrap_observations","_metrics_from_observation_sums","paired_bootstrap"],{"np":np,"SCALAR_METRICS":METRICS})
    for owner,groups in [(True,["a","a","b","c","c","c","c"]),(False,[str(i) for i in range(len(y))])]:
        report,draws = funcs["paired_bootstrap"](y,{"one":p,"two":q},groups,repetitions=BOOTSTRAP_REPETITIONS,seed=BOOTSTRAP_SEED,owner_equal=owner)
        weights = draw_weights(groups,owner)
        for name,scores in [("one",p),("two",q)]:
            close(draws[name],bootstrap_statistics(y,scores,weights),"Pure 3-class bootstrap")
        close(draws["one"]-draws["two"],bootstrap_statistics(y,p,weights)-bootstrap_statistics(y,q,weights),"Pure paired classification difference")
    tests.append("Classification bootstrap and paired differences match independent recording-weight computation")
    single = statistics(np.array([0,0]),np.array([[1.,0,0],[1.,0,0]]),np.array([.5,.5]))
    close(single["macro_f1"],1/3,"Missing classes retained in macro F1")
    edges = np.array([0.,np.nextafter(.175,0.),.175,np.nextafter(.32,0.),.32,np.nextafter(.64,0.),.64,5.])
    masks = duration_masks(edges)
    require([np.flatnonzero(x).tolist() for x in masks] == [[0,1],[2,3],[4,5],[6,7]], "Duration boundary assignment incorrect")
    require(np.array_equal(sum(masks),np.ones(len(edges),dtype=int)),"Duration strata do not partition recordings")
    tests.extend(["Absent true classes remain zero terms in fixed-three-class macro F1", "0.175/0.32/0.64 boundaries are left-inclusive and each original duration occurs once"])
    return {"status":"passed","tests":tests,"controlled_pairs":[list(x) for x in pairs[:-1]],
        "primary_comparison":list(pairs[-1]),"actual_models":list(MODELS),"views":23,
        "manual_code_findings":["clean_selected ranks only the three clean models by clean validation/inner-OOF F1, log loss, original relative order",
            "selected_primary uses the frozen per-fold selection for every condition; no stress-specific reselection",
            "classification and stability draw the same ordered original groups with the same RNG seed",
            "strata use authoritative original durations; within-stratum owner mass is equal among represented owners",
            "empty strata remain explicit and classes are never removed from macro F1"],
        "integrity_hardening_in_this_auditor":"All selection files are checked against selection_freeze hashes before clean-selected ranks are recomputed",
        "scope":"Code review and controlled arithmetic cases only; actual predictions audited separately when complete"}


def authoritative_tasks():
    cat_protocol_path = ROOT/"runs/catmeows_context_v1/protocol.json"
    cat_manifest_path = ROOT/"data/catmeows_research/manifest.jsonl"
    cp = load(cat_protocol_path)
    require(sha(cat_manifest_path) == cp["source_manifest_sha256"],"Original cat manifest changed")
    cats = {r["filename"]:r for r in jsonl(cat_manifest_path)}
    included = cp["included_filenames"]
    require(len(included) == len(set(included)) == 439,"Cat evaluation source denominator differs")
    cat_rows = {name:{"label":cats[name]["context_code"],"group":cats[name]["owner_component"],"duration":cats[name]["duration_seconds"]} for name in included}
    tasks = [{"task":"cat_context","dataset":"cat","class_order":["B","F","I"],"rows":cat_rows,"evaluation_ids":included,"folds":cp["outer_folds"]}]
    dc_path = ROOT/"configs/dog_emotion_training_v1.json"
    dm_path = ROOT/"data/emotionalcanines_research/clean_manifest.jsonl"
    dc = load(dc_path)
    require(sha(dm_path) == dc["clean_manifest_sha256"],"Original dog manifest changed")
    dogs = sorted(jsonl(dm_path),key=lambda r:r["audio_id"])
    require(len(dogs) == len({r["audio_id"] for r in dogs}) == 1390,"Canine clean source denominator differs")
    for breed in ("husky","shiba"):
        breed_rows = [r for r in dogs if r["breed"] == breed]
        for attribute in ("arousal","valence"):
            rows = {r["audio_id"]:{"label":r[attribute],"group":r["audio_id"],"duration":r["duration_seconds"]} for r in breed_rows}
            fold = {"outer_fold":"official",**{key:[r["audio_id"] for r in breed_rows if r["split"] == split]
                for key,split in [("train_filenames","train"),("validation_filenames","validation"),("test_filenames","test")]}}
            require(len(fold["test_filenames"]) == 98,"Expected 98 held-out dog recordings per task")
            tasks.append({"task":f"dog_{breed}_{attribute}","dataset":"dog","class_order":dc["labels"][attribute],
                "rows":rows,"evaluation_ids":fold["test_filenames"],"folds":[fold]})
    for task in tasks:
        membership = {}
        for fold in task["folds"]:
            for source in fold["test_filenames"]:
                require(source not in membership,"A recording is held out in multiple folds")
                membership[source] = str(fold["outer_fold"])
        require(set(membership) == set(task["evaluation_ids"]),"Outer-fold test coverage differs")
        task["fold_for_source"] = membership
    return tasks,[artifact(p) for p in (cat_protocol_path,cat_manifest_path,dc_path,dm_path)]


def check_selections(tasks, protocol, freeze):
    require(freeze["protocol_sha256"] == sha(RUN/"protocol.json"),"Selection freeze belongs to another protocol")
    require(freeze["all_model_groups"] == 21 and freeze["all_task_fold_models"] == 189,"Selection freeze decision count differs")
    require(freeze["test_evaluated_by_v3_before_this_freeze"] is False and freeze["stress_used_for_selection"] is False,"Selection provenance reports test/stress use")
    require([r["model_id"] for r in protocol["model_specs"]] == list(MODELS),"Frozen model order differs")
    require(protocol["source_fingerprints"]["configs/affect_augmentation_analysis_v3.json"] == sha(ROOT/"configs/affect_augmentation_analysis_v3.json"),"Analysis contract differs from training freeze")
    for relative,expected in protocol["source_fingerprints"].items():
        require(sha(inside(ROOT,relative)) == expected,"A source artifact differs from the training protocol: "+relative)
    public_tasks = {t["task"]:t for t in protocol["tasks"]}
    require(set(public_tasks) == {t["task"] for t in tasks},"Frozen task inventory differs")
    for task in tasks:
        frozen_task = public_tasks[task["task"]]
        require(frozen_task["folds"] == task["folds"] and frozen_task["class_order"] == task["class_order"],"Frozen task source splits/classes differ")
    frozen_records = {(r["task"],str(r["fold"]),r["model_id"]):r for r in freeze["records"]}
    require(len(frozen_records) == len(freeze["records"]) == 189,"Duplicate/missing freeze records")
    selections, model_records, evidence, metric_errors = {}, {}, [], []
    for task in tasks:
        name = task["task"]
        selections[name] = {p:{} for p in PIPELINES}
        for fold in task["folds"]:
            fid = str(fold["outer_fold"])
            choices = []
            for order, model in enumerate(MODELS):
                key = (name,fid,model)
                require(key in frozen_records,"Expected selection absent from freeze")
                frozen = frozen_records[key]
                directory = RUN/"tasks"/name/"models"/model/("fold_"+fid)
                path = directory/"trained_selection.json"
                require(inside(RUN,frozen["trained_selection"]) == path.resolve(),"Frozen selection path mismatch")
                require(sha(path) == frozen["trained_selection_sha256"],"Selection file changed after freeze: "+str(path))
                complete_path = directory/"completed.json"
                require(sha(complete_path) == frozen["completed_sha256"],"Completed record changed after freeze")
                complete = load(complete_path)
                # Hash every frozen training artifact. This is read-only and CPU-only.
                for relative,expected in complete["artifact_hashes"].items():
                    require(sha(inside(directory,relative)) == expected,"Frozen training artifact changed: "+relative)
                record = load(path)
                require(record["protocol_sha256"] == freeze["protocol_sha256"] and record["class_order"] == task["class_order"],"Selection protocol/class order mismatch")
                require(record["test_logits_computed"] is False,"Selection record reports held-out logits")
                require(record["train_ids"] == fold["train_filenames"] and record["test_ids"] == fold["test_filenames"],"Selection source split changed")
                selection_ids = fold["train_filenames"] if task["dataset"] == "cat" else fold["validation_filenames"]
                require(record["selection_ids"] == selection_ids,"Selection data are not authoritative clean selection sources")
                require(not set(selection_ids) & set(fold["test_filenames"]),"Selection/test overlap")
                scope = "clean_inner_oof_of_outer_training" if task["dataset"] == "cat" else "clean_official_validation_only"
                require(record["selection_scope"] == scope,"Unexpected selection scope")
                with np.load(directory/"selection_predictions.npz",allow_pickle=False) as z:
                    ids,labels,scores = z["source_ids"].tolist(),z["labels"].copy(),z["probabilities"].copy()
                require(ids == selection_ids,"Selection probability source order differs")
                expected_y = np.array([task["class_order"].index(task["rows"][s]["label"]) for s in ids])
                require(np.array_equal(labels,expected_y),"Selection probability labels differ from source manifest")
                weights = normalized_weights([task["rows"][s]["group"] for s in ids],task["dataset"] == "cat")
                metric = statistics(labels,scores,weights)
                metric_errors.append(close([metric[k] for k in METRICS],[record["primary_selection_metrics"][k] for k in METRICS],"Independent selection metrics"))
                # Rank the recorded selection values after independent equality checks.
                # Rounding at a 1e-12 tie boundary is part of the frozen contract.
                declared = record["primary_selection_metrics"]
                rank = (-round(declared["macro_f1"],12),round(declared["log_loss"],12),order)
                choices.append((rank,model))
                require(len(record["model_records"]) == 1,"Unexpected model/seed count")
                descriptor = record["model_records"][0]
                require(sha(inside(RUN,descriptor["metadata_path"])) == descriptor["metadata_sha256"],"Model metadata hash differs")
                model_records[key] = descriptor
                evidence.append({"task":name,"fold":fid,"model_id":model,"trained_selection_sha256":sha(path),
                    "selection_predictions_sha256":sha(directory/"selection_predictions.npz"),"selection_sources":len(ids),
                    "independent_macro_f1":metric["macro_f1"],"independent_log_loss":metric["log_loss"]})
            primary = min(choices)[1]
            clean = min(item for item in choices if item[1] in [f+"__clean" for f in FEATURES])[1]
            require(freeze["selected_primary"][name][fid]["model_id"] == primary,"Frozen primary choice differs from clean validation rank")
            selections[name]["selected_primary"][fid] = primary
            selections[name]["clean_selected"][fid] = clean
    require(len(evidence) == 189,"Independent selection audit incomplete")
    return selections,model_records,{"records":evidence,"decision_count":189,"all_selection_and_completed_artifact_hashes_verified":True,
        "max_selection_metric_abs_error":max(metric_errors),"chosen_models":selections}


def collect_predictions(task, descriptors, protocol_hash, freeze_hash):
    ids = task["evaluation_ids"]
    pos = {source:i for i,source in enumerate(ids)}
    y = np.array([task["class_order"].index(task["rows"][s]["label"]) for s in ids])
    groups = [task["rows"][s]["group"] for s in ids]
    duration = np.array([task["rows"][s]["duration"] for s in ids],dtype=float)
    predictions = {c:{m:np.full((len(ids),3),np.nan) for m in MODELS} for c in CONDITIONS}
    seen, inputs = set(), []
    stress_hash = sha(RUN/"stress_cache_freeze.json")
    for subdirectory, allowed in [(RUN/"tasks"/task["task"],{"clean"}),(RUN/"stress/tasks"/task["task"],set(STRESS))]:
        path = subdirectory/"predictions.jsonl"
        report = load(subdirectory/"report.json")
        require(sha(path) == report["prediction_sha256"],"Raw prediction file differs from task report")
        inputs.append(artifact(path))
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                source,model,condition = row["source_id"],row["model_id"],row["condition"]
                require(source in pos and model in MODELS and condition in allowed,"Unexpected prediction source/model/condition")
                key = (source,model,condition)
                require(key not in seen,"Duplicate prediction key")
                seen.add(key)
                i,fold = pos[source],task["fold_for_source"][source]
                require(row["task"] == task["task"] and row["dataset"] == task["dataset"],"Prediction task identity differs")
                require(str(row["fold"]) == fold,"Prediction assigned to a different outer fold")
                require(row["class_order"] == task["class_order"] and row["true_label"] == task["rows"][source]["label"],"Prediction labels differ from manifest")
                require(row["owner_component"] == (groups[i] if task["dataset"] == "cat" else None),"Prediction owner group differs")
                close(row["original_duration_seconds"],duration[i],"Prediction original duration")
                require(row["protocol_sha256"] == protocol_hash and row["selection_freeze_sha256"] == freeze_hash,"Prediction freeze/protocol mismatch")
                if condition != "clean":
                    require(row["stress_cache_freeze_sha256"] == stress_hash,"Prediction stress freeze mismatch")
                descriptor = descriptors[(task["task"],fold,model)]
                require(row["model_artifact"] == descriptor["metadata_path"] and row["model_sha256"] == descriptor["model_sha256"],"Prediction model artifact mismatch")
                feature,variant = model.split("__")
                require(row["feature"] == feature,"Prediction feature mismatch")
                require(row["augmentation"] == ("clean" if variant in BOUNDARIES else variant),"Prediction augmentation mismatch")
                require(row["processor"] == (variant if variant in BOUNDARIES else "right_uniform"),"Prediction processor mismatch")
                predictions[condition][model][i] = row["probabilities"]
    require(len(seen) == len(ids)*21*7,"Prediction Cartesian-product coverage incomplete")
    for condition in CONDITIONS:
        for model in MODELS:
            validate_scores(y,predictions[condition][model])
    return ids,y,groups,duration,predictions,inputs


def stitch_pipelines(task, predictions, choices):
    for condition in CONDITIONS:
        for pipeline in PIPELINES:
            predictions[condition][pipeline] = np.stack([predictions[condition][choices[pipeline][task["fold_for_source"][source]]][i]
                for i,source in enumerate(task["evaluation_ids"])])


def compare_report(task, choices, metrics, stable, strata, independent_draws, independent_stability_draws):
    path = ANALYSIS/task["task"]/"analysis.json"
    if not path.exists():
        return {"status":"analysis_not_ready","comparisons":0}
    report = load(path)
    require(report["actual_model_groups"] == 21 and report["derived_pipelines"] == 2 and report["computed_model_or_pipeline_views"] == 23,"Analysis view counts differ")
    require(report["original_recordings"] == len(task["evaluation_ids"]),"Analysis source count differs")
    require(report["bootstrap_units"] == len({task["rows"][s]["group"] for s in task["evaluation_ids"]}),"Analysis bootstrap units differ")
    for pipeline,field in [("selected_primary","selected_primary_by_fold"),("clean_selected","clean_selected_by_fold")]:
        require({fold:record["model_id"] for fold,record in report[field].items()} == choices[pipeline],"Analysis selected-model mapping differs")
    checks,max_error = 0,0.
    cached = {}
    views = MODELS+PIPELINES
    for condition in CONDITIONS:
        with np.load(path.parent/("bootstrap_"+condition+".npz"),allow_pickle=False) as z:
            require(z["metric_names"].tolist() == list(METRICS),"Bootstrap metric order changed")
            require(z["stability_metric_names"].tolist() == list(STABILITY),"Bootstrap stability order changed")
            cached[condition] = {name:z[name].copy() for name in z.files if name not in {"metric_names","stability_metric_names"}}
        for model in views:
            max_error = max(max_error,close([report["metrics"][condition][model][k] for k in METRICS],
                [metrics[condition][model][k] for k in METRICS],"Analysis classification points"))
            close(report["metrics"][condition][model]["confusion_probability_mass"],metrics[condition][model]["confusion_probability_mass"],"Analysis confusion matrix")
            checks += len(METRICS)+1
            if condition != "clean":
                actual,expected = report["stability"][condition][model],stable[condition][model]
                max_error = max(max_error,close([actual[k] for k in STABILITY],[expected[k] for k in STABILITY],"Analysis stability points"))
                require(actual["clip_counts"] == expected["clip_counts"],"Analysis transition counts differ")
                for key in ("clean_accuracy","transformed_accuracy","clean_macro_f1","transformed_macro_f1","accuracy_change","macro_f1_change"):
                    close(actual[key],expected[key],"Analysis clean/transformed classification relation")
                checks += len(STABILITY)+7
        for model in PIPELINES:
            expected = independent_draws[condition][model]
            max_error = max(max_error,close(cached[condition][model],expected,"Independent actual-prediction bootstrap draws"))
            for i,key in enumerate(METRICS):
                close(report["intervals"][condition][model][key],np.quantile(expected[:,i],[.025,.975]),"Independent actual-prediction classification CI")
            checks += len(METRICS)+1
            if condition != "clean":
                expected = independent_stability_draws[condition][model]
                max_error = max(max_error,close(cached[condition][model+"__stability"],expected,"Independent actual-prediction transition bootstrap"))
                for i,key in enumerate(STABILITY):
                    close(report["stability"][condition][model]["intervals"][key],np.quantile(expected[:,i],[.025,.975]),"Independent transition CI")
                checks += len(STABILITY)+1
    pairs = expected_pairs()+[("selected_primary","clean_selected")]
    actual_pairs = report["controlled_comparisons"]
    require([(r["treatment"],r["reference"]) for r in actual_pairs] == pairs,"Analysis fixed comparison list/order differs")
    for actual,(treatment,reference) in zip(actual_pairs,pairs):
        require(actual["direction"] == "treatment minus reference","Comparison direction mislabeled")
        for condition in CONDITIONS:
            for i,key in enumerate(METRICS):
                item = actual["conditions"][condition]["classification"][key]
                close(item["delta"],metrics[condition][treatment][key]-metrics[condition][reference][key],"Paired classification point direction")
                close(item["ci95"],np.quantile(cached[condition][treatment][:,i]-cached[condition][reference][:,i],[.025,.975]),"Paired classification sample alignment")
                checks += 2
            if condition != "clean":
                for i,key in enumerate(STABILITY):
                    item = actual["conditions"][condition]["stability"][key]
                    close(item["delta"],stable[condition][treatment][key]-stable[condition][reference][key],"Paired stability point direction")
                    close(item["ci95"],np.quantile(cached[condition][treatment+"__stability"][:,i]-cached[condition][reference+"__stability"][:,i],[.025,.975]),"Paired stability sample alignment")
                    checks += 2
    require(len(report["original_duration_strata"]) == 4,"Missing duration strata")
    for actual,expected in zip(report["original_duration_strata"],strata):
        for key in ("bounds_seconds","original_recordings","class_counts"):
            require(actual[key] == expected[key],"Duration stratum denominator/bounds differ")
        if expected["original_recordings"] == 0:
            require(actual["metrics"] is None,"Empty stratum is not explicit")
            continue
        for condition in CONDITIONS:
            for model in views:
                close([actual["metrics"][condition][model][k] for k in METRICS],
                    [expected["metrics"][condition][model][k] for k in METRICS],"Duration stratum classification")
                checks += len(METRICS)
                if condition != "clean":
                    for key in ("prediction_flip_rate","mean_total_variation"):
                        close(actual["stability"][condition][model][key],expected["stability"][condition][model][key],"Duration stratum stability")
                        checks += 1
    return {"status":"passed","report":artifact(path),"comparisons":checks,"max_abs_difference":max_error,
        "bootstrap_draws_independently_recomputed_for":"both selected pipelines, all seven conditions",
        "all_22_fixed_pairs_and_primary_pair_checked_against_recorded_paired_draws":True}


def audit_task(task,choices,descriptors,protocol_hash,freeze_hash):
    ids,y,groups,durations,predictions,inputs = collect_predictions(task,descriptors,protocol_hash,freeze_hash)
    stitch_pipelines(task,predictions,choices)
    owner = task["dataset"] == "cat"
    weights = normalized_weights(groups,owner)
    draw_mass = draw_weights(groups,owner)
    metrics,stable,draws,stability_draws = {},{},{},{}
    for condition in CONDITIONS:
        metrics[condition] = {name:statistics(y,p,weights) for name,p in predictions[condition].items()}
        draws[condition] = {name:bootstrap_statistics(y,predictions[condition][name],draw_mass) for name in PIPELINES}
        if condition != "clean":
            stable[condition],stability_draws[condition] = {},{}
            for name,p in predictions[condition].items():
                point,columns = transitions(y,predictions["clean"][name],p,weights)
                point.update({"clean_accuracy":metrics["clean"][name]["accuracy"],"transformed_accuracy":metrics[condition][name]["accuracy"],
                    "clean_macro_f1":metrics["clean"][name]["macro_f1"],"transformed_macro_f1":metrics[condition][name]["macro_f1"],
                    "accuracy_change":metrics[condition][name]["accuracy"]-metrics["clean"][name]["accuracy"],
                    "macro_f1_change":metrics[condition][name]["macro_f1"]-metrics["clean"][name]["macro_f1"]})
                close(point["accuracy_change"],point["wrong_to_correct_rate"]-point["correct_to_wrong_rate"],"Accuracy transition identity")
                stable[condition][name] = point
                if name in PIPELINES:
                    stability_draws[condition][name] = draw_mass @ columns
    strata = []
    for bounds,mask in zip(STRATA,duration_masks(durations)):
        row = {"bounds_seconds":list(bounds),"original_recordings":int(mask.sum()),"class_counts":[int(((y == c)&mask).sum()) for c in range(3)],"metrics":None}
        if mask.any():
            sw = normalized_weights(np.asarray(groups)[mask].tolist(),owner)
            row["metrics"] = {condition:{name:statistics(y[mask],p[mask],sw) for name,p in preds.items()} for condition,preds in predictions.items()}
            row["stability"] = {condition:{name:transitions(y[mask],predictions["clean"][name][mask],p[mask],sw)[0]
                for name,p in predictions[condition].items()} for condition in STRESS}
        strata.append(row)
    comparison = compare_report(task,choices,metrics,stable,strata,draws,stability_draws)
    require(sum(r["original_recordings"] for r in strata) == len(ids),"Stratum coverage incomplete")
    return {"task":task["task"],"class_order":task["class_order"],"sources":len(ids),"groups":len(set(groups)),
        "weighting":"owner_equal" if owner else "clip_equal","raw_prediction_rows":len(ids)*21*7,"inputs":inputs,
        "choices":choices,"pipelines":{name:{"classification":{c:metrics[c][name] for c in CONDITIONS},
            "stability":{c:stable[c][name] for c in STRESS}} for name in PIPELINES},
        "duration_strata":[{**{k:v for k,v in r.items() if k not in ("metrics","stability")},
            "pipeline_metrics":({c:{name:r["metrics"][c][name] for name in PIPELINES} for c in CONDITIONS} if r["metrics"] is not None else None),
            "pipeline_stability":({c:{name:r["stability"][c][name] for name in PIPELINES} for c in STRESS} if r["metrics"] is not None else None)} for r in strata],
        "analysis_comparison":comparison,"all_views_recomputed":23}


def write_report(report):
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-only",action="store_true",help="Review math now without waiting for prediction outputs")
    parser.add_argument("--require-complete",action="store_true",help="Fail if prediction or final analysis files are incomplete")
    args = parser.parse_args()
    report = {"schema_version":"affect-augmentation-independent-data-check-v3","created_at":datetime.now(timezone.utc).isoformat(),
        "status":"running","independence":"No production imports for labels, groups, choices, prediction alignment or recomputed metrics; AST pure functions are tested only in code-review cases",
        "numerical_comparison_atol":TOLERANCE,"numerical_comparison_rtol":0,
        "source_artifacts":[artifact(ROOT/p) for p in ["tools/analyze_affect_augmentation_v3.py","configs/affect_augmentation_analysis_v3.json",
            "src/animal_voice/affect_augmentation_v3.py","src/animal_voice/affect_benchmark_v2.py","src/animal_voice/context_training.py"]],
        "auditor":artifact(Path(__file__)),"model_fitting_performed":False,"model_inference_performed":False}
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            report["code_review"] = review_code()
            tasks,manifest_artifacts = authoritative_tasks()
            report["authoritative_artifacts"] = manifest_artifacts
            complete = all(p.exists() and load(p).get("status") == "complete" for p in [RUN/"report.json",RUN/"stress/report.json"])
            if args.code_only or not complete:
                require(not args.require_complete,"Prediction runs are not complete")
                report["status"] = "code_review_passed_predictions_pending"
                report["actual_prediction_checks_performed"] = False
                report["pending"] = "Wait for completed main/stress predictions and final analysis; do not interpret this code review as data verification"
            else:
                protocol,freeze = load(RUN/"protocol.json"),load(RUN/"selection_freeze.json")
                choices,descriptors,selection_audit = check_selections(tasks,protocol,freeze)
                report["selection_audit"] = selection_audit
                report["run_artifacts"] = [artifact(RUN/p) for p in ["protocol.json","selection_freeze.json","report.json","stress/report.json","stress_cache_freeze.json"]]
                report["tasks"] = [audit_task(task,choices[task["task"]],descriptors,sha(RUN/"protocol.json"),sha(RUN/"selection_freeze.json")) for task in tasks]
                require(sum(t["sources"] for t in report["tasks"]) == 831,"Task observation denominator differs")
                require(sum(t["raw_prediction_rows"] for t in report["tasks"]) == 122157,"All-conditions raw prediction denominator differs")
                analyzed = all(t["analysis_comparison"]["status"] == "passed" for t in report["tasks"])
                require(analyzed or not args.require_complete,"Final analysis reports are not yet complete")
                report["status"] = "passed" if analyzed else "predictions_verified_analysis_pending"
                report["actual_prediction_checks_performed"] = True
                report["unique_source_recordings"] = 635
                report["source_task_observations"] = 831
                report["raw_predictions_all_conditions"] = 122157
            report["limits"] = ["This audit verifies fixed predictions and arithmetic, not animal emotional truth or deployment validity.",
                "Bootstrap intervals omit refitting and selection uncertainty; 11 cat owner groups and dog clip IDs do not establish a large independent animal sample.",
                "Dog arousal/valence reuse each breed's recordings; perturbations do not create new independent audio sources.",
                "All reused V1/V2 test recordings remain development comparisons."]
    except Exception as error:
        report["status"] = "failed"
        report["error"] = {"type":type(error).__name__,"message":str(error)}
        write_report(report)
        raise
    write_report(report)
    print(json.dumps({"status":report["status"],"actual_prediction_checks_performed":report.get("actual_prediction_checks_performed",False),"tasks_checked":len(report.get("tasks",[]))}),flush=True)


if __name__ == "__main__":
    main()

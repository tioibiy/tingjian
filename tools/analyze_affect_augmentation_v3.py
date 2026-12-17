"""Apply the analysis contract frozen before supervised V3 training."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from animal_voice import affect_benchmark_v2 as v2
from animal_voice import affect_augmentation_v3 as v3
from animal_voice.affect_features_v2 import digest, write_json

RUN = ROOT/"runs/affect_augmentation_v3"
OUT = ROOT/"reports/affect_augmentation_v3"
CONDITIONS = ("clean",*v3.STRESS_CONDITIONS)
STABILITY_NAMES = ("prediction_flip_rate","mean_total_variation","correct_to_wrong_rate","wrong_to_correct_rate","mean_absolute_confidence_change")


def read(path):return json.loads(Path(path).read_text(encoding="utf8"))
def read_lines(path):return [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines() if x]


def selected_clean(task):
    selected={}
    for fold in task["folds"]:
        choices=[]
        for index,feature in enumerate(v3.FEATURES):
            model=feature+"__clean"
            path=RUN/"tasks"/task["task"]/"models"/model/f"fold_{fold['outer_fold']}"/"trained_selection.json"
            record=read(path)
            metric=record["primary_selection_metrics"]
            choices.append(((-round(metric["macro_f1"],12),round(metric["log_loss"],12),index),model,metric,path))
        _,model,metric,path=min(choices,key=lambda x:x[0])
        selected[str(fold["outer_fold"])]= {"model_id":model,"selection_metrics":metric,"selection_sha256":digest(path)}
    return selected


def matrices(task,freeze):
    ids,labels,groups,durations=v3._evaluation_population(task)
    ids=list(ids)
    lookup={s:i for i,s in enumerate(ids)}
    rows=read_lines(RUN/"tasks"/task["task"]/"predictions.jsonl")
    rows+=read_lines(RUN/"stress/tasks"/task["task"]/"predictions.jsonl")
    predictions={c:{spec["model_id"]:np.full((len(ids),3),np.nan) for spec in v3.MODEL_SPECS} for c in CONDITIONS}
    freeze_sha=digest(RUN/"selection_freeze.json")
    seen=set()
    for row in rows:
        condition,model,source=row["condition"],row["model_id"],row["source_id"]
        key=(condition,model,source)
        if key in seen:raise ValueError("Repeated prediction source/model/condition")
        seen.add(key)
        i=lookup[source]
        if row["true_label"] != task["class_order"][labels[i]] or row["class_order"] != task["class_order"]:
            raise ValueError("Authoritative label order mismatch")
        if row["selection_freeze_sha256"] != freeze_sha:
            raise ValueError("Prediction from a different selection freeze")
        predictions[condition][model][i]=row["probabilities"]
    clean_choice=selected_clean(task)
    for condition,preds in predictions.items():
        if any(not np.isfinite(p).all() or not np.allclose(p.sum(1),1.,atol=1e-12,rtol=0) or (p<0).any() for p in preds.values()):
            raise ValueError("Missing or invalid probabilities")
        preds["selected_primary"]=v3._selected_scores(task,preds,freeze["selected_primary"][task["task"]])
        preds["clean_selected"]=v3._selected_scores(task,preds,clean_choice)
    expected=21*7*len(ids)
    if len(rows)!=expected:raise ValueError("Unexpected prediction denominator")
    return ids,labels,groups,durations,predictions,clean_choice


def resampling(groups,owner_equal):
    unique=sorted(set(groups));idx=np.array([unique.index(g) for g in groups]);counts=np.bincount(idx)
    rng=np.random.default_rng(20261023)
    multiplicity=np.array([np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique)) for _ in range(2000)])
    unit_mass=np.ones(len(unique)) if owner_equal else counts
    return idx,counts,multiplicity,unit_mass


def stability(labels,clean,changed,weights,group_plan,owner_equal):
    before,after=clean.argmax(1),changed.argmax(1)
    columns=np.column_stack([before!=after,.5*np.abs(clean-changed).sum(1),
        (before==labels)&(after!=labels),(before!=labels)&(after==labels),
        np.abs(changed.max(1)-clean.max(1))]).astype(float)
    idx,counts,multiplicity,mass=group_plan
    aggregate=np.zeros((len(counts),len(STABILITY_NAMES)))
    np.add.at(aggregate,idx,columns)
    if owner_equal:aggregate/=counts[:,None]
    draws=(multiplicity@aggregate)/(multiplicity@mass)[:,None]
    point=weights@columns
    result={name:float(point[i]) for i,name in enumerate(STABILITY_NAMES)}
    result["intervals"]={name:np.quantile(draws[:,i],[.025,.975]).tolist() for i,name in enumerate(STABILITY_NAMES)}
    result["clip_counts"]={"flipped":int((before!=after).sum()),"correct_to_wrong":int(((before==labels)&(after!=labels)).sum()),
        "wrong_to_correct":int(((before!=labels)&(after==labels)).sum()),"wrong_to_different_wrong":int(((before!=labels)&(after!=labels)&(before!=after)).sum())}
    return result,draws


def declared_pairs():
    pairs=[]
    for feature in v3.FEATURES:
        pairs.extend((feature+"__"+regime,feature+"__clean") for regime in ("gain","noise","silence","combined"))
    for feature in ("panns_mean","beats_mean"):
        pairs.extend((feature+"__"+variant,feature+"__clean") for variant in v3.BOUNDARIES)
        pairs.extend((feature+"__center_coverage",feature+"__"+reference) for reference in ("right_coverage","center_uniform"))
    if len(pairs)!=22:raise ValueError("Analysis matrix changed")
    return [*pairs,("selected_primary","clean_selected")]


def difference(point_a,point_b,draws_a,draws_b,names):
    return {name:{"delta":float(point_a[name]-point_b[name]),"ci95":np.quantile(draws_a[:,i]-draws_b[:,i],[.025,.975]).tolist()} for i,name in enumerate(names)}


def analyze_task(task,freeze):
    ids,y,groups,durations,predictions,clean_choice=matrices(task,freeze)
    owner=task["dataset"]=="cat"
    weights=v2._weights(groups) if owner else np.ones(len(y),dtype=float)
    weights=weights/weights.sum()
    group_plan=resampling(groups,owner)
    metrics,draws,intervals,stress,stress_draws={},{},{},{},{}
    directory=OUT/task["task"];directory.mkdir(parents=True,exist_ok=True)
    for condition,preds in predictions.items():
        metrics[condition]={m:v2.metrics(y,p,task["class_order"],weights) for m,p in preds.items()}
        bootstrap,samples=v2.paired_bootstrap(y,preds,groups,repetitions=2000,seed=20261023,owner_equal=owner)
        draws[condition],intervals[condition]=samples,bootstrap["intervals"]
        arrays={m:v for m,v in samples.items()}
        if condition!="clean":
            stress[condition],stress_draws[condition]={},{}
            for model,changed in preds.items():
                result,sd=stability(y,predictions["clean"][model],changed,weights,group_plan,owner)
                result.update(clean_accuracy=metrics["clean"][model]["accuracy"],transformed_accuracy=metrics[condition][model]["accuracy"],
                    clean_macro_f1=metrics["clean"][model]["macro_f1"],transformed_macro_f1=metrics[condition][model]["macro_f1"],
                    accuracy_change=metrics[condition][model]["accuracy"]-metrics["clean"][model]["accuracy"],
                    macro_f1_change=metrics[condition][model]["macro_f1"]-metrics["clean"][model]["macro_f1"])
                stress[condition][model],stress_draws[condition][model]=result,sd
                arrays[model+"__stability"]=sd
        np.savez_compressed(directory/("bootstrap_"+condition+".npz"),metric_names=np.array(v2.SCALAR_METRICS),stability_metric_names=np.array(STABILITY_NAMES),**arrays)
    comparisons=[]
    for treatment,reference in declared_pairs():
        row={"treatment":treatment,"reference":reference,"direction":"treatment minus reference","conditions":{}}
        for condition in CONDITIONS:
            item={"classification":difference(metrics[condition][treatment],metrics[condition][reference],draws[condition][treatment],draws[condition][reference],v2.SCALAR_METRICS)}
            if condition!="clean":item["stability"]=difference(stress[condition][treatment],stress[condition][reference],stress_draws[condition][treatment],stress_draws[condition][reference],STABILITY_NAMES)
            row["conditions"][condition]=item
        comparisons.append(row)
    strata=[]
    for lo,hi in ((0.,.175),(.175,.32),(.32,.64),(.64,None)):
        mask=(durations>=lo)&(True if hi is None else durations<hi)
        row={"bounds_seconds":[lo,hi],"original_recordings":int(mask.sum()),"class_counts":np.bincount(y[mask],minlength=3).tolist(),"metrics":None}
        if mask.any():
            sw=v2._weights(np.asarray(groups)[mask].tolist()) if owner else np.ones(int(mask.sum()))
            sw=sw/sw.sum()
            row["metrics"]={condition:{model:v2.metrics(y[mask],p[mask],task["class_order"],sw) for model,p in preds.items()} for condition,preds in predictions.items()}
            row["stability"]={condition:{model:{"prediction_flip_rate":float(sw@(predictions['clean'][model][mask].argmax(1)!=p[mask].argmax(1))),"mean_total_variation":float(sw@(.5*np.abs(predictions['clean'][model][mask]-p[mask]).sum(1)))} for model,p in preds.items()} for condition,preds in predictions.items() if condition!="clean"}
        strata.append(row)
    report={"task":task["task"],"dataset":task["dataset"],"class_order":task["class_order"],"original_recordings":len(ids),
        "weighting":"owner_equal" if owner else "clip_equal","bootstrap_units":len(set(groups)),
        "clean_selected_by_fold":clean_choice,"selected_primary_by_fold":freeze["selected_primary"][task["task"]],
        "metrics":metrics,"intervals":intervals,"stability":stress,"controlled_comparisons":comparisons,"original_duration_strata":strata,
        "actual_model_groups":21,"derived_pipelines":2,"computed_model_or_pipeline_views":23,
        "raw_prediction_rows":len(ids)*21*7,"derived_prediction_views":len(ids)*2*7,
        "limits":[task["evaluation_status"],task.get("identity_limitation","Only 11 owner components; household/breed confounding remains."),
            "Intervals describe fixed predictions, omit fitting/selection uncertainty, and have no multiplicity correction.",
            "Dog arousal and valence share recordings; do not pool them as independent observations."]}
    write_json(directory/"analysis.json",report)
    return report


def check_replay():
    root=ROOT/"data/affect_features_v3/clean_replay"
    index=read(root/"index.json")
    if index["status"]!="passed" or index["sources"]!=635:raise ValueError("Full clean waveform replay not complete")
    for artifact in index["artifacts"]:
        if digest(root/artifact["relative_path"])!=artifact["sha256"]:raise ValueError("Replay artifact checksum mismatch")
    matrices_by_key={}
    records=[]
    for path in sorted((RUN/"tasks").glob("*/predictions.jsonl")):
        by_model=defaultdict(list)
        for row in read_lines(path):by_model[row["model_artifact"]].append(row)
        for model_path,rows in by_model.items():
            first=rows[0];key=(first["dataset"],first["feature"],first["processor"])
            if key not in matrices_by_key:
                with np.load(root/key[0]/key[1]/(key[2]+".npz"),allow_pickle=False) as z:
                    matrices_by_key[key]=({s:i for i,s in enumerate(z["sample_ids"].tolist())},z["values"])
            lookup,values=matrices_by_key[key]
            p=v2.predict_exported(RUN/model_path,values[[lookup[r["source_id"]] for r in rows]])
            expected=np.array([r["probabilities"] for r in rows])
            error=np.max(np.abs(p-expected),axis=1)
            argmax=p.argmax(1)!=expected.argmax(1)
            records.append({"task":first["task"],"model_id":first["model_id"],"fold":first["fold"],"sources":len(rows),
                "max_probability_abs_error":float(error.max()),"argmax_differences":int(argmax.sum()),
                "violations":[{"source_id":r["source_id"],"probability_error":float(error[i]),"argmax_changed":bool(argmax[i])} for i,r in enumerate(rows) if error[i]>2e-5 or argmax[i]]})
    total=sum(r["sources"] for r in records)
    if total!=17451 or len(records)!=189:raise ValueError("Clean prediction replay denominator changed")
    report={"status":"passed" if not any(r["violations"] for r in records) else "failed","probability_absolute_tolerance":2e-5,
        "argmax_must_match":True,"source_model_predictions":total,"model_artifacts":len(records),"records":records,
        "max_probability_abs_error":max(r["max_probability_abs_error"] for r in records),"argmax_differences":sum(r["argmax_differences"] for r in records)}
    write_json(OUT/"clean_prediction_replay.json",report)
    if report["status"]!="passed":raise ValueError("Clean prediction replay did not pass; do not attribute discrepancies to stress")
    return report


def main():
    from threadpoolctl import threadpool_limits
    OUT.mkdir(parents=True,exist_ok=True)
    if read(RUN/"report.json")["status"]!="complete" or read(RUN/"stress/report.json")["status"]!="complete":raise ValueError("Both evaluations must finish first")
    freeze=read(RUN/"selection_freeze.json")
    replay=check_replay()
    with threadpool_limits(limits=2):
        reports={task["task"]:analyze_task(task,freeze) for task in v2.load_tasks()}
    primary={task:{"clean_selected":r["metrics"]["clean"]["clean_selected"],"selected_primary":r["metrics"]["clean"]["selected_primary"],
        "comparison":r["controlled_comparisons"][-1],"stability":{condition:{m:r["stability"][condition][m] for m in ("clean_selected","selected_primary")} for condition in v3.STRESS_CONDITIONS}} for task,r in reports.items()}
    summary={"status":"complete","tasks":list(reports),"actual_model_groups":21,"derived_selection_pipelines":2,
        "original_audio_sources":635,"source_task_observations":831,"clean_raw_rows":17451,"stress_raw_rows":104706,
        "clean_derived_views":1662,"stress_derived_views":9972,"task_reports":{task:{"path":(OUT/task/"analysis.json").relative_to(ROOT).as_posix(),"sha256":digest(OUT/task/"analysis.json")} for task in reports},
        "primary":primary,"clean_prediction_replay":{k:v for k,v in replay.items() if k!="records"},
        "provenance":{"analysis_contract_sha256":digest(ROOT/"configs/affect_augmentation_analysis_v3.json"),"code_sha256":digest(__file__),"run_protocol_sha256":digest(RUN/"protocol.json"),"selection_freeze_sha256":digest(RUN/"selection_freeze.json")}}
    write_json(OUT/"summary.json",summary)
    print(json.dumps({"status":"complete","tasks":len(reports),"controlled_pairs_per_task":22,"primary_comparisons_per_task":1}),flush=True)


if __name__ == "__main__":main()

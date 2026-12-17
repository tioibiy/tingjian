"""Replay every frozen V2 model on a fixed, label-independent sensitivity subset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from animal_voice.affect_stability_v2 import CONDITIONS, sensitivity_metrics, sha256_file
from animal_voice.affect_benchmark_v2 import predict_exported, validate_protocol, freeze_selections

CURRENT_CONTEXT = {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def feature_input(arrays, feature):
    if feature == "acoustic":
        return arrays["acoustic"]
    if feature == "panns":
        return arrays["legacy_panns_mean"]
    if feature == "egemaps88":
        return arrays["egemaps"]
    if feature == "egemaps_panns":
        return np.concatenate([arrays["egemaps"], arrays["legacy_panns_mean"]])
    if feature == "panns_sequence":
        return arrays["panns_sequence"][arrays["panns_valid"]]
    if feature in {"beats_mean", "panns_stats"}:
        return arrays[feature]
    raise ValueError("Feature family not declared in sensitivity replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/affect_benchmark_v2")
    parser.add_argument("--features", default="data/affect_stability_v2")
    parser.add_argument("--protocol", default="configs/affect_stability_v2.json")
    parser.add_argument("--output", default="reports/affect_stability_v2")
    args = parser.parse_args()
    run, feature_root, output = ROOT / args.run, ROOT / args.features, ROOT / args.output
    CURRENT_CONTEXT.update(output=str(output), phase="integrity_checks")
    if (output / "report.json").exists():
        raise FileExistsError("Do not replace a completed sensitivity evaluation")
    benchmark = read_json(run / "report.json")
    if benchmark["status"] != "complete":
        raise ValueError("All model selection and primary evaluation must precede sensitivity replay")
    protocol = validate_protocol(run)
    if benchmark["protocol_sha256"] != sha256_file(run / "protocol.json"):
        raise ValueError("Benchmark protocol changed")
    selection = freeze_selections(run)
    stress_protocol = read_json(ROOT / args.protocol)
    index = read_json(feature_root / "index.json")
    expected_count = len(stress_protocol["rows"]) * (len(CONDITIONS) + 1)
    CURRENT_CONTEXT["declared_source_count"] = len(stress_protocol["rows"])
    if index["provenance"]["protocol_sha256"] != sha256_file(ROOT / args.protocol):
        raise ValueError("Sensitivity source protocol mismatch")
    if index["failed_records"] or index["completed_records"] != expected_count or len(index["records"]) != expected_count:
        write_json(output / "failure_report.json", {"status": "blocked_by_feature_failures", "declared_records": expected_count,
                   "completed_records": index["completed_records"], "failed_records": index["failed_records"],
                   "failures_removed_from_denominator": False})
        raise ValueError("Sensitivity replay requires every declared sample; failures cannot be omitted")
    if benchmark["selection_freeze_sha256"] != sha256_file(run / "selection_freeze.json"):
        raise ValueError("Model selection changed")

    record_by_key, array_cache = {}, {}
    for record in index["records"]:
        key = (record["species"], record["audio_id"], record["condition"])
        if key in record_by_key:
            raise ValueError("Duplicated sensitivity sample")
        record_by_key[key] = record
        path = feature_root / record["features_file"]
        if sha256_file(path) != record["features_sha256"]:
            raise ValueError("Sensitivity feature cache changed")
        with np.load(path, allow_pickle=False) as data:
            array_cache[key] = {name: data[name].copy() for name in data.files}
    for row in stress_protocol["rows"]:
        for condition in ("clean", *CONDITIONS):
            record = record_by_key[(row["species"], row["audio_id"], condition)]
            if record["source"] != row:
                raise ValueError("Sensitivity fixed source row differs")

    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(protocol["cpu_threads"])
    started = time.perf_counter()
    task_results, predictions, parity_maxima = {}, [], {}
    with threadpool_limits(limits=protocol["cpu_threads"]):
        for task in protocol["tasks"]:
            task_name, species = task["task"], task["dataset"]
            CURRENT_CONTEXT.update(phase="task_replay", task=task_name)
            task_report_path = run / benchmark["tasks"][task_name]["path"]
            if sha256_file(task_report_path) != benchmark["tasks"][task_name]["sha256"]:
                raise ValueError("Benchmark task report changed")
            task_report = read_json(task_report_path)
            prediction_reference = run / "tasks" / task_name / "predictions.jsonl"
            if sha256_file(prediction_reference) != task_report["prediction_sha256"]:
                raise ValueError("Benchmark reference predictions changed")
            rows = [row for row in stress_protocol["rows"] if row["species"] == species
                    and (species == "cat" or row["breed"] == task["breed"])]
            labels = np.array([task["class_order"].index(row["class_label"] if species == "cat" else row[task["attribute"]]) for row in rows])
            groups = [row["group"] for row in rows] if species == "cat" else None
            row_indices = {row["audio_id"]: i for i, row in enumerate(rows)}
            reference = {}
            for line in prediction_reference.read_text(encoding="utf-8").splitlines():
                value = json.loads(line)
                reference[(value["model_id"], str(value["seed"]), value["source_id"])] = np.asarray(value["probabilities"])
            model_results, primary_scores = {}, {}
            for spec in protocol["model_specs"]:
                model_id, feature = spec["model_id"], spec["feature"]
                CURRENT_CONTEXT.update(model_id=model_id, feature=feature)
                seeds = protocol["seeds"] if spec["head"] in {"mlp", "tcn"} else [protocol["deterministic_head_seed"]]
                predictions_by_condition = {condition: {str(seed): np.full((len(rows), 3), np.nan) for seed in seeds}
                                            for condition in ("clean", *CONDITIONS)}
                artifact_map = {}
                for fold in task["folds"]:
                    indices = [i for i, row in enumerate(rows) if row["audio_id"] in set(fold["test_filenames"])]
                    if not indices:
                        continue
                    trained = read_json(run / "tasks" / task_name / "models" / model_id / f"fold_{fold['outer_fold']}" / "trained_selection.json")
                    for model_record in trained["model_records"]:
                        CURRENT_CONTEXT.update(fold=fold["outer_fold"], seed=model_record["seed"])
                        metadata_path = run / model_record["metadata_path"]
                        if sha256_file(metadata_path) != model_record["metadata_sha256"]:
                            raise ValueError("Selected model metadata changed")
                        seed = str(model_record["seed"])
                        for i in indices:
                            artifact_map[(i, seed)] = [model_record["metadata_path"]]
                        for condition in ("clean", *CONDITIONS):
                            CURRENT_CONTEXT.update(condition=condition, source_ids=[rows[i]["audio_id"] for i in indices])
                            values = [feature_input(array_cache[(species, rows[i]["audio_id"], condition)], feature) for i in indices]
                            if feature != "panns_sequence":
                                values = np.stack(values)
                            probabilities = predict_exported(metadata_path, values)
                            predictions_by_condition[condition][seed][indices] = probabilities
                for condition in predictions_by_condition:
                    if any(not np.isfinite(p).all() for p in predictions_by_condition[condition].values()):
                        raise ValueError("Incomplete inference on fixed subset")
                    predictions_by_condition[condition]["primary"] = np.mean(list(predictions_by_condition[condition].values()), axis=0)
                primary_scores[model_id] = {condition: value["primary"] for condition, value in predictions_by_condition.items()}
                for seed in [*map(str, seeds), "primary"]:
                    clean = predictions_by_condition["clean"][seed]
                    reference_seed = ("ensemble" if len(seeds) > 1 else str(seeds[0])) if seed == "primary" else seed
                    for i, row in enumerate(rows):
                        CURRENT_CONTEXT.update(phase="clean_prediction_parity", seed=seed, source_ids=[row["audio_id"]])
                        expected = reference[(model_id, reference_seed, row["audio_id"])]
                        delta = float(np.max(np.abs(expected - clean[i])))
                        parity_maxima[feature] = max(parity_maxima.get(feature, 0), delta)
                        if delta > 2e-5 or expected.argmax() != clean[i].argmax():
                            raise ValueError(f"Clean waveform re-extraction changed recorded prediction: {task_name}/{model_id}/{row['audio_id']}")
                    seed_results = {}
                    for condition in CONDITIONS:
                        changed = predictions_by_condition[condition][seed]
                        weightings = {"clip_equal": sensitivity_metrics(labels, clean, changed)}
                        if species == "cat":
                            weightings["owner_equal"] = sensitivity_metrics(labels, clean, changed, groups=groups)
                        seed_results[condition] = weightings
                        # Deterministic primary duplicates its only seed; retain one record.
                        if len(seeds) == 1 and seed != "primary":
                            continue
                        for i, row in enumerate(rows):
                            transformed_record = record_by_key[(species, row["audio_id"], condition)]
                            artifacts = [p for value in seeds for p in artifact_map[(i, str(value))]] if seed == "primary" else artifact_map[(i, seed)]
                            predictions.append({"task": task_name, "model_id": model_id, "seed": seed, "source_id": row["audio_id"],
                                "condition": condition, "group": row["group"], "true_label": task["class_order"][int(labels[i])],
                                "class_order": task["class_order"], "source_wav_sha256": row["file_sha256"],
                                "transformed_float32_sha256": transformed_record["waveform_audit"]["transformed_float32_sha256"],
                                "clean_probabilities": clean[i].tolist(), "perturbed_probabilities": changed[i].tolist(),
                                "model_artifacts": artifacts, "feature_file": transformed_record["features_file"], "status": "complete"})
                    model_results.setdefault(model_id, {})[seed] = seed_results
                print(json.dumps({"task": task_name, "model_id": model_id, "source_count": len(rows), "sensitivity_complete": True}), flush=True)

            # Replay the already frozen family-selection pipeline, never reselect on stress results.
            selected_scores = {condition: np.full((len(rows), 3), np.nan) for condition in ("clean", *CONDITIONS)}
            for fold in task["folds"]:
                chosen = selection["selected_primary"][task_name][str(fold["outer_fold"])]["model_id"]
                indices = [row_indices[source_id] for source_id in fold["test_filenames"] if source_id in row_indices]
                for condition in selected_scores:
                    selected_scores[condition][indices] = primary_scores[chosen][condition][indices]
            selected_name = "nested_selected" if species == "cat" else "validation_selected"
            model_results[selected_name] = {"primary": {}}
            for condition in CONDITIONS:
                clean, changed = selected_scores["clean"], selected_scores[condition]
                weights = {"clip_equal": sensitivity_metrics(labels, clean, changed)}
                if species == "cat":
                    weights["owner_equal"] = sensitivity_metrics(labels, clean, changed, groups=groups)
                model_results[selected_name]["primary"][condition] = weights
                for i, row in enumerate(rows):
                    fold = row["outer_fold"] if species == "cat" else "official"
                    chosen = selection["selected_primary"][task_name][str(fold)]["model_id"]
                    predictions.append({"task": task_name, "model_id": selected_name, "selected_model_id": chosen,
                        "seed": "primary", "source_id": row["audio_id"], "condition": condition, "group": row["group"],
                        "true_label": task["class_order"][int(labels[i])], "class_order": task["class_order"],
                        "source_wav_sha256": row["file_sha256"], "clean_probabilities": clean[i].tolist(),
                        "perturbed_probabilities": changed[i].tolist(), "status": "complete"})
            task_results[task_name] = {"fixed_source_count": len(rows), "primary_weighting": "owner_equal" if species == "cat" else "clip_equal",
                                       "model_results": model_results, "failed_inference_count": 0,
                                       "fixed_source_ids": [row["audio_id"] for row in rows]}
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "predictions.jsonl"
    prediction_path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in predictions), encoding="utf-8")
    report = {"schema_version": "affect-sensitivity-evaluation-v2", "status": "complete", "tasks": task_results,
              "predictions_count": len(predictions), "predictions_sha256": sha256_file(prediction_path),
              "clean_prediction_parity_max_abs_error_by_feature": parity_maxima,
              "fixed_source_count": len(stress_protocol["rows"]), "all_declared_samples_retained": True,
              "failed_feature_records": 0, "failed_inference_records": 0,
              "protocol_sha256": sha256_file(ROOT / args.protocol), "feature_index_sha256": sha256_file(feature_root / "index.json"),
              "model_selection_freeze_sha256": sha256_file(run / "selection_freeze.json"),
              "elapsed_seconds": time.perf_counter() - started,
              "limitations": ["Only three specified digital perturbations on a fixed subset were examined; this is not a real-world robustness guarantee.",
                              "A low flip rate is not useful without clean correctness; all accuracy changes and error transitions are reported.",
                              "Perturbed inputs retain original labels under the specified recording-nuisance assumption; no new animal-state annotation was collected.",
                              "No perturbation outcome is used to fit, calibrate, choose a family or select a neural seed.",
                              "Dog identities are unknown and V1 held-out outcomes were already seen; no new independent generalization claim."]}
    write_json(output / "report.json", report)
    print(json.dumps({"output": str(output), "predictions": len(predictions), "parity": parity_maxima}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        output = Path(CURRENT_CONTEXT.get("output", ROOT / "reports/affect_stability_v2"))
        if not (output / "report.json").exists():
            previous = read_json(output / "failure_report.json") if (output / "failure_report.json").exists() else {}
            write_json(output / "failure_report.json", {**previous, "status": "incomplete_due_to_explicit_failure",
                       "context": CURRENT_CONTEXT, "error_type": type(exc).__name__, "error": str(exc),
                       "failed_samples_removed_from_denominator": False})
        raise

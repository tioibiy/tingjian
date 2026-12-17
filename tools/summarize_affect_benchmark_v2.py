"""Create comparison tables from immutable held-out and paired-bootstrap outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/affect_benchmark_v2"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    report, protocol = read_json(RUN / "report.json"), read_json(RUN / "protocol.json")
    if report["status"] != "complete":
        raise ValueError("Training and evaluation are not complete")
    old_dog = read_json(ROOT / "runs/dog_emotion_v1/report.json")
    specs = [spec["model_id"] for spec in protocol["model_specs"]]
    pairs = [("acoustic__svm", "acoustic__linear"), ("acoustic__mlp", "acoustic__linear"),
             ("panns__svm", "panns__linear"), ("panns__mlp", "panns__linear"),
             ("egemaps88__linear", "acoustic__linear"), ("egemaps88__svm", "acoustic__svm"),
             ("egemaps_panns__linear", "panns__linear"), ("beats_mean__linear", "panns__linear"),
             ("beats_mean__svm", "panns__svm"), ("beats_mean__mlp", "panns__mlp"),
             ("panns_stats__linear", "panns__linear"), ("panns_sequence__tcn", "panns_stats__linear")]
    flat, task_summary = [], {}
    for name, entry in report["tasks"].items():
        task = read_json(RUN / entry["path"])
        weight = "owner_equal_weighted" if name == "cat_context" else "clip_weighted"
        selected_key = "nested_selected" if name == "cat_context" else "validation_selected"
        v1_key = "v1_panns" if name == "cat_context" else "v1_" + old_dog["results"][name.removeprefix("dog_")]["primary_family_selected_without_test"]
        models = {}
        for model in [*specs, selected_key, "v1_acoustic", "v1_panns", "training_prior"]:
            metrics = task["model_metrics"][model][weight]
            interval = task["uncertainty"][weight]["intervals"][model]["macro_f1"]
            row = {"task": name, "model_id": model, "weighting": weight,
                   "accuracy": metrics["accuracy"], "clip_accuracy": task["model_metrics"][model]["clip_weighted"]["accuracy"],
                   "macro_f1": metrics["macro_f1"], "macro_f1_ci_low": interval[0], "macro_f1_ci_high": interval[1],
                   "log_loss": metrics["log_loss"], "ece": metrics["ece"]}
            if model in task["neural_seed_stability"]:
                row["seed_macro_f1_sd"] = task["neural_seed_stability"][model]["standard_deviation_population"]["macro_f1"]
            flat.append(row)
            models[model] = row
        comparisons = {}
        with np.load(RUN / "tasks" / name / f"bootstrap_{weight}.npz", allow_pickle=False) as bootstrap:
            metric_names = bootstrap["metric_names"].tolist()
            for first, second in [*pairs, (selected_key, v1_key)]:
                record = {}
                for metric in ("macro_f1", "accuracy", "ece", "log_loss"):
                    column = metric_names.index(metric)
                    differences = bootstrap[first][:, column] - bootstrap[second][:, column]
                    low, high = np.quantile(differences, [.025, .975]).tolist()
                    point = task["model_metrics"][first][weight][metric] - task["model_metrics"][second][weight][metric]
                    record[metric] = {"difference": point, "paired_percentile_95": [low, high],
                                      "interval_excludes_zero": bool(low > 0 or high < 0)}
                comparisons[f"{first}_minus_{second}"] = record
        primary_selections = task["selected_primary_by_fold"]
        worst_groups = {}
        if name == "cat_context":
            for model in specs + [selected_key]:
                by_group = task["model_metrics"][model]["by_group"]
                worst_groups[model] = {"minimum_group_accuracy": min(v["accuracy"] for v in by_group.values()),
                                       "minimum_group_macro_f1": min(v["macro_f1"] for v in by_group.values()),
                                       "note": "some groups lack classes; fixed-three-class group F1 treats absent classes as zero"}
        task_summary[name] = {"models": models, "selected_pipeline": selected_key, "v1_primary_reference": v1_key,
                              "selected_primary_by_fold": primary_selections, "controlled_comparisons": comparisons,
                              "neural_seed_stability": task["neural_seed_stability"], "group_diagnostics": worst_groups,
                              "test_outcome_ranking_is_exploratory_only": sorted(specs, key=lambda key: -models[key]["macro_f1"])}
    output = ROOT / "reports/affect_benchmark_v2_summary.json"
    value = {"schema_version": "affect-benchmark-comparison-summary-v2", "status": "complete", "tasks": task_summary,
             "multiple_comparison_policy": "exploratory prespecified comparison set; intervals are not corrected for multiple comparisons and do not prove a generalizable winner",
             "fine_tuning_performed": False}
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    columns = ["task", "model_id", "weighting", "accuracy", "clip_accuracy", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "log_loss", "ece", "seed_macro_f1_sd"]
    with (ROOT / "reports/affect_benchmark_v2_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps({"summary": str(output), "comparison_rows": len(flat)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

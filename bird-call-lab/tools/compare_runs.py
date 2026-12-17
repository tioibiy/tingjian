"""Select a frozen feature/model run using validation metrics only.

No test fields are accessed. Candidates must share the same data, group split,
training label support and executable inference source. The result pins the
chosen model SHA256 before a separate final-test evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validation_candidate(run):
    run = Path(run).resolve()
    report_file, model_file = run / "report.json", run / "model.joblib"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if report.get("schema") != "birdcall-training-report-v1":
        raise ValueError(f"Unsupported training report: {report_file}")
    actual_model_sha = sha256(model_file)
    if actual_model_sha != report["model_sha256"]:
        raise ValueError(f"Frozen model was modified: {model_file}")
    supported = {task: sorted(label for label, item in report["training_support"][task].items() if item["supported"])
                 for task in ("species", "type")}
    validation = report["validation"]
    values = [float(validation[task]["macro_f1_present_truth_classes"]) for task in ("species", "type")
              if len(supported[task]) >= 2 and validation[task]["count"] > 0]
    if not values:
        raise ValueError(f"Neither task is evaluable on validation: {run}")
    score = sum(values) / len(values)
    if abs(score - report["selection"]["selected_score"]) > 1e-10:
        raise ValueError(f"Validation objective disagrees with frozen selection: {run}")
    index = report["selection"]["selected_candidate_index"]
    config = report["selection"]["candidates"][index]["config"]
    candidate = {"run": str(run), "model_path": str(model_file), "model_sha256": actual_model_sha,
        "report_sha256_at_selection": sha256(report_file), "feature": report["feature_provenance"]["config"]["kind"],
        "validation_selection_score": score,
        "validation_species_accuracy": validation["species"].get("accuracy"),
        "validation_species_macro_f1": validation["species"].get("macro_f1_present_truth_classes"),
        "validation_type_accuracy": validation["type"].get("accuracy"),
        "validation_type_macro_f1": validation["type"].get("macro_f1_present_truth_classes"),
        "validation_joint_accuracy": validation.get("joint_species_and_type_accuracy"),
        "validation_missing_species": validation["species"].get("missing_trained_classes", []),
        "validation_missing_types": validation["type"].get("missing_trained_classes", []),
        "selected_config": config,
        "dataset_identity": report["dataset_identity"], "split_sha256": report["split"]["assignment_sha256"],
        "supported_labels": supported, "inference_source_hashes": report["inference_source_hashes"]}
    return candidate


def compare_runs(runs, output=None):
    candidates = [validation_candidate(run) for run in runs]
    if not candidates:
        raise ValueError("At least one frozen run is required")
    if len({candidate["run"] for candidate in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate run")
    reference = candidates[0]
    for candidate in candidates[1:]:
        for field in ("dataset_identity", "split_sha256", "supported_labels", "inference_source_hashes"):
            if candidate[field] != reference[field]:
                raise ValueError(f"Candidates differ in {field}; cannot compare {reference['run']} with {candidate['run']}")
    # Round only for tie resolution to prevent platform-level floating noise
    # from acting as a scientific preference. Full scores remain in the report.
    candidates.sort(key=lambda c: (-round(c["validation_selection_score"], 12), c["run"].casefold(), c["run"]))
    chosen = candidates[0]
    result = {"schema": "birdcall-validation-selection-v1", "decision_used_test": False,
        "criterion": "Mean validation macro-F1 over evaluable species/type tasks, identical to within-run selection",
        "tie_break": "Scores equal after 12 decimal places: ascending resolved run path, case-insensitive then exact",
        "dataset_identity": reference["dataset_identity"], "split_sha256": reference["split_sha256"],
        "selected_run": chosen["run"], "selected_model_path": chosen["model_path"],
        "selected_model_sha256": chosen["model_sha256"], "selected_feature": chosen["feature"],
        "selected_validation_score": chosen["validation_selection_score"], "selected_config": chosen["selected_config"],
        "candidates": candidates,
        "next_step": "Finalize test exactly once for the selected run; do not revise this decision using test results",
        "limitations": ["Missing validation classes are listed; their recognition quality was not selected or established.",
                        "All candidate comparisons reuse validation; the final test remains necessary."]}
    if output is not None:
        path = Path(output)
        if path.exists():
            raise FileExistsError(f"Selection record already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_runs(args.runs, args.output)
    print("feature     val_species  val_type  val_joint  mean_macro_F1  config")
    for candidate in result["candidates"]:
        formatted = lambda value: "n/a" if value is None else f"{value:.4f}"
        values = [formatted(candidate[key]) for key in ("validation_species_accuracy", "validation_type_accuracy",
                  "validation_joint_accuracy", "validation_selection_score")]
        print(f"{candidate['feature']:<11} {'  '.join(values)}  {json.dumps(candidate['selected_config'], ensure_ascii=False)}")
    print(f"Selected run: {result['selected_run']}")
    print(f"Selected model SHA256: {result['selected_model_sha256']}")
    print(f"Validation-only selection saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()

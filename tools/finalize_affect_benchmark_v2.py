"""Verify preserved baselines and record the completed comparison delivery."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha(path):
    with (ROOT / path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    benchmark = read("runs/affect_benchmark_v2/report.json")
    stress = read("reports/affect_stability_v2/report.json")
    review = read("reports/context_training_review_v2/review_summary.json")
    decision = read("reports/affect_benchmark_v2_conclusion.json")
    summary = read("reports/affect_benchmark_v2_summary.json")
    if benchmark["status"] != "complete" or stress["status"] != "complete" or decision["status"] != "reviewed" or not review["status"].startswith("passed"):
        raise ValueError("Experiment and independent review must be complete")
    original = read("reports/affect_benchmark_v2_initial_state.json")
    for entry in original["files"]:
        if sha(entry["path"]) != entry["sha256"] or (ROOT / entry["path"]).stat().st_size != entry["bytes"]:
            raise ValueError(f"Original artifact changed: {entry['path']}")
    test_path = "reports/unit_tests_affect_benchmark_v2_loopback.log"
    log = (ROOT / test_path).read_text(encoding="utf-8-sig")
    count = int(re.search(r"Ran (\d+) tests", log).group(1))
    skipped = int(re.search(r"OK \(skipped=(\d+)\)", log).group(1))
    if count != 254 or skipped != 7 or "\nFAILED" in log:
        raise ValueError("Expected complete final suite with only seven existing optional-dependency skips")
    evidence = ["runs/affect_benchmark_v2/protocol.json", "runs/affect_benchmark_v2/selection_freeze.json",
                "runs/affect_benchmark_v2/report.json", "reports/affect_stability_v2/report.json",
                "reports/context_training_review_v2/review_summary.json", "reports/context_training_review_v2/stability_feature_review.json",
                "reports/affect_benchmark_v2_summary.json", "reports/affect_benchmark_v2_conclusion.json",
                "reports/模型对照与稳定性实验报告.html", "README.md", test_path]
    selected = {name: task["models"][task["selected_pipeline"]] for name, task in summary["tasks"].items()}
    output = {"schema_version": "animal-affect-benchmark-delivery-v2", "status": "complete_research_comparison_with_limits",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "device": "local_cpu", "gpu_used": False,
              "fine_tuning_performed": False, "decision": decision["decision_title"], "reason": decision["decision_reason"],
              "model_families": 14, "tasks": 5,
              "task_fold_selection_count": len(list((ROOT / "runs/affect_benchmark_v2/tasks").rglob("trained_selection.json"))),
              "selected_numeric_head_artifacts": len(list((ROOT / "runs/affect_benchmark_v2/tasks").rglob("model.json"))),
              "cat_clips": 439, "cat_owner_components": 11, "dog_clips": 1390,
              "prespecified_primary_results": selected,
              "stability_sources": stress["fixed_source_count"], "stability_transforms": 3,
              "stability_prediction_records": stress["predictions_count"],
              "stability_failed_inference_records": stress["failed_inference_records"],
              "clean_prediction_parity_max_abs_error_by_feature": stress["clean_prediction_parity_max_abs_error_by_feature"],
              "previous_artifacts_verified_unchanged": len(original["files"]),
              "tests": {"total": count, "passed": count-skipped, "skipped": skipped, "failed": 0, "errors": 0, "log": test_path,
                        "skip_reason": "Seven pre-existing SA3 tests need optional server-only dependencies; unchanged this iteration."},
              "test_interpretation": "Development comparison on held-out clips already inspected in V1; not new independent confirmation.",
              "intention_model_trained": False,
              "evidence_sha256": {path: sha(path) for path in evidence}}
    destination = ROOT / "reports/affect_training_delivery_v2.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"path": str(destination), "preserved": len(original["files"]), "model_artifacts": output["selected_numeric_head_artifacts"],
                      "tests": output["tests"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

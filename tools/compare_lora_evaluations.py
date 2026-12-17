"""Pair immutable base/LoRA run records and frozen CLAP evaluations.

This reads generated-output reports only, never training/validation/test audio.
All comparisons are descriptive proxies, with no checkpoint or seed selection.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, object_hash, write_json

TRAINED_ORIGINAL_LABELS = ("dog", "cat", "frog", "cricket")
OTHER_ORIGINAL_LABELS = ("cow", "sheep", "pig", "horse", "crow", "rooster", "duck", "cicada")
ADAPTER_FIELDS = {"adapter_path", "adapter_sha256", "adapter_strength"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _unique_by_id(rows, description):
    result = {row["job_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate job IDs in {description}")
    return result


def _load_verified(evaluation_path, run_path):
    evaluation, run = read_json(evaluation_path), read_json(run_path)
    if evaluation.get("schema_version") != "animal-voice-evaluation-v2" or run.get("schema_version") != "animal-voice-run-v1":
        raise ValueError("Unsupported evaluation/run schema")
    if evaluation.get("input_run_sha256") != file_hash(run_path) or run.get("plan_sha256") != object_hash(run["plan"]):
        raise ValueError("Run/plan hash does not match the evaluated source")
    if evaluation.get("status") != "completed" or run.get("status") != "complete":
        raise ValueError("Both generation and evaluation must be complete")
    planned = _unique_by_id(run["plan"]["jobs"], "plan")
    completed = _unique_by_id(run["completed_jobs"], "completed run")
    rows = _unique_by_id(evaluation["results"], "evaluation")
    if set(planned) != set(completed) or set(planned) != set(rows) or run["requested_jobs"] != len(planned):
        raise ValueError("Partial or mismatched job coverage cannot be presented as a full paired comparison")
    for identity, row in rows.items():
        if row.get("status") != "analyzed" or row.get("semantic", {}).get("status") != "scored" or row["semantic"].get("classification", {}).get("status") != "scored":
            raise ValueError(f"Missing actual technical/CLAP result for {identity}")
        if row.get("actual_audio_sha256") != completed[identity]["sha256"] or row.get("recorded_audio_sha256") != completed[identity]["sha256"]:
            raise ValueError(f"Audio integrity mismatch for {identity}")
        if completed[identity].get("seed") != planned[identity]["seed"]:
            raise ValueError(f"Recorded generation seed mismatch for {identity}")
        for key in ("label", "scenario", "prompt"):
            if row.get(key) != planned[identity][key]:
                raise ValueError(f"Evaluation metadata differs from the plan: {identity}, {key}")
        classification = row["semantic"]["classification"]
        if classification.get("target_label") != row["label"] or classification.get("candidate_set_sha256") != evaluation["semantic_evaluation"]["classification"]["candidate_set_sha256"]:
            raise ValueError(f"Classification target/candidate mismatch for {identity}")
    return evaluation, run, planned, rows


def load_paired(base_evaluation_path, lora_evaluation_path, base_run_path, lora_run_path):
    base, base_run, base_jobs, base_rows = _load_verified(base_evaluation_path, base_run_path)
    lora, lora_run, lora_jobs, lora_rows = _load_verified(lora_evaluation_path, lora_run_path)
    if base_jobs != lora_jobs:
        raise ValueError("Paired prompts, labels, scenarios, durations, seeds, or job IDs differ")
    base_config, lora_config = base_run["plan"]["config"], lora_run["plan"]["config"]
    if any(key in base_config for key in ADAPTER_FIELDS) or not lora_config.get("adapter_sha256"):
        raise ValueError("Comparison requires an unadapted base and a pinned LoRA adapter")
    if base_config != {key: value for key, value in lora_config.items() if key not in ADAPTER_FIELDS}:
        raise ValueError("Generation settings differ beyond the LoRA adapter")
    if base_run.get("packages") != lora_run.get("packages"):
        raise ValueError("Generation package versions differ")
    for key in ("files_sha256", "resolved_revision", "effective_config_sha256", "upstream_model_module_sha256"):
        if key not in base_run.get("model", {}) or base_run["model"][key] != lora_run.get("model", {}).get(key):
            raise ValueError(f"Base model provenance differs or is missing: {key}")
    for key in ("analysis_parameters", "evaluator_source_sha256"):
        if base[key] != lora[key]:
            raise ValueError(f"Evaluator mismatch: {key}")
    for key in ("expected_model_sha256", "files_sha256", "packages", "preprocessing", "classification", "device", "cpu_threads"):
        if base["semantic_evaluation"].get(key) != lora["semantic_evaluation"].get(key):
            raise ValueError(f"Semantic evaluator mismatch: {key}")
    pairs = []
    for identity, job in base_jobs.items():
        row = {key: job[key] for key in ("job_id", "label", "scenario", "prompt", "duration_seconds", "seed")}
        for model, values in (("base", base_rows[identity]), ("lora", lora_rows[identity])):
            semantic, technical = values["semantic"], values["technical"]
            classification = semantic["classification"]
            row[model] = {
                "audio_sha256": values["actual_audio_sha256"], "top1_label": classification["top1_label"],
                "target_is_top1": classification["target_is_top1"], "target_rank": classification["target_rank"],
                "target_margin": classification["target_margin"], "target_cosine": classification["target_similarity"],
                "prompt_cosine": semantic["cosine_similarity"],
                "near_full_scale_sample_fraction": technical["near_full_scale_sample_fraction"],
                "overrange_sample_fraction": technical["overrange_sample_fraction"],
                "quality_flags": technical["quality_flags"],
            }
        row["paired_delta_lora_minus_base"] = {key: row["lora"][key] - row["base"][key] for key in ("prompt_cosine", "target_cosine", "target_margin", "near_full_scale_sample_fraction")}
        pairs.append(row)
    return pairs, {
        "base_evaluation": str(base_evaluation_path), "lora_evaluation": str(lora_evaluation_path),
        "base_evaluation_sha256": file_hash(base_evaluation_path), "lora_evaluation_sha256": file_hash(lora_evaluation_path),
        "base_run_sha256": file_hash(base_run_path), "lora_run_sha256": file_hash(lora_run_path),
        "base_config": base_config, "lora_config": lora_config,
        "candidate_set_sha256": base["semantic_evaluation"]["classification"]["candidate_set_sha256"],
        "evaluator_source_sha256": base["evaluator_source_sha256"],
        "verified_generation_provenance": {key: base_run["model"][key] for key in ("files_sha256", "resolved_revision", "effective_config_sha256", "upstream_model_module_sha256")},
        "generation_packages": base_run.get("packages"),
        "generation_seconds": {"base": base_run.get("elapsed_seconds"), "lora": lora_run.get("elapsed_seconds")},
    }


def summarize_pairs(pairs):
    if not pairs:
        raise ValueError("Cannot summarize an empty paired group")
    labels = sorted({row["label"] for row in pairs})
    models = {}
    for model in ("base", "lora"):
        rates = [statistics.mean(row[model]["target_is_top1"] for row in pairs if row["label"] == label) for label in labels]
        models[model] = {
            "matching_top1_clips": sum(row[model]["target_is_top1"] for row in pairs),
            "clip_top1_consistency": statistics.mean(row[model]["target_is_top1"] for row in pairs),
            "macro_top1_consistency": statistics.mean(rates),
            "prompt_cosine_mean": statistics.mean(row[model]["prompt_cosine"] for row in pairs),
            "target_cosine_mean": statistics.mean(row[model]["target_cosine"] for row in pairs),
            "target_margin_mean": statistics.mean(row[model]["target_margin"] for row in pairs),
            "near_full_scale_clips": sum(row[model]["near_full_scale_sample_fraction"] > 0 for row in pairs),
            "overrange_clips": sum(row[model]["overrange_sample_fraction"] > 0 for row in pairs),
            "confusions": [{"target": target, "prediction": prediction, "count": count} for (target, prediction), count in sorted(Counter((row["label"], row[model]["top1_label"]) for row in pairs if not row[model]["target_is_top1"]).items())],
        }
    return {
        "paired_clip_count": len(pairs), "labels": labels, "class_count": len(labels),
        "base": models["base"], "lora": models["lora"],
        "paired_delta_lora_minus_base": {key: models["lora"][key] - models["base"][key] for key in ("matching_top1_clips", "clip_top1_consistency", "macro_top1_consistency", "prompt_cosine_mean", "target_cosine_mean", "target_margin_mean", "near_full_scale_clips", "overrange_clips")},
        "top1_transitions": {"both_match": sum(row["base"]["target_is_top1"] and row["lora"]["target_is_top1"] for row in pairs), "base_only_matches": sum(row["base"]["target_is_top1"] and not row["lora"]["target_is_top1"] for row in pairs), "lora_only_matches": sum(not row["base"]["target_is_top1"] and row["lora"]["target_is_top1"] for row in pairs), "neither_matches": sum(not row["base"]["target_is_top1"] and not row["lora"]["target_is_top1"] for row in pairs)},
        "different_audio_hash_pairs": sum(row["base"]["audio_sha256"] != row["lora"]["audio_sha256"] for row in pairs),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-evaluation", default="reports/sa3_base_benchmark_v1_eval_v2/evaluation.json")
    parser.add_argument("--lora-evaluation", default="reports/sa3_lora_benchmark_v1_eval_v2/evaluation.json")
    parser.add_argument("--base-run", default="runs/sa3_base_benchmark_v1/run.json")
    parser.add_argument("--lora-run", default="runs/sa3_lora_benchmark_v1/run.json")
    parser.add_argument("--include-bird", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if Path(args.output).exists():
        raise ValueError("Comparison output exists; preserve the prior report")
    pairs, evidence = load_paired(args.base_evaluation, args.lora_evaluation, args.base_run, args.lora_run)
    if len(pairs) != 192 or Counter(row["label"] for row in pairs) != Counter({label: 16 for label in TRAINED_ORIGINAL_LABELS + OTHER_ORIGINAL_LABELS}):
        raise ValueError("Original benchmark must contain all 12 labels with 16 paired clips each")
    groups = {"original_12_classes": summarize_pairs(pairs), "exact_training_labels_in_original_benchmark": summarize_pairs([row for row in pairs if row["label"] in TRAINED_ORIGINAL_LABELS]), "other_8_original_task_labels": summarize_pairs([row for row in pairs if row["label"] in OTHER_ORIGINAL_LABELS])}
    sources = {"original_benchmark": evidence}
    if args.include_bird:
        birds, bird_evidence = load_paired("reports/sa3_generic_bird_base_v1_eval_v2/evaluation.json", "reports/sa3_generic_bird_lora_v1_eval_v2/evaluation.json", "runs/sa3_generic_bird_base_v1/run.json", "runs/sa3_generic_bird_lora_v1/run.json")
        if len(birds) != 16 or any(row["label"] != "generic_bird" for row in birds):
            raise ValueError("Bird supplement must contain exactly 16 generic_bird pairs")
        for key in ("base_config", "lora_config", "candidate_set_sha256", "evaluator_source_sha256"):
            if evidence[key] != bird_evidence[key]:
                raise ValueError(f"Supplement and original benchmark differ in {key}")
        groups["generic_bird_supplement"] = summarize_pairs(birds)
        groups["all_5_exact_training_labels_with_supplement"] = summarize_pairs([row for row in pairs if row["label"] in TRAINED_ORIGINAL_LABELS] + birds)
        sources["generic_bird_supplement"] = bird_evidence
        pairs += birds
    report = {
        "schema_version": "animal-voice-paired-comparison-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": sources, "groups": groups,
        "by_label": {label: summarize_pairs([row for row in pairs if row["label"] == label]) for label in sorted({row["label"] for row in pairs})},
        "by_scenario_original_12_classes": {scenario: summarize_pairs([row for row in pairs if row["scenario"] == scenario and row["label"] != "generic_bird"]) for scenario in sorted({row["scenario"] for row in pairs})},
        "pairs": pairs,
        "limitations": ["Descriptive paired proxy metrics only, not human listening results, calibrated probabilities, or a statistical significance claim.", "All original fixed prompt/seed pairs are retained. No seed, checkpoint, or inference-setting selection from test data.", "Other 8 labels were not exact training labels; generic bird training may still transfer to crow/rooster/duck, so they are not wholly unseen acoustic families.", "Generic-bird is an independently frozen coverage supplement and is excluded from the original 12-class macro. The 5-label group is reported separately.", "Near-full-scale samples are an amplitude diagnostic, not proof of audible clipping. Training-label improvement alone does not establish held-out generalization."],
    }
    write_json(args.output, report)
    print(json.dumps({"status": "paired_descriptive_comparison_written", "pairs": len(pairs), "groups": groups, "output": args.output}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

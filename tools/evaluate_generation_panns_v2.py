"""Frozen CPU PANNs semantic audit of the complete V2 cat generation grid.

This measures model activation and proposed event coverage, never naturalness,
metallic timbre, perceptual quality, or species-level biological correctness.
Every requested run is verified in full before inference starts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice import annotation as a
from animal_voice.common import object_hash, safe_data_path
from animal_voice.planning import validate_plan

EXPECTED_GRID = {(duration, seed) for duration in (5, 15, 30) for seed in (17, 29, 43, 71)}
EXPECTED_BENCHMARK_SHA = "f384b5ab7d378364de994d8c537b720e4d39860b73bab455c60cbf6670d6638e"
FROZEN_CONFIG_SHA = "3fa5fc384a87779f0b4d91dcc0d6c83863fe25f71c9f389cee3cec0d08694944"
DEFAULT_RUNS = ("v2_preview_small_base", "v2_preview_small_cfg3", "v2_preview_small_cfg3_steps100")
LIMITATIONS = [
    "PANNs activation and event proposals are semantic proxies, not human accuracy, naturalness, metallic-timbre, or overall quality ratings.",
    "The cat group pools Cat/Purr/Meow/Hiss/Caterwaul by maximum; it does not prove the requested meowing or spacing is acoustically correct.",
    "PANNs was trained using weak clip-level labels; native temporal stride is 0.32s despite a repeated 0.01s export grid.",
    "Other animal labels are unverified off-target proposals, not confirmed wrong species; parent/child categories can overlap.",
    "Scores are not calibrated probabilities. Loudness and any recorded preview constant gain can affect them; no extra normalization is applied here.",
    "The complete declared 12-job grid is evaluated. No threshold fitting, seed selection, or human preference inference occurs.",
    "Run plans and local WAV bytes are verified. Generator weights and unavailable remote raw diagnostic WAVs are not independently reloaded by this evaluator.",
]


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"Invalid numeric field: {name}")
    return float(value)


def audit_run(run_path, config):
    import numpy as np
    import soundfile as sf
    path = Path(run_path).resolve()
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("schema_version") != "animal-voice-run-v1" or run.get("status") != "complete":
        raise ValueError(f"Run is not complete: {path}")
    plan = run["plan"]
    validate_plan(plan)
    if object_hash(plan) != run.get("plan_sha256") or plan["benchmark_sha256"] != EXPECTED_BENCHMARK_SHA:
        raise ValueError("Run plan/hash differs from the frozen V2 cat benchmark")
    if plan["job_count"] != 12 or run.get("requested_jobs") != 12 or len(run.get("completed_jobs", [])) != 12:
        raise ValueError("Every run must contain all 12 requested/completed jobs")
    planned = {job["job_id"]: job for job in plan["jobs"]}
    completed = {job["job_id"]: job for job in run["completed_jobs"]}
    if len(planned) != 12 or len(completed) != 12 or set(planned) != set(completed):
        raise ValueError("Missing, duplicate, or unexpected job IDs")
    if {(job["duration_seconds"], job["seed"]) for job in planned.values()} != EXPECTED_GRID or any(job["label"] != "cat" or job["scenario"] != "spaced" for job in planned.values()):
        raise ValueError("Unexpected task grid or target")
    if run.get("human_quality_confirmed") is True:
        raise ValueError("These unreviewed V2 diagnostics must not claim human quality confirmation")
    model_record = run.get("model", {})
    recorded_revision = model_record.get("resolved_revision", model_record.get("revision"))
    if recorded_revision is not None and recorded_revision != plan["config"]["revision"]:
        raise ValueError("Recorded generation model revision differs from plan")
    items, paths = [], set()
    for job in plan["jobs"]:
        completed_job = completed[job["job_id"]]
        audio_path = safe_data_path(path.parent, completed_job["path"])
        if audio_path in paths:
            raise ValueError("Two jobs reuse the same audio path")
        paths.add(audio_path)
        if not audio_path.is_file() or a.sha256(audio_path) != completed_job.get("sha256"):
            raise ValueError(f"Audio hash mismatch/missing: {job['job_id']}")
        info = a.inspect_wav(audio_path, config)
        if completed_job.get("seed") != job["seed"] or abs(info["duration_seconds"] - job["duration_seconds"]) > 1 / info["sample_rate"]:
            raise ValueError("Completed audio seed/duration differs from plan")
        for key in ("sample_rate", "channels"):
            if completed_job.get(key) != info[key]:
                raise ValueError(f"Recorded {key} differs from WAV")
        if abs(finite_number(completed_job.get("duration_seconds"), "duration_seconds") - info["duration_seconds"]) > 1 / info["sample_rate"]:
            raise ValueError("Recorded duration differs from WAV")
        waveform, rate = sf.read(audio_path, dtype="float32", always_2d=True)
        if waveform.shape != (info["frames"], info["channels"]) or rate != info["sample_rate"] or not np.isfinite(waveform).all():
            raise ValueError("Decoded audio shape/finite validation failed")
        peak = float(np.abs(waveform).max())
        rms = float(np.sqrt(np.mean(waveform.astype("float64") ** 2)))
        for key, actual in (("peak_amplitude", peak), ("rms_amplitude", rms)):
            if key in completed_job and abs(finite_number(completed_job[key], key) - actual) > 1e-6:
                raise ValueError(f"Recorded {key} differs from decoded audio")
        gain_record = {key: completed_job[key] for key in ("preview_constant_gain", "raw_sha256", "raw_peak_amplitude", "raw_overrange_fraction") if key in completed_job}
        if "preview_constant_gain" in gain_record:
            gain = finite_number(gain_record["preview_constant_gain"], "preview_constant_gain")
            if not 0 < gain <= 1:
                raise ValueError("Preview gain must be a positive attenuation or identity")
            raw_peak = finite_number(gain_record.get("raw_peak_amplitude"), "raw_peak_amplitude")
            expected_gain = min(1, .95 / raw_peak) if raw_peak > 0 else 1
            if raw_peak < 0 or abs(gain - expected_gain) > 1e-8 or abs(peak - raw_peak * gain) > 1e-6:
                raise ValueError("Recorded preview constant gain/peak relationship is inconsistent")
            gain_record["verification"] = "recorded_gain_rule_and_decoded_preview_peak_verified; raw_waveform_relation_not_reverified"
        else:
            gain_record["verification"] = "no_preview_gain_field_recorded; no_gain_applied_by_evaluator"
        items.append({"job": job, "completed_job": completed_job, "audio_path": audio_path, "wav": info,
                      "measured_peak_amplitude": peak, "measured_rms_amplitude": rms, "generation_amplitude_processing": gain_record})
    source = run.get("source_diagnostic")
    source_status = {"recorded": source, "local_copy_verified": False, "reason": "Source raw diagnostic not required for playback-file semantic scoring"} if source else None
    if source and isinstance(source.get("path"), str):
        marker = "/runs/"
        if marker in source["path"].replace("\\", "/"):
            relative = "runs/" + source["path"].replace("\\", "/").split(marker, 1)[1]
            local = safe_data_path(ROOT, relative)
            if local.is_file():
                if a.sha256(local) != source.get("sha256"):
                    raise ValueError("Local source diagnostic hash differs from preview provenance")
                source_status = {"recorded": source, "local_copy_verified": True, "local_path": str(local)}
    audit = {"run_path": str(path), "run_sha256": a.sha256(path), "plan_sha256": run["plan_sha256"],
             "benchmark_sha256": plan["benchmark_sha256"], "generation_config_sha256": plan["config_sha256"],
             "all_plan_hashes_verified": True, "complete_grid_verified": True, "all_audio_hashes_verified": True,
             "all_wav_metadata_verified": True, "requested_jobs": 12, "completed_jobs": 12,
             "generation_config": plan["config"], "generation_model_recorded": model_record,
             "source_diagnostic": source_status, "recorded_processing": run.get("processing"), "human_quality_confirmed": False}
    return audit, items


def metrics_from_scores(scores, duration, config):
    import numpy as np
    events = a.segment_scores(scores, duration, config)
    groups = {row["label"]: row for row in config["taxonomy"]}
    animal_labels = [row["label"] for row in config["taxonomy"] if row["category"] == "animal"]
    labels = [row["label"] for row in config["taxonomy"]]
    cat_values = scores[:, labels.index("cat")]
    cat_events = [row for row in events if row["label"] == "cat"]
    off_target = [row for row in events if row["category"] == "animal" and row["label"] != "cat"]
    coverage = sum(row["end_seconds"] - row["start_seconds"] for row in cat_events)
    return {"cat_score_max": float(cat_values.max()), "cat_score_mean": float(cat_values.mean()),
            "cat_detected": bool(cat_events), "cat_event_count": len(cat_events), "cat_coverage_seconds": coverage,
            "cat_coverage_fraction": coverage / duration, "cat_events": cat_events,
            "off_target_animal_labels": sorted({row["label"] for row in off_target}), "off_target_animal_events": off_target,
            "animal_score_max": {label: float(scores[:, labels.index(label)].max()) for label in animal_labels},
            "other_category_events": [row for row in events if row["category"] != "animal"],
            "all_model_events": events}


def summarize(rows):
    if not rows:
        raise ValueError("Cannot summarize empty evaluation")
    return {"count": len(rows), "cat_detected_count": sum(row["cat_detected"] for row in rows),
            "cat_detection_rate": sum(row["cat_detected"] for row in rows) / len(rows),
            "cat_score_max_mean": statistics.mean(row["cat_score_max"] for row in rows),
            "cat_score_max_median": statistics.median(row["cat_score_max"] for row in rows),
            "cat_coverage_fraction_mean": statistics.mean(row["cat_coverage_fraction"] for row in rows),
            "cat_total_coverage_seconds": sum(row["cat_coverage_seconds"] for row in rows),
            "total_audio_seconds": sum(row["duration_seconds"] for row in rows),
            "off_target_animal_clip_count": sum(bool(row["off_target_animal_labels"]) for row in rows),
            "off_target_label_clip_counts": dict(Counter(label for row in rows for label in row["off_target_animal_labels"])),
            "constant_attenuation_clip_count": sum(row["generation_amplitude_processing"].get("preview_constant_gain", 1) < 1 for row in rows)}


def evaluate(audit, items, config, model, indices, provenance, destination):
    import numpy as np
    output = destination / Path(audit["run_path"]).parent.name
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "evaluation.json"
    cached = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else None
    if cached and (cached["audit"]["run_sha256"] != audit["run_sha256"] or cached["evaluator_config_sha256"] != config["_config_sha256"]):
        raise ValueError("Existing output belongs to different run/config; use a fresh output directory")
    rows = []
    cached_rows = {row["job_id"]: row for row in cached.get("rows", [])} if cached else {}
    for index, item in enumerate(items, 1):
        job, completed = item["job"], item["completed_job"]
        duration = item["wav"]["duration_seconds"]
        score_path = output / (job["job_id"] + ".frame_scores.npy")
        start = time.monotonic()
        cached_row = cached_rows.get(job["job_id"])
        if cached_row:
            if cached_row["audio_sha256"] != completed["sha256"] or not score_path.is_file() or a.sha256(score_path) != cached_row["frame_scores_sha256"]:
                raise ValueError("Cached frame score/audio provenance mismatch")
            scores = np.load(score_path, allow_pickle=False)
            preprocessing = cached_row["preprocessing"]
            elapsed = cached_row["inference_seconds"]
        else:
            waveform, preprocessing = a.decode_mono(item["audio_path"], config)
            scores = a.infer_frames(waveform, config, model, indices)[:math.ceil(duration / .01 - 1e-8)]
            np.save(score_path, scores, allow_pickle=False)
            elapsed = time.monotonic() - start
        rows.append({"job_id": job["job_id"], "seed": job["seed"], "duration_seconds": duration, "prompt": job["prompt"],
                     "audio_path": str(item["audio_path"]), "audio_sha256": completed["sha256"], "target_label": "cat",
                     "generation_amplitude_processing": item["generation_amplitude_processing"],
                     "measured_peak_amplitude": item["measured_peak_amplitude"], "measured_rms_amplitude": item["measured_rms_amplitude"],
                     "preprocessing": preprocessing, "inference_seconds": round(elapsed, 6), "frame_scores_sha256": a.sha256(score_path),
                     **metrics_from_scores(scores, duration, config)})
        print(json.dumps({"run": output.name, "completed": index, "total": 12, "job_id": job["job_id"], "cat_detected": rows[-1]["cat_detected"]}), flush=True)
    report = {"schema_version": "animal-voice-generation-panns-v2", "status": "complete", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "audit": audit, "evaluator_config_sha256": config["_config_sha256"], "evaluator_model": provenance,
              "thresholds": config["thresholds"], "taxonomy": config["taxonomy"], "thresholds_changed": False,
              "seed_selection_performed": False, "human_quality_evaluated": False, "additional_amplitude_normalization": False,
              "summary": summarize(rows), "by_duration": {str(seconds): summarize([row for row in rows if row["duration_seconds"] == seconds]) for seconds in (5, 15, 30)},
              "rows": rows, "limitations": LIMITATIONS}
    a._write_json(metadata_path, report)
    return report, metadata_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=Path, help="Repeat for complete 12-job run.json files")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/generation_panns_v2")
    args = parser.parse_args()
    runs = args.run or [ROOT / "runs" / name / "run.json" for name in DEFAULT_RUNS]
    if len({path.resolve().parent.name for path in runs}) != len(runs):
        raise ValueError("Run directory names must be unique")
    config = a.load_config(ROOT / "configs/annotation_panns_calibrated_v1.json")
    if config["_config_sha256"] != FROZEN_CONFIG_SHA:
        raise ValueError("The previously frozen evaluator thresholds/config changed")
    # Validate every planned job and every audio file BEFORE any inference.
    audited = [audit_run(path, config) for path in runs]
    print(json.dumps({"stage": "audit_complete", "runs": len(audited), "verified_jobs": sum(len(items) for _, items in audited)}), flush=True)
    model, indices, provenance = a.load_model(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = [evaluate(audit, items, config, model, indices, provenance, args.output_dir) for audit, items in audited]
    combined = {"schema_version": "animal-voice-generation-panns-comparison-v2", "status": "complete",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "evaluated_run_count": len(reports), "evaluated_job_count": len(reports) * 12,
                "benchmark_sha256": EXPECTED_BENCHMARK_SHA, "evaluator_config_sha256": FROZEN_CONFIG_SHA,
                "evaluator_model": provenance, "all_requested_runs_complete": True, "thresholds_changed": False,
                "seed_selection_performed": False, "human_quality_evaluated": False,
                "runs": [{"run": path.parent.name, "report_path": str(path), "report_sha256": a.sha256(path), "summary": report["summary"], "by_duration": report["by_duration"]} for report, path in reports],
                "limitations": LIMITATIONS}
    a._write_json(args.output_dir / "comparison.json", combined)
    fields = ["run", "job_id", "seed", "duration_seconds", "audio_sha256", "cat_detected", "cat_score_max", "cat_score_mean", "cat_event_count", "cat_coverage_seconds", "cat_coverage_fraction", "off_target_animal_labels", "preview_constant_gain", "raw_sha256", "raw_peak_amplitude"]
    with (args.output_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for report, path in reports:
            for row in report["rows"]:
                writer.writerow({**row, "run": path.parent.name, "off_target_animal_labels": "|".join(row["off_target_animal_labels"]), **row["generation_amplitude_processing"]})
    print(json.dumps({"status": "complete", "jobs": combined["evaluated_job_count"], "summaries": [{"run": row["run"], **row["summary"]} for row in combined["runs"]]}), flush=True)


if __name__ == "__main__":
    main()

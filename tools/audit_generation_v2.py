"""Audit existing windows and previews without rerunning a model or changing sources."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from generation_v2_validation import (finite_number, load_diagnostic, read_verified_audio,
                                      unique_by_job, validate_metrics, window_layout)
from animal_voice.common import file_hash, object_hash, safe_data_path, write_json
from animal_voice.planning import validate_plan


TIMING_NOTE = "diagnostic_job_seconds includes inference, diagnostics, statistics, and audio writes; it is not pure generation time or RTF."


def source_path(value, source_root=None):
    path = Path(value)
    if source_root is None:
        return path.resolve()
    # Relocation changes only how existing files are located; original source
    # bytes and hashes remain mandatory and their saved paths are not rewritten.
    if path.name not in {"run.json", "diagnostic.json"}:
        raise ValueError("Unexpected relocated diagnostic filename")
    return safe_data_path(source_root, path.parent.name + "/" + path.name)


def audit_evaluation(evaluation_path, source_root=None):
    evaluation_path = Path(evaluation_path).resolve()
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8-sig"))
    if evaluation.get("status") != "complete" or evaluation.get("window_seconds") != 5 or evaluation.get("stride_seconds") != 5:
        raise ValueError("Expected a completed full-coverage five-second window evaluation")
    runs = evaluation.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Evaluation has no runs")
    verified, summaries = {}, []
    for run in runs:
        source, diagnostic, rows = load_diagnostic(source_path(run["source"], source_root))
        source_sha = file_hash(source)
        if source in verified or source_sha != run.get("source_sha256") or object_hash(run.get("config")) != object_hash(diagnostic["config"]):
            raise ValueError("Evaluation source identity/hash/config mismatch or duplicate source")
        clips = unique_by_job(run.get("clips"))
        if set(clips) != {row["job"]["job_id"] for row in rows}:
            raise ValueError("Evaluated clips do not exactly cover the diagnostic plan")
        coverage_rows = []
        for row in rows:
            job = row["job"]
            clip = clips[job["job_id"]]
            if object_hash(clip["job"]) != object_hash(job):
                raise ValueError("Evaluation clip metadata differs from original plan")
            _, audio, rate, artifact = read_verified_audio(source, row)
            if clip.get("raw_sha256") != artifact["sha256"]:
                raise ValueError("Evaluation raw audio hash mismatch")
            validate_metrics(clip.get("metrics", {}), artifact)
            layout, coverage = window_layout(len(audio), rate)
            windows = clip.get("windows")
            if not isinstance(windows, list) or len(windows) != len(layout):
                raise ValueError("Evaluation omitted or duplicated a planned window")
            for window, expected in zip(windows, layout):
                for field in ("start_seconds", "end_seconds"):
                    if abs(finite_number(window.get(field), field) - expected[field]) > 1e-10:
                        raise ValueError("Evaluation windows have a gap, overlap, wrong order, or wrong tail")
                for field in ("start_frame", "end_frame", "frames", "source_sample_rate", "partial_tail"):
                    if field in window and window[field] != expected[field]:
                        raise ValueError("Evaluation window frame metadata mismatch")
                if window.get("status") != "scored" or window.get("prompt") != job["prompt"] or window.get("classification", {}).get("target_label") != job["label"]:
                    raise ValueError("Window is unscored or attributed to the wrong task")
                cosine = finite_number(window.get("cosine_similarity"), "window cosine")
                if not -1.000001 <= cosine <= 1.000001:
                    raise ValueError("Window cosine is outside its valid range")
                target_rate = window.get("sample_rate")
                if isinstance(target_rate, bool) or not isinstance(target_rate, int) or target_rate <= 0:
                    raise ValueError("Scoring sample rate is invalid")
                if window.get("resampled_frames") != math.ceil(expected["frames"] * target_rate / rate):
                    raise ValueError("Scored window sample count differs from its complete interval")
            if abs(finite_number(clip.get("mean_prompt_cosine"), "mean cosine") - sum(w["cosine_similarity"] for w in windows) / len(windows)) > 1e-10:
                raise ValueError("Stored mean does not include every window")
            if "coverage" in clip and clip["coverage"] != coverage:
                raise ValueError("Stored clip coverage metadata is inconsistent")
            coverage_rows.append({"job_id": job["job_id"], "raw_sha256": artifact["sha256"], "sample_rate": rate, "channels": audio.shape[1], **coverage})
        summary = {"source": str(source), "recorded_source": run["source"], "source_sha256": source_sha, "plan_sha256": diagnostic["plan_sha256"],
                   "expected_jobs": len(rows), "verified_jobs": len(coverage_rows),
                   "expected_frames": sum(row["expected_frames"] for row in coverage_rows),
                   "covered_frames": sum(row["covered_frames"] for row in coverage_rows),
                   "window_count": sum(row["window_count"] for row in coverage_rows), "clips": coverage_rows}
        summaries.append(summary)
        verified[source] = (diagnostic, rows)
    return evaluation, verified, summaries


def audit_preview(preview_path, verified, source_root=None):
    import numpy as np
    import soundfile as sf
    preview_path = Path(preview_path).resolve()
    preview = json.loads(preview_path.read_text(encoding="utf-8-sig"))
    if preview.get("status") != "complete" or object_hash(preview.get("plan")) != preview.get("plan_sha256"):
        raise ValueError("Preview is incomplete or its plan hash is invalid")
    validate_plan(preview["plan"])
    source = source_path(preview.get("source_diagnostic", {}).get("path", ""), source_root)
    if source not in verified or preview["source_diagnostic"].get("sha256") != file_hash(source):
        raise ValueError("Preview source is missing from the audited evaluation or has changed")
    diagnostic, rows = verified[source]
    if object_hash(preview["plan"]["jobs"]) != object_hash(diagnostic["plan"]["jobs"]):
        raise ValueError("Preview plan does not preserve every original job and metadata")
    config = dict(diagnostic["config"], experiment_name=preview["plan"]["config"].get("experiment_name"))
    config.setdefault("max_duration_seconds", 30)
    config.setdefault("model_id", config.get("model_repo"))
    config.setdefault("negative_prompt", "")
    if object_hash(config) != object_hash(preview["plan"]["config"]):
        raise ValueError("Preview configuration differs from diagnostic parameters")
    completed = preview.get("completed_jobs")
    if not isinstance(completed, list) or len(completed) != len(rows) or preview.get("requested_jobs") != len(rows):
        raise ValueError("Preview result count does not cover every diagnostic job")
    by_id = {}
    for item in completed:
        identity = item.get("job_id")
        if identity in by_id:
            raise ValueError("Preview contains a duplicate completed job")
        by_id[identity] = item
    if set(by_id) != {row["job"]["job_id"] for row in rows}:
        raise ValueError("Preview completed job IDs differ from the original plan")
    clips = []
    for row in rows:
        job = row["job"]
        if set(job) & {"num_inference_steps", "guidance_scale", "chunked_decode"}:
            raise ValueError("Preview cannot represent per-job generation overrides")
        item = by_id[job["job_id"]]
        _, raw, rate, artifact = read_verified_audio(source, row)
        path = safe_data_path(preview_path.parent, item.get("path"))
        if file_hash(path) != item.get("sha256") or item.get("raw_sha256") != artifact["sha256"]:
            raise ValueError("Preview file/raw hashes differ from recorded artifacts")
        audio, preview_rate = sf.read(path, dtype="float32", always_2d=True)
        expected_gain = min(1., .95 / max(float(np.abs(raw).max()), 1e-12))
        if preview_rate != rate or audio.shape != raw.shape or not np.isfinite(audio).all() or not np.array_equal(audio, raw * expected_gain):
            raise ValueError("Preview is not the complete raw audio with the documented single gain")
        if item.get("seed") != job["seed"] or item.get("sample_rate") != rate or item.get("channels") != raw.shape[1] or item.get("duration_seconds") != len(raw) / rate or item.get("preview_constant_gain") != expected_gain:
            raise ValueError("Preview metadata differs from the verified audio/job")
        elapsed = row["elapsed_seconds"]
        if "diagnostic_job_seconds" in item and item["diagnostic_job_seconds"] != elapsed:
            raise ValueError("Corrected diagnostic timing differs from original source")
        if "generation_seconds" in item and item["generation_seconds"] not in {elapsed, row.get("generation_seconds", elapsed)}:
            raise ValueError("Legacy timing does not match the diagnostic being corrected")
        if "real_time_factor" in item and item["real_time_factor"] != item.get("generation_seconds", elapsed) / job["duration_seconds"]:
            raise ValueError("Legacy RTF does not match the known diagnostic timing")
        for field in ("generation_timing_scope", "generation_metadata"):
            if field in item and object_hash(item[field]) != object_hash(row.get(field)):
                raise ValueError(f"Preview {field} differs from its original source")
        if "diagnostic_job_seconds" not in item and "generation_seconds" not in item:
            raise ValueError("Preview has no traceable diagnostic timing")
        clips.append({"job_id": job["job_id"], "path": item["path"], "sha256": item["sha256"], "raw_sha256": artifact["sha256"],
                      "frames": len(raw), "sample_rate": rate, "channels": raw.shape[1], "diagnostic_job_seconds": elapsed})
    return preview, {"path": str(preview_path), "sha256_before": file_hash(preview_path), "source": str(source), "verified_jobs": len(clips), "clips": clips}


def audit(evaluation_path, previews, *, correct_preview_timing=False, source_root=None):
    evaluation_path = Path(evaluation_path).resolve()
    before = file_hash(evaluation_path)
    _, verified, summaries = audit_evaluation(evaluation_path, source_root)
    paths = [Path(path).resolve() for path in previews]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Preview paths must be nonempty and unique")
    audited = [(path, *audit_preview(path, verified, source_root)) for path in paths]
    sources = [Path(summary["source"]) for _, _, summary in audited]
    if len(set(sources)) != len(sources) or set(sources) != set(verified):
        raise ValueError("Preview set and evaluation run set must cover each other exactly")
    if file_hash(evaluation_path) != before or any(file_hash(Path(summary["source"])) != summary["source_sha256"] for summary in summaries):
        raise ValueError("Source evidence changed during the audit")
    # No mutation is possible until every source, window, and preview has passed.
    if correct_preview_timing:
        for path, _, summary in audited:
            if file_hash(path) != summary["sha256_before"]:
                raise ValueError("Preview metadata changed during the audit")
        for path, preview, summary in audited:
            updated = deepcopy(preview)
            timings = {row["job_id"]: row["diagnostic_job_seconds"] for row in summary["clips"]}
            originals = {row["job"]["job_id"]: row for row in verified[Path(summary["source"])][1]}
            for item in updated["completed_jobs"]:
                item.pop("generation_seconds", None)
                item.pop("real_time_factor", None)
                item["diagnostic_job_seconds"] = timings[item["job_id"]]
                for field in ("generation_seconds", "generation_timing_scope", "generation_metadata"):
                    if field in originals[item["job_id"]]:
                        item[field] = deepcopy(originals[item["job_id"]][field])
            updated["timing_note"] = TIMING_NOTE
            if updated != preview:
                backup = path.with_name("run.before_timing_correction." + summary["sha256_before"][:16] + ".json")
                if backup.exists() and file_hash(backup) != summary["sha256_before"]:
                    raise ValueError("Timing correction backup already exists with other content")
                if not backup.exists():
                    backup.write_bytes(path.read_bytes())
                write_json(path, updated)
                summary["backup"] = str(backup)
            summary["sha256_after"] = file_hash(path)
    return {"schema_version": "animal-voice-generation-v2-audit-v1", "status": "passed",
            "created_at": datetime.now(timezone.utc).isoformat(), "model_inference_rerun": False,
            "evaluation_path": str(evaluation_path), "evaluation_sha256": before,
            "source_root_override": str(Path(source_root).resolve()) if source_root else None,
            "source_diagnostics_unchanged": True, "preview_timing_corrected": correct_preview_timing,
            "expected_jobs": sum(run["expected_jobs"] for run in summaries),
            "verified_jobs": sum(run["verified_jobs"] for run in summaries),
            "expected_frames": sum(run["expected_frames"] for run in summaries),
            "covered_frames": sum(run["covered_frames"] for run in summaries),
            "verified_windows": sum(run["window_count"] for run in summaries), "runs": summaries,
            "previews": [summary for _, _, summary in audited]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--preview", action="append", required=True, help="A preview run.json; include every evaluated run exactly once")
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-root", help="Locate read-only copies under this runs directory; saved evidence paths and hashes are preserved")
    parser.add_argument("--correct-preview-timing", action="store_true", help="After the complete audit, back up and correct only preview timing metadata")
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    result = audit(args.evaluation, args.preview, correct_preview_timing=args.correct_preview_timing, source_root=args.source_root)
    write_json(destination, result)
    print(json.dumps({key: result[key] for key in ("status", "expected_jobs", "verified_jobs", "verified_windows", "expected_frames", "covered_frames", "preview_timing_corrected")}), flush=True)

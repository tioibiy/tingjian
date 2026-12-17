"""Strict, model-free validation shared by diagnostic export and evaluation."""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.benchmark import validate_jobs
from animal_voice.common import file_hash, object_hash, safe_data_path


def finite_number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def unique_by_job(rows, field="job"):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Completed jobs must be a nonempty list")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(field), dict):
            raise ValueError("Each completed row must contain its complete job metadata")
        identity = row[field].get("job_id")
        if not isinstance(identity, str) or identity in indexed:
            raise ValueError("Completed job IDs must be unique")
        indexed[identity] = row
    return indexed


def validate_diagnostic(report):
    if not isinstance(report, dict) or report.get("status") != "complete":
        raise ValueError("Only completed diagnostics are accepted")
    if report.get("schema_version") not in {"animal-voice-raw-capture-v2", "animal-voice-candidate-run-v2"}:
        raise ValueError("Unsupported diagnostic schema")
    plan = report.get("plan")
    if not isinstance(plan, dict) or object_hash(plan) != report.get("plan_sha256"):
        raise ValueError("Original diagnostic plan_sha256 mismatch")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("Original plan must contain a jobs list")
    validate_jobs(jobs)
    indexed = unique_by_job(report.get("completed_jobs"))
    if set(indexed) != {job["job_id"] for job in jobs}:
        raise ValueError("Completed jobs do not exactly cover the original plan")
    config = report.get("config")
    if not isinstance(config, dict):
        raise ValueError("Diagnostic configuration is missing")
    for job in jobs:
        row = indexed[job["job_id"]]
        if object_hash(row["job"]) != object_hash(job):
            raise ValueError(f"Completed job metadata differs from original plan: {job['job_id']}")
        if finite_number(row.get("elapsed_seconds"), "diagnostic elapsed_seconds") < 0:
            raise ValueError("Diagnostic elapsed_seconds cannot be negative")
        if "generation_seconds" in row:
            seconds = finite_number(row["generation_seconds"], "generation_seconds")
            if not 0 <= seconds <= row["elapsed_seconds"] + 1e-6 or not isinstance(row.get("generation_timing_scope"), str) or not row["generation_timing_scope"].strip():
                raise ValueError("A separate generation timer requires its measured scope and a valid duration")
        if "generation_metadata" in row:
            if not isinstance(row["generation_metadata"], dict):
                raise ValueError("Generation metadata must be an object")
            object_hash(row["generation_metadata"])
        if config.get("backend") == "stable-audio-3":
            expected = {"prompt": job["prompt"], "negative_prompt": config.get("negative_prompt") or None,
                        "duration": job["duration_seconds"], "steps": job.get("num_inference_steps", config.get("num_inference_steps")),
                        "cfg_scale": job.get("guidance_scale", config.get("guidance_scale")), "seed": job["seed"], "batch_size": 1}
            if "chunked_decode" in job:
                expected["chunked_decode"] = job["chunked_decode"]
            if object_hash(row.get("effective_generate_kwargs")) != object_hash(expected):
                raise ValueError(f"Effective generation parameters differ from plan/config: {job['job_id']}")
        raw_artifact(row)
    return [indexed[job["job_id"]] for job in jobs]


def load_diagnostic(source):
    source = Path(source).resolve()
    report = json.loads(source.read_text(encoding="utf-8-sig"))
    return source, report, validate_diagnostic(report)


def raw_artifact(row):
    artifacts = row.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ValueError("Artifact records must be an object")
    direct, nested = row.get("raw_decoder"), artifacts.get("raw_decoder")
    if direct is not None and nested is not None and object_hash(direct) != object_hash(nested):
        raise ValueError("Conflicting raw decoder artifact records")
    artifact = direct if direct is not None else nested
    if not isinstance(artifact, dict):
        raise ValueError("Missing raw decoder artifact")
    return artifact


def read_verified_audio(source, row):
    import numpy as np
    import soundfile as sf
    source = Path(source).resolve()
    job, artifact = row["job"], raw_artifact(row)
    directory = safe_data_path(source.parent, job["job_id"])
    path = safe_data_path(directory, artifact.get("file"))
    if not path.is_file() or file_hash(path) != artifact.get("sha256"):
        raise ValueError(f"Diagnostic audio path/hash mismatch: {job['job_id']}")
    for field in ("sample_rate", "channels", "frames"):
        if isinstance(artifact.get(field), bool) or not isinstance(artifact.get(field), int) or artifact[field] <= 0:
            raise ValueError(f"Artifact {field} must be a positive integer")
    rate, channels, frames = (artifact[field] for field in ("sample_rate", "channels", "frames"))
    expected_frames = int(job["duration_seconds"] * rate)
    if frames != expected_frames:
        raise ValueError(f"Artifact frame count differs from requested duration: {job['job_id']}")
    if abs(finite_number(artifact.get("duration_seconds"), "artifact duration") - frames / rate) > 1e-9:
        raise ValueError("Artifact duration differs from its frames/sample_rate")
    for field in ("sample_rate", "channels", "frames"):
        if field in job and job[field] != artifact[field]:
            raise ValueError(f"Job/artifact {field} mismatch")
    if "finite" in artifact and artifact["finite"] is not True:
        raise ValueError("Artifact declares nonfinite audio")
    metadata = sf.info(path)
    if (metadata.frames, metadata.samplerate, metadata.channels) != (frames, rate, channels):
        raise ValueError(f"Actual frames/sample_rate/channels differ from artifact: {job['job_id']}")
    if metadata.format != "WAV" or metadata.subtype != artifact.get("subtype"):
        raise ValueError("Actual audio format/subtype differs from artifact")
    audio, actual_rate = sf.read(path, dtype="float32", always_2d=True)
    if actual_rate != rate or audio.shape != (frames, channels) or not np.isfinite(audio).all():
        raise ValueError(f"Decoded audio shape/rate/finite check failed: {job['job_id']}")
    return path, audio, rate, artifact


def window_layout(frames, rate, window_seconds=5):
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (frames, rate, window_seconds)):
        raise ValueError("Window frame counts/rate/seconds must be positive integers")
    size = rate * window_seconds
    windows = [{"start_frame": start, "end_frame": min(start + size, frames),
                "frames": min(size, frames - start), "source_sample_rate": rate,
                "start_seconds": start / rate, "end_seconds": min(start + size, frames) / rate,
                "partial_tail": frames - start < size}
               for start in range(0, frames, size)]
    covered = sum(window["frames"] for window in windows)
    if covered != frames:
        raise ValueError("Window layout does not cover every frame")
    coverage = {"expected_frames": frames, "covered_frames": covered,
                "window_count": len(windows), "full_window_count": sum(not row["partial_tail"] for row in windows),
                "partial_tail_frames": frames % size, "partial_tail_included": bool(frames % size),
                "contiguous_nonoverlapping": True, "all_frames_covered": True}
    return windows, coverage


def validate_metrics(metrics, artifact):
    if metrics.get("finite") is not True or metrics.get("nonfinite_samples") != 0:
        raise ValueError("Audio analysis did not confirm finite values")
    for field in ("frames", "sample_rate", "channels"):
        if metrics.get(field) != artifact[field]:
            raise ValueError(f"Audio analysis {field} differs from verified artifact")
    if abs(finite_number(metrics.get("duration_seconds"), "analysis duration") - artifact["frames"] / artifact["sample_rate"]) > 1e-9:
        raise ValueError("Audio analysis duration differs from verified artifact")
    if set(metrics.get("quality_flags", [])) & {"duration_mismatch", "sample_rate_mismatch", "non_finite_samples"}:
        raise ValueError("Audio analysis reports an invalid duration/rate/value")

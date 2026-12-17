"""Read-only, offline audit of this project's generated experiment artifacts.

No models are loaded, no network requests are made, and no source artifacts are
modified. Only the requested JSON audit report is written. Active runs and
references absent from a copied workspace are reported separately from corrupt
completed artifacts. Large model weights are not rehashed unless requested.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
import struct


SCHEMA = "animal-voice-artifact-audit-v1"
ACTIVE = {"planned", "planned_not_generated", "loading", "running", "generating", "training", "pending", "starting"}
SPLITS = {"train", "validation", "test"}
SHA256 = re.compile(r"[0-9a-f]{64}")
LIMITATIONS = [
    "Artifact integrity does not establish perceptual quality, species authenticity, or scientific improvement.",
    "FSD50K uploader-disjoint project holdouts are not established to be unseen by the pretrained generator or evaluator; pretraining overlap remains unknown.",
    "Formal FSD50K labels and templated prompts remain weak labels until documented human listening review. Collection tags are not promoted to verified truth.",
    "Exact hash/decoded-PCM isolation does not rule out near duplicates, excerpts of a longer recording, or related recordings by different uploaders.",
    "CLAP similarity and class ranking are model-dependent proxies, not probabilities or human quality judgments; prompt choice and shared pretraining can bias them.",
    "Small pilot data, fixed highest-energy crops, one adaptation seed, and incomplete blinded listening do not support a general claim of improvement.",
    "Successful checkpoint serialization does not itself prove interruption/restart recovery or bitwise reproducibility.",
]


def object_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def wav_info(path):
    """Parse RIFF PCM/IEEE-float WAV without importing audio/GPU packages."""
    size = path.stat().st_size
    fmt = None
    data_sizes, pcm_digest = [], hashlib.sha256()
    with path.open("rb") as stream:
        head = stream.read(12)
        if len(head) != 12 or head[:4] != b"RIFF" or head[8:] != b"WAVE":
            raise ValueError("Expected a RIFF/WAVE file")
        declared_end = struct.unpack_from("<I", head, 4)[0] + 8
        if declared_end > size:
            raise ValueError("Truncated RIFF container")
        while stream.tell() + 8 <= declared_end:
            chunk, length = struct.unpack("<4sI", stream.read(8))
            start = stream.tell()
            if start + length > declared_end:
                raise ValueError("Truncated WAV chunk")
            if chunk == b"fmt ":
                if length < 16 or length > 4096:
                    raise ValueError("Invalid WAV format chunk")
                raw = stream.read(length)
                code, channels, rate, byte_rate, block, bits = struct.unpack_from("<HHIIHH", raw)
                if code == 0xFFFE and length >= 40:
                    code = struct.unpack_from("<H", raw, 24)[0]
                if code not in (1, 3) or not channels or not rate or bits % 8 or block != channels * bits // 8 or byte_rate != rate * block:
                    raise ValueError("Unsupported or inconsistent PCM/float WAV format")
                fmt = {"format_code": code, "sample_rate": rate, "channels": channels, "bits_per_sample": bits, "block_align": block}
            elif chunk == b"data":
                remaining = length
                while remaining:
                    block_data = stream.read(min(1024 * 1024, remaining))
                    if not block_data:
                        raise ValueError("Truncated WAV frame data")
                    pcm_digest.update(block_data)
                    remaining -= len(block_data)
                data_sizes.append(length)
            stream.seek(start + length + (length % 2))
    if fmt is None or not data_sizes or not sum(data_sizes) or sum(data_sizes) % fmt["block_align"]:
        raise ValueError("Missing/unaligned WAV frame data")
    frames = sum(data_sizes) // fmt["block_align"]
    return dict(fmt, frames=frames, duration_seconds=frames / fmt["sample_rate"], pcm_sha256=pcm_digest.hexdigest())


class Auditor:
    def __init__(self, root, recorded_roots=(), hash_model_weights=False):
        self.root = Path(root).resolve()
        self.recorded_roots = [str(value).replace("\\", "/").rstrip("/") for value in recorded_roots]
        self.hash_model_weights = hash_model_weights
        self.findings, self.inventory = [], {}
        self.runs, self.evaluations, self.datasets, self.training, self.references = [], [], [], [], []
        self.json_cache, self.hash_cache, self.audio_cache = {}, {}, {}

    def relative(self, path):
        return Path(path).resolve().relative_to(self.root).as_posix()

    def finding(self, severity, code, artifact, detail, **evidence):
        self.findings.append(dict(severity=severity, code=code, artifact=str(artifact), detail=detail, **evidence))

    def resolve(self, reference, base=None):
        if not isinstance(reference, str) or not reference.strip() or "\x00" in reference:
            raise ValueError("Missing or invalid artifact path")
        normalized = reference.replace("\\", "/")
        for prefix in self.recorded_roots:
            if normalized == prefix or normalized.startswith(prefix + "/"):
                normalized = normalized[len(prefix):].lstrip("/")
                base = self.root
                break
        candidate = Path(normalized)
        if PureWindowsPath(normalized).drive and not candidate.is_absolute():
            return None
        candidate = (candidate if candidate.is_absolute() else (base or self.root) / candidate).resolve()
        if not candidate.is_relative_to(self.root):
            return None
        return candidate

    def hash(self, path, kind="artifact", force=False):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Refusing to read outside project root")
        stat = path.stat()
        fingerprint = (str(path), stat.st_size, stat.st_mtime_ns)
        if force or fingerprint not in self.hash_cache:
            self.hash_cache[fingerprint] = file_hash(path)
        value = self.hash_cache[fingerprint]
        self.inventory[self.relative(path)] = {"path": self.relative(path), "kind": kind, "bytes": stat.st_size, "sha256": value, "verification": "read_and_hashed"}
        return value

    def read_json(self, path):
        key = self.hash(path, "json_record")
        if key not in self.json_cache:
            self.json_cache[key] = json.loads(path.read_text(encoding="utf-8-sig"))
        return self.json_cache[key]

    def read_rows(self, path):
        self.hash(path, "dataset_manifest")
        rows = []
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Manifest line {number} is not an object")
                rows.append(row)
        return rows

    def source_constant(self, relative, name):
        """Read a literal contract without importing or executing project code."""
        path = self.resolve(relative)
        if path is None or not path.is_file():
            raise ValueError(f"Contract source file is missing: {relative}")
        self.hash(path, "contract_source")
        for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                return ast.literal_eval(node.value)
        raise ValueError(f"Literal contract {name} not found in {relative}")

    def check_hash(self, path, expected, artifact, code, kind="artifact"):
        actual = self.hash(path, kind)
        if not isinstance(expected, str) or not SHA256.fullmatch(expected) or actual != expected:
            self.finding("error", code, artifact, "Recorded SHA256 does not match file bytes", expected=expected, actual=actual, path=self.relative(path))
        return actual

    def audio(self, reference, base, expected, artifact, recorded=None):
        path = self.resolve(reference, base)
        if path is None:
            self.finding("deferred", "external_audio_not_read", artifact, "Audio reference is outside this project copy; run audit on its owning workspace or provide --recorded-root", reference=reference)
            return None
        if not path.is_file():
            self.finding("error", "completed_audio_missing", artifact, "A manifest-declared completed audio file is missing", path=self.relative(path))
            return None
        sha = self.check_hash(path, expected, artifact, "audio_hash_mismatch", "audio")
        if sha not in self.audio_cache:
            self.audio_cache[sha] = wav_info(path)
        info = dict(self.audio_cache[sha], sha256=sha, path=self.relative(path))
        if recorded:
            for key in ("sample_rate", "channels"):
                if key in recorded and recorded[key] != info[key]:
                    self.finding("error", "audio_metadata_mismatch", artifact, f"Recorded {key} differs from WAV", recorded=recorded[key], actual=info[key])
            if "duration_seconds" not in recorded:
                self.finding("error", "audio_duration_missing", artifact, "Completed audio lacks recorded duration")
            else:
                duration = recorded["duration_seconds"]
                if not isinstance(duration, (int, float)) or not math.isfinite(duration) or abs(duration - info["duration_seconds"]) > max(1 / info["sample_rate"], 1e-6):
                    self.finding("error", "audio_duration_mismatch", artifact, "Recorded duration differs from complete WAV frame count", recorded=duration, actual=info["duration_seconds"])
        return info

    def audit_model(self, provenance, config, artifact):
        if not isinstance(provenance, dict) or not provenance.get("resolved_revision"):
            self.finding("error", "model_provenance_missing", artifact, "Generated/trained artifact has no resolved model revision")
            return
        if config.get("revision") and config["revision"] != "resolved-by-upstream" and provenance["resolved_revision"] != config["revision"]:
            self.finding("error", "model_revision_mismatch", artifact, "Recorded model revision differs from requested config")
        if bool(config.get("adapter_path")) != bool(provenance.get("adapter")):
            self.finding("error", "adapter_presence_mismatch", artifact, "Requested adapter presence and recorded loaded adapter presence differ")
        if not config.get("local_model_dir"):
            self.finding("warning", "nonlocal_model_provenance_not_rechecked", artifact, "Only recorded model provenance was inspected for this backend")
            return
        root = self.resolve(config["local_model_dir"])
        if root is None or not root.is_dir():
            self.finding("deferred", "model_copy_absent", artifact, "Model files are not present in this project copy")
            return
        manifest_path, model_config_path = root / "download_manifest.json", root / "model_config.json"
        if not manifest_path.is_file() or not model_config_path.is_file():
            self.finding("error", "model_config_provenance_missing", artifact, "Local model requires its publisher download manifest and model_config.json")
            return
        manifest = self.read_json(manifest_path)
        if manifest.get("revision") != provenance["resolved_revision"] or manifest.get("repo") != provenance.get("source_repo"):
            self.finding("error", "model_source_mismatch", artifact, "Download manifest and experiment model source/revision differ")
        recorded_hashes = provenance.get("files_sha256", {})
        for entry in manifest.get("files", []):
            name = entry.get("file", "")
            path = self.resolve(name, root)
            if path is None or not path.is_relative_to(root):
                self.finding("error", "model_path_escape", artifact, "Model manifest path escapes its model directory", reference=name)
                continue
            if not path.is_file():
                self.finding("error", "model_file_missing", artifact, "Publisher manifest file is absent", path=self.relative(path))
                continue
            if recorded_hashes.get(name) != entry.get("sha256"):
                self.finding("error", "model_recorded_hash_mismatch", artifact, "Experiment and download manifest record different hashes", file=name)
            if path.stat().st_size != entry.get("bytes"):
                self.finding("error", "model_size_mismatch", artifact, "Model file size differs from publisher download record", file=name)
            is_weight = path.suffix.lower() in {".safetensors", ".bin", ".pt", ".ckpt"}
            if self.hash_model_weights or not is_weight:
                self.check_hash(path, entry.get("sha256"), artifact, "model_file_hash_mismatch", "model_file")
            else:
                self.inventory[self.relative(path)] = {"path": self.relative(path), "kind": "model_weight", "bytes": path.stat().st_size, "recorded_sha256": entry.get("sha256"), "verification": "size_and_recorded_provenance_only_not_rehashed"}
        if "model_config.json" not in recorded_hashes:
            self.finding("error", "model_config_hash_missing", artifact, "Experiment lacks the original model config hash")
        effective = copy.deepcopy(self.read_json(model_config_path))
        for override in provenance.get("config_overrides", []):
            if override.get("field") != "t5gemma.repo_id":
                self.finding("warning", "unhandled_config_override", artifact, "Effective config hash could not be reconstructed for an unknown override", override=override)
                break
            matched = [item for item in effective.get("model", {}).get("conditioning", {}).get("configs", []) if item.get("type") == "t5gemma"]
            if len(matched) != 1 or matched[0]["config"].get("repo_id") != override.get("original"):
                self.finding("error", "model_override_source_mismatch", artifact, "Recorded config override does not match the publisher config")
                break
            matched[0]["config"]["repo_id"] = override.get("effective")
        else:
            if provenance.get("effective_config_sha256") != object_hash(effective):
                self.finding("error", "effective_model_config_mismatch", artifact, "Effective config hash does not match original config plus recorded overrides")
        adapter = provenance.get("adapter")
        if adapter:
            path = self.resolve(adapter.get("path"))
            if path is None:
                self.finding("deferred", "adapter_copy_absent", artifact, "Adapter path belongs to another workspace copy")
            elif not path.is_file():
                self.finding("error", "adapter_missing", artifact, "Recorded inference adapter does not exist")
            else:
                self.check_hash(path, adapter.get("sha256"), artifact, "adapter_hash_mismatch", "adapter")
            if config.get("adapter_sha256") != adapter.get("sha256") or config.get("adapter_strength", 1.0) != adapter.get("strength", 1.0):
                self.finding("error", "adapter_config_mismatch", artifact, "Requested and recorded adapter hash/strength differ")

    def audit_run(self, path):
        record = self.read_json(path)
        artifact = self.relative(path)
        status = record.get("status")
        plan = record.get("plan", {})
        completed = record.get("completed_jobs", [])
        jobs = {row["job_id"]: row for row in plan.get("jobs", [])}
        result = {"path": artifact, "sha256": self.hash(path), "status": status, "requested_jobs": record.get("requested_jobs"), "completed_jobs": len(completed), "verified_audio_count": 0, "labels": sorted({row.get("label", "") for row in jobs.values()}), "evaluation_paths": []}
        self.runs.append(result)
        if record.get("plan_sha256") != object_hash(plan) or plan.get("config_sha256") != object_hash(plan.get("config", {})) or plan.get("benchmark_sha256") != object_hash(plan.get("jobs", [])):
            self.finding("error", "run_plan_hash_mismatch", artifact, "Embedded plan/config/benchmark hashes are inconsistent")
        requested = record.get("requested_jobs")
        requested_valid = isinstance(requested, int) and not isinstance(requested, bool) and 1 <= requested <= len(jobs)
        if len(jobs) != len(plan.get("jobs", [])) or plan.get("job_count") != len(jobs) or not requested_valid:
            self.finding("error", "run_plan_count_mismatch", artifact, "Requested job count or IDs are inconsistent")
        requested_ids = {row["job_id"] for row in plan.get("jobs", [])[:requested]} if requested_valid else set(jobs)
        ids = [row.get("job_id") for row in completed]
        if len(set(ids)) != len(ids) or set(ids) - requested_ids:
            self.finding("error", "run_completed_ids_invalid", artifact, "Completed IDs are duplicated or absent from the plan")
        if status == "complete" and set(ids) != requested_ids:
            self.finding("error", "complete_run_missing_jobs", artifact, "A complete run does not contain every planned job")
        elif status in ACTIVE:
            self.finding("pending", "run_in_progress", artifact, "Active run: only already completed audio entries were checked", completed=len(completed), planned=len(jobs))
        elif status in {"failed", "interrupted", "time_budget_stopped"}:
            self.finding("warning", "recorded_run_not_complete", artifact, "Historical run records an unsuccessful or interrupted execution; this is not hidden as a successful delivery", status=status, recorded_error=record.get("error"))
        for item in completed:
            identity = f"{artifact}:{item.get('job_id')}"
            try:
                info = self.audio(item.get("path"), path.parent, item.get("sha256"), identity, item)
                if info:
                    result["verified_audio_count"] += 1
                    target = jobs.get(item.get("job_id"), {})
                    if target.get("seed") != item.get("seed"):
                        self.finding("error", "completed_seed_mismatch", identity, "Completed seed differs from plan")
                    requested = target.get("duration_seconds")
                    if isinstance(requested, (int, float)) and abs(requested - info["duration_seconds"]) > 1 / info["sample_rate"]:
                        self.finding("error", "requested_duration_mismatch", identity, "Generated WAV duration differs from the requested job duration", requested=requested, actual=info["duration_seconds"])
            except Exception as error:
                self.finding("error", "audio_unreadable", identity, str(error))
        if completed or status == "complete":
            self.audit_model(record.get("model"), plan.get("config", {}), artifact)
        if self.hash(path, force=True) != result["sha256"]:
            self.finding("pending", "run_changed_during_audit", artifact, "Run metadata changed during this snapshot; rerun after completion")

    def audit_evaluation(self, path):
        record = self.read_json(path)
        artifact = self.relative(path)
        candidates = [row for row in self.runs if row["sha256"] == record.get("input_run_sha256")]
        target = candidates[0] if len(candidates) == 1 else None
        if target is None:
            resolved = self.resolve(record.get("input_run"))
            target = next((row for row in self.runs if resolved and row["path"] == self.relative(resolved)), None)
        summary = {"path": artifact, "input_run_sha256": record.get("input_run_sha256"), "status": record.get("status"), "result_count": len(record.get("results", [])), "analyzed_count": record.get("analyzed_count"), "semantic_status": record.get("semantic_evaluation", {}).get("status")}
        self.evaluations.append(summary)
        if target is None:
            self.finding("deferred", "evaluation_run_copy_absent", artifact, "No local run snapshot matches the evaluation input; its coverage cannot be independently confirmed")
            return
        target["evaluation_paths"].append(artifact)
        run = self.read_json(self.root / target["path"])
        if target["sha256"] != record.get("input_run_sha256"):
            severity = "pending" if run.get("status") in ACTIVE else "error"
            self.finding(severity, "evaluation_run_hash_mismatch", artifact, "Evaluation references a different run.json snapshot")
        completed = {row["job_id"]: row for row in run.get("completed_jobs", [])}
        results = record.get("results", [])
        result_ids = [row.get("job_id") for row in results]
        if len(set(result_ids)) != len(result_ids):
            self.finding("error", "evaluation_duplicate_jobs", artifact, "Evaluation repeats job IDs")
        missing, extra = sorted(completed.keys() - set(result_ids)), sorted(set(result_ids) - completed.keys())
        if missing or extra or record.get("completed_audio_count") != len(results):
            self.finding("pending" if run.get("status") in ACTIVE else "error", "evaluation_coverage_mismatch", artifact, "Evaluation does not cover exactly the completed audio entries", missing=missing, extra=extra)
        for row in results:
            generated = completed.get(row.get("job_id"))
            if not generated:
                continue
            if row.get("recorded_audio_sha256") != generated.get("sha256") or (row.get("status") == "analyzed" and row.get("actual_audio_sha256") != generated.get("sha256")) or (row.get("actual_audio_sha256") is not None and row["actual_audio_sha256"] != generated.get("sha256")):
                self.finding("error", "evaluation_audio_hash_mismatch", artifact, "Evaluation audio digest differs from run manifest", job_id=row.get("job_id"))
            if row.get("status") != "analyzed":
                self.finding("warning", "evaluation_item_unscored", artifact, "Evaluation contains an invalid or unscored entry", job_id=row.get("job_id"), status=row.get("status"))
        if record.get("generator") != run.get("plan", {}).get("config"):
            self.finding("error", "evaluation_generator_mismatch", artifact, "Evaluation generator config differs from the input run")
        semantic = record.get("semantic_evaluation", {})
        if semantic.get("status") == "scored" and not semantic.get("files_sha256"):
            self.finding("error", "evaluator_provenance_missing", artifact, "Semantic scores have no evaluator file provenance")

    def audit_dataset(self, path):
        artifact = self.relative(path)
        rows = self.read_rows(path)
        summary = {"path": artifact, "sha256": self.hash(path), "rows": len(rows), "split_counts": dict(Counter(row.get("split") for row in rows)), "labels": sorted({row.get("label", "") for row in rows}), "manually_verified_rows": sum(row.get("manually_verified") is True for row in rows), "verified_audio_count": 0}
        self.datasets.append(summary)
        owners = defaultdict(lambda: defaultdict(set))
        seen_ids = set()
        for row in rows:
            identity = f"{artifact}:{row.get('audio_id')}"
            if row.get("split") not in SPLITS:
                self.finding("error", "dataset_invalid_split", identity, "Prepared rows must use train/validation/test")
            for key in ("audio_id", "author", "path", "sha256", "source_sha256", "decoded_source_sha256", "label", "prompt", "license", "license_url", "source_url"):
                if not str(row.get(key, "")).strip():
                    self.finding("error", "dataset_required_field_missing", identity, f"Missing required prepared/source field: {key}")
            if row.get("audio_id") in seen_ids:
                self.finding("error", "dataset_duplicate_id", identity, "Audio ID occurs more than once")
            seen_ids.add(row.get("audio_id"))
            for key in ("audio_id", "author", "sha256", "source_sha256", "decoded_source_sha256"):
                value = str(row.get(key, "")).strip()
                if key == "author":
                    value = value.casefold()
                if value:
                    owners[key][value].add(row.get("split"))
            try:
                info = self.audio(row.get("path"), path.parent, row.get("sha256"), identity, row)
                if info:
                    summary["verified_audio_count"] += 1
                    key = tuple(info[name] for name in ("format_code", "sample_rate", "channels", "bits_per_sample", "pcm_sha256"))
                    owners["actual_prepared_pcm"][str(key)].add(row.get("split"))
                if row.get("source_path"):
                    source_info = self.audio(row["source_path"], path.parent, row.get("source_sha256"), identity + ":source")
                    if source_info:
                        source_key = tuple(source_info[name] for name in ("format_code", "sample_rate", "channels", "bits_per_sample", "pcm_sha256"))
                        owners["actual_source_pcm"][str(source_key)].add(row.get("split"))
            except Exception as error:
                self.finding("error", "dataset_audio_unreadable", identity, str(error))
            if row.get("manually_verified") is not False or row.get("label_verified") is not False:
                if not row.get("human_review_evidence"):
                    self.finding("error", "unsubstantiated_human_review", identity, "Human/label verification must remain false unless explicit review evidence is attached")
        leaks = {kind: [{"value": value, "splits": sorted(splits)} for value, splits in values.items() if len(splits) > 1] for kind, values in owners.items()}
        summary["cross_split_overlaps"] = {kind: values for kind, values in leaks.items() if values}
        if summary["cross_split_overlaps"]:
            self.finding("error", "dataset_cross_split_leakage", artifact, "Prepared/source identities or content overlap across splits", overlaps=summary["cross_split_overlaps"])
        ambiguous = [row["audio_id"] for row in rows if row.get("audio_path") and row["audio_path"] != row.get("path") and row.get("audio_sha256") != row.get("sha256")]
        if ambiguous:
            self.finding("warning", "legacy_source_audio_alias_ambiguity", artifact, "Legacy audio_path/audio_sha256/waveform refer to source audio while path/sha256/top-level duration refer to prepared audio; prefer source-prefixed fields", affected_rows=len(ambiguous))
        report_path = path.parent / "preparation.json"
        if report_path.is_file():
            preparation = self.read_json(report_path)
            if preparation.get("prepared_manifest_sha256") != summary["sha256"] or preparation.get("accepted") != len(rows):
                self.finding("error", "preparation_manifest_mismatch", artifact, "Preparation report count/hash does not match prepared manifest")
            if summary["manually_verified_rows"] == 0 and preparation.get("human_listening_review") not in {"not_completed", "incomplete", "not_started"}:
                self.finding("error", "preparation_review_claim_mismatch", artifact, "Preparation report does not preserve the manifest's unreviewed status")
        else:
            self.finding("pending", "preparation_report_pending", artifact, "Prepared manifest has no finalized preparation report yet")

    def audit_training(self, path):
        record = self.read_json(path)
        artifact = self.relative(path)
        status = record.get("status")
        summary = {"path": artifact, "status": status, "global_step": record.get("global_step"), "requested_steps": record.get("args", {}).get("steps"), "manifest_sha256": record.get("manifest_sha256"), "label_quality": record.get("label_quality"), "test_data_used_for_optimization": record.get("test_data_used_for_optimization")}
        self.training.append(summary)
        if status in ACTIVE:
            self.finding("pending", "training_in_progress", artifact, "Training is active; missing final adapter/checkpoint is not treated as failure")
        elif status in {"failed", "interrupted", "time_budget_stopped"}:
            self.finding("warning", "recorded_training_not_complete", artifact, "Training recorded an unsuccessful/interrupted/budget-limited outcome", recorded_error=record.get("error"), status=status)
        if record.get("test_data_used_for_optimization") is not False:
            self.finding("error", "training_test_split_claim_invalid", artifact, "Training must explicitly record that test data was excluded from optimization")
        datasets = [row for row in self.datasets if row["sha256"] == record.get("manifest_sha256")]
        if len(datasets) == 1:
            data = datasets[0]
            if data["split_counts"] != record.get("split_counts"):
                self.finding("error", "training_split_counts_mismatch", artifact, "Training split counts differ from the hashed prepared manifest")
            summary["dataset_path"], summary["dataset_labels"] = data["path"], data["labels"]
            quality = str(record.get("label_quality", "")).casefold()
            negative = any(token in quality for token in ("incomplete", "unreviewed", "not verified", "not reviewed", "未复核", "未审核"))
            if data["manually_verified_rows"] < data["rows"] and not negative:
                self.finding("error", "training_human_review_claim_mismatch", artifact, "Unreviewed training data must remain explicitly identified as unreviewed/incomplete")
            if data["manually_verified_rows"] < data["rows"] and any(record.get(key) is True for key in ("manually_verified", "human_verified", "label_verified", "all_manually_verified")):
                self.finding("error", "training_false_review_flag", artifact, "Training claims human verification absent from its hashed input manifest")
        else:
            self.finding("deferred", "training_dataset_copy_absent", artifact, "No prepared manifest in this project copy matches the training manifest hash")
        args = record.get("args", {})
        config_path = self.resolve(args.get("model_config")) if args.get("model_config") else None
        if record.get("model"):
            if config_path and config_path.is_file():
                self.audit_model(record["model"], self.read_json(config_path), artifact)
            else:
                self.finding("deferred", "training_config_copy_absent", artifact, "Training config file is absent from this project copy")
        elif status not in ACTIVE:
            self.finding("warning", "training_model_not_loaded", artifact, "Training ended without saved model provenance")
        if status == "complete":
            if not isinstance(record.get("global_step"), int) or record["global_step"] < args.get("steps", 0):
                self.finding("error", "complete_training_steps_missing", artifact, "Complete training has not recorded the requested step count")
            for field in ("adapter_path", "resume_checkpoint"):
                reference = record.get(field)
                if not reference:
                    self.finding("error", "training_output_missing", artifact, f"Complete training lacks {field}")
                    continue
                output = self.resolve(reference)
                if output is None:
                    self.finding("deferred", "training_output_external", artifact, "Training output belongs to another project copy", reference=reference)
                elif not output.is_file():
                    self.finding("error", "training_output_missing", artifact, "Recorded final training artifact is absent", reference=reference)
                elif field == "adapter_path":
                    self.check_hash(output, record.get("adapter_sha256"), artifact, "training_adapter_hash_mismatch", "adapter")
                else:
                    self.inventory[self.relative(output)] = {"path": self.relative(output), "kind": "resume_checkpoint", "bytes": output.stat().st_size, "verification": "exists_not_reloaded"}

    def audit_reference(self, path):
        record = self.read_json(path)
        artifact = self.relative(path)
        results = record.get("results", [])
        self.references.append({"path": artifact, "status": record.get("status"), "selected_split": record.get("selected_split"), "result_count": len(results), "input_manifest_sha256": record.get("input_manifest_sha256"), "summary": record.get("summary")})
        if record.get("selected_split") != "validation" or record.get("test_audio_opened") is not False or record.get("threshold_fitting") != "none":
            self.finding("error", "reference_validation_contract_violated", artifact, "Reference diagnostic must explicitly use validation only and fit no test-derived thresholds")
        candidates = [[item["label"], item["prompt"]] for item in record.get("candidate_set", [])]
        candidate_hash = object_hash({"version": record.get("candidate_set_version"), "candidates": candidates})
        if candidate_hash != record.get("candidate_set_sha256"):
            self.finding("error", "reference_candidate_hash_mismatch", artifact, "Recorded candidate descriptions do not match their frozen hash")
        fixed_candidates = self.source_constant("src/animal_voice/evaluation.py", "CLAP_CANDIDATES")
        fixed_version = self.source_constant("src/animal_voice/evaluation.py", "CLAP_CANDIDATE_VERSION")
        fixed_mapping = self.source_constant("tools/evaluate_reference.py", "LABEL_MAP")
        if candidate_hash != object_hash({"version": fixed_version, "candidates": fixed_candidates}) or record.get("label_mapping") != fixed_mapping:
            self.finding("error", "reference_frozen_contract_changed", artifact, "Reference diagnostic changed the project's frozen candidate prompts, version, or fixed target mapping")
        if record.get("human_review_completed") is not False:
            self.finding("error", "reference_false_human_review_claim", artifact, "Weak-label reference diagnostic must not imply completed human review")
        config_path = self.resolve(record.get("config_path")) if record.get("config_path") else None
        if config_path is None or not config_path.is_file():
            fallback = self.root / "configs/clap_evaluator.json"
            config_path = fallback if fallback.is_file() and self.hash(fallback) == record.get("config_sha256") else None
        if config_path:
            self.check_hash(config_path, record.get("config_sha256"), artifact, "reference_evaluator_config_hash_mismatch", "evaluator_config")
            config = self.read_json(config_path)
            if config != record.get("evaluator_config"):
                self.finding("error", "reference_evaluator_config_mismatch", artifact, "Reference evaluator config differs from the project's pinned configuration")
            provenance = record.get("evaluator_provenance", {})
            if record.get("status") not in {"loading", "failed", "interrupted"}:
                if provenance.get("device") != "cpu" or provenance.get("download_allowed") is not False or provenance.get("requested_revision") != config.get("revision") or provenance.get("expected_model_sha256") != config.get("expected_weight_sha256") or provenance.get("files_sha256", {}).get("pytorch_model.bin") != config.get("expected_weight_sha256"):
                    self.finding("error", "reference_evaluator_provenance_mismatch", artifact, "Actual evaluator provenance does not match the pinned offline CPU model")
        else:
            self.finding("deferred", "reference_evaluator_config_copy_absent", artifact, "The pinned reference evaluator configuration is absent from this copy")
        datasets = [item for item in self.datasets if item["sha256"] == record.get("input_manifest_sha256")]
        if len(datasets) != 1:
            self.finding("deferred", "reference_dataset_copy_absent", artifact, "Reference input manifest is not present in this project copy")
            return
        rows = self.read_rows(self.root / datasets[0]["path"])
        expected = {row["audio_id"]: row for row in rows if row.get("split") == "validation"}
        selected = record.get("selected_audio_ids", [])
        ids = [row.get("audio_id") for row in results]
        if len(set(selected)) != len(selected) or set(selected) != expected.keys():
            self.finding("error", "reference_selection_mismatch", artifact, "Reference selection does not equal the prepared validation partition")
        if len(set(ids)) != len(ids) or set(ids) - expected.keys():
            self.finding("error", "reference_result_ids_invalid", artifact, "Reference results contain duplicate/non-validation audio IDs")
        if record.get("status") in ACTIVE:
            self.finding("pending", "reference_scoring_in_progress", artifact, "Only already produced validation scores were checked")
        elif record.get("status") in {"failed", "interrupted"}:
            self.finding("warning", "recorded_reference_not_complete", artifact, "Reference scoring recorded a failed/interrupted attempt; only its completed entries were checked", recorded_error=record.get("error"))
        elif set(ids) != expected.keys():
            self.finding("error", "reference_result_coverage_mismatch", artifact, "Finished reference diagnostic does not cover all validation rows")
        for row in results:
            source = expected.get(row.get("audio_id"))
            if not source:
                continue
            if row.get("split") != "validation" or row.get("sha256") != source.get("sha256") or (row.get("actual_audio_sha256") and row["actual_audio_sha256"] != source.get("sha256")):
                self.finding("error", "reference_audio_source_mismatch", artifact, "Reference result split/hash differs from prepared validation metadata", audio_id=row.get("audio_id"))
            if row.get("metadata_label") != source.get("label") or row.get("target_candidate") != fixed_mapping.get(source.get("label")) or row.get("manually_verified") != source.get("manually_verified") or row.get("label_verified") != source.get("label_verified"):
                self.finding("error", "reference_metadata_source_mismatch", artifact, "Reference result labels or review flags differ from its source row", audio_id=row.get("audio_id"))
            if row.get("status") == "scored":
                classification = row.get("semantic", {}).get("classification", {})
                if row.get("actual_audio_sha256") != source.get("sha256"):
                    self.finding("error", "reference_scored_audio_hash_missing", artifact, "Scored reference must record the actual verified source audio hash", audio_id=row.get("audio_id"))
                if classification.get("candidate_set_sha256") != candidate_hash or classification.get("target_label") != record.get("label_mapping", {}).get(source.get("label")):
                    self.finding("error", "reference_classification_contract_mismatch", artifact, "Scored reference used a different candidate set or target mapping", audio_id=row.get("audio_id"))
                labels = [label for label, _ in fixed_candidates]
                scores = classification.get("cosines_by_label", {})
                if set(scores) != set(labels) or any(not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score) for score in scores.values()):
                    self.finding("error", "reference_candidate_scores_invalid", artifact, "Scored reference must contain one finite cosine per frozen candidate", audio_id=row.get("audio_id"))
                else:
                    ranked = sorted(labels, key=lambda label: -scores[label])
                    target = fixed_mapping[source["label"]]
                    if classification.get("top1_label") != ranked[0] or classification.get("target_rank") != ranked.index(target) + 1 or classification.get("target_is_top1") is not (ranked[0] == target):
                        self.finding("error", "reference_rank_summary_mismatch", artifact, "Top-1/rank/match fields disagree with the frozen-order cosine ranking", audio_id=row.get("audio_id"))
            else:
                self.finding("warning", "reference_audio_not_scored", artifact, "Reference audio failed or has not yet been scored", audio_id=row.get("audio_id"), status=row.get("status"))
        if record.get("status") in {"completed", "completed_with_errors"}:
            scored = [row for row in results if row.get("status") == "scored"]
            matches = sum(row.get("semantic", {}).get("classification", {}).get("target_is_top1") is True for row in scored)
            summary = record.get("summary", {})
            if summary.get("scored_clip_count") != len(scored) or summary.get("matching_top1_clip_count") != matches:
                self.finding("error", "reference_summary_count_mismatch", artifact, "Reference summary counts differ from scored per-audio results")
            rates = []
            for label, mapped in fixed_mapping.items():
                per_label = [row for row in scored if row.get("metadata_label") == label]
                correct = sum(row["semantic"]["classification"].get("target_is_top1") is True for row in per_label)
                rate = correct / len(per_label) if per_label else None
                if per_label:
                    rates.append(rate)
                expected_counts = {"target_candidate": mapped, "expected_clips": sum(row.get("label") == label for row in expected.values()), "completed_clips": sum(row.get("metadata_label") == label for row in results), "scored_clips": len(per_label), "matching_top1_clips": correct, "top1_label_consistency": rate}
                if summary.get("by_metadata_label", {}).get(label) != expected_counts:
                    self.finding("error", "reference_per_class_summary_mismatch", artifact, "Per-class reference summary differs from scored results", label=label)
                expected_confusion = {candidate: sum(row["semantic"]["classification"].get("top1_label") == candidate for row in per_label) for candidate, _ in fixed_candidates}
                if summary.get("confusion_counts", {}).get(label) != expected_confusion:
                    self.finding("error", "reference_confusion_summary_mismatch", artifact, "Reference confusion matrix differs from scored per-audio predictions", label=label)
            expected_rate = matches / len(scored) if scored else None
            expected_macro = sum(rates) / len(rates) if rates else None
            if summary.get("clip_top1_label_consistency") != expected_rate or summary.get("macro_top1_label_consistency") != expected_macro or summary.get("covered_class_count") != len(rates):
                self.finding("error", "reference_consistency_summary_mismatch", artifact, "Reference consistency aggregates differ from scored results")
            if summary.get("expected_clip_count") != len(expected) or summary.get("expected_class_count") != len(fixed_mapping) or record.get("expected_audio_count") != len(expected):
                self.finding("error", "reference_expected_count_mismatch", artifact, "Reference expected clip/class counts differ from the fixed validation partition")
            if record.get("status") == "completed" and len(scored) != len(expected):
                self.finding("error", "reference_completed_with_missing_scores", artifact, "Completed reference diagnostic has missing/failed validation scores")

    def perform(self):
        run_paths = sorted((self.root / "runs").rglob("run.json")) if (self.root / "runs").exists() else []
        evaluation_paths = sorted((self.root / "reports").rglob("evaluation.json")) if (self.root / "reports").exists() else []
        dataset_paths = sorted((self.root / "data").rglob("prepared.jsonl")) if (self.root / "data").exists() else []
        reference_paths = sorted((self.root / "reports").rglob("reference_evaluation.json")) if (self.root / "reports").exists() else []
        training_paths = []
        for directory in ("runs", "training", "experiments", "adapters"):
            base = self.root / directory
            if base.exists():
                training_paths.extend(base.rglob("training.json"))
        for function, paths in ((self.audit_run, run_paths), (self.audit_evaluation, evaluation_paths), (self.audit_dataset, dataset_paths), (self.audit_training, sorted(set(training_paths))), (self.audit_reference, reference_paths)):
            for path in paths:
                try:
                    function(path)
                except Exception as error:
                    self.finding("error", "artifact_unreadable", self.relative(path), f"{type(error).__name__}: {error}")
        for run in self.runs:
            if run["status"] == "complete" and not run["evaluation_paths"]:
                self.finding("pending", "evaluation_not_yet_present", run["path"], "Completed generated audio has no matching evaluation artifact in this copy")
        severity_counts = dict(Counter(row["severity"] for row in self.findings))
        status = "needs_attention" if severity_counts.get("error") else "pending" if severity_counts.get("pending") or severity_counts.get("deferred") else "passed_with_warnings" if severity_counts.get("warning") else "passed"
        scientific_evidence = []
        model_card = self.root / "models/stable-audio-3-small-sfx-base/README.md"
        if model_card.is_file():
            for number, line in enumerate(model_card.read_text(encoding="utf-8").splitlines(), 1):
                if "Freesound" in line and "recordings" in line:
                    scientific_evidence.append({"path": self.relative(model_card), "line": number, "sha256": self.hash(model_card, "model_card"), "finding": "Publisher card explicitly includes Freesound in training data; exact overlap with this project dataset is undetermined."})
                    break
        return {"schema_version": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "project_root": str(self.root), "auditor_sha256": file_hash(Path(__file__)), "status": status,
                "scope": {"offline": True, "read_only_except_this_report": True, "recorded_roots_rebased": self.recorded_roots, "model_weights_rehashed": self.hash_model_weights, "snapshot_may_change_while_jobs_run": True},
                "counts": {"runs": len(self.runs), "evaluations": len(self.evaluations), "prepared_datasets": len(self.datasets), "training_records": len(self.training), "reference_evaluations": len(self.references), "inventory_files": len(self.inventory), "findings_by_severity": severity_counts},
                "runs": self.runs, "evaluations": self.evaluations, "prepared_datasets": self.datasets, "training": self.training, "reference_evaluations": self.references, "findings": self.findings, "scientific_limitations": LIMITATIONS, "scientific_evidence": scientific_evidence,
                "inventory": sorted(self.inventory.values(), key=lambda item: item["path"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("reports/artifact_audit.json"))
    parser.add_argument("--recorded-root", action="append", default=[], help="Explicit old project root to rebase into --root; repeat for multiple copied locations")
    parser.add_argument("--hash-model-weights", action="store_true", help="Also reread multi-GB model weights; default checks recorded hashes and size, plus actual config/support files")
    args = parser.parse_args()
    auditor = Auditor(args.root, args.recorded_root, args.hash_model_weights)
    output = auditor.resolve(str(args.output))
    if output is None:
        parser.error("Audit report output must be inside --root")
    report = auditor.perform()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"status": report["status"], "counts": report["counts"], "report": str(output), "findings": report["findings"]}, ensure_ascii=False, indent=2))
    raise SystemExit(1 if report["counts"]["findings_by_severity"].get("error") else 0)


if __name__ == "__main__":
    main()

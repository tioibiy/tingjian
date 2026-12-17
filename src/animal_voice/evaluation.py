"""Independent, read-only audio checks and optional semantic/listening evaluation.

Technical statistics are diagnostic proxies, never a verdict on naturalness,
species identity, emotional meaning, or biological authenticity. Heavy audio/ML
packages are imported only by functions that actually need them.
"""
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from numbers import Real
from pathlib import Path
import random
import shutil
import statistics

from .common import file_hash, object_hash, safe_data_path, write_json

EVALUATION_VERSION = "animal-voice-evaluation-v2"
CLAP_CANDIDATE_VERSION = "animal-voice-clap-label-prompts-v1"
# Freeze this set before running label evaluation. Do not tune it using outputs.
CLAP_CANDIDATES = (
    ("dog", "The sound of a dog barking."),
    ("cat", "The sound of a cat meowing."),
    ("cow", "The sound of a cow mooing."),
    ("sheep", "The sound of a sheep bleating."),
    ("pig", "The sound of a pig grunting."),
    ("horse", "The sound of a horse neighing."),
    ("crow", "The sound of a crow cawing."),
    ("rooster", "The sound of a rooster crowing."),
    ("duck", "The sound of a duck quacking."),
    ("frog", "The sound of a frog croaking."),
    ("cricket", "The sound of a cricket chirping."),
    ("cicada", "The sound of a cicada buzzing."),
    ("generic_bird", "The sound of birds chirping and singing."),
    ("speech", "The sound of human speech."),
    ("music", "The sound of music playing."),
    ("wind", "The sound of wind blowing."),
)
CLAP_TASK_LABELS = tuple(label for label, _ in CLAP_CANDIDATES[:12])
CLAP_CANDIDATE_SHA256 = object_hash({"version": CLAP_CANDIDATE_VERSION, "candidates": CLAP_CANDIDATES})
LIMITS = [
    "Technical checks and embedding similarities are proxies; they do not establish perceived quality or species authenticity.",
    "Near-full-scale samples indicate amplitude risk, not proof of audible clipping. Envelope regions are not counts of biological calls.",
    "Original audio is read without normalization, filtering, or alteration. Silence/event thresholds must stay fixed across compared runs.",
    "CLAP scores depend on its pretraining and prompts. AudioLDM2 uses the CLAP family internally, so CLAP is not an independent model-family judge for that baseline.",
    "CLAP label consistency compares the requested label with the largest cosine among 16 fixed English descriptions. It is not a calibrated probability, ground-truth species accuracy, or a human listening result.",
]


def classify_cosines(cosines_by_label, target_label=None):
    """Rank the frozen candidate set without interpreting similarities as probabilities."""
    labels = tuple(label for label, _ in CLAP_CANDIDATES)
    if set(cosines_by_label) != set(labels):
        raise ValueError("Classification requires exactly the frozen candidate labels")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) for value in cosines_by_label.values()):
        raise ValueError("Candidate cosine similarities must be finite numbers")
    scores = {label: float(cosines_by_label[label]) for label in labels}
    # Stable sort resolves exact ties using the recorded candidate order.
    ranking = sorted(labels, key=lambda label: -scores[label])
    known_target = target_label in scores
    return {
        "status": "scored" if known_target else "scored_unknown_target",
        "candidate_set_version": CLAP_CANDIDATE_VERSION,
        "candidate_set_sha256": CLAP_CANDIDATE_SHA256,
        "target_label": target_label,
        "top1_label": ranking[0], "top1_similarity": scores[ranking[0]],
        "top1_margin": scores[ranking[0]] - scores[ranking[1]],
        "target_rank": ranking.index(target_label) + 1 if known_target else None,
        "target_similarity": scores[target_label] if known_target else None,
        "target_margin": scores[target_label] - max(scores[label] for label in labels if label != target_label) if known_target else None,
        "target_is_top1": ranking[0] == target_label if known_target else None,
        "cosines_by_label": scores,
        "tie_policy": "Exact ties follow the frozen candidate order.",
    }


def summarize_classification(results):
    """Macro-average scored class rates; retain missing coverage explicitly."""
    labels = tuple(label for label, _ in CLAP_CANDIDATES)
    by_label = {label: {"completed_clips": 0, "classified_clips": 0, "matching_top1_clips": 0, "unscored_clips": 0} for label in CLAP_TASK_LABELS}
    confusion = {label: {prediction: 0 for prediction in labels} for label in CLAP_TASK_LABELS}
    non_task_target_clips = 0
    for row in results:
        target = row.get("label")
        if target not in by_label:
            non_task_target_clips += 1
            continue
        counts = by_label[target]
        counts["completed_clips"] += 1
        classification = row.get("semantic", {}).get("classification", {})
        prediction = classification.get("top1_label")
        if (classification.get("status") != "scored" or classification.get("target_label") != target
                or classification.get("candidate_set_sha256") != CLAP_CANDIDATE_SHA256 or prediction not in labels):
            counts["unscored_clips"] += 1
            continue
        counts["classified_clips"] += 1
        counts["matching_top1_clips"] += prediction == target
        confusion[target][prediction] += 1
    for counts in by_label.values():
        counts["top1_consistency"] = counts["matching_top1_clips"] / counts["classified_clips"] if counts["classified_clips"] else None
    rates = [counts["top1_consistency"] for counts in by_label.values() if counts["classified_clips"]]
    total = sum(counts["classified_clips"] for counts in by_label.values())
    matches = sum(counts["matching_top1_clips"] for counts in by_label.values())
    unscored = sum(counts["unscored_clips"] for counts in by_label.values())
    covered = [label for label, counts in by_label.items() if counts["classified_clips"]]
    return {
        "status": "not_scored" if not total else "scored" if len(covered) == len(CLAP_TASK_LABELS) and not unscored and not non_task_target_clips else "partial_coverage",
        "candidate_set_version": CLAP_CANDIDATE_VERSION, "candidate_set_sha256": CLAP_CANDIDATE_SHA256,
        "target_labels": list(CLAP_TASK_LABELS), "prediction_labels": list(labels),
        "covered_target_labels": covered, "missing_target_labels": [label for label in CLAP_TASK_LABELS if label not in covered],
        "completed_clip_count": len(results), "classified_clip_count": total, "unscored_task_clip_count": unscored,
        "non_task_target_clip_count": non_task_target_clips, "matching_top1_clip_count": matches,
        "clip_top1_consistency": matches / total if total else None,
        "macro_top1_consistency": statistics.mean(rates) if rates else None,
        "macro_class_count": len(rates), "expected_class_count": len(CLAP_TASK_LABELS),
        "by_target_label": by_label, "confusion_counts": confusion,
        "aggregation": "Macro is the unweighted mean of per-target top1 consistency among classes with scored clips. Clip consistency is matches / classified clips. Missing clips/classes remain missing, never zero-imputed; inspect coverage before comparisons.",
        "meaning": "Agreement with the requested label among fixed CLAP descriptions; not ground-truth accuracy or calibrated confidence.",
    }


@dataclass(frozen=True)
class MetricConfig:
    window_ms: float = 20.0
    silence_dbfs: float = -50.0
    event_relative_db: float = -20.0
    min_event_ms: float = 40.0
    merge_gap_ms: float = 40.0
    near_full_scale_threshold: float = 0.999
    duration_tolerance_seconds: float = 0.02

    def validate(self):
        values = asdict(self)
        if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) for value in values.values()):
            raise ValueError("Metric thresholds must be finite numbers")
        if self.window_ms <= 0 or self.min_event_ms < 0 or self.merge_gap_ms < 0 or self.duration_tolerance_seconds < 0:
            raise ValueError("Window length must be positive and time thresholds nonnegative")
        if self.silence_dbfs > 0 or self.event_relative_db > 0 or not 0 < self.near_full_scale_threshold <= 1:
            raise ValueError("Invalid dBFS/relative/near-full-scale threshold")


def _rms(values):
    if not values:
        return 0.0
    peak = max(abs(value) for value in values)
    return peak * math.sqrt(math.fsum((value / peak) ** 2 for value in values) / len(values)) if peak else 0.0


def _dbfs(amplitude):
    # JSON cannot encode -infinity; exactly zero is represented by null.
    return 20 * math.log10(amplitude) if amplitude > 0 else None


def analyze_samples(samples, sample_rate, *, expected_duration=None, expected_sample_rate=None, config=None):
    """Analyze normalized floating point mono samples or frame-major multichannel samples.

    This standard-library core neither imports ML libraries nor decodes files.
    Stereo channels are pooled by energy, avoiding cancellation in RMS/events.
    """
    config = config or MetricConfig()
    config.validate()
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    raw = list(samples)
    if not raw:
        raise ValueError("Audio has no sample frames")
    frames = [[float(frame)] if isinstance(frame, Real) else [float(value) for value in frame] for frame in raw]
    channels = len(frames[0])
    if not channels or any(len(frame) != channels for frame in frames):
        raise ValueError("Audio must have a constant, nonzero channel count")
    flat = [value for frame in frames for value in frame]
    nonfinite = sum(not math.isfinite(value) for value in flat)
    duration = len(frames) / sample_rate
    flags = []
    if expected_duration is not None:
        if isinstance(expected_duration, bool) or not isinstance(expected_duration, Real) or not math.isfinite(expected_duration) or expected_duration <= 0:
            raise ValueError("expected_duration must be finite and positive")
        if abs(duration - expected_duration) > config.duration_tolerance_seconds:
            flags.append("duration_mismatch")
    if expected_sample_rate is not None:
        if isinstance(expected_sample_rate, bool) or not isinstance(expected_sample_rate, int) or expected_sample_rate <= 0:
            raise ValueError("expected_sample_rate must be a positive integer")
        if sample_rate != expected_sample_rate:
            flags.append("sample_rate_mismatch")
    result = {
        "sample_rate": sample_rate, "channels": channels, "frames": len(frames), "duration_seconds": duration,
        "finite": not nonfinite, "sample_values": len(flat), "nonfinite_samples": nonfinite,
        "analysis_parameters": asdict(config), "quality_flags": flags,
        "peak_amplitude": None, "rms_amplitude": None, "rms_dbfs": None,
        "near_full_scale_sample_fraction": None, "overrange_sample_fraction": None,
        "zero_sample_fraction": None, "silent_window_fraction": None, "silence_duration_seconds": None,
        "envelope_event_count": None, "envelope_events": [],
        "interpretation": "Diagnostic proxies only; no perceptual or biological quality verdict.",
    }
    if nonfinite:
        flags.append("non_finite_samples")
        return result
    peak = max(abs(value) for value in flat)
    rms = _rms(flat)
    near_full_scale = sum(abs(value) >= config.near_full_scale_threshold for value in flat) / len(flat)
    overrange = sum(abs(value) > 1.0 for value in flat) / len(flat)
    channel_rms = [_rms([frame[index] for frame in frames]) for index in range(channels)]
    dc_offset = [peak * math.fsum(frame[index] / peak for frame in frames) / len(frames) if peak else 0.0 for index in range(channels)]
    if near_full_scale > 0:
        flags.append("near_full_scale_samples")
    if overrange > 0:
        flags.append("out_of_nominal_range")
    silence_level = 10 ** (config.silence_dbfs / 20)
    if rms <= silence_level:
        flags.append("silent_or_very_quiet_audio")
    width = max(1, round(sample_rate * config.window_ms / 1000))
    windows = []
    for start in range(0, len(frames), width):
        stop = min(start + width, len(frames))
        value = _rms([sample for frame in frames[start:stop] for sample in frame])
        windows.append((start, stop, value))
    silence_windows = [window for window in windows if window[2] <= silence_level]
    event_threshold = max(silence_level, max(window[2] for window in windows) * 10 ** (config.event_relative_db / 20))
    regions = []
    for start, stop, value in windows:
        if value > event_threshold:
            if regions and start - regions[-1][1] <= sample_rate * config.merge_gap_ms / 1000:
                regions[-1][1] = stop
            else:
                regions.append([start, stop])
    events = [
        {"start_seconds": start / sample_rate, "end_seconds": stop / sample_rate, "duration_seconds": (stop - start) / sample_rate}
        for start, stop in regions if stop - start >= sample_rate * config.min_event_ms / 1000
    ]
    quarter = max(1, len(frames) // 4)
    first_rms = _rms([value for frame in frames[:quarter] for value in frame])
    last_rms = _rms([value for frame in frames[-quarter:] for value in frame])
    onset_intervals = [events[index]["start_seconds"] - events[index - 1]["start_seconds"] for index in range(1, len(events))]
    result.update({
        "peak_amplitude": peak, "rms_amplitude": rms, "rms_dbfs": _dbfs(rms),
        "channel_rms_amplitudes": channel_rms, "channel_dc_offsets": dc_offset,
        "near_full_scale_sample_fraction": near_full_scale, "overrange_sample_fraction": overrange,
        "zero_sample_fraction": sum(value == 0 for value in flat) / len(flat),
        "window_count": len(windows), "silent_window_fraction": len(silence_windows) / len(windows),
        "silence_duration_seconds": sum(stop - start for start, stop, _ in silence_windows) / sample_rate,
        "envelope_event_threshold_amplitude": event_threshold,
        "envelope_event_count": len(events), "envelope_events": events,
        "event_onset_interval_median_seconds": statistics.median(onset_intervals) if onset_intervals else None,
        "first_quarter_rms": first_rms, "last_quarter_rms": last_rms,
        "last_minus_first_quarter_db": _dbfs(last_rms) - _dbfs(first_rms) if first_rms and last_rms else None,
    })
    return result


def analyze_audio_file(path, *, expected_duration=None, expected_sample_rate=None, config=None):
    """Read PCM/FLOAT WAV (and other libsndfile formats), preserving all originals."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Audio decoding needs soundfile in this Python environment; no substitute score was produced") from exc
    audio, rate = sf.read(str(path), dtype="float64", always_2d=True)
    result = analyze_samples(audio.tolist(), int(rate), expected_duration=expected_duration, expected_sample_rate=expected_sample_rate, config=config)
    info = sf.info(str(path))
    result.update(audio_format=info.format, audio_subtype=info.subtype, decoder="soundfile", decoder_version=sf.__version__)
    return result


def load_run_items(run_file):
    """Read the actual runner contract: run.json with completed_jobs, not JSONL."""
    run_file = Path(run_file).resolve()
    run = json.loads(run_file.read_text(encoding="utf-8-sig"))
    if not isinstance(run, dict) or run.get("schema_version") != "animal-voice-run-v1":
        raise ValueError("Unsupported run.json schema")
    if "plan_sha256" in run and object_hash(run.get("plan")) != run["plan_sha256"]:
        raise ValueError("Run plan does not match its recorded hash")
    jobs = run.get("plan", {}).get("jobs", [])
    if not isinstance(jobs, list) or not isinstance(run.get("completed_jobs"), list):
        raise ValueError("Run must include planned jobs and completed_jobs lists")
    by_id = {}
    for job in jobs:
        if not isinstance(job, dict) or not isinstance(job.get("job_id"), str) or job["job_id"] in by_id:
            raise ValueError("Invalid or duplicate planned job_id")
        by_id[job["job_id"]] = job
    items, seen = [], set()
    for item in run["completed_jobs"]:
        if not isinstance(item, dict) or item.get("job_id") not in by_id or item["job_id"] in seen:
            raise ValueError("Completed job missing from plan or duplicated")
        seen.add(item["job_id"])
        path = safe_data_path(run_file.parent, item.get("path"))
        if not isinstance(item.get("sha256"), str) or len(item["sha256"]) != 64:
            raise ValueError("Completed audio needs its recorded SHA256")
        items.append({"record": item, "job": by_id[item["job_id"]], "path": path})
    return run, items


METRIC_COLUMNS = ["sample_rate", "channels", "frames", "duration_seconds", "finite", "nonfinite_samples", "peak_amplitude", "rms_amplitude", "rms_dbfs", "near_full_scale_sample_fraction", "overrange_sample_fraction", "zero_sample_fraction", "silent_window_fraction", "silence_duration_seconds", "envelope_event_count", "last_minus_first_quarter_db"]


def _write_csv(path, rows, columns):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_run(run_file, output_dir, *, config=None, semantic_scorer=None):
    run_file = Path(run_file).resolve()
    run, items = load_run_items(run_file)
    if not items:
        raise ValueError("This run contains no completed audio; no evaluation was fabricated")
    output = Path(output_dir)
    if output.exists():
        raise ValueError("Evaluation output directory already exists; choose a new one")
    output.mkdir(parents=True)
    metric_config = config or MetricConfig()
    metric_config.validate()
    report = {
        "schema_version": EVALUATION_VERSION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_run": str(run_file), "input_run_sha256": file_hash(run_file), "input_run_status": run.get("status"),
        "generator": run.get("plan", {}).get("config", {}), "evaluator_source_sha256": file_hash(__file__),
        "analysis_parameters": asdict(metric_config), "limitations": LIMITS,
        "semantic_evaluation": {"status": "not_requested"} if semantic_scorer is None else semantic_scorer.provenance,
        "requested_jobs": run.get("requested_jobs"), "completed_audio_count": len(items), "results": [],
    }
    for item in items:
        row = {key: item["job"].get(key) for key in ("job_id", "label", "animal_group", "scenario", "prompt")}
        row.update(audio_path=item["record"]["path"], recorded_audio_sha256=item["record"]["sha256"], status="pending", semantic={"status": "not_requested"})
        try:
            actual_hash = file_hash(item["path"])
            row["actual_audio_sha256"] = actual_hash
            if actual_hash != item["record"]["sha256"].lower():
                raise ValueError("Audio SHA256 differs from the generation record")
            metrics = analyze_audio_file(item["path"], expected_duration=item["job"].get("duration_seconds"), expected_sample_rate=item["record"].get("sample_rate"), config=metric_config)
            row.update(status="analyzed" if metrics["finite"] else "invalid_audio", technical=metrics)
            if semantic_scorer is not None:
                if metrics["finite"]:
                    try:
                        row["semantic"] = semantic_scorer.score(item["path"], item["job"]["prompt"], target_label=item["job"].get("label"))
                    except Exception as exc:
                        row["semantic"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                else:
                    row["semantic"] = {"status": "skipped_invalid_audio"}
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        report["results"].append(row)
    report["analyzed_count"] = sum(row["status"] == "analyzed" for row in report["results"])
    report["invalid_or_failed_count"] = len(items) - report["analyzed_count"]
    report["semantic_scored_count"] = sum(row["semantic"]["status"] == "scored" for row in report["results"])
    report["semantic_failed_or_skipped_count"] = sum(row["semantic"]["status"] in {"failed", "skipped_invalid_audio"} for row in report["results"])
    if semantic_scorer is not None:
        report["semantic_evaluation"] = dict(semantic_scorer.provenance, status="scored" if report["semantic_scored_count"] else "no_scores_produced")
    report["classification_summary"] = summarize_classification(report["results"])
    report["status"] = "completed" if not (report["invalid_or_failed_count"] or report["semantic_failed_or_skipped_count"]) else "completed_with_errors"
    write_json(output / "evaluation.json", report)
    flat_rows = []
    for row in report["results"]:
        flat = {key: row.get(key) for key in ("job_id", "label", "scenario", "status", "audio_path", "error")}
        flat.update(row.get("technical", {}))
        flat["quality_flags"] = ";".join(row.get("technical", {}).get("quality_flags", []))
        flat["clap_status"] = row["semantic"]["status"]
        flat["clap_cosine_similarity"] = row["semantic"].get("cosine_similarity")
        classification = row["semantic"].get("classification", {})
        flat.update({f"clap_{key}": classification.get(key) for key in ("top1_label", "target_rank", "target_similarity", "target_margin", "top1_margin", "target_is_top1")})
        flat_rows.append(flat)
    _write_csv(output / "metrics.csv", flat_rows, ["job_id", "label", "scenario", "status", "audio_path"] + METRIC_COLUMNS + ["quality_flags", "clap_status", "clap_cosine_similarity", "clap_top1_label", "clap_target_rank", "clap_target_similarity", "clap_target_margin", "clap_top1_margin", "clap_target_is_top1", "error"])
    return report


class ClapScorer:
    """Optional official LAION CLAP similarity, evaluated on CPU only.

    Default loading is offline. A real model call is required for every score.
    Sources: https://huggingface.co/laion/clap-htsat-unfused and the official
    Transformers CLAP forward API (audio_embeds/text_embeds, not scaled logits).
    """

    def __init__(self, model_source="laion/clap-htsat-unfused", *, revision="main", allow_download=False, cpu_threads=4, expected_model_sha256=None):
        if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer")
        try:
            import torch
            import torchaudio
            from transformers import ClapModel, ClapProcessor
        except ImportError as exc:
            raise RuntimeError("CLAP scoring needs torch, torchaudio and transformers; no score was produced") from exc
        source = Path(model_source)
        if source.is_dir():
            snapshot = source.resolve()
            resolved_revision = None
        else:
            if model_source != "laion/clap-htsat-unfused":
                raise ValueError("Use the verified official CLAP model ID or an explicit local model directory")
            from huggingface_hub import snapshot_download
            snapshot = Path(snapshot_download(model_source, revision=revision, local_files_only=not allow_download, allow_patterns=["*.json", "*.safetensors", "pytorch_model.bin", "*.txt", "*.model"]))
            resolved_revision = snapshot.name
        if expected_model_sha256 is not None and file_hash(snapshot / "pytorch_model.bin") != expected_model_sha256.lower():
            raise ValueError("CLAP weight hash does not match the pinned evaluator configuration")
        torch.set_num_threads(cpu_threads)
        self.torch = torch
        self.torchaudio = torchaudio
        self.processor = ClapProcessor.from_pretrained(str(snapshot), local_files_only=True)
        self.model = ClapModel.from_pretrained(str(snapshot), local_files_only=True).to("cpu").eval()
        self.target_rate = int(self.processor.feature_extractor.sampling_rate)
        self.max_samples = int(getattr(self.processor.feature_extractor, "nb_max_samples", self.target_rate * 10))
        self.provenance = {
            "status": "loaded_not_scored", "model_source": str(model_source), "requested_revision": revision,
            "resolved_revision": resolved_revision, "device": "cpu", "cpu_threads": cpu_threads,
            "expected_model_sha256": expected_model_sha256,
            "download_allowed": allow_download,
            "files_sha256": {str(path.relative_to(snapshot)): file_hash(path) for path in sorted(snapshot.rglob("*")) if path.is_file() and path.suffix in {".json", ".bin", ".safetensors", ".txt", ".model"}},
            "packages": {name: importlib.metadata.version(name) for name in ("torch", "torchaudio", "transformers", "soundfile")},
            "preprocessing": {"target_sample_rate": self.target_rate, "downmix": "arithmetic channel mean", "resampling": "torchaudio.functional.resample defaults", "loudness_normalization": False, "long_audio_policy": "reject instead of silent/random cropping", "feature_extractor": self.processor.feature_extractor.to_dict()},
            "meaning": "Raw cosine similarity of CLAP audio/text embeddings; not a probability or human quality rating.",
            "classification": {
                "candidate_set_version": CLAP_CANDIDATE_VERSION, "candidate_set_sha256": CLAP_CANDIDATE_SHA256,
                "candidates": [{"label": label, "prompt": prompt} for label, prompt in CLAP_CANDIDATES],
                "policy": "Frozen before label evaluation; no seed selection or prompt tuning from these results. Cosines are not probabilities.",
            },
        }

    def score(self, audio_path, prompt, *, target_label=None):
        import soundfile as sf
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("CLAP scoring needs a nonempty prompt")
        audio, rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
        tensor = self.torch.from_numpy(audio)
        if not tensor.numel() or not bool(self.torch.isfinite(tensor).all()):
            raise ValueError("CLAP cannot score empty/non-finite audio")
        mono = tensor.mean(dim=1)
        if rate != self.target_rate:
            mono = self.torchaudio.functional.resample(mono, int(rate), self.target_rate)
        if mono.numel() > self.max_samples:
            raise ValueError("Audio exceeds this CLAP encoder's clip length; explicit evaluation segmentation is required")
        audio_inputs = self.processor.feature_extractor(mono.numpy(), sampling_rate=self.target_rate, return_tensors="pt")
        text_inputs = self.processor.tokenizer([prompt] + [text for _, text in CLAP_CANDIDATES], padding=True, truncation=True, return_tensors="pt")
        with self.torch.inference_mode():
            outputs = self.model(**audio_inputs, **text_inputs)
            similarities = self.torch.nn.functional.cosine_similarity(outputs.audio_embeds, outputs.text_embeds, dim=-1).tolist()
        if len(similarities) != len(CLAP_CANDIDATES) + 1 or not all(math.isfinite(value) for value in similarities):
            raise RuntimeError("CLAP returned a non-finite score")
        classification = classify_cosines({label: value for (label, _), value in zip(CLAP_CANDIDATES, similarities[1:])}, target_label)
        return {"status": "scored", "cosine_similarity": float(similarities[0]), "prompt": prompt, "resampled_frames": int(mono.numel()), "sample_rate": self.target_rate, "classification": classification}


SCORE_FIELDS = ("semantic_match_1_5", "naturalness_1_5", "control_match_1_5", "artifact_absence_1_5")
LISTENING_COLUMNS = ("trial_id", "audio_file", "prompt", "rater_id") + SCORE_FIELDS + ("heard_label", "notes")
LISTENING_INSTRUCTIONS = """多动物声音盲听评分说明

只分发 participant 文件夹；organizer_key.json 含模型身份与源文件映射，由组织者保管。
不会自动播放。由参与者主动播放 audio 中的音频，并填写 listening.csv 的 rater_id 与评分。
每名参与者独立保存一份CSV；同一参与者对同一 trial_id 只保留一条记录。

所有维度使用整数1到5，分数越高越好；无法判断的维度留空，不填0：
semantic_match_1_5：声音与文字中动物/声音类别匹配程度，1明显不符，3部分匹配，5清楚匹配。
naturalness_1_5：听起来像自然动物录音的程度，1明显人工，3混合，5自然；不要求物种专家认证。
control_match_1_5：次数、间隔、渐弱等可听控制与提示词匹配程度，1不符，3部分符合，5清楚符合。
artifact_absence_1_5：缺少杂音、异常失真、无关人声/音乐的程度，1严重，3部分，5基本没有。
heard_label：可选，填写你实际听到的动物/声音类别；notes 可记录不确定之处。

播放前使用同一设备和舒适且固定的音量；不自动归一化原始文件。避免从源文件名猜模型。
评分只代表本次参与者和样本的主观判断。小样本均值不证明模型总体更好。
"""


def create_listening_pack(run_files, output_dir, *, randomization_seed=20261016):
    if not run_files:
        raise ValueError("At least one run is required")
    if isinstance(randomization_seed, bool) or not isinstance(randomization_seed, int):
        raise ValueError("randomization_seed must be an integer")
    candidates, sources = [], {}
    for run_file in run_files:
        run_file = Path(run_file).resolve()
        run, items = load_run_items(run_file)
        run_hash = file_hash(run_file)
        if run_hash in sources:
            raise ValueError("The same run was supplied more than once")
        sources[run_hash] = {"run_path": str(run_file), "status": run.get("status"), "generator": run.get("plan", {}).get("config", {})}
        for item in items:
            actual = file_hash(item["path"])
            if actual != item["record"]["sha256"].lower():
                raise ValueError("An audio hash differs from its run record; listening pack was not created")
            if not isinstance(item["job"].get("prompt"), str) or not item["job"]["prompt"].strip():
                raise ValueError("Every listening item needs a target prompt")
            candidates.append(dict(item, run_sha256=run_hash, audio_sha256=actual))
    if not candidates:
        raise ValueError("No completed audio to include in a listening pack")
    output = Path(output_dir)
    if output.exists():
        raise ValueError("Listening output directory exists; choose a new one")
    random.Random(randomization_seed).shuffle(candidates)
    participant = output / "participant"
    (participant / "audio").mkdir(parents=True)
    rows, key = [], []
    for number, item in enumerate(candidates, 1):
        trial_id = f"clip_{number:04d}"
        relative = f"audio/{trial_id}{item['path'].suffix.lower()}"
        copied = participant / relative
        shutil.copyfile(item["path"], copied)
        if file_hash(copied) != item["audio_sha256"]:
            raise RuntimeError("Copied listening audio failed its integrity check")
        row = {field: "" for field in LISTENING_COLUMNS}
        row.update(trial_id=trial_id, audio_file=relative, prompt=item["job"]["prompt"])
        rows.append(row)
        key.append({"trial_id": trial_id, "audio_file": relative, "prompt": item["job"]["prompt"], "run_sha256": item["run_sha256"], "job_id": item["job"]["job_id"], "label": item["job"].get("label"), "scenario": item["job"].get("scenario"), "original_path": str(item["path"]), "audio_sha256": item["audio_sha256"]})
    _write_csv(participant / "listening.csv", rows, LISTENING_COLUMNS)
    (participant / "instructions.txt").write_text(LISTENING_INSTRUCTIONS, encoding="utf-8")
    organizer = {"schema_version": "animal-voice-listening-v1", "randomization_seed": randomization_seed, "sources": sources, "trials": key, "warning": "Keep this key private from raters. Share only the participant folder."}
    write_json(output / "organizer_key.json", organizer)
    return {"status": "template_created_not_scored", "trials": len(rows), "participant_folder": str(participant), "private_key": str(output / "organizer_key.json")}


def _statistics(values):
    return {"count": len(values), "mean": statistics.mean(values) if values else None, "median": statistics.median(values) if values else None, "sample_stddev": statistics.stdev(values) if len(values) >= 2 else None}


def summarize_listening(rating_files, organizer_key):
    key = json.loads(Path(organizer_key).read_text(encoding="utf-8-sig"))
    if key.get("schema_version") != "animal-voice-listening-v1":
        raise ValueError("Unsupported organizer key schema")
    trials = {item["trial_id"]: item for item in key["trials"]}
    if len(trials) != len(key["trials"]):
        raise ValueError("Duplicate trial IDs in organizer key")
    scores = {trial_id: {field: [] for field in SCORE_FIELDS} for trial_id in trials}
    seen, raters = set(), set()
    complete, partial, blank = 0, 0, 0
    for rating_file in rating_files:
        with Path(rating_file).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not set(LISTENING_COLUMNS).issubset(reader.fieldnames):
                raise ValueError("Ratings CSV is missing template columns")
            for number, row in enumerate(reader, 2):
                trial = row.get("trial_id", "")
                if trial not in trials:
                    raise ValueError(f"Unknown trial_id {trial!r} on row {number}")
                if row.get("audio_file") != trials[trial]["audio_file"] or row.get("prompt") != trials[trial]["prompt"]:
                    raise ValueError(f"Template audio/prompt changed on row {number}")
                present = [field for field in SCORE_FIELDS if (row.get(field) or "").strip()]
                if not present:
                    blank += 1
                    continue
                rater = (row.get("rater_id") or "").strip()
                if not rater:
                    raise ValueError(f"Scored row {number} has no rater_id")
                identity = (trial, rater)
                if identity in seen:
                    raise ValueError(f"Duplicate rating for trial {trial} and rater {rater}")
                seen.add(identity)
                raters.add(rater)
                for field in present:
                    try:
                        value = float(row[field])
                    except ValueError as exc:
                        raise ValueError(f"Invalid {field} on row {number}") from exc
                    if not math.isfinite(value) or value != int(value) or not 1 <= value <= 5:
                        raise ValueError(f"{field} must be an integer from 1 to 5 on row {number}")
                    scores[trial][field].append(int(value))
                if len(present) == len(SCORE_FIELDS):
                    complete += 1
                else:
                    partial += 1
    by_trial = []
    for trial, score_map in scores.items():
        by_trial.append({"trial_id": trial, "run_sha256": trials[trial]["run_sha256"], "job_id": trials[trial]["job_id"], "metrics": {field: _statistics(values) for field, values in score_map.items()}})
    by_run = []
    for run_hash, source in key["sources"].items():
        rows = [row for row in by_trial if row["run_sha256"] == run_hash]
        means = {field: [row["metrics"][field]["mean"] for row in rows if row["metrics"][field]["count"]] for field in SCORE_FIELDS}
        by_run.append({"run_sha256": run_hash, "source": source, "total_trials": len(rows), "metrics_over_trial_means": {field: _statistics(values) for field, values in means.items()}})
    return {
        "schema_version": "animal-voice-listening-summary-v1", "status": "scored" if seen else "not_scored",
        "organizer_key_sha256": file_hash(organizer_key), "rating_files_sha256": {str(path): file_hash(path) for path in rating_files},
        "raters": len(raters), "scored_rows": len(seen), "complete_rows": complete, "partial_rows": partial, "unscored_rows": blank,
        "by_trial": by_trial, "by_run": by_run,
        "aggregation": "For each metric, average raters within each trial, then average trial means within each run. Missing scores remain missing; no zero imputation.",
        "limitations": "Descriptive summaries only. Unbalanced raters, clip choice and small samples limit interpretation; no significance or model superiority claim is computed.",
    }

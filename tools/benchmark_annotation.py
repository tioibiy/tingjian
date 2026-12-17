"""Reproducible real-source mixture stress test, not strong-label SED accuracy.

The source insertion support is known exactly; natural vocalization boundaries
and species remain unreviewed. Development mixtures choose thresholds, validation
chooses whether to retain that candidate, and test is opened only after freezing.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice import annotation as a

ANIMALS = ("bird", "cat", "cricket", "dog", "frog")
ENVIRONMENT = ("rain", "wind", "traffic")
SPLITS = ("train", "validation", "test")
EVALUATED_LABELS = (*ANIMALS, *ENVIRONMENT)
ARCHIVE_SHA = "8b7dd17fce34538a9236f502520b7c67be278b9b290c8d32461995b78680770b"


def write_json(path, value):
    a._write_json(path, value)


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def prepare_sources(destination, background_manifest):
    archive = ROOT / "data/annotation_source_subset_v1.tar"
    if a.sha256(archive) != ARCHIVE_SHA:
        raise ValueError("Transferred source archive hash mismatch")
    folder = destination / "sources"
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for entry in tar.getmembers():
            if not entry.isfile() or not entry.name.startswith("audio/") or Path(entry.name).name != entry.name.split("/")[-1] or ".." in Path(entry.name).parts:
                raise ValueError("Unexpected archive member")
            path = folder / Path(entry.name).name
            data = tar.extractfile(entry).read()
            if path.exists() and path.read_bytes() != data:
                raise ValueError("Existing source differs")
            if not path.exists():
                path.write_bytes(data)
    all_animals = load_rows(ROOT / "reports/fsd50k_downloaded_candidates.jsonl")
    animals = [dict(row, local_path=str(folder / (row["source_id"] + ".wav"))) for row in all_animals if (folder / (row["source_id"] + ".wav")).exists()]
    backgrounds = [dict(row, local_path=row["audio_path"]) for row in load_rows(background_manifest) if row["label"] in ENVIRONMENT]
    rows = animals + backgrounds
    if len(animals) != 75 or any(not any(row["label"] == label and row["split"] == split for row in backgrounds) for label in ENVIRONMENT for split in SPLITS):
        raise ValueError("Expected 75 animals and at least one background per requested group/split")
    for row in rows:
        if a.sha256(row["local_path"]) != row["audio_sha256"] or row["manually_verified"] is not False:
            raise ValueError("Source hash/review status mismatch")
    isolation = {}
    for field in ("source_id", "audio_sha256", "author", "pcm_sha256"):
        seen = defaultdict(set)
        for row in rows:
            value = row["waveform"][field] if field == "pcm_sha256" else str(row[field]).strip().casefold()
            seen[value].add(row["split"])
        duplicates = [key for key, values in seen.items() if len(values) > 1]
        isolation[field] = {"cross_split_count": len(duplicates), "values": duplicates}
    if any(item["cross_split_count"] for item in isolation.values()):
        raise ValueError("Source leakage detected")
    write_json(destination / "source_audit.json", {"source_count": len(rows), "animal_count": len(animals), "background_count": len(backgrounds),
                "counts": dict(Counter(row["split"] for row in rows)), "isolation": isolation, "manually_reviewed_count": 0,
                "pretraining_overlap_unknown": True, "near_duplicates_not_excluded": True, "source_archive_sha256": ARCHIVE_SHA})
    (destination / "sources.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return rows


def make_mixtures(rows, destination, config):
    import numpy as np
    import soundfile as sf
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["label"])].append(row)
    for subset in groups.values():
        subset.sort(key=lambda row: int(row["source_id"]))
    folder = destination / "mixtures"
    folder.mkdir(parents=True, exist_ok=True)
    manifests = []
    rate, duration = 32000, 20.48
    starts = (1.28, 3.2, 6.4, 8.32, 11.52)
    for split in SPLITS:
        background_pool = [row for label in ENVIRONMENT for row in groups[(split, label)]]
        for index in range(max(5, len(background_pool))):
            waveform = np.zeros(round(duration * rate), dtype=np.float32)
            tracks = []
            chosen = [(groups[(split, label)][index % 5], starts[position], False) for position, label in enumerate(ANIMALS)]
            chosen.append((background_pool[index % len(background_pool)], 0.0, True))
            for row, start, background in chosen:
                audio, preprocessing = a.decode_mono(row["local_path"], config)
                maximum = len(waveform) if background else round(5.12 * rate)
                crop = audio[:maximum].copy()
                repeats = 1
                if background and len(crop) < maximum:
                    repeats = math.ceil(maximum / len(crop))
                    crop = np.tile(crop, repeats)[:maximum]
                rms = float(np.sqrt(np.mean(crop.astype("float64") ** 2)))
                target_db = -32 if background else -22
                gain = 10 ** (target_db / 20) / max(rms, 1e-7)
                # Limit quiet source amplification, and document every gain.
                gain = min(gain, 10)
                crop *= gain
                fade = min(320, len(crop) // 2)
                if fade:
                    crop[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
                    crop[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
                first = round(start * rate)
                crop = crop[:len(waveform) - first]
                waveform[first:first + len(crop)] += crop
                tracks.append({"label": row["label"], "source_id": row["source_id"], "source_sha256": row["audio_sha256"], "source_split": row["split"],
                               "author": row["author"], "source_url": row["source_url"], "license": row["license"], "license_url": row["license_url"],
                               "attribution": row["attribution"], "formal_labels": row["formal_labels"], "manually_verified": False,
                               "start_seconds": start, "end_seconds": start + len(crop) / rate, "source_crop_start_seconds": 0,
                               "source_crop_end_seconds": min(len(audio), maximum) / rate, "gain": gain, "loop_repetitions": repeats,
                               "fade_seconds": fade / rate, "preprocessing": preprocessing})
            peak = float(np.abs(waveform).max())
            scale = min(1.0, .95 / max(peak, 1e-12))
            waveform *= scale
            path = folder / f"{split}_{index + 1:02d}.wav"
            sf.write(path, waveform, rate, subtype="FLOAT")
            manifests.append({"id": path.stem, "split": split, "audio_path": str(path), "audio_sha256": a.sha256(path), "duration_seconds": duration,
                              "sample_rate": rate, "mix_scale": scale, "tracks": tracks, "reference_kind": "known_source_insertion_support_not_strong_sed_labels",
                              "natural_event_boundaries_reviewed": False})
    write_json(destination / "mixtures.json", {"schema_version": "animal-voice-real-mixture-v1", "selection": "source ID order, no listening or model scores used", "mixtures": manifests})
    return manifests


def frame_counts(events, mixture, labels=None):
    import numpy as np
    labels = EVALUATED_LABELS if labels is None else labels
    step = .1
    times = (np.arange(math.ceil(mixture["duration_seconds"] / step)) + .5) * step
    truth, predicted = np.zeros((len(times), len(labels)), bool), np.zeros((len(times), len(labels)), bool)
    for rows, matrix in ((mixture["tracks"], truth), (events, predicted)):
        for row in rows:
            if row["label"] in labels:
                matrix[:, labels.index(row["label"])] |= (times >= row["start_seconds"]) & (times < row["end_seconds"])
    tp, fp, fn = (predicted & truth).sum(axis=0), (predicted & ~truth).sum(axis=0), (~predicted & truth).sum(axis=0)
    animal_columns = [labels.index(label) for label in ANIMALS if label in labels]
    overlap = truth[:, animal_columns].sum(axis=1) >= 2 if animal_columns else np.zeros(len(times), bool)
    return {label: {"tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i])} for i, label in enumerate(labels)}, {
        "true_positive_label_frames": int((predicted & truth)[overlap][:, animal_columns].sum()),
        "reference_label_frames": int(truth[overlap][:, animal_columns].sum()), "overlap_frame_count": int(overlap.sum())}


def ratios(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {**counts, "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def event_counts(events, mixture):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    totals, errors = Counter(tp=0, fp=0, fn=0), []
    per_label = {}
    for label in EVALUATED_LABELS:
        predicted = [r for r in events if r["label"] == label]
        truth = [r for r in mixture["tracks"] if r["label"] == label]
        overlaps = np.zeros((len(predicted), len(truth)))
        for i, p in enumerate(predicted):
            for j, t in enumerate(truth):
                intersection = max(0, min(p["end_seconds"], t["end_seconds"]) - max(p["start_seconds"], t["start_seconds"]))
                union = max(p["end_seconds"], t["end_seconds"]) - min(p["start_seconds"], t["start_seconds"])
                overlaps[i, j] = intersection / union
        matched = []
        if predicted and truth:
            # Cardinality first, then IoU, so a high-IoU edge cannot hide a
            # larger feasible matching at the fixed 0.3 IoU threshold.
            objective = (overlaps >= .3).astype(float) * (min(overlaps.shape) + 1) + overlaps
            left, right = linear_sum_assignment(-objective)
            matched = [(int(i), int(j)) for i, j in zip(left, right) if overlaps[i, j] >= .3]
        counts = {"tp": len(matched), "fp": len(predicted) - len(matched), "fn": len(truth) - len(matched)}
        totals.update(counts)
        per_label[label] = counts
        for i, j in matched:
            errors.append({"label": label, "iou": float(overlaps[i, j]), "onset_absolute_error_seconds": abs(predicted[i]["start_seconds"] - truth[j]["start_seconds"]),
                           "offset_absolute_error_seconds": abs(predicted[i]["end_seconds"] - truth[j]["end_seconds"])})
    return dict(totals), per_label, errors


def summarize(mixtures, scores, config):
    per_label = {label: Counter(tp=0, fp=0, fn=0) for label in EVALUATED_LABELS}
    event_totals, overlap_totals = Counter(tp=0, fp=0, fn=0), Counter()
    errors, details, additional = [], [], Counter()
    for mixture in mixtures:
        events = a.segment_scores(scores[mixture["id"]], mixture["duration_seconds"], config)
        frames, overlap = frame_counts(events, mixture)
        for label, count in frames.items():
            per_label[label].update(count)
        event_count, event_by_label, boundaries = event_counts(events, mixture)
        event_totals.update(event_count)
        overlap_totals.update(overlap)
        errors.extend(boundaries)
        additional.update(row["label"] for row in events if row["label"] not in EVALUATED_LABELS)
        details.append({"id": mixture["id"], "events": events, "frame_counts": frames, "event_counts": event_count, "event_counts_per_label": event_by_label,
                        "matched_boundary_errors": boundaries, "overlap": overlap})
    counts = Counter(tp=0, fp=0, fn=0)
    for item in per_label.values():
        counts.update(item)
    denominator = overlap_totals["reference_label_frames"]
    return {"frame": ratios(counts), "frame_per_label": {label: ratios(value) for label, value in per_label.items()},
            "event": ratios(event_totals), "event_iou_threshold": .3, "frame_step_seconds": .1,
            "animal_overlap": {**dict(overlap_totals), "recall": overlap_totals["true_positive_label_frames"] / denominator if denominator else None},
            "onset_mae_seconds": sum(row["onset_absolute_error_seconds"] for row in errors) / len(errors) if errors else None,
            "offset_mae_seconds": sum(row["offset_absolute_error_seconds"] for row in errors) / len(errors) if errors else None,
            "matched_event_count": len(errors), "additional_unverified_labels": dict(additional), "mixtures": details}


def main():
    global ENVIRONMENT, EVALUATED_LABELS
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/annotation_benchmark_v1")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--background-manifest", type=Path, default=ROOT / "data/annotation_backgrounds_v1/downloaded_candidates.jsonl")
    parser.add_argument("--environment-labels", nargs="+", choices=("rain", "wind", "traffic"), default=list(ENVIRONMENT))
    args = parser.parse_args()
    ENVIRONMENT = tuple(dict.fromkeys(args.environment_labels))
    EVALUATED_LABELS = (*ANIMALS, *ENVIRONMENT)
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "benchmark.json").exists():
        raise ValueError("Completed benchmark exists; do not silently retune test")
    config = a.load_config(ROOT / "configs/annotation_panns.json")
    if not (destination / "mixtures.json").exists():
        rows = prepare_sources(destination, args.background_manifest)
        mixtures = make_mixtures(rows, destination, config)
    else:
        mixtures = json.loads((destination / "mixtures.json").read_text(encoding="utf-8"))["mixtures"]
    if args.prepare_only:
        print(json.dumps({"mixtures": len(mixtures), "output": str(destination)}))
        return
    scores = {}
    def infer_split(split):
        for mixture in [item for item in mixtures if item["split"] == split]:
            if a.sha256(mixture["audio_path"]) != mixture["audio_sha256"]:
                raise ValueError("Mixture audio changed")
            output = destination / "predictions" / mixture["id"]
            if not (output / "annotation.json").exists():
                result = a.analyze_audio(mixture["audio_path"], output, config_path=ROOT / "configs/annotation_panns.json", allow_manual_only=False)
            else:
                result = json.loads((output / "annotation.json").read_text(encoding="utf-8"))
            if result["config_sha256"] != config["_config_sha256"] or result["audio"]["source_sha256"] != mixture["audio_sha256"]:
                raise ValueError("Cached prediction provenance mismatch")
            score_record = json.loads((output / "frame_scores.json").read_text(encoding="utf-8"))
            if score_record["sha256"] != a.sha256(output / "frame_scores.npy") or score_record["source_sha256"] != mixture["audio_sha256"]:
                raise ValueError("Cached score matrix provenance mismatch")
            scores[mixture["id"]] = np.load(output / "frame_scores.npy", allow_pickle=False)
            print(json.dumps({"stage": "inference", "split": split, "id": mixture["id"], "events": len(result["events"]), "seconds": result["elapsed_seconds"]}), flush=True)

    infer_split("train")
    training = [row for row in mixtures if row["split"] == "train"]
    candidate = copy.deepcopy(config)
    grid = (.1, .15, .2, .25, .35, .5)
    search = {}
    for label in EVALUATED_LABELS:
        candidates = []
        for threshold in grid:
            trial = copy.deepcopy(config)
            trial["thresholds"]["per_label"][label] = {"on": threshold, "off": threshold * .6}
            metrics = summarize(training, scores, trial)["frame_per_label"][label]
            candidates.append({"on": threshold, "off": threshold * .6, **metrics})
        # If tied, prefer the higher threshold to avoid extra proposals.
        best = max(candidates, key=lambda row: (row["f1"], row["on"]))
        candidate["thresholds"]["per_label"][label] = {"on": best["on"], "off": best["off"]}
        search[label] = candidates
    infer_split("validation")
    validation = [row for row in mixtures if row["split"] == "validation"]
    default_validation = summarize(validation, scores, config)
    tuned_validation = summarize(validation, scores, candidate)
    accepted = tuned_validation["frame"]["f1"] >= default_validation["frame"]["f1"]
    selected = candidate if accepted else copy.deepcopy(config)
    selected["calibration"] = {"status": "source_insertion_proxy_calibrated" if accepted else "default_retained_after_validation",
                               "development_split": "train", "selection_split": "validation", "test_used_for_tuning": False,
                               "objective": "100ms source-insertion-support multilabel F1, not natural-event accuracy",
                               "candidate_accepted": accepted, "human_review_completed": False}
    frozen = {key: value for key, value in selected.items() if not key.startswith("_")}
    frozen_path = ROOT / "configs/annotation_panns_calibrated_v1.json"
    write_json(frozen_path, frozen)
    frozen_sha = a.sha256(frozen_path)
    write_json(destination / "threshold_freeze.json", {"config_sha256": frozen_sha, "test_used_for_tuning": False,
               "search": search, "candidate_accepted": accepted, "validation_default_frame_f1": default_validation["frame"]["f1"],
               "validation_candidate_frame_f1": tuned_validation["frame"]["f1"], "frozen_before_test_inference": True,
               "test_prediction_files_present_at_freeze": sum((destination / "predictions" / row["id"] / "annotation.json").exists() for row in mixtures if row["split"] == "test")})
    infer_split("test")
    test = [row for row in mixtures if row["split"] == "test"]
    report = {"schema_version": "animal-voice-annotation-benchmark-v1", "status": "completed", "mixture_count": len(mixtures),
              "config_sha256": config["_config_sha256"], "frozen_config_sha256": frozen_sha,
              "evaluated_labels": list(EVALUATED_LABELS), "native_temporal_stride_seconds": .32,
              "reference_kind": "known_source_insertion_support_not_manually_verified_natural_events",
              "test_used_for_tuning": False, "human_review_completed": False, "candidate_accepted": accepted,
              "validation_default": default_validation, "validation_candidate": tuned_validation,
              "test_default": summarize(test, scores, config), "test_selected": summarize(test, scores, selected),
              "limitations": ["Source-level metadata is weak and unreviewed; placement windows include pauses and co-occurring sounds.",
                              "False positives mean proposals outside known insertion support, not verified audible false alarms.",
                              "Additional taxonomy classes are reported separately and cannot be called false without review.",
                              "Mixtures reuse sources within each split and are not independent recordings; see source_audit.json for actual counts.",
                              "Only the explicitly listed groups are evaluated; remaining categories have no measured accuracy here.",
                              "Timing errors are relative to inserted source support, not annotated onset/offset of vocalizations.",
                              "Threshold fitting is a small proxy calibration, not probability calibration.",
                              "No test thresholds tuned; uploader/hash/PCM isolation does not exclude near duplicates or pretraining overlap."]}
    write_json(destination / "benchmark.json", report)
    print(json.dumps({"status": "completed", "accepted": accepted, "test_frame": report["test_selected"]["frame"],
                      "overlap": report["test_selected"]["animal_overlap"], "events": report["test_selected"]["event"]}), flush=True)


if __name__ == "__main__":
    main()

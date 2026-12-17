"""Frozen-threshold positive-clip coverage and paired mixing interference audit.

Full originals and matched, faded/gained/cropped single-source placements are
evaluated separately. Existing mixture predictions are reused without tuning.
This measures agreement with unreviewed clip metadata, not acoustic accuracy.
"""
import argparse
import copy
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice import annotation as a

ANIMALS = ("bird", "cat", "cricket", "dog", "frog")


def target_detection(scores, duration, label, config, support=None):
    column = [row["label"] for row in config["taxonomy"]].index(label)
    target = [row for row in a.segment_scores(scores, duration, config) if row["label"] == label]
    start, end = support or (0, duration)
    hits = [row for row in target if min(end, row["end_seconds"]) > max(start, row["start_seconds"])]
    return {"detected": bool(hits), "event_count": len(target), "overlapping_event_count": len(hits),
            "maximum_activation": float(scores[:, column].max()), "events": target,
            "support_start_seconds": start, "support_end_seconds": end}


def summarize(rows):
    result = {}
    for label in ("all", *ANIMALS):
        subset = rows if label == "all" else [row for row in rows if row["label"] == label]
        counts = {kind: sum(row[kind]["detected"] for row in subset) for kind in ("full_original", "matched_solo", "mixed")}
        lost = sum(row["matched_solo"]["detected"] and not row["mixed"]["detected"] for row in subset)
        gained = sum(not row["matched_solo"]["detected"] and row["mixed"]["detected"] for row in subset)
        both_missed = sum(not row["matched_solo"]["detected"] and not row["mixed"]["detected"] for row in subset)
        result[label] = {"count": len(subset), "detected_counts": counts, "detection_rates": {key: value / len(subset) if subset else None for key, value in counts.items()},
                         "detected_solo_but_lost_in_mix": lost, "missed_solo_but_detected_in_mix": gained, "missed_both_solo_and_mix": both_missed}
    return result


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=ROOT / "reports/annotation_benchmark_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/annotation_isolated_v1")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "isolated_evaluation.json").exists():
        raise ValueError("Completed reference evaluation exists")
    config = a.load_config(ROOT / "configs/annotation_panns_calibrated_v1.json")
    baseline = a.load_config(ROOT / "configs/annotation_panns.json")
    ignored = {"thresholds", "calibration"}
    compatible = lambda value: {key: item for key, item in value.items() if key not in ignored and not key.startswith("_")}
    if compatible(config) != compatible(baseline):
        raise ValueError("Frozen model preprocessing differs from cached mixture scores")
    freeze = json.loads((args.benchmark_dir / "threshold_freeze.json").read_text(encoding="utf-8"))
    if freeze["config_sha256"] != config["_config_sha256"] or not freeze["frozen_before_test_inference"] or freeze["test_prediction_files_present_at_freeze"] != 0:
        raise ValueError("Invalid original threshold freeze provenance")
    sources = [json.loads(line) for line in (args.benchmark_dir / "sources.jsonl").read_text(encoding="utf-8").splitlines()]
    sources = [row for row in sources if row["label"] in ANIMALS]
    if len(sources) != 75:
        raise ValueError("Expected 75 isolated animal sources")
    mixtures = json.loads((args.benchmark_dir / "mixtures.json").read_text(encoding="utf-8"))["mixtures"]
    paired = {}
    for mixture in mixtures:
        record = json.loads((args.benchmark_dir / "predictions" / mixture["id"] / "frame_scores.json").read_text(encoding="utf-8"))
        path = args.benchmark_dir / "predictions" / mixture["id"] / "frame_scores.npy"
        if record["sha256"] != a.sha256(path) or record["source_sha256"] != mixture["audio_sha256"] or record["config_sha256"] != baseline["_config_sha256"]:
            raise ValueError("Mixture score provenance mismatch")
        scores = np.load(path, allow_pickle=False)
        for track in mixture["tracks"]:
            if track["label"] in ANIMALS:
                if track["source_id"] in paired:
                    raise ValueError("This comparison requires one placement per source")
                paired[track["source_id"]] = mixture, track, scores
    if set(paired) != {row["source_id"] for row in sources}:
        raise ValueError("Source/mixture pairing incomplete")
    model, indices, provenance = a.load_model(config)
    records, started = [], time.monotonic()
    ordered_sources = sorted(sources, key=lambda item: (item["split"], item["label"], int(item["source_id"])))
    for index, row in enumerate(ordered_sources, 1):
        if a.sha256(row["local_path"]) != row["audio_sha256"]:
            raise ValueError("Real source audio changed")
        waveform, preprocessing = a.decode_mono(row["local_path"], config)
        duration = row["waveform"]["duration_seconds"]
        full = a.infer_frames(waveform, config, model, indices)[:math.ceil(duration / .01 - 1e-8)]
        mixture, track, mixed_scores = paired[row["source_id"]]
        # Same source crop, linear gain, fade, global mixture scale, start time,
        # context and duration; only other sources are removed.
        first = round(track["start_seconds"] * 32000)
        count = round((track["end_seconds"] - track["start_seconds"]) * 32000)
        crop = waveform[:count].copy() * track["gain"]
        fade = round(track["fade_seconds"] * 32000)
        if fade:
            crop[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            crop[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        solo = np.zeros(round(mixture["duration_seconds"] * 32000), dtype=np.float32)
        solo[first:first + len(crop)] = crop
        solo *= mixture["mix_scale"]
        solo_scores = a.infer_frames(solo, config, model, indices)
        support = track["start_seconds"], track["end_seconds"]
        result = {"source_id": row["source_id"], "label": row["label"], "split": row["split"], "source_sha256": row["audio_sha256"],
                  "source_url": row["source_url"], "author": row["author"], "license": row["license"], "manually_verified": False,
                  "full_duration_seconds": duration, "preprocessing": preprocessing, "mixture_id": mixture["id"], "mixture_sha256": mixture["audio_sha256"],
                  "solo_float32_pcm_sha256": __import__("hashlib").sha256(solo.tobytes()).hexdigest(),
                  "full_original": target_detection(full, duration, row["label"], config),
                  "matched_solo": target_detection(solo_scores, mixture["duration_seconds"], row["label"], config, support),
                  "mixed": target_detection(mixed_scores, mixture["duration_seconds"], row["label"], config, support)}
        records.append(result)
        if index % 5 == 0:
            a._write_json(output / "progress.json", {"status": "running", "completed": index, "total": 75, "elapsed_seconds": time.monotonic() - started})
            print(json.dumps({"completed": index, "total": 75, "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    report = {"schema_version": "animal-voice-annotation-isolated-v1", "status": "completed", "count": len(records),
              "config_sha256": config["_config_sha256"], "model": provenance, "thresholds_changed": False, "test_used_for_tuning": False,
              "positive_clip_detection_definition": "at least one accepted target-class proposal; paired cases additionally require temporal intersection with known source placement",
              "overall": summarize(records), "by_split": {split: summarize([row for row in records if row["split"] == split]) for split in ("train", "validation", "test")},
              "elapsed_seconds": round(time.monotonic() - started, 3), "records": records,
              "limitations": ["FSD50K positive clip metadata remains unreviewed; this is positive-label proposal coverage, not precision or overall accuracy.",
                              "Full original and matched crop have different content/context; only matched solo vs mixed isolates added-source interference.",
                              "A proposal intersecting a source window does not verify the vocalization itself or its natural boundaries.",
                              "Training/validation subsets informed proxy thresholds; test did not. Near duplicates and pretraining overlap remain unknown.",
                              "All 75 comparisons use the existing frozen thresholds, with no tuning or source selection based on these results."]}
    a._write_json(output / "isolated_evaluation.json", report)
    a._write_json(output / "progress.json", {"status": "completed", "completed": 75, "total": 75, "elapsed_seconds": report["elapsed_seconds"]})
    print(json.dumps({"status": "completed", "overall": report["overall"], "test": report["by_split"]["test"]}), flush=True)


if __name__ == "__main__":
    main()

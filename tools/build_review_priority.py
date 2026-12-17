"""Rank unreviewed FSD50K cat and dog crops for a human listener, offline."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from animal_voice import annotation
import prepare_generation_data_v3 as source

DATA = source.DATA
REPORT = ROOT / "reports/review_priority_v1"
QUOTAS = {"train": 10, "validation": 3}
ANIMALS = ("cat", "dog")
HOP = 0.32


def inputs(data=DATA):
    rows = []
    for split in QUOTAS:
        for row in source.load_jsonl(data / f"{split}_review_queue.jsonl"):
            if row["split"] != split or row["label"] not in ANIMALS:
                raise ValueError("Invalid review split or target")
            if not row["candidate_author_group"] or not row["source_pcm_sha256"]:
                raise ValueError("Missing uploader or PCM identity")
            path = (data / row["audio_relpath"]).resolve()
            if path.parent != (data / "audio").resolve() or path.suffix.lower() != ".wav":
                raise ValueError("Expected a WAV in the source audio directory")
            rows.append(row)
    if len({r["audio_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate audio id")
    source.audit_isolation(rows)
    return rows


def checked_path(row, data=DATA):
    path = data / row["audio_relpath"]
    if annotation.sha256(path) != row["sha256"]:
        raise ValueError("Audio changed: " + row["audio_id"])
    return path


def score(rows, data=DATA, report=REPORT):
    """Save native 320 ms activations, without re-encoding the recordings."""
    started = time.monotonic()
    cfg = annotation.load_config()
    cfg["cpu_threads"] = 2
    model, indices, provenance = annotation.load_model(cfg)
    labels = [row["label"] for row in cfg["taxonomy"]]
    if cfg["native_stride_seconds"] != HOP or cfg["frame_hop_seconds"] != .01:
        raise ValueError("Unexpected PANNs time grid")
    eligible = [r for r in rows if r["automatic_technical_checks_passed"]]
    records = []
    for i, row in enumerate(eligible, 1):
        wave, _ = annotation.decode_mono(checked_path(row, data), cfg)
        frames = annotation.infer_frames(wave, cfg, model, indices)[::32]
        records.append({"audio_id": row["audio_id"], "sha256": row["sha256"],
                        "frames": frames.astype(float).round(8).tolist()})
        if i == 1 or i % 20 == 0 or i == len(eligible):
            print(f"PANNs CPU {i}/{len(eligible)} | {time.monotonic()-started:.1f}s", flush=True)
    source.write_jsonl(report / "activations.jsonl", records)
    source.write_json(report / "inference.json", {
        "model": provenance, "labels": labels, "cfg_sha256": cfg["_config_sha256"],
        "scorer_sha256": annotation.sha256(annotation.__file__), "threads": cfg["cpu_threads"],
        "count": len(records), "elapsed_seconds": round(time.monotonic() - started, 2),
        "activations_sha256": annotation.sha256(report / "activations.jsonl"),
    })


def windows(frames, labels, target, duration):
    """Use time-weighted averages so a partial final model step has its real length."""
    scores = np.asarray(frames, dtype=float)
    if (scores.ndim != 2 or scores.shape[1] != len(labels)
            or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
            or len(scores) * HOP < duration - 1e-5 or (len(scores)-1)*HOP > duration + 1e-5):
        raise ValueError("Invalid scores or duration")
    idx = labels.index(target)
    speech, music = labels.index("speech"), labels.index("music")
    others = [i for i in range(len(labels)) if i not in (idx, speech, music)]
    length = int(duration * 1000)
    width = min(3200, length)
    if width < 300:
        return []
    bins = np.arange(len(scores)) * 320
    starts = sorted(set(range(0, length-width+1, 320)) | {length-width})
    candidates = []
    for start in starts:
        end = start + width
        weights = np.maximum(0, np.minimum(bins + 320, end) - np.maximum(bins, start))
        peak = scores[weights > 0].max(axis=0)
        mean = np.average(scores[:, idx], weights=weights)
        rival = max(others, key=lambda i: peak[i])
        rank = .5 * (mean + peak[idx]) - max(peak[speech], peak[music]) - .35 * peak[rival]
        candidates.append(dict(start_seconds=start/1000, end_seconds=end/1000,
            score=round(float(rank), 8), target_peak=float(peak[idx]), target_mean=round(float(mean), 8),
            speech_peak=float(peak[speech]), music_peak=float(peak[music]),
            other_label=labels[rival], other_peak=float(peak[rival])))
    return sorted(candidates, key=lambda w: -w["score"])


def best_crop(row, frames, labels, data=DATA):
    samples, rate = sf.read(checked_path(row, data), dtype="float32", always_2d=True)
    if rate != 44100 or samples.shape != (row["frames"], 1) or abs(len(samples)/rate-row["duration_seconds"]) > 1e-6:
        raise ValueError("Expected the original mono 44.1 kHz release")
    for w in windows(frames, labels, row["label"], len(samples)/rate):
        clip = samples[round(rate*w["start_seconds"]):round(rate*w["end_seconds"])]
        buf = io.BytesIO()
        sf.write(buf, np.repeat(clip, 2, axis=1), rate, format="WAV", subtype="FLOAT")
        quality = source.analyze_wave(buf.getvalue())
        if quality["automatic_technical_checks_passed"]:
            return {**{k: row[k] for k in ("audio_id", "sha256", "label", "split", "source_id",
                "candidate_author_group", "audio_relpath", "duration_seconds", "source_url", "license",
                "author", "source_pcm_sha256")}, **w, "crop_rms": quality["rms"],
                "crop_clipping_fraction": quality["clipping_fraction"]}
    return None


def prioritize(rows, quotas=QUOTAS):
    """Take each uploader's highest scoring recording first across both targets."""
    groups = {(s, a): [] for s in quotas for a in ANIMALS}
    seen_pcm = set()
    for r in sorted(rows, key=lambda r: (-r["score"], r["audio_id"])):
        if r["source_pcm_sha256"] in seen_pcm:
            continue
        seen_pcm.add(r["source_pcm_sha256"])
        groups[r["split"], r["label"]].append(r)
    ordered, count, authors = [], Counter(), Counter()
    while any(groups.values()):
        for key, group in groups.items():
            if not group:
                continue
            i = min(range(len(group)), key=lambda i: authors[group[i]["candidate_author_group"]])
            r = group.pop(i)
            authors[r["candidate_author_group"]] += 1
            count[key] += 1
            ordered.append({**r, "group_rank": count[key],
                            "first_batch": count[key] <= quotas[r["split"]]})
    if any(count[k] < quotas[k[0]] for k in groups):
        raise ValueError("Too few distinct sources to build initial queue")
    return sorted(ordered, key=lambda r: not r["first_batch"])


def build(rows, data=DATA, report=REPORT):
    run = json.loads((report / "inference.json").read_text(encoding="utf-8"))
    cfg = annotation.load_config()
    if (run["cfg_sha256"] != cfg["_config_sha256"]
            or run["scorer_sha256"] != annotation.sha256(annotation.__file__)
            or run["activations_sha256"] != annotation.sha256(report / "activations.jsonl")
            or run["labels"] != [g["label"] for g in cfg["taxonomy"]]):
        raise ValueError("Stale model configuration or score cache")
    scores = {r["audio_id"]: r for r in source.load_jsonl(report / "activations.jsonl")}
    available = [r for r in rows if r["automatic_technical_checks_passed"]]
    if len(scores) != len(available) or run["count"] != len(available):
        raise ValueError("Score cache count mismatch")
    valid, skipped = [], []
    for r in available:
        record = scores[r["audio_id"]]
        if record["sha256"] != r["sha256"]:
            raise ValueError("Stale recording hash")
        crop = best_crop(r, record["frames"], run["labels"], data)
        if crop:
            valid.append(crop)
        else:
            skipped.append(r["audio_id"])
    queue = prioritize(valid)
    first = [r for r in queue if r["first_batch"]]
    source.write_jsonl(data / "priority_queue.jsonl", queue)
    html = (ROOT / "tools/review_priority.html").read_text(encoding="utf-8")
    payload = json.dumps(queue, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (data / "priority.html").write_text(html.replace("__QUEUE_DATA__", payload), encoding="utf-8")
    bins = []
    for s in QUOTAS:
        for a in ANIMALS:
            group = [r for r in queue if (r["split"], r["label"]) == (s, a)]
            bins.append({"split": s, "label": a, "initial": sum(r["first_batch"] for r in group),
                         "total": len(group)})
    summary = {"total_sources": len(rows), "whole_recording_pass": len(available),
        "crop_checks_failed": skipped, "exact_pcm_duplicates": len(valid)-len(queue),
        "queue": len(queue), "first_batch": len(first), "backups": len(queue)-len(first),
        "first_batch_uploaders": len({r["candidate_author_group"] for r in first}),
        "first_batch_seconds": round(sum(r["end_seconds"]-r["start_seconds"] for r in first), 3),
        "cross_split_overlap": source.audit_isolation(queue),
        "bins": bins,
        "model": run["model"]["name"], "model_seconds": run["elapsed_seconds"],
        "queue_sha256": annotation.sha256(data / "priority_queue.jsonl"),
        "inputs": {s: annotation.sha256(data / f"{s}_review_queue.jsonl") for s in QUOTAS}}
    source.write_json(report / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Use existing verified PANNs output")
    args = parser.parse_args()
    sources = inputs()
    if not args.reuse:
        score(sources)
    build(sources)

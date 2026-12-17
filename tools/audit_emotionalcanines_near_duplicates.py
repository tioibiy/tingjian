"""Predefined CPU waveform-similarity audit; never changes source data or splits."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
import scipy
from scipy.signal import correlate, correlation_lags, resample_poly, welch
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.audit_emotionalcanines import write_json


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(waveform, config):
    n = min(512, len(waveform))
    freq, power = welch(waveform, fs=config["coarse_sample_rate"], nperseg=n, noverlap=n // 2, nfft=512)
    values = np.interp(np.linspace(0, config["coarse_sample_rate"] / 2, config["spectral_fingerprint_bins"]), freq, power)
    values = 10 * np.log10(np.maximum(values, 1e-20))
    values = np.maximum(values - values.max(), config["spectral_floor_db"])
    values -= values.mean()
    norm = np.linalg.norm(values)
    return values / norm if norm > 1e-12 else np.zeros_like(values)


def aligned_ranges(n, m, lag):
    x_start, y_start = max(0, lag), max(0, -lag)
    count = min(n - x_start, m - y_start)
    return x_start, y_start, count


def best_normalized_correlation(x, y, max_lag, minimum_fraction):
    n, m = len(x), len(y)
    if min(n, m) < 2:
        return None
    dots = correlate(x, y, mode="full", method="fft")
    lags = correlation_lags(n, m, mode="full")
    mask = np.abs(lags) <= max_lag
    lags, dots = lags[mask], dots[mask]
    x_start, y_start = np.maximum(0, lags), np.maximum(0, -lags)
    count = np.minimum(n - x_start, m - y_start)
    valid = count >= max(2, math.ceil(min(n, m) * minimum_fraction))
    sx = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    sy = np.concatenate(([0.0], np.cumsum(y, dtype=np.float64)))
    sx2 = np.concatenate(([0.0], np.cumsum(x * x, dtype=np.float64)))
    sy2 = np.concatenate(([0.0], np.cumsum(y * y, dtype=np.float64)))
    sum_x, sum_y = sx[x_start + count] - sx[x_start], sy[y_start + count] - sy[y_start]
    energy_x = sx2[x_start + count] - sx2[x_start] - sum_x ** 2 / count
    energy_y = sy2[y_start + count] - sy2[y_start] - sum_y ** 2 / count
    denominator = np.sqrt(np.maximum(energy_x, 0) * np.maximum(energy_y, 0))
    valid &= denominator > 1e-12
    if not valid.any():
        return None
    scores = np.zeros_like(dots, dtype=np.float64)
    scores[valid] = (dots[valid] - sum_x[valid] * sum_y[valid] / count[valid]) / denominator[valid]
    index = np.argmax(np.where(valid, np.abs(scores), -1))
    return {"signed_correlation": float(np.clip(scores[index], -1, 1)), "lag_samples": int(lags[index]),
            "x_start": int(x_start[index]), "y_start": int(y_start[index]), "overlap_samples": int(count[index])}


def refine_native(x, y, center_lag, radius, max_lag, minimum_fraction):
    best = None
    for lag in range(max(-max_lag, center_lag - radius), min(max_lag, center_lag + radius) + 1):
        i, j, length = aligned_ranges(len(x), len(y), lag)
        if length < max(2, math.ceil(min(len(x), len(y)) * minimum_fraction)):
            continue
        a, b = x[i:i + length].astype(np.float64), y[j:j + length].astype(np.float64)
        ac, bc = a - a.mean(), b - b.mean()
        denominator = np.linalg.norm(ac) * np.linalg.norm(bc)
        if denominator < 1e-12:
            continue
        score = float(np.clip(np.dot(ac, bc) / denominator, -1, 1))
        if best is None or abs(score) > abs(best["signed_correlation"]):
            gain = float(np.dot(ac, bc) / np.dot(bc, bc))
            offset = float(a.mean() - gain * b.mean())
            residual = float(np.sqrt(np.mean((a - (gain * b + offset)) ** 2)) / np.sqrt(np.mean(ac ** 2)))
            best = {"signed_correlation": score, "lag_samples": lag, "x_start": i, "y_start": j, "overlap_samples": length,
                    "gain_y_to_x": gain, "offset_y_to_x": offset, "normalized_affine_residual_rmse": residual,
                    "aligned_samples_exactly_equal": bool(np.array_equal(a, b))}
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/emotionalcanines_research/clean_manifest.jsonl")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/emotionalcanines_near_duplicate_audit_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/emotionalcanines_near_duplicate_audit_v1.json")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve completed audit; select a new output path")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if file_sha(args.manifest) != config["input_manifest_sha256"] or config["automatic_exclusion"] is not False:
        raise ValueError("Manifest or exclusion policy differs from the frozen audit")
    if config["same_breed_only"] is not True or config["cross_official_split_only"] is not True:
        raise ValueError("This audit only implements same-breed cross-split candidates")
    started = time.monotonic()
    frozen_at = datetime.now(timezone.utc).isoformat()
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    native, coarse, fingerprints, sample_rates = [], [], [], []
    for row in records:
        path = Path(row["local_path"])
        if file_sha(path) != row["file_sha256"]:
            raise ValueError("Source audio hash changed")
        audio, rate = sf.read(path, dtype="float64", always_2d=True)
        if audio.shape[1] != 1 or rate != 16000 or not np.isfinite(audio).all():
            raise ValueError("Unexpected source audio format")
        signal = audio[:, 0]
        reduced = resample_poly(signal, 1, 4)
        native.append(signal)
        coarse.append(reduced)
        fingerprints.append(fingerprint(reduced, config))
        sample_rates.append(rate)
    matrix = np.asarray(fingerprints)
    similarity = matrix @ matrix.T
    durations = np.asarray([r["duration_seconds"] for r in records])
    pairs = set()
    for i, row in enumerate(records):
        ratio = np.minimum(durations, durations[i]) / np.maximum(durations, durations[i])
        eligible = [j for j, other in enumerate(records) if other["breed"] == row["breed"] and other["split"] != row["split"]
                    and ratio[j] >= config["minimum_duration_ratio"] and similarity[i, j] >= config["minimum_fingerprint_cosine"]]
        eligible.sort(key=lambda j: (-similarity[i, j], records[j]["audio_id"]))
        for j in eligible[:config["maximum_neighbors_per_clip"]]:
            pairs.add(tuple(sorted((i, j))))
    print(json.dumps({"stage": "candidate_set_frozen", "files": len(records), "pairs": len(pairs), "config_sha256": file_sha(args.config)}), flush=True)
    candidates, inspected, coarse_passed = [], [], 0
    for progress, (i, j) in enumerate(sorted(pairs), 1):
        match = best_normalized_correlation(coarse[i], coarse[j], round(config["coarse_sample_rate"] * config["maximum_absolute_lag_seconds"]), config["minimum_overlap_fraction_of_shorter_clip"])
        entry = {"audio_id_a": records[i]["audio_id"], "audio_id_b": records[j]["audio_id"], "fingerprint_cosine": float(similarity[i, j]),
                 "coarse_signed_correlation": match["signed_correlation"] if match else None}
        if match and abs(match["signed_correlation"]) >= config["coarse_absolute_correlation_gate"]:
            coarse_passed += 1
            exact = refine_native(native[i], native[j], match["lag_samples"] * 4, config["native_lag_refinement_radius_samples"],
                                  round(sample_rates[i] * config["maximum_absolute_lag_seconds"]), config["minimum_overlap_fraction_of_shorter_clip"])
            entry["native_signed_correlation"] = exact["signed_correlation"] if exact else None
            if exact and abs(exact["signed_correlation"]) >= config["native_absolute_correlation_report_threshold"]:
                rate = sample_rates[i]
                sides = []
                for position, start_sample in ((i, exact["x_start"]), (j, exact["y_start"])):
                    row = records[position]
                    sides.append({key: row[key] for key in ("audio_id", "github_audio_id", "breed", "split", "arousal", "valence", "local_path", "file_sha256", "pcm_sha256", "duration_seconds")})
                    sides[-1]["matched_interval_seconds"] = [start_sample / rate, (start_sample + exact["overlap_samples"]) / rate]
                    sides[-1]["matched_interval_samples"] = [start_sample, start_sample + exact["overlap_samples"]]
                    sides[-1]["overlap_fraction"] = exact["overlap_samples"] / len(native[position])
                candidates.append({"a": sides[0], "b": sides[1], "fingerprint_cosine": float(similarity[i, j]), "coarse": match, "native": exact,
                                   "sample_rate": rate, "label_conflicts": [k for k in ("arousal", "valence") if records[i][k] != records[j][k]],
                                   "interpretation": "potential waveform copy; review evidence before changing any dataset", "automatically_excluded": False})
        inspected.append(entry)
        if progress % 2000 == 0 or progress == len(pairs):
            print(json.dumps({"pairs_checked": progress, "total": len(pairs), "coarse_passed": coarse_passed, "native_candidates": len(candidates)}), flush=True)
    candidates.sort(key=lambda c: (-abs(c["native"]["signed_correlation"]), c["a"]["audio_id"], c["b"]["audio_id"]))
    pair_file = args.output.with_suffix(".checked_pairs.jsonl")
    pair_file.write_text("".join(json.dumps(row) + "\n" for row in inspected), encoding="utf-8")
    report = {"schema_version": "animal-voice-emotionalcanines-near-duplicate-audit-v1", "status": "complete",
              "audit_frozen_at_utc": frozen_at, "completed_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - started,
              "config": config, "config_sha256": file_sha(args.config), "script_sha256": file_sha(Path(__file__)),
              "manifest_sha256": file_sha(args.manifest), "files_verified": len(records), "candidate_pairs_checked": len(pairs),
              "coarse_gate_passed": coarse_passed, "reported_pairs": len(candidates), "candidates": candidates,
              "split_pair_counts": dict(Counter('/'.join(sorted([c['a']['split'], c['b']['split']])) for c in candidates)),
              "all_checked_pairs": {"path": str(pair_file), "sha256": file_sha(pair_file)},
              "automatic_exclusion_performed": False, "source_audio_or_manifest_modified": False,
              "target_labels_used_to_select_candidates": False, "model_predictions_used": False,
              "runtime": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "soundfile": sf.__version__},
              "limitations": [config["limitations"], "A high waveform correlation is evidence about acoustic copies, not animal identity or label validity.",
                              "Periodic short vocalizations can correlate strongly without proving a shared recording; exact matching original sample intervals are stronger evidence.",
                              "Candidate count is not a dataset-level false-positive or false-negative rate."]}
    write_json(args.output, report)
    print(json.dumps({"status": "complete", "reported_pairs": len(candidates), "elapsed_seconds": report["elapsed_seconds"], "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()

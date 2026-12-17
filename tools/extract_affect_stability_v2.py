"""Extract frozen sensitivity features without fitting or selecting any model."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import soundfile as sf

from animal_voice.affect_stability_v2 import CONDITIONS, perturb_wave, sha256_file, wave_sha256
from animal_voice.context_training import acoustic_features


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_source(row):
    path = ROOT / row["path"]
    if row.get("archive_member"):
        with zipfile.ZipFile(path) as archive:
            raw = archive.read(row["archive_member"])
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["file_sha256"]:
        raise ValueError("Original audio source changed")
    wave, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return wave.mean(axis=1).astype(np.float32), int(rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="configs/affect_stability_v2.json")
    parser.add_argument("--feature-config", default="configs/affect_features_v2.json")
    parser.add_argument("--output", default="data/affect_stability_v2")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    from animal_voice.affect_features_v2 import AffectFeatureExtractor
    import torch

    torch.set_num_threads(args.threads)
    protocol_path, config_path, output = ROOT / args.protocol, ROOT / args.feature_config, ROOT / args.output
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["conditions"] != list(CONDITIONS):
        raise ValueError("Frozen conditions do not match implementation")
    extractor = AffectFeatureExtractor(config_path, families=("egemaps", "beats", "panns"), device="cpu")
    provenance = {"schema_version": "affect-stability-features-v2", "protocol_sha256": sha256_file(protocol_path),
                  "feature_config_sha256": sha256_file(config_path),
                  "extractor_code_sha256": sha256_file(ROOT / "src/animal_voice/affect_features_v2.py"),
                  "perturbation_code_sha256": sha256_file(ROOT / "src/animal_voice/affect_stability_v2.py"),
                  "driver_code_sha256": sha256_file(__file__),
                  "original_context_code_sha256": sha256_file(ROOT / "src/animal_voice/context_training.py"),
                  "families": ["egemaps", "beats", "panns", "acoustic", "duration_rms"],
                  "extractor_provenance": extractor.provenance, "versions": extractor.versions}
    output.mkdir(parents=True, exist_ok=True)
    provenance_path = output / "provenance.json"
    if provenance_path.exists():
        if json.loads(provenance_path.read_text(encoding="utf-8")) != provenance:
            raise ValueError("Immutable cache provenance mismatch; choose a new output directory")
    else:
        write_json(provenance_path, provenance)
    started = time.perf_counter()
    results = []
    for source_index, row in enumerate(protocol["rows"]):
        original, rate = read_source(row)
        for condition in ("clean", *CONDITIONS):
            item_key = hashlib.sha256((row["species"] + "|" + row["audio_id"] + "|" + condition).encode()).hexdigest()
            record_path, features_path = output / "records" / (item_key + ".json"), output / "features" / (item_key + ".npz")
            if record_path.exists():
                existing = json.loads(record_path.read_text(encoding="utf-8"))
                if existing["status"] == "complete":
                    if sha256_file(features_path) != existing["features_sha256"]:
                        raise ValueError("Cached feature file changed")
                    results.append(existing)
                    continue
                raise ValueError("Existing failed extraction remains in audit; investigate before starting a new cache")
            record = {"source": row, "audio_id": row["audio_id"], "species": row["species"],
                      "condition": condition, "source_wav_sha256": row["file_sha256"], "status": "pending"}
            try:
                if condition == "clean":
                    wave = original.copy()
                    audit = {"condition": "clean", "audio_id": row["audio_id"], "sample_rate": rate,
                             "original_samples": len(wave), "transformed_samples": len(wave),
                             "original_float32_sha256": wave_sha256(wave), "transformed_float32_sha256": wave_sha256(wave),
                             "transformed_rms": float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))),
                             "transformed_peak": float(np.abs(wave).max()), "clipping_applied": False}
                else:
                    wave, audit = perturb_wave(original, rate, condition, row["audio_id"])
                feature_result = extractor.extract(wave, rate)
                arrays = {key: value for key, value in feature_result.items() if isinstance(value, np.ndarray)}
                arrays["acoustic"] = acoustic_features(wave, rate)
                arrays["duration_rms"] = np.array([len(wave) / rate, np.sqrt(np.mean(wave.astype(np.float64) ** 2))], dtype=np.float32)
                features_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(features_path, **arrays)
                record.update(status="complete", waveform_audit=audit, feature_audit=feature_result.get("audit", {}),
                              features_file=str(features_path.relative_to(output)), features_sha256=sha256_file(features_path),
                              feature_shapes={key: list(value.shape) for key, value in arrays.items()})
            except Exception as exc:
                record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            write_json(record_path, record)
            results.append(record)
        if (source_index + 1) % 10 == 0 or source_index + 1 == len(protocol["rows"]):
            progress = {"sources_finished": source_index + 1, "sources_total": len(protocol["rows"]),
                        "records": len(results), "failed": sum(r["status"] != "complete" for r in results),
                        "elapsed_seconds": time.perf_counter() - started}
            write_json(output / "progress.json", progress)
            print(json.dumps(progress), flush=True)
    report = {"provenance": provenance, "declared_source_count": len(protocol["rows"]),
              "declared_record_count": len(protocol["rows"]) * 4, "records": results,
              "completed_records": sum(r["status"] == "complete" for r in results),
              "failed_records": sum(r["status"] != "complete" for r in results),
              "elapsed_seconds_this_invocation": time.perf_counter() - started,
              "missing_samples_must_not_be_removed_from_denominators": True}
    write_json(output / "index.json", report)
    extractor.close()
    if report["failed_records"]:
        raise SystemExit("Extraction failures preserved in index; comparison cannot silently drop them")


if __name__ == "__main__":
    main()

"""Extract auditable frozen eGeMAPS, BEATs and PANNs features, without training."""
from __future__ import annotations
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from animal_voice.affect_features_v2 import (
    AffectFeatureExtractor, DEFAULT_CONFIG, FAMILY_OUTPUTS, dataset_rows, digest,
    load_config, object_digest, read_source, validate_cache, write_json,
)


def run(args):
    config = load_config(args.config)
    families = tuple(args.family or ("egemaps", "beats", "panns"))
    datasets = ("cat", "dog") if args.dataset == "all" else (args.dataset,)
    extractor = AffectFeatureExtractor(args.config, families=families, device=args.device)
    code = ROOT / "src/animal_voice/affect_features_v2.py"
    base = {"schema_version": "animal-affect-feature-artifact-v2", "config_sha256": digest(args.config),
        "source_code_sha256": digest(code), "extraction_tool_sha256": digest(__file__),
        "legacy_context_code_sha256": digest(ROOT / "src/animal_voice/context_training.py"),
        "annotation_code_sha256": digest(ROOT / "src/animal_voice/annotation.py"),
        "runtime_versions": extractor.versions, "device": args.device, "uses_labels_for_features": False,
        "fitted_transforms": [], "limitations": config["limitations"]}
    summaries = []
    try:
        for dataset in datasets:
            rows, provenance = dataset_rows(dataset, config)
            chosen = rows[:args.limit] if args.limit else rows
            if args.benchmark:
                # Deterministically include shortest, longest and spread samples;
                # never choose using labels, model predictions or test scores.
                ordered = sorted(rows, key=lambda r: (r["duration_seconds"], r["sample_id"]))
                n = min(args.limit or 8, len(rows))
                chosen = [ordered[i] for i in np.linspace(0, len(rows)-1, n, dtype=int)]
            ids = [r["sample_id"] for r in chosen]
            contracts = {}
            outputs = [o for f in families for o in FAMILY_OUTPUTS[f]]
            source_family = {o: f for f in families for o in FAMILY_OUTPUTS[f]}
            for name in outputs:
                family = source_family[name]
                contracts[name] = {**base, **provenance, "dataset": dataset, "feature_family": name,
                    "sample_count": len(chosen), "sample_ids_sha256": object_digest(ids),
                    "source_audio_sha256": object_digest([{ "sample_id": r["sample_id"], "file_sha256": r["file_sha256"]} for r in chosen]),
                    "model_sha256": extractor.provenance[family]["model_sha256"],
                    "model_provenance": extractor.provenance[family], "feature_schema": config[family]}
            destination = args.output / dataset
            if not args.benchmark:
                existing = [(destination / name / "metadata.json").exists() for name in outputs]
                if any(existing):
                    if not all(existing):
                        raise ValueError("Partial finalized output set; use a new output directory")
                    cached = [validate_cache(destination / name, contracts[name]) for name in outputs]
                    # Reverify all source WAV bytes even when feature artifacts exist.
                    for row in chosen:
                        read_source(row, dataset, config)
                    summaries.append({"dataset": dataset, "cached": True, "samples": len(chosen), "families": outputs})
                    continue
            values, audits = [], []
            started = time.perf_counter()
            archive = zipfile.ZipFile(ROOT / config["datasets"][dataset]["archive"]) if dataset == "cat" else None
            try:
                for i, row in enumerate(chosen):
                    waveform, rate = read_source(row, dataset, config, archive)
                    result = extractor.extract(waveform, rate)
                    audit = {"sample_id": row["sample_id"], "source_file_sha256": row["file_sha256"],
                        "source_pcm_sha256": row["pcm_sha256"], "source_frames": row["frames"],
                        "source_channels": row["channels"], **result.pop("audit")}
                    values.append(result); audits.append(audit)
                    if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(chosen):
                        print(json.dumps({"dataset": dataset, "completed": i+1, "total": len(chosen),
                            "elapsed_seconds": time.perf_counter()-started}), flush=True)
            finally:
                if archive is not None:
                    archive.close()
            elapsed = time.perf_counter()-started
            summary = {"dataset": dataset, "samples": len(chosen), "elapsed_seconds": elapsed,
                       "families": outputs, "source_duration_seconds": sum(r["duration_seconds"] for r in chosen)}
            if args.benchmark:
                summary.update(benchmark_rows=audits, total_dataset_samples=len(rows),
                    full_duration_seconds=sum(r["duration_seconds"] for r in rows),
                    time_per_source_second=elapsed/max(1e-9, summary["source_duration_seconds"]),
                    estimated_full_seconds=elapsed/max(1e-9, summary["source_duration_seconds"])*sum(r["duration_seconds"] for r in rows))
                summaries.append(summary)
                continue
            for name in outputs:
                folder = destination / name
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "artifact.npz").exists():
                    raise ValueError("Unfinalized artifact exists; use a new output directory")
                arrays = {"sample_ids": np.asarray(ids)}
                if name.endswith("_sequence"):
                    f = source_family[name]
                    seqs = [v[name][v[f+"_valid"]] for v in values]
                    arrays.update(values=np.concatenate(seqs), offsets=np.r_[0, np.cumsum([len(v) for v in seqs])].astype(np.int64),
                        times=np.concatenate([v[f+"_times"][v[f+"_valid"]] for v in values]),
                        coverage_fraction=np.concatenate([v[f+"_coverage"][v[f+"_valid"]] for v in values]))
                elif name == "egemaps88":
                    arrays.update(values=np.stack([v["egemaps"] for v in values]), missing=np.stack([v["egemaps_missing"] for v in values]))
                else:
                    arrays["values"] = np.stack([v[name] for v in values])
                if name != "egemaps88" and not np.isfinite(arrays["values"]).all():
                    raise ValueError("Nonfinite learned features")
                np.savez_compressed(folder / "artifact.npz", **arrays)
                write_json(folder / "source_audit.json", audits)
                write_json(folder / "metadata.json", {**contracts[name], "artifact_sha256": digest(folder / "artifact.npz"),
                    "audit_sha256": digest(folder / "source_audit.json"), "shapes": {k: list(v.shape) for k,v in arrays.items()},
                    "extraction_seconds_all_requested_families": elapsed, "status": "complete",
                    "nonfinite_feature_count": int((~np.isfinite(arrays["values"])).sum()),
                    "imputation_performed": False, "only_nonzero_coverage_sequence_frames_exported": True})
            summaries.append(summary)
        report = {"status": "complete", "benchmark_only": args.benchmark, "config_sha256": digest(args.config),
                  "source_code_sha256": digest(code), "extraction_tool_sha256": digest(__file__),
                  "device": args.device, "datasets": summaries}
        write_json(args.report, report)
        return report
    finally:
        extractor.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--dataset", choices=("cat", "dog", "all"), default="all")
    p.add_argument("--family", action="append", choices=tuple(FAMILY_OUTPUTS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=ROOT / "data/affect_features_v2")
    p.add_argument("--report", type=Path, default=ROOT / "reports/affect_features_v2_extraction.json")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.limit is not None and (args.limit < 1 or not args.benchmark):
        p.error("--limit is positive and permitted only for declared benchmark runs")
    run(args)


if __name__ == "__main__":
    main()

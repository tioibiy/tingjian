"""Build immutable augmentation and boundary caches without fitting or labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from animal_voice.affect_features_v2 import digest, load_config, dataset_rows, read_source, write_json
from animal_voice.affect_features_v3 import BoundaryExtractor, FEATURES, TRAIN_CONDITIONS, STRESS_CONDITIONS, perturb


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def immutable_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Immutable provenance changed: {path}")
    else:
        write_json(path, value)


def cached_v2(dataset):
    arrays = {}
    for feature in (*FEATURES, "panns_sequence", "beats_sequence"):
        directory = ROOT / "data/affect_features_v2" / dataset / feature
        meta = read_json(directory / "metadata.json")
        if digest(directory / "artifact.npz") != meta["artifact_sha256"]:
            raise ValueError("V2 cache checksum changed")
        with np.load(directory / "artifact.npz", allow_pickle=False) as z:
            arrays[feature] = {k: z[k] for k in z.files}
    ids = arrays["egemaps88"]["sample_ids"]
    if any(not np.array_equal(v["sample_ids"], ids) for v in arrays.values()):
        raise ValueError("V2 sample order mismatch")
    return arrays


def baseline_at(arrays, i):
    result = {key: arrays[feature]["values"][i] for feature, key in FEATURES.items()}
    for family in ("panns", "beats"):
        seq = arrays[family+"_sequence"]
        start, end = seq["offsets"][i:i+2]
        result[family+"_sequence"] = seq["values"][start:end]
        result[family+"_coverage"] = seq["coverage_fraction"][start:end]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("main", "stress"), required=True)
    parser.add_argument("--output", default="data/affect_features_v3")
    args = parser.parse_args()
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / "configs/affect_augmentation_features_v3.json"
    protocol = read_json(protocol_path)
    cfg = load_config(ROOT / protocol["feature_config"])
    extractor = BoundaryExtractor(ROOT / protocol["feature_config"], device="cpu")
    provenance = {"transform_protocol_sha256": digest(protocol_path),
        "v2_feature_config_sha256": digest(ROOT / protocol["feature_config"]),
        "code_sha256": {p: digest(ROOT / p) for p in ("src/animal_voice/affect_features_v2.py", "src/animal_voice/affect_features_v3.py", "tools/extract_affect_features_v3.py")},
        "extractor_provenance": extractor.provenance, "versions": extractor.versions}
    immutable_json(output / "provenance.json", provenance)
    index_path = output / ("main_index.json" if args.stage == "main" else "stress_index.json")
    artifacts, totals, start_time = [], [], time.perf_counter()

    def save_dense(path, dataset, feature, condition, ids, values, source_prov, processor=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        array = np.stack(values).astype(np.float32)
        strings = np.array(ids, dtype=str)
        meta = {"schema_version": "affect-features-v3-dense", "dataset": dataset, "feature": feature,
            "condition": condition, "processor": processor, **source_prov,
            "transform_protocol_sha256": provenance["transform_protocol_sha256"],
            "provenance_sha256": digest(output / "provenance.json"), "rows": len(ids), "columns": array.shape[1]}
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if not np.array_equal(z["sample_ids"], strings) or not np.array_equal(z["values"], array, equal_nan=True):
                    raise ValueError("Refusing to overwrite a changed dense cache")
        else:
            np.savez_compressed(path, sample_ids=strings, values=array)
        meta["artifact_sha256"] = digest(path)
        metadata_path = path.with_suffix(".metadata.json")
        immutable_json(metadata_path, meta)
        artifacts.append({"relative_path": str(path.relative_to(output)).replace("\\", "/"),
            "artifact_sha256": meta["artifact_sha256"], "metadata_path": str(metadata_path.relative_to(output)).replace("\\", "/"),
            "metadata_sha256": digest(metadata_path)})

    for dataset in ("cat", "dog"):
        rows, source_prov = dataset_rows(dataset, cfg)
        arrays = cached_v2(dataset)
        if [r["sample_id"] for r in rows] != arrays["egemaps88"]["sample_ids"].tolist():
            raise ValueError("Manifest and cache ordering differ")
        archive = zipfile.ZipFile(ROOT / cfg["datasets"][dataset]["archive"]) if dataset == "cat" else None
        selected = rows if args.stage == "main" or dataset == "cat" else [r for r in rows if r["split"] == "test"]
        collected = {}
        def collect(feature, processor, condition, source_id, value):
            ids, values = collected.setdefault((feature, processor, condition), ([], []))
            ids.append(source_id); values.append(value)
        for number, row in enumerate(selected):
            i = next_index = number if args.stage == "main" or dataset == "cat" else int(np.flatnonzero(arrays["egemaps88"]["sample_ids"] == row["sample_id"])[0])
            source_id = row["sample_id"]
            wave, rate = read_source(row, dataset, cfg, archive)
            if args.stage == "main":
                base = baseline_at(arrays, i)
                evidence = {}
                boundary, audit = extractor.boundary(wave, rate, base, evidence)
                if evidence:
                    evidence_path = output / "boundary_audit" / dataset / (source_id+".npz")
                    evidence_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(evidence_path, **evidence)
                    audit["evidence"] = {"relative_path": str(evidence_path.relative_to(output)).replace("\\", "/"), "sha256": digest(evidence_path)}
                for feature in FEATURES:
                    collect(feature, None, "clean", source_id, arrays[feature]["values"][i])
                for feature, versions in boundary.items():
                    for processor, value in versions.items():
                        if processor != "right_uniform":
                            collect(feature, None, processor, source_id, value)
                # Only input length/support, never target labels, controls boundary processing.
                write_json(output / "boundary_audit" / dataset / (source_id+".json"), audit)
                conditions = TRAIN_CONDITIONS if dataset == "cat" or row["split"] == "train" else ()
            else:
                conditions = STRESS_CONDITIONS
            for condition in conditions:
                record_key = __import__("hashlib").sha256(f"{args.stage}|{dataset}|{source_id}|{condition}".encode()).hexdigest()
                cache_path = output / "records" / (record_key+".npz")
                record_path = output / "records" / (record_key+".json")
                if record_path.exists():
                    record = read_json(record_path)
                    if record["provenance_sha256"] != digest(output / "provenance.json") or record["artifact_sha256"] != digest(cache_path):
                        raise ValueError("Per-source cache failed provenance/hash verification")
                    identity = {"dataset": dataset, "sample_id": source_id, "stage": args.stage,
                        "condition": condition, "original_file_sha256": row["file_sha256"]}
                    if any(record.get(k) != v for k, v in identity.items()):
                        raise ValueError("Per-source cache identity mismatch")
                    if record.get("boundary_evidence") and digest(output / record["boundary_evidence"]["relative_path"]) != record["boundary_evidence"]["sha256"]:
                        raise ValueError("Boundary evidence checksum mismatch")
                    with np.load(cache_path, allow_pickle=False) as z:
                        vectors = {k: z[k] for k in z.files}
                else:
                    transformed, transform_audit = perturb(wave, rate, dataset, source_id, condition, phase="train" if args.stage == "main" else "stress")
                    result = extractor.extract(transformed, rate)
                    vectors = {feature+"__right_uniform": result[key] for feature, key in FEATURES.items()}
                    boundary_audit, boundary_evidence = None, None
                    if args.stage == "stress":
                        evidence = {}
                        boundary, boundary_audit = extractor.boundary(transformed, rate, result, evidence)
                        if evidence:
                            evidence_path = output / "records" / (record_key+".boundary.npz")
                            evidence_path.parent.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(evidence_path, **evidence)
                            boundary_evidence = {"relative_path": str(evidence_path.relative_to(output)).replace("\\", "/"), "sha256": digest(evidence_path)}
                        for feature, versions in boundary.items():
                            vectors.update({feature+"__"+processor: value for processor, value in versions.items()})
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache_path, **vectors)
                    record = {"dataset": dataset, "sample_id": source_id, "condition": condition,
                        "stage": args.stage, "original_file_sha256": row["file_sha256"], "transform": transform_audit,
                        "feature_audit": result["audit"], "boundary_audit": boundary_audit, "boundary_evidence": boundary_evidence,
                        "provenance_sha256": digest(output / "provenance.json"), "artifact_sha256": digest(cache_path)}
                    write_json(record_path, record)
                for key, value in vectors.items():
                    feature, processor = key.split("__")
                    collect(feature, processor if args.stage == "stress" else None, condition, source_id, value)
            if (number+1) % 25 == 0 or number+1 == len(selected):
                progress = {"stage": args.stage, "dataset": dataset, "sources_finished": number+1,
                    "sources_total": len(selected), "elapsed_seconds": time.perf_counter()-start_time}
                write_json(output / (args.stage+"_progress.json"), progress)
                print(json.dumps(progress), flush=True)
        if archive is not None:
            archive.close()
        for (feature, processor, condition), (ids, values) in collected.items():
            path = output / dataset / feature / (condition+".npz") if args.stage == "main" else output / "stress" / dataset / feature / processor / (condition+".npz")
            save_dense(path, dataset, feature, condition, ids, values, source_prov, processor)
        totals.append({"dataset": dataset, "sources": len(selected)})
    result = {"schema_version": "affect-features-v3-index", "stage": args.stage, "artifacts": artifacts,
        "source_counts": totals, "transform_protocol_sha256": provenance["transform_protocol_sha256"],
        "provenance_sha256": digest(output / "provenance.json"), "elapsed_seconds": time.perf_counter()-start_time}
    write_json(index_path, result)
    extractor.close()
    print(json.dumps({"stage": args.stage, "artifacts": len(artifacts), "complete": True}), flush=True)


if __name__ == "__main__":
    main()

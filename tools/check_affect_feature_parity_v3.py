"""Replay every held-out clean waveform before attributing changes to stress."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from animal_voice.affect_features_v2 import digest, load_config, dataset_rows, read_source, write_json
from animal_voice.affect_features_v3 import BoundaryExtractor, FEATURES
from extract_affect_features_v3 import cached_v2, immutable_json


def main():
    out = ROOT / "data/affect_features_v3/clean_replay"
    if not (out.parent/"main_index.json").exists():
        raise ValueError("Main cache must be complete before clean replay")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    provenance = {"code_sha256": digest(__file__), "feature_provenance_sha256": digest(ROOT / "data/affect_features_v3/provenance.json"),
        "feature_tolerance": {"atol": 1e-5, "rtol": 1e-6, "nan_mask_exact": True},
        "prediction_contract": "All 21 fitted groups must have absolute probability error <=2e-5 and identical argmax; otherwise record discrepancy rather than count it as a perturbation effect."}
    immutable_json(out / "protocol.json", provenance)
    extractor = BoundaryExtractor(device="cpu")
    records, artifacts, start = [], [], time.perf_counter()
    for dataset in ("cat", "dog"):
        all_rows, _ = dataset_rows(dataset,cfg)
        rows = all_rows if dataset == "cat" else [r for r in all_rows if r["split"] == "test"]
        arrays = cached_v2(dataset)
        indices = {str(s):i for i,s in enumerate(arrays["egemaps88"]["sample_ids"])}
        reference_arrays = {}
        for feature in FEATURES:
            for processor in (("right_uniform",) if feature == "egemaps88" else ("right_uniform","center_uniform","right_coverage","center_coverage")):
                path = out.parent/dataset/feature/(("clean" if processor == "right_uniform" else processor)+".npz")
                with np.load(path,allow_pickle=False) as z:
                    if z["sample_ids"].tolist() != arrays["egemaps88"]["sample_ids"].tolist():raise ValueError("Main replay order mismatch")
                    reference_arrays[feature+"__"+processor]=z["values"]
        archive = zipfile.ZipFile(ROOT / cfg["datasets"][dataset]["archive"]) if dataset == "cat" else None
        collected = {}
        for number,row in enumerate(rows):
            source = row["sample_id"]
            path = out / "records" / dataset / (source+".npz")
            audit_path = path.with_suffix(".json")
            if audit_path.exists():
                audit = json.loads(audit_path.read_text(encoding="utf8"))
                if audit["sample_id"] != source or audit["dataset"] != dataset or audit["source_sha256"] != row["file_sha256"] or audit["artifact_sha256"] != digest(path) or audit["protocol_sha256"] != digest(out/"protocol.json"):
                    raise ValueError("Clean replay source/checksum mismatch")
                with np.load(path,allow_pickle=False) as z: values={k:z[k] for k in z.files}
            else:
                wave,rate = read_source(row,dataset,cfg,archive)
                result = extractor.extract(wave,rate)
                boundary,_ = extractor.boundary(wave,rate,result)
                values = {feature+"__right_uniform":result[key] for feature,key in FEATURES.items()}
                for feature, variants in boundary.items():
                    values.update({feature+"__"+processor:v for processor,v in variants.items()})
                expected={key:value[indices[source]] for key,value in reference_arrays.items()}
                compare={}
                for key,v in values.items():
                    old=expected[key]
                    finite=np.isfinite(v)&np.isfinite(old)
                    compare[key]={"max_abs_error":float(np.max(np.abs(v[finite].astype(float)-old[finite]))) if finite.any() else 0.,
                        "bit_equal":bool(np.array_equal(v,old,equal_nan=True)),
                        "within_feature_tolerance":bool(np.allclose(v,old,atol=1e-5,rtol=1e-6,equal_nan=True)),
                        "nan_mask_equal":bool(np.array_equal(np.isnan(v),np.isnan(old)))}
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,**values)
                audit={"dataset":dataset,"sample_id":source,"source_sha256":row["file_sha256"],
                    "artifact_sha256":digest(path),"protocol_sha256":digest(out/"protocol.json"),"comparison":compare}
                write_json(audit_path,audit)
            records.append(audit)
            for key,v in values.items():
                ids,vals=collected.setdefault(key,([],[]));ids.append(source);vals.append(v)
            if (number+1)%50==0 or number+1==len(rows):
                print(json.dumps({"dataset":dataset,"clean_replayed":number+1,"total":len(rows),"elapsed_seconds":time.perf_counter()-start}),flush=True)
        if archive:archive.close()
        for key,(ids,vals) in collected.items():
            feature,processor=key.split("__")
            path=out/dataset/feature/(processor+".npz")
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,sample_ids=np.array(ids,dtype=str),values=np.stack(vals))
            artifacts.append({"relative_path":path.relative_to(out).as_posix(),"sha256":digest(path)})
    failures=[{"dataset":r["dataset"],"sample_id":r["sample_id"],"feature_processor":k} for r in records for k,c in r["comparison"].items() if not c["within_feature_tolerance"] or not c["nan_mask_equal"]]
    summary={"status":"passed" if not failures else "failed", "sources":len(records),"records":records,"artifacts":artifacts,
        "failures":failures,"elapsed_seconds":time.perf_counter()-start,"prediction_parity":"pending after all model decisions frozen",
        "max_abs_error":{k:max(r["comparison"][k]["max_abs_error"] for r in records) for k in records[0]["comparison"]},
        "non_bit_equal":{k:sum(not r["comparison"][k]["bit_equal"] for r in records) for k in records[0]["comparison"]}}
    write_json(out/"index.json",summary)
    write_json(ROOT/"reports/affect_v3_clean_feature_replay.json",{k:v for k,v in summary.items() if k!="records"})
    extractor.close()
    if failures:raise SystemExit("Clean feature replay failed tolerance; inspect preserved evidence")


if __name__ == "__main__":main()

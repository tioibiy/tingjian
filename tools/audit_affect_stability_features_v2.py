"""Independent read-only verification of frozen V2 waveform sensitivity caches.

Does not import the production perturbation code, train, or modify any
source/audio/cache. Optional clean-repeat diagnostics load BEATs without fitting.
Only the requested JSON audit report is written.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("clean", "gain_half", "white_noise_snr25", "silence_100ms_each_side")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def wave_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def require(value, message):
    if not value:
        raise ValueError(message)


def close(actual, expected, label, atol=1e-12, rtol=1e-12):
    require(isinstance(actual, (int, float)) and math.isfinite(actual), label + " is not finite")
    require(math.isclose(actual, expected, abs_tol=atol, rel_tol=rtol), label + " differs from independent reconstruction")


def reconstruct(x, rate, condition, identifier, protocol):
    """Reimplement the frozen mathematical transforms, not the production helper."""
    raw = np.ascontiguousarray(x, dtype=np.float32)
    original = raw.astype(np.float64)
    rms = float(np.sqrt(np.mean(original**2)))
    extra = {}
    if condition == "clean":
        result = raw.copy()
    elif condition == "gain_half":
        result = (original * protocol["policy"]["gain"]).astype(np.float32)
    elif condition == "white_noise_snr25":
        seed_text = protocol["selection_salt"] + "|noise|" + identifier
        seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16)
        extra["seed"] = seed
        if rms <= 1e-12:
            result = raw.copy()
            extra.update(snr_undefined=True, actual_snr_db=None)
        else:
            generator = np.random.Generator(np.random.PCG64(seed))
            noise = generator.normal(size=len(raw))
            noise -= noise.mean()
            noise *= rms / (10**(protocol["policy"]["noise_snr_db"]/20)) / np.sqrt(np.mean(noise**2))
            result = (original + noise).astype(np.float32)
            residual_rms = float(np.sqrt(np.mean((result.astype(np.float64)-original)**2)))
            extra.update(snr_undefined=False, actual_snr_db=float(20*np.log10(rms/residual_rms)))
    elif condition == "silence_100ms_each_side":
        pad = round(rate*protocol["policy"]["silence_seconds_each_side"])
        result = np.zeros(len(raw)+2*pad, dtype=np.float32)
        result[pad:pad+len(raw)] = raw
        extra.update(leading_samples=pad, trailing_samples=pad)
    else:
        raise ValueError("Unknown condition")
    return np.ascontiguousarray(result), {"original_rms": rms, **extra}


def verify_selection(protocol):
    require(protocol["conditions"] == list(CONDITIONS[1:]), "Unexpected condition set or order")
    policy = protocol["policy"]
    require(policy["gain"] == .5 and policy["noise_snr_db"] == 25 and policy["silence_seconds_each_side"] == .1,
            "Unreviewed transform parameters")
    require(policy["fit_or_select_on_perturbations"] is False and policy["replace_failed_sample"] is False,
            "Training/selection or replacement is not permitted")
    content = {k:v for k,v in protocol.items() if k not in ("frozen_at_utc", "content_sha256")}
    require(hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == protocol["content_sha256"],
            "Protocol content hash mismatch")
    paths = {"cat_protocol": ROOT/"runs/catmeows_context_v1/protocol.json",
             "cat_manifest": ROOT/"data/catmeows_research/manifest.jsonl",
             "dog_manifest": ROOT/"data/emotionalcanines_research/clean_manifest.jsonl"}
    for key, path in paths.items():
        require(sha(path) == protocol["source_sha256"][key], "Frozen source changed: " + key)
    cat_ids = set(read_json(paths["cat_protocol"])["included_filenames"])
    cats = [r for r in jsonl(paths["cat_manifest"]) if r["filename"] in cat_ids]
    dogs = [r for r in jsonl(paths["dog_manifest"]) if r["split"] == "test"]
    require(len(cats) == 439, "Incorrect CatMeows frozen population")
    expected, manifest_lookup = [], {}
    for species, population, id_field, group_field, cap in (
        ("cat", cats, "filename", "owner_component", protocol["per_cat_owner_group"]),
        ("dog", dogs, "audio_id", "breed", protocol["per_dog_breed_test"])):
        groups = defaultdict(list)
        for r in population:
            groups[r[group_field]].append(r)
        for group in sorted(groups):
            selected = sorted(groups[group], key=lambda r:(hashlib.sha256((protocol["selection_salt"]+"|"+r[id_field]).encode()).hexdigest(),r[id_field]))[:cap]
            for r in selected:
                key = (species, r[id_field])
                expected.append(key)
                manifest_lookup[key] = r
    actual = [(r["species"], r["audio_id"]) for r in protocol["rows"]]
    require(actual == expected and len(actual) == len(set(actual)) == 180, "Selection is not the frozen independent hash ordering")
    for r in protocol["rows"]:
        original = manifest_lookup[(r["species"],r["audio_id"])]
        require(r["file_sha256"] == original["file_sha256"], "Selected source hash differs from manifest")
        if r["species"] == "cat":
            for field, source_field in (("group","owner_component"),("outer_fold","suggested_owner_component_fold"),
                                       ("class_label","context_code"),("archive_member","archive_member")):
                require(r[field] == original[source_field], "Cat selection metadata mismatch: " + field)
        else:
            for field in ("breed", "arousal", "valence"):
                require(r[field] == original[field], "Dog selection metadata mismatch: " + field)
    require(Counter(r["species"] for r in protocol["rows"]) == {"cat":100,"dog":80}, "Wrong declared species counts")
    return manifest_lookup


def original_wave(row, manifest):
    path = (ROOT / row["path"]).resolve()
    require(path.is_relative_to(ROOT), "Source path escapes project")
    if row.get("archive_member"):
        with zipfile.ZipFile(path) as z:
            raw = z.read(row["archive_member"])
    else:
        raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row["file_sha256"], "Source WAV hash mismatch")
    wave, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    require(wave.shape == (manifest["frames"],manifest["channels"]) and rate == manifest["sample_rate"],
            "Decoded original geometry mismatch")
    require(np.isfinite(wave).all(), "Nonfinite source audio")
    return wave.mean(axis=1).astype(np.float32), int(rate)


def verify_wave_audit(audit, row, condition, original, transformed, rate, independent, protocol):
    for key, expected in {"condition":condition,"audio_id":row["audio_id"],"sample_rate":rate,
        "original_samples":len(original),"transformed_samples":len(transformed),
        "original_float32_sha256":wave_hash(original),"transformed_float32_sha256":wave_hash(transformed),
        "clipping_applied":False}.items():
        require(audit.get(key) == expected, "Wave audit mismatch: " + key)
    close(audit["transformed_peak"], float(np.abs(transformed).max()), "peak")
    close(audit["transformed_rms"], float(np.sqrt(np.mean(transformed.astype(np.float64)**2))), "RMS")
    if condition != "clean":
        close(audit["original_rms"], independent["original_rms"], "original RMS")
        require(audit["extra_model_padding_is_separate"] is True, "Model padding incorrectly merged with perturbation")
        require(audit["peak_exceeds_one"] == bool(np.max(np.abs(transformed))>1), "Peak-over-one flag differs")
    if condition == "gain_half":
        require(audit["gain"] == .5 and len(transformed)==len(original), "Gain transform changed sample count")
        require(np.array_equal(transformed, original*np.float32(.5)), "Gain waveform mismatch")
    elif condition == "white_noise_snr25":
        require(audit["seed"] == independent["seed"] and audit["requested_snr_db"] == 25., "Noise seed/SNR differs")
        require(audit["snr_undefined"] == independent["snr_undefined"], "Silent-source noise policy differs")
        require(len(transformed)==len(original), "Noise transform cropped/extended audio")
        if independent["snr_undefined"]:
            require(audit["actual_snr_db"] is None and np.array_equal(transformed,original), "Silent-source no-op differs")
        else:
            close(audit["actual_snr_db"], independent["actual_snr_db"], "actual SNR")
            require(abs(independent["actual_snr_db"]-25) < .001, "Generated noise does not achieve 25 dB SNR")
    elif condition == "silence_100ms_each_side":
        pad=independent["leading_samples"]
        require(audit["leading_samples"] == audit["trailing_samples"] == pad, "Silence sample count differs")
        require(audit["added_silence_is_valid_input_audio"] is True, "Silence incorrectly treated as model padding")
        require(np.array_equal(transformed[pad:pad+len(original)],original) and not transformed[:pad].any()
                and not transformed[pad+len(original):].any(), "Silence transform altered original samples")


def load_original_caches():
    result={}
    for species in ("cat","dog"):
        for family in ("egemaps88","beats_mean","beats_stats","beats_sequence","panns_mean","panns_stats","panns_sequence"):
            folder=ROOT/"data/affect_features_v2"/species/family
            meta=read_json(folder/"metadata.json")
            require(sha(folder/"artifact.npz")==meta["artifact_sha256"], "Original feature artifact hash mismatch")
            require(sha(folder/"source_audit.json")==meta["audit_sha256"], "Original source audit hash mismatch")
            with np.load(folder/"artifact.npz",allow_pickle=False) as z:
                arrays={k:z[k].copy() for k in z.files}
            ids=arrays["sample_ids"].tolist()
            require(len(ids)==len(set(ids)), "Duplicate original cache IDs")
            result[(species,family)]={"arrays":arrays,"index":{s:i for i,s in enumerate(ids)},"metadata":meta}
    with np.load(ROOT/"runs/catmeows_context_v1/features.npz",allow_pickle=False) as z:
        result[("cat","acoustic")]={"arrays":{"values":z["acoustic"].copy()},"index":{s:i for i,s in enumerate(z["filenames"].tolist())}}
    dog_info=read_json(ROOT/"data/emotionalcanines_research/features_v1/features.json")
    require(sha(ROOT/"data/emotionalcanines_research/features_v1/features.npz")==dog_info["features_sha256"], "V1 dog feature hash mismatch")
    with np.load(ROOT/"data/emotionalcanines_research/features_v1/features.npz",allow_pickle=False) as z:
        result[("dog","acoustic")]={"arrays":{"values":z["acoustic"].copy()},"index":{s:i for i,s in enumerate(dog_info["audio_ids"])}}
    return result


def compare_array(actual, expected, label, counters, comparisons, identifier):
    require(actual.shape==expected.shape, "Clean feature shape mismatch: "+label)
    require(actual.dtype==expected.dtype, "Clean feature dtype mismatch: "+label)
    counters[label+"_arrays"]+=1
    counters[label+"_scalars"]+=int(actual.size)
    exact=bool(np.array_equal(actual,expected,equal_nan=True))
    require(np.array_equal(np.isnan(actual),np.isnan(expected)), "Clean NaN placement differs: "+label)
    finite=np.isfinite(actual)&np.isfinite(expected)
    delta=actual[finite].astype(np.float64)-expected[finite].astype(np.float64)
    maximum=float(np.max(np.abs(delta))) if delta.size else 0.0
    relative=float(np.linalg.norm(delta)/(np.linalg.norm(expected[finite].astype(np.float64))+1e-30))
    comparisons.append({"audio_id":identifier,"feature":label,"bit_exact":exact,
        "scalars":int(actual.size),"maximum_absolute_difference":maximum,
        "relative_l2_difference":relative})
    # Keep the strict bitwise result; do not invent a post-hoc feature tolerance.
    # Only learned BEATs floating-point deviations are diagnostic warnings.
    if not exact and label.split(":",1)[1] not in ("beats_mean","beats_stats","beats_sequence"):
        raise ValueError("Clean feature differs from frozen cache: "+label)


def verify_clean_features(species, identifier, features, caches, counters, comparisons):
    for family in ("egemaps88","beats_mean","beats_stats","panns_mean","panns_stats","acoustic"):
        cache=caches[(species,family)];idx=cache["index"][identifier]
        key="egemaps" if family=="egemaps88" else family
        compare_array(features[key],cache["arrays"]["values"][idx],species+":"+family,counters,comparisons,identifier)
        if family=="egemaps88":
            compare_array(features["egemaps_missing"],cache["arrays"]["missing"][idx],species+":egemaps_missing",counters,comparisons,identifier)
    for family in ("beats","panns"):
        cache=caches[(species,family+"_sequence")];idx=cache["index"][identifier]
        arrays=cache["arrays"];start,end=arrays["offsets"][idx:idx+2]
        valid=features[family+"_valid"]
        for current, original in ((family+"_sequence","values"),(family+"_times","times"),(family+"_coverage","coverage_fraction")):
            compare_array(features[current][valid],arrays[original][start:end],species+":"+current,counters,comparisons,identifier)
    compare_array(features["panns_mean"],features["legacy_panns_mean"],species+":panns_legacy_alias",counters,comparisons,identifier)


def diagnose_clean_repeats(protocol, manifests, keyed, caches, cache_path, comparisons):
    """Small read-only repeat probe; no artifact, model, or acceptance rule changes."""
    sys.path.insert(0,str(ROOT/"src"))
    from animal_voice.affect_features_v2 import AffectFeatureExtractor
    differing=[r for r in comparisons if r["feature"].endswith(":beats_sequence") and not r["bit_exact"]]
    source_by_key={(r["species"],r["audio_id"]):r for r in protocol["rows"]}
    chosen=[]
    for species in ("cat","dog"):
        rows=[r for r in differing if r["feature"].startswith(species+":")]
        if rows:
            worst=max(rows,key=lambda r:r["maximum_absolute_difference"])
            chosen.append((species,worst["audio_id"]))
    dog_differences=[("dog",r["audio_id"]) for r in differing if r["feature"].startswith("dog:")]
    if dog_differences:
        chosen.append(min(dog_differences,key=lambda k:keyed[(*k,"clean")]["feature_audit"]["duration_seconds"]))
    equal=next((r for r in comparisons if r["feature"].endswith(":beats_sequence") and r["bit_exact"]),None)
    if equal:
        chosen.append((equal["feature"].split(":")[0],equal["audio_id"]))
    result=[]
    def difference(a,b):
        return {"bit_exact":bool(np.array_equal(a,b)),"maximum_absolute_difference":float(np.max(np.abs(a-b)))}
    extractor=AffectFeatureExtractor(families=("beats",),device="cpu")
    try:
        for identity in dict.fromkeys(chosen):
            source=source_by_key[identity]
            waveform,rate=original_wave(source,manifests[identity])
            first=extractor.extract(waveform,rate);second=extractor.extract(waveform,rate)
            a=first["beats_sequence"][first["beats_valid"]]
            b=second["beats_sequence"][second["beats_valid"]]
            cached=caches[(identity[0],"beats_sequence")];i=cached["index"][identity[1]]
            start,end=cached["arrays"]["offsets"][i:i+2];original=cached["arrays"]["values"][start:end]
            with np.load(cache_path/keyed[(*identity,"clean")]["features_file"],allow_pickle=False) as z:
                clean=z["beats_sequence"][z["beats_valid"]]
            result.append({"species":identity[0],"audio_id":identity[1],"duration_seconds":len(waveform)/rate,
                "repeat_in_same_process":difference(a,b),"against_original_cache":difference(a,original),
                "against_sensitivity_clean_cache":difference(a,clean)})
    finally:
        extractor.close()
    return {"device":"cpu","families":["beats"],"samples":result,
        "scope":"Diagnostic probes selected from largest numerical differences, shortest differing dog, and an exact control; not model/data selection or a general reproducibility guarantee."}


def verify_feature_geometry(features, record, transformed, rate):
    require({k:list(v.shape) for k,v in features.items()}==record["feature_shapes"], "Recorded feature shapes differ")
    require(np.array_equal(features["egemaps_missing"],~np.isfinite(features["egemaps"])), "eGeMAPS missing mask mismatch")
    for key,array in features.items():
        if key!="egemaps":
            require(np.isfinite(array).all(), "Nonfinite derived feature: "+key)
    audit=record["feature_audit"]
    require(audit["native_samples"]==len(transformed) and audit["native_rate"]==rate, "Feature extractor consumed wrong waveform shape")
    close(audit["duration_seconds"],len(transformed)/rate,"feature duration")
    desired=np.asarray([len(transformed)/rate,np.sqrt(np.mean(transformed.astype(np.float64)**2))],dtype=np.float32)
    require(np.array_equal(features["duration_rms"],desired), "Duration/RMS features do not match reconstructed waveform")
    for f,dim in (("beats",768),("panns",2048)):
        sequence,valid,times,coverage=(features[f+s] for s in ("_sequence","_valid","_times","_coverage"))
        require(sequence.ndim==2 and sequence.shape[1]==dim and valid.shape==(len(sequence),)
                and times.shape==(len(sequence),2) and coverage.shape==(len(sequence),), "Invalid time feature geometry")
        require(valid.dtype==np.bool_ and np.array_equal(valid,coverage>0), "Time mask differs from actual coverage")
        require(valid.any() and np.all((coverage>=0)&(coverage<=1)), "Invalid/all-empty time coverage")
        require(np.all(times[:,1]>=times[:,0]) and np.all(times>=-1e-12)
                and np.all(times<=len(transformed)/rate+1e-9), "Time coordinates exceed actual transformed duration")


def audit(protocol_path, cache_path, diagnose_clean=False):
    started=time.perf_counter()
    protocol=read_json(protocol_path)
    manifests=verify_selection(protocol)
    index=read_json(cache_path/"index.json")
    provenance=read_json(cache_path/"provenance.json")
    require(index["provenance"]==provenance,"Index/cache provenance differs")
    checks={"protocol_sha256":protocol_path,"feature_config_sha256":ROOT/"configs/affect_features_v2.json",
        "extractor_code_sha256":ROOT/"src/animal_voice/affect_features_v2.py",
        "perturbation_code_sha256":ROOT/"src/animal_voice/affect_stability_v2.py",
        "driver_code_sha256":ROOT/"tools/extract_affect_stability_v2.py",
        "original_context_code_sha256":ROOT/"src/animal_voice/context_training.py"}
    for field,path in checks.items():
        require(provenance[field]==sha(path),"Frozen implementation changed: "+field)
    records=index["records"]
    require(index["declared_source_count"]==180 and index["declared_record_count"]==720,
            "Incorrect frozen denominator")
    require(len(records)==720 and index["completed_records"]==720 and index["failed_records"]==0,
            "Incomplete sensitivity extraction; do not omit failed records")
    keyed={(r["species"],r["audio_id"],r["condition"]):r for r in records}
    expected={(r["species"],r["audio_id"],c) for r in protocol["rows"] for c in CONDITIONS}
    require(len(keyed)==720 and set(keyed)==expected,"Missing, repeated or extra source/condition pair")
    caches=load_original_caches()
    for species in ("cat","dog"):
        for family,provider in (("egemaps88","egemaps"),("beats_mean","beats"),("panns_mean","panns")):
            meta=caches[(species,family)]["metadata"]
            require(meta["model_provenance"]==provenance["extractor_provenance"][provider],"Clean/perturbed model provenance differs")
            require(meta["config_sha256"]==provenance["feature_config_sha256"],"Clean/perturbed configuration differs")
            require(meta["source_code_sha256"]==provenance["extractor_code_sha256"],"Clean/perturbed extractor code differs")
    counters=Counter();snrs=[];peaks=[];rows=[];errors=[];expected_files=set();comparisons=[];waveforms_verified=0
    for source in protocol["rows"]:
        identity=(source["species"],source["audio_id"])
        original,rate=original_wave(source,manifests[identity])
        for condition in CONDITIONS:
            record=keyed[(*identity,condition)]
            key=hashlib.sha256((source["species"]+"|"+source["audio_id"]+"|"+condition).encode()).hexdigest()
            expected_files.add(key)
            try:
                require(record["source"]==source and record["source_wav_sha256"]==source["file_sha256"],"Record source differs from protocol")
                require(record["status"]=="complete","Record failed")
                require(read_json(cache_path/"records"/(key+".json"))==record,"Index and individual record differ")
                feature_path=(cache_path/record["features_file"]).resolve()
                require(feature_path== (cache_path/"features"/(key+".npz")).resolve(),"Unexpected feature file mapping")
                require(sha(feature_path)==record["features_sha256"],"Sensitivity feature hash mismatch")
                transformed,independent=reconstruct(original,rate,condition,source["audio_id"],protocol)
                verify_wave_audit(record["waveform_audit"],source,condition,original,transformed,rate,independent,protocol)
                waveforms_verified+=1
                with np.load(feature_path,allow_pickle=False) as z:
                    features={k:z[k] for k in z.files}
                verify_feature_geometry(features,record,transformed,rate)
                if condition=="clean":
                    verify_clean_features(source["species"],source["audio_id"],features,caches,counters,comparisons)
                if condition=="white_noise_snr25" and not independent["snr_undefined"]:
                    snrs.append(independent["actual_snr_db"])
                peak=float(np.abs(transformed).max());peaks.append(peak)
                rows.append({"species":source["species"],"audio_id":source["audio_id"],"condition":condition,
                    "status":"passed","source_wav_sha256":source["file_sha256"],"transformed_float32_sha256":wave_hash(transformed),
                    "sample_rate":rate,"original_samples":len(original),"transformed_samples":len(transformed),
                    "peak":peak,"rms":float(np.sqrt(np.mean(transformed.astype(np.float64)**2))),
                    "actual_snr_db":independent.get("actual_snr_db"),"clipping_applied":False})
            except Exception as exc:
                errors.append({"species":source["species"],"audio_id":source["audio_id"],"condition":condition,"error":str(exc)})
    require({p.stem for p in (cache_path/"records").glob("*.json")}==expected_files,"Unexpected saved record inventory")
    require({p.stem for p in (cache_path/"features").glob("*.npz")}==expected_files,"Unexpected saved feature inventory")
    differences=[r for r in comparisons if not r["bit_exact"]]
    warnings=[]
    if differences:
        warnings.append({"code":"BEATS_CROSS_EXTRACTION_FLOAT32_DIFFERENCES",
            "affected_samples":len({(r["feature"].split(":")[0],r["audio_id"]) for r in differences}),
            "maximum_absolute_difference":max(r["maximum_absolute_difference"] for r in differences),
            "maximum_relative_l2_difference":max(r["relative_l2_difference"] for r in differences),
            "feature_tolerance":None,"strict_bitwise_reproduction_passed":False,
            "cause":"Not uniquely established; differs in sequence before final pooling, with identical source/model/config/code/time support.",
            "required_followup":"Use separately frozen prediction probability tolerance and exact argmax checks; this feature audit does not establish predictive equivalence."})
    diagnostic=diagnose_clean_repeats(protocol,manifests,keyed,caches,cache_path,comparisons) if diagnose_clean else None
    return {"schema_version":"independent-affect-stability-feature-audit-v2",
        "status":"failed" if errors else ("passed_with_numerical_warning" if warnings else "passed"),
        "auditor_code_sha256":sha(__file__),"protocol_sha256":sha(protocol_path),"index_sha256":sha(cache_path/"index.json"),
        "provenance_sha256":sha(cache_path/"provenance.json"),"sources":180,"expected_records":720,"verified_records":len(rows),
        "waveform_verified_records":waveforms_verified,
        "missing_or_extra_source_condition_pairs":0,"waveform_reconstruction":"independent formulas and PCG64 RNG; production perturbation helper not imported",
        "selection_rebuilt_from_original_manifests":True,
        "clean_feature_comparison":"Strict bitwise checks and exact difference accounting for all 180 selected clean samples; no post-hoc feature tolerance.",
        "clean_strict_bitwise_all_passed":not differences,"clean_numeric_comparisons":comparisons,
        "clean_repeat_diagnostics":diagnostic,"warnings":warnings,
        "clean_comparison_counts":dict(counters),"actual_noise_snr_db_range":[min(snrs),max(snrs)] if snrs else None,
        "noise_records_with_defined_snr":len(snrs),"maximum_transformed_peak":max(peaks) if peaks else None,
        "peak_over_one_records":sum(p>1 for p in peaks),"audio_samples_cropped":False,"waveform_clipping_applied":False,
        "elapsed_seconds":time.perf_counter()-started,"errors":errors,"rows":rows,
        "scope_limits":["Does not rerun the 720 learned backbone forwards; verifies saved hashes, input audits, geometry, and all 180 clean feature outputs against independent frozen caches.",
                        "Float32 samples above unit magnitude remain unclipped; this is not an integer WAV playback clipping claim.",
                        "Fixed digital transforms only; no evidence of real recording-device, environmental, or animal-identity invariance."]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=ROOT/"configs/affect_stability_v2.json")
    parser.add_argument("--cache",type=Path,default=ROOT/"data/affect_stability_v2")
    parser.add_argument("--output",type=Path,default=ROOT/"reports/context_training_review_v2/stability_feature_review.json")
    parser.add_argument("--diagnose-clean",action="store_true",help="Run up to four repeated CPU BEATs probes, without writing feature caches")
    args=parser.parse_args()
    try:
        result=audit(args.protocol,args.cache,args.diagnose_clean)
    except Exception as exc:
        result={"schema_version":"independent-affect-stability-feature-audit-v2","status":"failed",
                "auditor_code_sha256":sha(__file__),"errors":[{"error":str(exc),"type":type(exc).__name__}]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","clean_comparison_counts","clean_numeric_comparisons")},ensure_ascii=False))
    if result["status"]=="failed":
        raise SystemExit(1)


if __name__=="__main__":
    main()

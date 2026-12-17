"""Replay fixed historical CEB events, separate from selection and the new confirmation."""
from pathlib import Path
import argparse

import numpy as np

from soundscape_species import (DEFAULT_RUN, ROOT, OLD, DATA, PLAN, file_sha256, read, lines,
                                verified_artifact, require, metrics, write_json)
from birdcall.features import FeatureConfig, FeatureExtractor
from birdcall.data import write_jsonl
from birdcall.splitting import audit_split
from evaluate_ceb_external import prediction_records, source_overlap


def summarize(predictions):
    result = {}
    for name in ("all", "in_scope"):
        sub = [r for r in predictions if name == "all" or r["in_trained_species_and_type_scope"]]
        s = metrics([r["truth_species"] for r in sub], [r["predicted_species"] for r in sub])
        accepted = [r for r in sub if r["species_accepted"]]
        s.update(accepted=len(accepted), accepted_correct=sum(r["truth_species"] == r["predicted_species"]
                  for r in accepted), type_correct=sum(r["truth_type"] == r["predicted_type"] for r in sub),
                 joint_correct=sum(r["truth_species"] == r["predicted_species"] and r["truth_type"] == r["predicted_type"]
                                   for r in sub), parents=len({r["parent_id"] for r in sub}))
        result[name] = s
    return result


def replay(run):
    history = ROOT / "runs/ceb_external_v1"
    evidence = read(history / "report.json")
    require(evidence["model_sha256"] == read(PLAN)["release_sha256"], "Wrong release for history")
    require(file_sha256(history / "external_manifest.jsonl") == evidence["external_manifest_sha256"], "External manifest changed")
    require(file_sha256(history / "test_predictions.jsonl") == evidence["predictions_sha256"], "Original predictions changed")
    conf = read(run / "confirmation.json")
    require(conf["selection_sha256"] == file_sha256(run / "selection.json"), "Selection changed")
    selected = read(run / "selection.json")
    artifact = verified_artifact(run / "model.joblib", selected["model_sha256"])
    extractor = FeatureExtractor(FeatureConfig(kind="birdnet"))
    require(extractor.signature == artifact["feature_signature"], "Feature identity mismatch")
    require(file_sha256(DATA / "combined_manifest.jsonl") == read(PLAN)["combined_manifest_sha256"], "Training corpus changed")
    rows = lines(history / "external_manifest.jsonl")
    corpus = lines(DATA / "combined_manifest.jsonl")
    overlap = source_overlap(corpus, rows)
    require(overlap["passed_exact_identity_check"], "External and development parents overlap")
    roles = {r["id"]: r["split"] for r in corpus if r["split"] != "test"}
    audit_split([r for r in corpus if r["split"] != "test"] + rows, {**roles, **{r["id"]: "test" for r in rows}})
    previous = lines(history / "test_predictions.jsonl")
    require([r["id"] for r in previous] == [r["id"] for r in rows], "Historical IDs changed")
    require(not (run / "external_regression.json").exists(), "Historical replay already complete")
    features = []
    for row in rows:
        v, info = extractor.extract_file(ROOT / row["audio_path"], cache_directory=ROOT / "data/ceb/external/feature_cache")
        require(info["audio_sha256"] == row["sha256"] and info["extractor_signature"] == extractor.signature,
                "External feature mismatch")
        features.append(v)
    updated = prediction_records(artifact["model"], np.stack(features), rows)
    for old, new in zip(previous, updated):
        for key in ("truth_species", "truth_type", "in_trained_species_and_type_scope", "predicted_type", "type_accepted"):
            require(old[key] == new[key], "Changed historical comparison field: " + key)
    path = run / "external_regression_predictions.jsonl"
    write_jsonl(path, updated)
    report = {"release": summarize(previous), "selected": summarize(updated), "overlap": overlap,
              "protocol": "Replay of historical external events with known boundaries; no selection or retuning",
              "model_sha256": selected["model_sha256"], "predictions_sha256": file_sha256(path),
              "original_predictions_sha256": evidence["predictions_sha256"]}
    write_json(run / "external_regression.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    replay(parser.parse_args().run)

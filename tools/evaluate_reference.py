"""Score only the prepared validation recordings using the frozen CLAP labels.

This CPU-only diagnostic compares CLAP predictions with unreviewed FSD50K
metadata, not verified species truth. Test audio is never opened. Candidate
prompts and the bird->generic_bird mapping are fixed before any score is read.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, object_hash, read_jsonl, write_json
from animal_voice.evaluation import CLAP_CANDIDATES, CLAP_CANDIDATE_SHA256, CLAP_CANDIDATE_VERSION, ClapScorer


LABEL_MAP = {"bird": "generic_bird", "dog": "dog", "cat": "cat", "frog": "frog", "cricket": "cricket"}
LIMITATIONS = [
    "These reference labels are FSD50K formal metadata and have not been manually verified; top-1 agreement is label consistency, not ground-truth accuracy.",
    "Only 25 validation recordings (five per label) are used. This is a small evaluator sanity check, not a robust estimate of classifier performance.",
    "Validation audio was prepared using a fixed highest-energy crop; it may contain background animals or other sounds. Multi-label metadata is retained.",
    "Bird is mapped to the existing generic_bird candidate, not a new species or songbird category. All 16 candidate descriptions remain unchanged.",
    "CLAP may have encountered FSD50K/Freesound recordings or related audio during pretraining. Project holdout status does not prove pretraining novelty.",
    "No test audio is opened, no thresholds are fitted, and no prompts or seeds are selected using this result.",
]


def select_validation(rows):
    # Inspect metadata for aliases before opening selected audio. A validation
    # row must not secretly point at an audio/source identity also in test.
    owners = {}
    for row in rows:
        for key in ("audio_id", "source_id", "sha256", "source_sha256", "decoded_source_sha256", "path", "source_path", "author"):
            value = str(row.get(key, "")).strip()
            if not value:
                continue
            if key in {"path", "source_path"}:
                value = os.path.normcase(str(Path(value).resolve()))
            elif key == "author" or "sha256" in key:
                value = value.casefold()
            identity = key, value
            split = row.get("split")
            if identity in owners and owners[identity] != split:
                raise ValueError(f"Cross-split metadata alias: {key}")
            owners[identity] = split
    selected = [row for row in rows if row.get("split") == "validation"]
    if len({row.get("audio_id") for row in selected}) != len(selected):
        raise ValueError("Duplicate validation audio ID")
    counts = Counter(row.get("label") for row in selected)
    if counts != Counter({label: 5 for label in LABEL_MAP}):
        raise ValueError(f"Expected exactly five validation recordings per fixed pilot label; got {dict(counts)}")
    for row in selected:
        if row.get("manually_verified") is not False or row.get("label_verified") is not False:
            raise ValueError("This diagnostic expects the explicitly unreviewed weak-label pilot")
        if not row.get("sha256") or not row.get("path"):
            raise ValueError("Validation record is missing audio path/hash")
    return sorted(selected, key=lambda row: (list(LABEL_MAP).index(row["label"]), row["audio_id"]))


def summarize(results):
    predictions = [label for label, _ in CLAP_CANDIDATES]
    by_label = {}
    confusion = {}
    for original, mapped in LABEL_MAP.items():
        rows = [row for row in results if row["metadata_label"] == original]
        scored = [row for row in rows if row["status"] == "scored"]
        matched = sum(row["semantic"]["classification"]["target_is_top1"] is True for row in scored)
        by_label[original] = {"target_candidate": mapped, "expected_clips": 5, "completed_clips": len(rows), "scored_clips": len(scored), "matching_top1_clips": matched, "top1_label_consistency": matched / len(scored) if scored else None}
        confusion[original] = dict(Counter({label: 0 for label in predictions}) + Counter(row["semantic"]["classification"]["top1_label"] for row in scored))
        # Counter addition removes zero entries; keep the entire frozen matrix.
        confusion[original] = {label: confusion[original].get(label, 0) for label in predictions}
    total = sum(row["scored_clips"] for row in by_label.values())
    matches = sum(row["matching_top1_clips"] for row in by_label.values())
    rates = [row["top1_label_consistency"] for row in by_label.values() if row["scored_clips"]]
    return {"expected_clip_count": 25, "scored_clip_count": total, "matching_top1_clip_count": matches, "clip_top1_label_consistency": matches / total if total else None,
            "macro_top1_label_consistency": sum(rates) / len(rates) if rates else None, "covered_class_count": len(rates), "expected_class_count": 5,
            "by_metadata_label": by_label, "confusion_counts": confusion, "meaning": "Agreement between fixed CLAP candidate ranking and unreviewed metadata labels; not species accuracy or a calibrated probability."}


def evaluate(manifest, config_path, output, scorer_factory=ClapScorer):
    manifest, config_path, output = Path(manifest).resolve(), Path(config_path).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Output directory already exists; preserve the previous diagnostic")
    rows = read_jsonl(manifest)
    selected = select_validation(rows)  # Before opening any audio or loading CLAP.
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("device") != "cpu" or config.get("model_id") != "laion/clap-htsat-unfused" or not config.get("expected_weight_sha256"):
        raise ValueError("Use the pinned official CPU evaluator config")
    candidate_prompts = dict(CLAP_CANDIDATES)
    if any(mapped not in candidate_prompts for mapped in LABEL_MAP.values()):
        raise ValueError("Fixed pilot target mapping is not covered by the existing candidate set")
    source = Path(config["local_model_dir"])
    if not source.is_absolute():
        source = ROOT / source
    output.mkdir(parents=True)
    record = {"schema_version": "animal-voice-reference-evaluation-v1", "status": "loading", "created_utc": datetime.now(timezone.utc).isoformat(),
              "input_manifest": str(manifest), "input_manifest_sha256": file_hash(manifest), "selected_split": "validation", "selected_audio_ids": [row["audio_id"] for row in selected],
              "expected_audio_count": len(selected), "input_row_counts_by_split": dict(Counter(row.get("split") for row in rows)), "test_audio_opened": False,
              "config_path": str(config_path), "config_sha256": file_hash(config_path), "evaluator_config": config,
              "reference_script_sha256": file_hash(Path(__file__)), "evaluation_module_sha256": file_hash(ROOT / "src/animal_voice/evaluation.py"),
              "label_mapping": LABEL_MAP, "candidate_set_version": CLAP_CANDIDATE_VERSION, "candidate_set_sha256": CLAP_CANDIDATE_SHA256,
              "candidate_set": [{"label": label, "prompt": prompt} for label, prompt in CLAP_CANDIDATES],
              "threshold_fitting": "none", "human_review_completed": False, "limitations": LIMITATIONS, "results": []}
    report_path = output / "reference_evaluation.json"
    write_json(report_path, record)
    try:
        scorer = scorer_factory(str(source), revision=config["revision"], allow_download=False, cpu_threads=config.get("cpu_threads", 4), expected_model_sha256=config["expected_weight_sha256"])
        record.update(status="running", evaluator_provenance=scorer.provenance)
        for index, row in enumerate(selected, 1):
            item = {key: row.get(key) for key in ("audio_id", "source_id", "author", "split", "path", "sha256", "formal_labels", "collection_labels", "manually_verified", "label_verified", "source_url", "license", "license_url")}
            item.update(metadata_label=row["label"], target_candidate=LABEL_MAP[row["label"]], status="pending")
            path = Path(row["path"])
            if not path.is_absolute():
                path = manifest.parent / path
            try:
                if file_hash(path) != row["sha256"]:
                    raise ValueError("Prepared validation audio hash mismatch")
                prompt = candidate_prompts[item["target_candidate"]]
                semantic = scorer.score(path, prompt, target_label=item["target_candidate"])
                if semantic.get("classification", {}).get("candidate_set_sha256") != CLAP_CANDIDATE_SHA256:
                    raise ValueError("Scorer changed the frozen candidate set")
                item.update(status="scored", semantic=semantic, actual_audio_sha256=file_hash(path))
            except Exception as error:
                item.update(status="failed", error=f"{type(error).__name__}: {error}")
            record["results"].append(item)
            write_json(report_path, record)
            print(json.dumps({"completed": index, "total": len(selected), "audio_id": item["audio_id"], "status": item["status"], "metadata_label": item["metadata_label"], "prediction": item.get("semantic", {}).get("classification", {}).get("top1_label")}), flush=True)
        record["summary"] = summarize(record["results"])
        record["status"] = "completed" if record["summary"]["scored_clip_count"] == len(selected) else "completed_with_errors"
    except BaseException as error:
        record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(report_path, record)
    with (output / "reference_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["audio_id", "metadata_label", "target_candidate", "status", "top1_label", "target_rank", "target_similarity", "target_margin", "target_is_top1"])
        writer.writeheader()
        for item in record["results"]:
            classification = item.get("semantic", {}).get("classification", {})
            writer.writerow({**{key: item[key] for key in ("audio_id", "metadata_label", "target_candidate", "status")}, **{key: classification.get(key) for key in ("top1_label", "target_rank", "target_similarity", "target_margin", "target_is_top1")}})
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/pilot_v2/prepared.jsonl")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/clap_evaluator.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # This diagnostic has no reason to access the allocated GPU.
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = evaluate(args.manifest, args.config, args.output_dir)
    print(json.dumps({"status": result["status"], "summary": result.get("summary")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "completed" else 1)


if __name__ == "__main__":
    main()

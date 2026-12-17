"""Map author's HF splits to verified audio and exclude entire exact-duplicate groups.

Preserves both complete official releases and every source label. This does not
infer dog IDs or change labels, and cannot establish animal-identity isolation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.audit_emotionalcanines import COMMIT, inspect_audio, sha256, write_json

HF_REPO = "ArlingtonCL2/BarkopediaDogEmotionClassification_Data"
HF_REVISION = "c0617b15562882b9eee4cc1bcb8e6aa80e51bd34"


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def group_counts(rows):
    output = {}
    for breed in ("husky", "shiba"):
        for split in ("train", "validation", "test"):
            values = [r for r in rows if r["breed"] == breed and r["split"] == split]
            output[f"{breed}/{split}"] = {"count": len(values), "duration_seconds": sum(r["duration_seconds"] for r in values),
                                         "arousal": dict(Counter(r["arousal"] for r in values)), "valence": dict(Counter(r["valence"] for r in values))}
    return output


def duplicate_exclusions(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["decoded_pcm_identity"]].append(row)
    groups = []
    for identity, members in sorted(grouped.items()):
        if len(members) < 2:
            continue
        groups.append({"group_id": "pcm_" + sha256(identity.encode())[:16], "decoded_pcm_identity": identity,
                       "file_sha256_values": sorted({r["file_sha256"] for r in members}),
                       "cross_hf_splits": len({r["split"] for r in members}) > 1,
                       "conflicting_label_dimensions": [key for key in ("arousal", "valence") if len({r[key] for r in members}) > 1],
                       "members": [{key: row[key] for key in ("audio_id", "github_audio_id", "breed", "split", "github_official_split", "arousal", "valence", "file_sha256", "pcm_sha256")} for row in members],
                       "action": "exclude_all_members_from_every_official_split; preserve_original_files_and_labels"})
    excluded = {row["audio_id"] for group in groups for row in group["members"]}
    return groups, excluded


def prepare(root, report_path):
    hf = root / "barkopedia_official"
    source_manifest = root / "manifest.jsonl"
    source_rows = jsonl(source_manifest)
    if len(source_rows) != 1400 or len({r["audio_id"] for r in source_rows}) != 1400:
        raise ValueError("The complete verified GitHub release is required")
    source_by_id = {r["audio_id"]: r for r in source_rows}
    info = json.loads((hf / "repository_info.json").read_text(encoding="utf-8"))
    if info["sha"] != HF_REVISION or info["id"] != HF_REPO:
        raise ValueError("Unexpected official HF release revision")
    root_entries = {r["path"]: r for r in json.loads((hf / "repository_tree_page1.json").read_text(encoding="utf-8"))}
    evidence = []
    for name in ("README.md", "husky_train_labels.csv", "husky_validation_labels.csv", "shiba_train_labels.csv", "shiba_validation_labels.csv"):
        path = hf / name
        content = path.read_bytes()
        git_blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if root_entries[name]["oid"] != git_blob or root_entries[name]["size"] != len(content):
            raise ValueError("HF source metadata differs from upstream Git object")
        evidence.append({"path": str(path), "sha256": sha256(content), "official_git_blob_sha1_verified": True})
    rows, mapping, matched_source_ids = [], [], set()
    for breed in ("husky", "shiba"):
        for split, expected in (("train", 500), ("validation", 100), ("test", 100)):
            tree_file = hf / f"tree_{split}_{breed}.json"
            tree = json.loads(tree_file.read_text(encoding="utf-8"))
            evidence.append({"path": str(tree_file), "sha256": sha256(tree_file.read_bytes()), "entries": len(tree)})
            if len(tree) != expected or len({entry["path"] for entry in tree}) != expected:
                raise ValueError("Unexpected HF split count or duplicate path")
            label_file = hf / f"{breed}_{split}_labels.csv"
            labels = {}
            if split != "test":
                with label_file.open(encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle)
                    if reader.fieldnames != ["audio_id", "arousal", "valence"]:
                        raise ValueError("Unexpected HF annotation columns")
                    labels = {row["audio_id"]: row for row in reader}
                if len(labels) != expected:
                    raise ValueError("Wrong number of HF labels")
            for index, entry in enumerate(sorted(tree, key=lambda e: e["path"])):
                audio_id = f"{breed}_{split}_{index:05d}"
                if entry["path"] != f"{split}/{breed}/{audio_id}.wav":
                    raise ValueError("Unexpected HF sequence or filename")
                github_id = f"{breed}_train_{500 + index:05d}" if split == "validation" else audio_id
                source = source_by_id[github_id]
                if github_id in matched_source_ids or source["source_commit"] != COMMIT or source["breed"] != breed:
                    raise ValueError("Source audio mapping is not one-to-one")
                matched_source_ids.add(github_id)
                if source["file_sha256"] != entry["lfs"]["oid"] or source["bytes"] != entry["lfs"]["size"]:
                    raise ValueError("HF-to-GitHub filename mapping does not match official audio SHA256")
                if split != "test" and (source["arousal"], source["valence"]) != (labels[audio_id]["arousal"], labels[audio_id]["valence"]):
                    raise ValueError("Source releases disagree on mapped rating labels")
                actual = inspect_audio(Path(source["local_path"]), {"size": entry["lfs"]["size"], "oid": "sha256:" + entry["lfs"]["oid"]})
                if actual["decoded_pcm_identity"] != source["decoded_pcm_identity"] or actual["sha256"] != source["file_sha256"]:
                    raise ValueError("Local source manifest/audio no longer agree")
                row = {**source, "audio_id": audio_id, "github_audio_id": github_id, "github_official_split": source["split"],
                       "github_member": source["member"], "split": split, "official_split": split, "hf_member": entry["path"],
                       "hf_repository": HF_REPO, "hf_commit": HF_REVISION, "split_source": "author_official_huggingface_release",
                       "label_source": "author_huggingface_csv" if split != "test" else "author_github_test_csv_matched_by_exact_audio_sha256",
                       "hf_audio_sha256_verified": True, "project_split_assignment_invented": False}
                rows.append(row)
                mapping.append({"hf_audio_id": audio_id, "hf_split": split, "hf_member": entry["path"], "github_audio_id": github_id,
                                "github_split": source["split"], "github_member": source["member"], "file_sha256": source["file_sha256"],
                                "arousal": source["arousal"], "valence": source["valence"]})
    if len(rows) != 1400 or matched_source_ids != set(source_by_id):
        raise ValueError("Official release mapping does not cover every source item exactly once")
    groups, excluded = duplicate_exclusions(rows)
    clean = [{**row, "exact_duplicate_audit_passed": True, "exclusion_policy": "remove_all_members_of_every_exact_pcm_duplicate_group"} for row in rows if row["audio_id"] not in excluded]
    if len({r["decoded_pcm_identity"] for r in clean}) != len(clean) or len({r["file_sha256"] for r in clean}) != len(clean):
        raise ValueError("Exact duplicates remain after applying the fixed exclusion policy")
    full_path, clean_path = root / "manifest_barkopedia_official.jsonl", root / "clean_manifest.jsonl"
    mapping_path, exclusions_path = root / "official_release_mapping.jsonl", root / "exclusions.json"
    save_jsonl(full_path, rows)
    save_jsonl(clean_path, clean)
    save_jsonl(mapping_path, mapping)
    exclusions = {"schema_version": "animal-voice-emotionalcanines-exclusions-v1", "source_commit": COMMIT, "hf_commit": HF_REVISION,
                  "policy": "exclude every member of every exact PCM duplicate group, regardless of split or label agreement",
                  "labels_changed": False, "source_files_changed": False, "model_scores_used": False,
                  "groups": groups, "excluded_audio_ids": sorted(excluded), "excluded_count": len(excluded),
                  "mapping_sha256": sha256(mapping_path.read_bytes()), "official_full_count": len(rows), "clean_count": len(clean)}
    write_json(exclusions_path, exclusions)
    report = {"schema_version": "animal-voice-emotionalcanines-official-split-audit-v1", "status": "complete_with_source_findings",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_github_commit": COMMIT, "official_hf_repository": HF_REPO,
              "official_hf_commit": HF_REVISION, "official_validation_split_exists": True,
              "all_1400_files_match_both_official_releases": True, "all_available_labels_match_between_releases": True,
              "mapping_rule": "Train/test filenames retain their IDs. HF validation index j corresponds to GitHub train index 500+j; all 200 mappings verified against byte SHA256 and both labels.",
              "test_label_source": "GitHub author's released test labels; HF test audio is identical. No model predictions informed this audit.",
              "original_counts": group_counts(rows), "clean_counts": group_counts(clean), "exact_duplicate_groups": len(groups),
              "duplicate_groups_with_label_conflicts": sum(bool(g["conflicting_label_dimensions"]) for g in groups),
              "duplicate_groups_crossing_hf_splits": sum(g["cross_hf_splits"] for g in groups), "excluded_count": len(excluded),
              "known_dog_ids_available": False, "known_owner_ids_available": False, "known_source_video_ids_available": False,
              "official_dog_isolation_claim_independently_verified": False, "exact_duplicates_remaining": 0,
              "training_performed": False, "test_model_predictions_accessed": False,
              "source_evidence_files": evidence,
              "artifacts": {name: {"path": str(path), "sha256": sha256(path.read_bytes())} for name, path in
                            (("github_manifest", source_manifest), ("official_hf_manifest", full_path), ("clean_manifest", clean_path), ("release_mapping", mapping_path), ("exclusions", exclusions_path))},
              "limitations": ["Removing exact duplicates does not certify independence of dogs, owners, source videos, near duplicates, or recording conditions.",
                              "Human arousal/valence ratings are not direct subjective-state measurements; intent is not labeled.",
                              "Do not use audio IDs, filename index, directory/split or breed metadata as audio-model features.",
                              "Official HF validation/test numerical IDs are ordered by label combinations.",
                              "All source rows and conflicting labels remain available in original/full manifests; exclusion does not resolve which conflicting label is correct."]}
    write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/emotionalcanines_research")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/emotionalcanines_official_split_audit.json")
    args = parser.parse_args()
    result = prepare(args.root.resolve(), args.report)
    print(json.dumps({"status": result["status"], "excluded": result["excluded_count"], "counts": {k: v["count"] for k, v in result["clean_counts"].items()},
                      "clean_manifest": result["artifacts"]["clean_manifest"]}), flush=True)


if __name__ == "__main__":
    main()

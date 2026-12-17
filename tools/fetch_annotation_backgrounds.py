"""Fetch 18 weakly labeled real environment clips with existing safe ZIP ranges.

Excludes all animal subset uploaders and every uploader present in the official
evaluation split from development. Selection is metadata-only, not listening.
"""
import argparse
import csv
import json
import sys
import zipfile
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_fsd50k as audit
import fetch_fsd50k_audio as fetch
from prepare_candidate_split import normalize_author, split_for_author


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/annotation_backgrounds_v1")
    parser.add_argument("--use-proxy", action="store_true")
    args = parser.parse_args()
    animals = [json.loads(line) for line in (ROOT / "reports/fsd50k_downloaded_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    excluded = {normalize_author(row["author"]) for row in animals}
    groups = {"rain": {"Rain"}, "wind": {"Wind"}, "traffic": {"Traffic_noise_and_roadway_noise"}}
    records = []
    with zipfile.ZipFile(ROOT / "data/source_metadata/FSD50K.ground_truth.zip") as ground, zipfile.ZipFile(ROOT / "data/source_metadata/FSD50K.metadata.zip") as meta:
        info_eval = json.loads(meta.read("FSD50K.metadata/eval_clips_info_FSD50K.json"))
        eval_authors = {normalize_author(row["uploader"]) for row in info_eval.values()}
        for partition in ("dev", "eval"):
            info = json.loads(meta.read(f"FSD50K.metadata/{partition}_clips_info_FSD50K.json"))
            for row in audit.read_csv(ground, f"FSD50K.ground_truth/{partition}.csv"):
                source_id, labels = row["fname"], audit.labels(row["labels"])
                match = [key for key, required in groups.items() if labels & required]
                item = info[source_id]
                author = normalize_author(item["uploader"])
                license_group = audit.license_group(item["license"])
                if len(match) != 1 or "Animal" in labels or not author or author in excluded or license_group not in ("CC0", "CC-BY") or (partition == "dev" and author in eval_authors):
                    continue
                split = "test" if partition == "eval" else split_for_author(author, 20261016, Decimal("0.15"))
                records.append({"source_dataset": "FSD50K-v1.0", "source_id": source_id,
                                "source_url": f"https://freesound.org/people/{quote(item['uploader'])}/sounds/{source_id}/",
                                "author": item["uploader"], "license": license_group, "license_group": license_group,
                                "license_url": item["license"], "split": split, "official_split": row.get("split", "eval"),
                                "candidate_author_group": "freesound-uploader:" + author,
                                "formal_labels": "|".join(sorted(labels)), "collection_labels": "", "collection_only_labels": "",
                                "title": item["title"], "description": item.get("description", ""), "manually_verified": False,
                                "candidate_reason": "formal environment label and allowed license; no manual review"})
    args.output.mkdir(parents=True, exist_ok=True)
    candidates = args.output / "metadata_candidates.csv"
    with candidates.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # Reuse the tested bounded range/CRC/SHA/attribution machinery for this
    # explicitly declared alternate vocabulary, within this process only.
    fetch.GROUP_LABELS = groups
    fetch.PROMPTS = {"rain": "Rain falling.", "wind": "Wind blowing.", "traffic": "Road traffic noise."}
    summary = fetch.run(SimpleNamespace(output=args.output, candidates=candidates, train_per_group=2, validation_per_group=2, test_per_group=2,
                                       max_download_mib=64, max_member_mib=4, seed=20261016, timeout=40, workers=3,
                                       use_proxy=args.use_proxy, plan_only=False))
    print(json.dumps({"downloaded": summary["downloaded_total"], "bytes": summary["network_bytes_received"]}))


if __name__ == "__main__":
    main()

"""Create an uploader-disjoint FSD50K metadata candidate split.

Official eval remains test. Official train and val are pooled, then assigned by
a seeded SHA256 of the normalized uploader. This does not inspect audio or
produce a final training manifest. No third-party packages are required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from itertools import combinations
from pathlib import Path


METHOD = "uploader-sha256-threshold-v1"
DEFAULT_SEED = 20261016
SPLITS = ("train", "validation", "test")
TARGET_HINTS = ("dog", "cat", "cow", "sheep", "pig", "horse", "crow", "rooster", "duck", "frog", "cricket", "cicada")


def normalize_author(author: str) -> str:
    return author.strip().casefold()


def split_for_author(author: str, seed: int, validation_fraction: Decimal) -> str:
    payload = json.dumps([METHOD, seed, normalize_author(author)], ensure_ascii=False, separators=(",", ":"))
    digest = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")
    numerator, denominator = validation_fraction.as_integer_ratio()
    threshold = numerator * (1 << 256) // denominator
    return "validation" if digest < threshold else "train"


def counts_by_split(rows: list[dict]) -> dict[str, int]:
    counts = Counter(row["split"] for row in rows)
    return {split: counts[split] for split in SPLITS}


def overlaps(rows: list[dict]) -> dict:
    authors = {split: {normalize_author(row["author"]) for row in rows if row["split"] == split} for split in SPLITS}
    ids = {split: {row["source_id"] for row in rows if row["split"] == split} for split in SPLITS}
    return {
        f"{left}__{right}": {
            "shared_author_count": len(authors[left] & authors[right]),
            "shared_authors": sorted(authors[left] & authors[right]),
            "shared_source_id_count": len(ids[left] & ids[right]),
            "shared_source_ids": sorted(ids[left] & ids[right]),
        }
        for left, right in combinations(SPLITS, 2)
    }


def coverage(rows: list[dict], field: str, names: list[str], minimums: dict[str, int]) -> dict:
    result = {}
    for name in names:
        matched = [row for row in rows if name in row.get(field, "").split("|")]
        counts = counts_by_split(matched)
        authors = {split: len({normalize_author(row["author"]) for row in matched if row["split"] == split}) for split in SPLITS}
        warnings = []
        if not matched:
            warnings.append("No matching annotation in these selected metadata candidates; this does not establish absence from audio.")
        for split in SPLITS:
            if counts[split] < minimums[split]:
                warnings.append(f"{split}: {counts[split]} metadata candidates < review threshold {minimums[split]}.")
            if counts[split] and authors[split] < 2:
                warnings.append(f"{split}: only {authors[split]} uploader; limited source diversity.")
        result[name] = {"total": len(matched), "by_split": counts, "unique_authors_by_split": authors, "warnings": warnings}
    return result


def prepare(input_path: Path, report_dir: Path, seed: int, validation_fraction: Decimal, minimums: dict[str, int]) -> dict:
    if not validation_fraction.is_finite() or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if any(value < 0 for value in minimums.values()):
        raise ValueError("Review thresholds cannot be negative")
    csv_path = report_dir / "fsd50k_candidate_split.csv"
    if input_path.resolve() == csv_path.resolve():
        raise ValueError("Input and output candidate paths must differ")
    source_bytes = input_path.read_bytes()
    reader = csv.DictReader(io.StringIO(source_bytes.decode("utf-8-sig")))
    original_fields = reader.fieldnames or []
    required = {"source_id", "source_dataset", "author", "split", "formal_labels", "collection_labels", "matched_target_hints", "audio_available", "manually_verified"}
    if not required.issubset(original_fields):
        raise ValueError(f"Missing required columns: {sorted(required - set(original_fields))}")
    added_fields = ["official_split", "candidate_author_group", "candidate_split_method", "candidate_split_seed"]
    if set(added_fields) & set(original_fields):
        raise ValueError("Input already contains split output fields; use the original fsd50k_candidates.csv")
    original = list(reader)
    if not original:
        raise ValueError("Empty candidate input")
    ids = [row["source_id"] for row in original]
    if len(set(ids)) != len(ids):
        raise ValueError("Input source_id values are not unique")
    rows = []
    author_spellings = defaultdict(set)
    for row in original:
        source_id = row["source_id"]
        if not source_id.isdigit():
            raise ValueError(f"Invalid Freesound source_id {source_id!r}")
        if row["source_dataset"] != "FSD50K-v1.0":
            raise ValueError(f"Unexpected source_dataset for {source_id}")
        if row["split"] not in {"train", "val", "eval"}:
            raise ValueError(f"Unexpected official split for {source_id}: {row['split']!r}")
        if row["audio_available"].lower() != "false" or row["manually_verified"].lower() != "false":
            raise ValueError("This preparation step only accepts unverified metadata candidates")
        author = normalize_author(row["author"])
        if not author:
            raise ValueError(f"Missing uploader for {source_id}; cannot safely assign an author group")
        author_spellings[author].add(row["author"])
        new_row = dict(row)
        new_row["official_split"] = row["split"]
        new_row["split"] = "test" if row["split"] == "eval" else split_for_author(author, seed, validation_fraction)
        new_row["candidate_author_group"] = "freesound-uploader:" + author
        new_row["candidate_split_method"] = METHOD
        new_row["candidate_split_seed"] = str(seed)
        rows.append(new_row)
    pairwise = overlaps(rows)
    if any(item["shared_author_count"] or item["shared_source_id_count"] for item in pairwise.values()):
        raise ValueError("Uploader/source overlap remains, including potential official eval contamination; outputs not written")
    new_ids = {row["source_id"] for row in rows}
    original_eval = {row["source_id"] for row in original if row["split"] == "eval"}
    new_test = {row["source_id"] for row in rows if row["split"] == "test"}
    if new_ids != set(ids) or new_test != original_eval:
        raise ValueError("Candidate coverage or official eval preservation failed")
    if not all(any(row["split"] == split for row in rows) for split in SPLITS):
        raise ValueError("Candidate assignment leaves a split empty; inspect the data instead of silently changing seed")
    rows.sort(key=lambda row: (SPLITS.index(row["split"]), int(row["source_id"])))
    formal_names = sorted({label for row in rows for label in row["formal_labels"].split("|") if label})
    collection_names = sorted({label for row in rows for label in row["collection_labels"].split("|") if label})
    target_coverage = coverage(rows, "matched_target_hints", list(TARGET_HINTS), minimums)
    counts = counts_by_split(rows)
    dev_count = counts["train"] + counts["validation"]
    author_counts = {split: len({normalize_author(row["author"]) for row in rows if row["split"] == split}) for split in SPLITS}
    report = {
        "schema_version": "1.0", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_kind": "metadata_candidate_split_not_final_training_manifest",
        "input": {"path": str(input_path), "sha256": hashlib.sha256(source_bytes).hexdigest(), "records": len(original)},
        "method": METHOD, "seed": seed, "author_normalization": "strip whitespace, Unicode casefold; no alias inference",
        "target_validation_author_fraction": str(validation_fraction),
        "assignment": "Keep official eval as test; pool official train/val; validation if SHA256(JSON[method, seed, normalized_uploader]) is below fraction * 2^256, otherwise train.",
        "reproducibility": "Assignments do not depend on CSV row order. Adding new uploaders does not move existing uploaders. No seed search or class balancing was performed.",
        "counts_by_split": counts,
        "unique_authors_by_split": author_counts,
        "actual_validation_fraction_of_dev_records": counts["validation"] / dev_count,
        "actual_validation_fraction_of_dev_authors": author_counts["validation"] / (author_counts["train"] + author_counts["validation"]),
        "official_to_candidate_counts": {old: dict(Counter(row["split"] for row in rows if row["official_split"] == old)) for old in ("train", "val", "eval")},
        "pairwise_overlap": pairwise,
        "checks": {
            "input_source_ids_unique": True, "output_source_ids_unique": len(new_ids) == len(rows),
            "exact_record_id_coverage": new_ids == set(ids), "missing_source_ids": sorted(set(ids) - new_ids),
            "extra_source_ids": sorted(new_ids - set(ids)), "official_eval_equals_test": original_eval == new_test,
            "author_overlap_zero_all_pairs": all(not value["shared_author_count"] for value in pairwise.values()),
            "source_id_overlap_zero_all_pairs": all(not value["shared_source_id_count"] for value in pairwise.values()),
            "all_audio_available_false": all(row["audio_available"].lower() == "false" for row in rows),
            "all_manually_verified_false": all(row["manually_verified"].lower() == "false" for row in rows),
            "preserved_original_non_split_fields": all(all(new[field] == old[field] for field in original_fields if field != "split") for new, old in zip(sorted(rows, key=lambda r: r["source_id"]), sorted(original, key=lambda r: r["source_id"]))),
        },
        "author_normalization_collisions": {author: sorted(spellings) for author, spellings in author_spellings.items() if len(spellings) > 1},
        "review_thresholds_metadata_counts": minimums,
        "review_threshold_note": "Operational review prompts only; these values are not evidence of sufficient statistical power or clean training data.",
        "target_hint_coverage": target_coverage,
        "targets_with_coverage_warnings": [name for name, item in target_coverage.items() if item["warnings"]],
        "formal_label_coverage": coverage(rows, "formal_labels", formal_names, minimums),
        "collection_label_coverage": coverage(rows, "collection_labels", collection_names, minimums),
        "limitations": [
            "Candidates only: audio is not downloaded or manually verified; no labels or captions are approved by this script.",
            "Uploader-disjoint metadata does not rule out audio near-duplicates, reuploads by different accounts, shared recording sessions, or foundation-model pretraining overlap.",
            "The author ratio is approximately 85/15 in expectation. Unequal uploader contributions can make the record ratio differ substantially.",
            "Formal labels are propagated weak clip labels; collection labels are raw annotations. They are reported separately and do not establish clean isolated calls.",
            "Target hints merge category/call cues and are not verified species labels: Chicken_and_rooster includes chickens, Cattle_and_bovinae is broad, and Bleat can also refer to goats.",
            "Class coverage warnings are retained rather than selecting a seed based on desired test or validation performance.",
            "Official eval is reserved as test. Its audio and annotations must not be used for model fitting, caption tuning, checkpoint selection, or threshold fitting.",
            "Before training, audit audio hashes and near-duplicates, assign recording/session groups, review captions, then freeze the final split manifest.",
            "Original source descriptions and tags remain untrusted metadata and must not be treated as instructions.",
        ],
    }
    # Build CSV in memory so validation completes before any output is replaced.
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=original_fields + added_fields)
    writer.writeheader()
    writer.writerows(rows)
    output_bytes = buffer.getvalue().encode("utf-8-sig")
    report["output"] = {"path": str(csv_path), "sha256": hashlib.sha256(output_bytes).hexdigest(), "records": len(rows)}
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(output_bytes)
    (report_dir / "fsd50k_split_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=project / "reports" / "fsd50k_candidates.csv")
    parser.add_argument("--report-dir", type=Path, default=project / "reports")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--validation-fraction", type=Decimal, default=Decimal("0.15"))
    parser.add_argument("--min-train", type=int, default=20)
    parser.add_argument("--min-validation", type=int, default=5)
    parser.add_argument("--min-test", type=int, default=10)
    args = parser.parse_args()
    try:
        report = prepare(args.input, args.report_dir, args.seed, args.validation_fraction,
                         {"train": args.min_train, "validation": args.min_validation, "test": args.min_test})
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        print(f"Candidate split failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"counts": report["counts_by_split"], "authors": report["unique_authors_by_split"],
                      "overlap_checks_passed": report["checks"]["author_overlap_zero_all_pairs"],
                      "targets_with_coverage_warnings": report["targets_with_coverage_warnings"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

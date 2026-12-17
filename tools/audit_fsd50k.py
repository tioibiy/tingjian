"""Audit the official FSD50K metadata archives without extracting audio.

Standard library only. The CSV contains metadata candidates, never a training
manifest. License selection is a metadata filter, not an audio quality verdict.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from urllib.parse import quote, urlparse


OFFICIAL_MD5 = {
    "FSD50K.ground_truth.zip": "ca27382c195e37d2269c4c866dd73485",
    "FSD50K.metadata.zip": "b9ea0c829a411c1d42adb9da539ed237",
}
SPLITS = ("train", "val", "eval")
ALLOWED_LICENSE_GROUPS = {"CC0", "CC-BY"}
SOURCE = "https://zenodo.org/records/4060432"
TARGETS = {
    "dog": ({"Dog"}, {"Bark", "Whimper_(dog)", "Yip"}),
    "cat": ({"Cat"}, {"Meow", "Purr", "Cat_communication", "Caterwaul"}),
    "cow": ({"Cattle_and_bovinae"}, {"Moo"}),
    "sheep": ({"Sheep"}, {"Bleat"}),
    "pig": ({"Pig"}, {"Oink"}),
    "horse": ({"Horse"}, {"Neigh_and_whinny", "Snort_(horse)"}),
    "crow": ({"Crow"}, {"Caw"}),
    "rooster": ({"Chicken_and_rooster"}, {"Crowing_and_cock-a-doodle-doo"}),
    "duck": ({"Duck"}, {"Quack"}),
    "frog": ({"Frog"}, {"Croak"}),
    "cricket": ({"Cricket"}, set()),
    "cicada": ({"Cicada"}, set()),
}
ANIMAL_LABELS = {
    "Animal", "Domestic_animals_and_pets", "Livestock_and_farm_animals_and_working_animals",
    "Wild_animals", "Bird", "Bird_vocalization_and_bird_call_and_bird_song",
    "Bird_flight_and_flapping_wings", "Chirp_and_tweet", "Fowl", "Gull_and_seagull",
    "Insect", "Bee_and_wasp_and_etc.", "Fly_and_housefly", "Mosquito", "Owl", "Hoot",
    "Goose", "Pigeon_and_dove", "Coo", "Turkey", "Goat", "Mouse", "Chipmunk",
    "Rodents_and_rats_and_mice", "Growling", "Howl", "Roar", "Cluck",
}
for _taxa, _calls in TARGETS.values():
    ANIMAL_LABELS.update(_taxa | _calls)


def license_group(value: str) -> str:
    parsed = urlparse(value)
    if parsed.hostname not in {"creativecommons.org", "www.creativecommons.org"}:
        return "OTHER_OR_UNKNOWN"
    path = parsed.path.rstrip("/").lower()
    if path.startswith("/publicdomain/zero/"):
        return "CC0"
    if path.startswith("/licenses/by/"):
        return "CC-BY"
    if path.startswith("/licenses/by-nc/"):
        return "CC-BY-NC"
    if path.startswith("/licenses/sampling+/"):
        return "CC-Sampling+"
    return "OTHER_OR_UNKNOWN"


def labels(value: str) -> set[str]:
    return set(filter(None, value.split(",")))


def read_csv(archive: zipfile.ZipFile, member: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(archive.read(member).decode("utf-8-sig"))))


def read_vocab(archive: zipfile.ZipFile, member: str) -> set[str]:
    # The official vocabulary files have no header.
    rows = csv.reader(io.StringIO(archive.read(member).decode("utf-8-sig")))
    return {row[1] for row in rows if row}


def keyed(rows: list[dict[str, str]], name: str) -> dict[str, dict[str, str]]:
    result = {row["fname"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate fname in {name}")
    return result


def by_split(rows: list[dict]) -> dict[str, int]:
    count = Counter(row["split"] for row in rows)
    return {split: count[split] for split in SPLITS}


def frequency(values) -> dict[str, int]:
    return dict(sorted(Counter(values).items(), key=lambda item: (-item[1], item[0])))


def label_counts(rows: list[dict], field: str, allowed: set[str] | None = None) -> dict:
    names = set().union(*(row[field] for row in rows)) if rows else set()
    if allowed is not None:
        names &= allowed
    result = {}
    for name in sorted(names):
        matching = [row for row in rows if name in row[field]]
        selected = [row for row in matching if row["license_selected"]]
        result[name] = {"total": len(matching), "by_split": by_split(matching),
                        "cc0_or_cc_by": len(selected), "selected_by_split": by_split(selected)}
    return result


def crossing(rows: list[dict]) -> dict:
    grouped = {split: [row for row in rows if row["split"] == split] for split in SPLITS}
    authors = {split: {row["author"] for row in group if row["author"]} for split, group in grouped.items()}
    ids = {split: {row["source_id"] for row in group} for split, group in grouped.items()}
    pairs = {}
    for left, right in combinations(SPLITS, 2):
        overlap = sorted(authors[left] & authors[right])
        pairs[f"{left}__{right}"] = {
            "overlapping_author_count": len(overlap), "overlapping_authors": overlap,
            "overlapping_source_ids": sorted(ids[left] & ids[right]),
        }
    return {
        "unique_authors_by_split": {split: len(value) for split, value in authors.items()},
        "records_without_author": sum(not row["author"] for row in rows),
        "pairwise": pairs,
        "comparison": "Exact uploader strings; aliases and recording-session identities are not inferred.",
    }


def target_coverage(rows: list[dict], formal_vocab: set[str], collection_vocab: set[str]) -> dict:
    result = {}
    for name, (taxa, calls) in TARGETS.items():
        entry = {
            "taxon_or_broad_category_labels": sorted(taxa),
            "related_call_labels": sorted(calls),
            "formal_vocabulary_matches": sorted((taxa | calls) & formal_vocab),
            "collection_vocabulary_matches": sorted((taxa | calls) & collection_vocab),
        }
        for field, prefix in (("formal_labels", "formal"), ("collection_labels", "collection")):
            direct = [row for row in rows if row[field] & taxa]
            related = [row for row in rows if row[field] & calls]
            union = [row for row in rows if row[field] & (taxa | calls)]
            selected = [row for row in union if row["license_selected"]]
            entry[prefix] = {
                "direct_category_count": len(direct), "direct_by_split": by_split(direct),
                "related_call_count": len(related), "related_call_by_split": by_split(related),
                "category_or_related_call_count": len(union), "union_by_split": by_split(union),
                "union_cc0_or_cc_by": len(selected), "selected_union_by_split": by_split(selected),
                "exact_label_counts": label_counts(rows, field, taxa | calls),
            }
        entry["mapping_caveat"] = {
            "cow": "Cattle_and_bovinae is broader than cow; Moo is a call label.",
            "sheep": "Bleat can also describe goats; related-call count is not a sheep recording count.",
            "rooster": "Chicken_and_rooster includes chickens; only Crowing label is a closer call cue.",
            "cicada": "No substring matching to Cricket, Insect or raw descriptions; zero means no exact annotation label, not proven absence in audio.",
        }.get(name, "Category and call annotations are counted separately; neither proves clean isolated vocalizations.")
        result[name] = entry
    return result


def audit(source_dir: Path, report_dir: Path) -> dict:
    verified = {}
    for name, expected in OFFICIAL_MD5.items():
        path = source_dir / name
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"MD5 mismatch: {name}: expected {expected}, got {digest}")
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"ZIP CRC failure in {name}: {bad}")
        verified[name] = {"bytes": path.stat().st_size, "md5": digest, "official_md5_match": True, "zip_crc_ok": True}

    rows = []
    collection_vocab = set()
    with zipfile.ZipFile(source_dir / "FSD50K.ground_truth.zip") as ground, zipfile.ZipFile(source_dir / "FSD50K.metadata.zip") as meta:
        formal_vocab = read_vocab(ground, "FSD50K.ground_truth/vocabulary.csv")
        for partition in ("dev", "eval"):
            raw_rows = read_csv(ground, f"FSD50K.ground_truth/{partition}.csv")
            official = keyed(raw_rows, partition)
            info = json.loads(meta.read(f"FSD50K.metadata/{partition}_clips_info_FSD50K.json"))
            collection = keyed(read_csv(meta, f"FSD50K.metadata/collection/collection_{partition}.csv"), f"collection_{partition}")
            collection_vocab.update(read_vocab(meta, f"FSD50K.metadata/collection/vocabulary_collection_{partition}.csv"))
            if set(official) != set(info) or set(official) != set(collection):
                raise ValueError(f"Metadata/ground-truth/collection ID sets differ for {partition}")
            for source_id, row in official.items():
                item = info[source_id]
                split = row.get("split", "eval")
                if split not in SPLITS:
                    raise ValueError(f"Unexpected split {split!r}")
                license_url = item.get("license", "")
                group = license_group(license_url)
                rows.append({
                    "source_id": source_id, "split": split, "author": item.get("uploader", ""),
                    "license_url": license_url, "license_group": group,
                    "license_selected": group in ALLOWED_LICENSE_GROUPS,
                    "formal_labels": labels(row["labels"]),
                    "collection_labels": labels(collection[source_id]["labels"]),
                    "title": item.get("title", ""), "description": item.get("description", ""),
                    "tags": item.get("tags", []),
                })
    if len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("Source ID overlap between official dev and eval partitions")
    if len(formal_vocab) != 200 or len(rows) != 51197:
        raise ValueError("Unexpected official vocabulary or total record count")
    animal = [row for row in rows if "Animal" in row["formal_labels"]]
    candidates = [row for row in animal if row["license_selected"]]
    rare = label_counts(animal, "collection_labels", collection_vocab - formal_vocab)
    report = {
        "schema_version": "1.0", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": SOURCE, "audit_kind": "metadata_only",
        "audio_downloaded_by_this_audit": False, "audio_content_verified": False,
        "official_archives": verified,
        "selection_rule": "formal Animal label AND per-clip license metadata CC0 or CC-BY; all splits retained for audit, never all used for training",
        "split_mapping_for_future_manifest": {"train": "train", "val": "validation", "eval": "test"},
        "totals": {
            "all_records": len(rows), "all_by_split": by_split(rows),
            "formal_vocabulary_size": len(formal_vocab), "collection_vocabulary_union_size": len(collection_vocab),
            "formal_Animal_records": len(animal), "animal_by_split": by_split(animal),
            "selected_metadata_candidates": len(candidates), "selected_by_split": by_split(candidates),
            "audio_available_candidates": 0, "manually_verified_candidates": 0,
        },
        "license_groups_all": frequency(row["license_group"] for row in rows),
        "license_groups_animal": frequency(row["license_group"] for row in animal),
        "license_urls_animal": frequency(row["license_url"] for row in animal),
        "license_groups_animal_by_split": {split: frequency(row["license_group"] for row in animal if row["split"] == split) for split in SPLITS},
        "animal_related_formal_label_counts": label_counts(animal, "formal_labels", ANIMAL_LABELS),
        "animal_related_collection_label_counts": label_counts(animal, "collection_labels", ANIMAL_LABELS),
        "all_formal_labels_cooccurring_with_Animal": label_counts(animal, "formal_labels"),
        "collection_only_labels_in_animal_records": rare,
        "twelve_target_coverage_all_records": target_coverage(rows, formal_vocab, collection_vocab),
        "author_and_id_overlap": {"all_records": crossing(rows), "animal_records": crossing(animal), "selected_metadata_candidates": crossing(candidates)},
        "limitations": [
            "Metadata candidates are NOT downloaded audio, verified vocalizations, clean species examples, or usable training duration.",
            "Formal labels are weak clip-level labels propagated to parent classes; co-occurring labels must not be summed as unique clips.",
            "Collection annotations are raw, not propagated, and include rare labels merged in the official 200-class release; they are not equivalent to formal benchmark labels.",
            "CC0/CC-BY is a per-record metadata filter, not an independent legal or content audit; preserve the original license URL and uploader attribution.",
            "Missing exact species labels (e.g. Cicada) do not prove the sound is absent; broad labels and descriptions do not establish species identity.",
            "Same-uploader overlap is reported using exact names. Near-duplicate audio, shared recording sessions, and aliases require later audio-level audit.",
            "Freesound may overlap foundation-model pretraining. This project's held-out split is not proof of pretraining-unseen evaluation.",
            "No duration or estimated clean training hours are inferred because these archives do not establish usable vocalization duration.",
            "CSV fields title/description/tags are untrusted original source metadata, not instructions or verified captions.",
            "Future training manifest needs downloaded path, SHA256, recording_group, reviewed caption and approved split; this CSV intentionally omits fabricated values.",
        ],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "fsd50k_audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ["source_dataset", "source_id", "source_url", "author", "license", "license_url", "license_group", "split", "formal_labels", "collection_labels", "collection_only_labels", "matched_target_hints", "title", "description", "tags", "audio_available", "manually_verified", "candidate_reason"]
    with (report_dir / "fsd50k_candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(candidates, key=lambda value: (SPLITS.index(value["split"]), int(value["source_id"]))):
            hints = sorted(name for name, (taxa, calls) in TARGETS.items() if (row["formal_labels"] | row["collection_labels"]) & (taxa | calls))
            writer.writerow({
                "source_dataset": "FSD50K-v1.0", "source_id": row["source_id"],
                "source_url": f"https://freesound.org/people/{quote(row['author'], safe='')}/sounds/{row['source_id']}/",
                "author": row["author"], "license": row["license_group"], "license_url": row["license_url"],
                "license_group": row["license_group"], "split": row["split"],
                "formal_labels": "|".join(sorted(row["formal_labels"])),
                "collection_labels": "|".join(sorted(row["collection_labels"])),
                "collection_only_labels": "|".join(sorted(row["collection_labels"] - formal_vocab)),
                "matched_target_hints": "|".join(hints), "title": row["title"],
                "description": row["description"], "tags": json.dumps(row["tags"], ensure_ascii=False),
                "audio_available": "false", "manually_verified": "false",
                "candidate_reason": "formal_Animal_and_CC0_or_CC-BY_metadata_only",
            })
    return report


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=project / "data" / "source_metadata")
    parser.add_argument("--report-dir", type=Path, default=project / "reports")
    args = parser.parse_args()
    try:
        report = audit(args.source_dir, args.report_dir)
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Download and audit the author's frozen EmotionalCanines release, without training.

The published labels are human video/audio ratings, not directly measured canine
subjective states. No animal, owner, or source-video identities are invented.
Only the author's train/test assignments are retained; no validation split is made.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import time
import urllib.request
import wave

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "6b73c5fce55fc132e97db6a76899f8594a955f59"
REPO = "https://github.com/tmdang1101/EmotionalCanines"
PAPER = "https://kenzhu2000.github.io/papers/acmmm25-dogemo.pdf"
EXPECTED_COUNT = 1400
EXPECTED_BYTES = 67390428
EXPECTED_LICENSE_SHA = "1d8699dc09ec0c0a179c74e74f9efc60ea8543fc8b66108342fac6c241865487"
EXPECTED_ARCHIVE_SHA = "3137d371a1a53538a1e9e04e7d1ad2ae166694341feec56ee6b22b17bf27833b"
AROUSAL = {"Low", "Medium", "High"}
VALENCE = {"Negative", "Neutral", "Positive"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_release(root):
    commit_record = json.loads((root / "repository_commit.json").read_text(encoding="utf-8"))
    pointers = json.loads((root / "lfs_pointers.json").read_text(encoding="utf-8"))
    if commit_record["sha"] != COMMIT or pointers["repository_commit"] != COMMIT:
        raise ValueError("Unexpected upstream snapshot")
    if sha256((root / "LICENSE").read_bytes()) != EXPECTED_LICENSE_SHA:
        raise ValueError("License file differs from the audited research license")
    archive_bytes = (root / "source_repository.tar.gz").read_bytes()
    if sha256(archive_bytes) != EXPECTED_ARCHIVE_SHA:
        raise ValueError("Frozen source archive hash changed")
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
        archived_pointers = []
        for member in archive.getmembers():
            if not member.isfile():
                continue
            relative = "/".join(member.name.split("/")[1:])
            if member.size > 100_000:
                raise ValueError("Unexpected large source-repository member")
            content = archive.extractfile(member).read()
            if relative.endswith(".wav"):
                fields = dict(line.split(" ", 1) for line in content.decode("utf-8").splitlines())
                archived_pointers.append({"path": relative, **fields})
            elif relative in {"LICENSE", "README.md", ".gitattributes", "husky_train_labels.csv", "husky_test_labels.csv", "shiba_train_labels.csv", "shiba_test_labels.csv"}:
                if content != (root / relative).read_bytes():
                    raise ValueError(f"Local source metadata differs from frozen repository: {relative}")
        if archived_pointers != pointers["pointers"]:
            raise ValueError("Local LFS manifest differs from frozen repository")
    entries = pointers["pointers"]
    if len(entries) != EXPECTED_COUNT or sum(int(p["size"]) for p in entries) != EXPECTED_BYTES:
        raise ValueError("Unexpected count or total LFS size")
    by_path = {}
    for p in entries:
        if not re.fullmatch(r"(husky|shiba)/(train|test)/\1_\2_\d{5}\.wav", p["path"]):
            raise ValueError("Unexpected or unsafe release path")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", p["oid"]) or not 44 <= int(p["size"]) <= 2_000_000:
            raise ValueError("Invalid LFS content identity or size")
        if p["path"] in by_path:
            raise ValueError("Duplicate LFS path")
        by_path[p["path"]] = p
    labels, official_files = [], []
    for breed in ("husky", "shiba"):
        for split, expected in (("train", 600), ("test", 100)):
            source = root / f"{breed}_{split}_labels.csv"
            with source.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != ["audio_id", "arousal", "valence"]:
                    raise ValueError("Unexpected source label columns")
                rows = list(reader)
            if len(rows) != expected or len({r["audio_id"] for r in rows}) != expected:
                raise ValueError("Unexpected official split size or duplicate ID")
            for r in rows:
                if r["arousal"] not in AROUSAL or r["valence"] not in VALENCE:
                    raise ValueError("Unknown source rating")
                relative = f"{breed}/{split}/{r['audio_id']}.wav"
                if relative not in by_path:
                    raise ValueError("Label has no corresponding official audio object")
                labels.append({**r, "breed": breed, "split": split, "relative_path": relative, "lfs": by_path[relative]})
            official_files.append({"path": str(source.resolve()), "sha256": sha256(source.read_bytes()), "rows": len(rows), "fields": reader.fieldnames})
    if {r["relative_path"] for r in labels} != set(by_path):
        raise ValueError("Release contains unlabeled audio")
    return labels, official_files


def fetch_one(root, item, proxy, attempts=3):
    expected = item["lfs"]
    target = root / item["relative_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, size = expected["oid"].split(":", 1)[1], int(expected["size"])
    if target.is_file():
        content = target.read_bytes()
        if len(content) == size and sha256(content) == digest:
            return {"path": item["relative_path"], "downloaded_bytes": 0, "verified_existing": True}
        raise ValueError(f"Existing source file has wrong hash; preserved: {target}")
    url = f"https://media.githubusercontent.com/media/tmdang1101/EmotionalCanines/{COMMIT}/{item['relative_path']}"
    handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {})
    opener = urllib.request.build_opener(handler)
    for attempt in range(attempts):
        try:
            with opener.open(urllib.request.Request(url, headers={"User-Agent": "AnimalVoiceResearchAudit/1.0"}), timeout=40) as response:
                if response.status != 200:
                    raise ValueError(f"Unexpected HTTP status {response.status}")
                content = response.read(size + 1)
            if len(content) != size or sha256(content) != digest:
                raise ValueError("Downloaded LFS content size/hash mismatch")
            temporary = target.with_suffix(".wav.download")
            temporary.write_bytes(content)
            temporary.replace(target)
            return {"path": item["relative_path"], "downloaded_bytes": len(content), "verified_existing": False}
        except Exception:
            if attempt + 1 == attempts:
                raise
            time.sleep(0.5 * 2 ** attempt)


def inspect_audio(path, expected):
    content = path.read_bytes()
    digest = sha256(content)
    if len(content) != int(expected["size"]) or digest != expected["oid"].split(":", 1)[1]:
        raise ValueError(f"Source audio differs from official LFS object: {path}")
    with wave.open(io.BytesIO(content), "rb") as audio:
        frames, rate, channels, width = audio.getnframes(), audio.getframerate(), audio.getnchannels(), audio.getsampwidth()
        if audio.getcomptype() != "NONE" or frames < 1 or not 1000 <= rate <= 384000 or not 1 <= channels <= 8:
            raise ValueError("Unsupported or invalid source PCM audio")
        pcm = audio.readframes(frames)
        if len(pcm) != frames * channels * width:
            raise ValueError("Truncated source PCM data")
    return {"sha256": digest, "bytes": len(content), "frames": frames, "sample_rate": rate, "channels": channels,
            "sample_width_bytes": width, "duration_seconds": frames / rate,
            "decoded_pcm_sha256": sha256(pcm), "decoded_pcm_identity": f"{rate}:{channels}:{width}:{sha256(pcm)}"}


def summarize_groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    duplicates = [values for values in groups.values() if len(values) > 1]
    return [{"audio_ids": [v["audio_id"] for v in values], "splits": sorted({v["split"] for v in values}),
             "across_official_split": len({v["split"] for v in values}) > 1,
             "label_pairs": sorted({v["arousal"] + "/" + v["valence"] for v in values})} for values in duplicates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/emotionalcanines_research")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/emotionalcanines_audit.json")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--proxy")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        raise ValueError("Worker count must be between 1 and 12")
    root = args.root.resolve()
    labels, official_files = read_release(root)
    started = time.monotonic()
    transfer = {"download_requested": args.download, "downloaded_bytes": 0, "verified_existing": 0, "failures": []}
    if args.download:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(fetch_one, root, row, args.proxy): row for row in labels}
            for completed, future in enumerate(as_completed(futures), 1):
                row = futures[future]
                try:
                    item = future.result()
                    transfer["downloaded_bytes"] += item["downloaded_bytes"]
                    transfer["verified_existing"] += int(item["verified_existing"])
                except Exception as exc:
                    transfer["failures"].append({"path": row["relative_path"], "error": f"{type(exc).__name__}: {exc}"})
                if completed % 100 == 0 or completed == len(labels):
                    write_json(root / "download_progress.json", {**transfer, "completed_requests": completed, "total": len(labels), "elapsed_seconds": time.monotonic() - started})
                    print(json.dumps({"completed": completed, "total": len(labels), "bytes": transfer["downloaded_bytes"], "failures": len(transfer["failures"])}), flush=True)
    missing = [row["relative_path"] for row in labels if not (root / row["relative_path"]).is_file()]
    if transfer["failures"] or missing:
        write_json(args.report, {"schema_version": "animal-voice-emotionalcanines-audit-v1", "status": "incomplete", "transfer": transfer, "missing_audio": missing})
        raise RuntimeError(f"Incomplete source download: {len(missing)} missing files; see report")
    rows = []
    for source in labels:
        audio_path = root / source["relative_path"]
        audio_info = inspect_audio(audio_path, source["lfs"])
        rows.append({"source_dataset": "EmotionalCanines", "source_repository": REPO, "source_revision": COMMIT, "source_commit": COMMIT,
                     "audio_id": source["audio_id"], "path": str(audio_path), "local_path": str(audio_path), "member": source["relative_path"],
                     "source_url": f"https://github.com/tmdang1101/EmotionalCanines/blob/{COMMIT}/{source['relative_path']}",
                     "split": source["split"], "official_split": source["split"], "breed": source["breed"],
                     "arousal": source["arousal"], "valence": source["valence"], "dog_id": None, "owner_id": None, "source_video_id": None,
                     "label_origin": "published_human_audio_video_majority_ratings", "manually_verified_by_project": False,
                     "subjective_animal_state_ground_truth_confirmed": False, "intent_label": None,
                     "license": "CC-BY-NC-SA-4.0", "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                     "official_lfs_sha256": source["lfs"]["oid"].split(":", 1)[1],
                     "file_sha256": audio_info["sha256"], "pcm_sha256": audio_info["decoded_pcm_sha256"], **audio_info})
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    with (root / "official_splits.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_id", "breed", "split", "arousal", "valence", "member", "sha256"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
    groups = {}
    for breed in ("husky", "shiba"):
        for split in ("train", "test"):
            part = [r for r in rows if r["breed"] == breed and r["split"] == split]
            groups[f"{breed}/{split}"] = {"count": len(part), "duration_seconds": sum(r["duration_seconds"] for r in part),
                                         "arousal": dict(Counter(r["arousal"] for r in part)), "valence": dict(Counter(r["valence"] for r in part)),
                                         "joint_labels": dict(Counter(r["arousal"] + "/" + r["valence"] for r in part))}
    report = {"schema_version": "animal-voice-emotionalcanines-audit-v1", "status": "complete",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_repository": REPO, "source_paper": PAPER,
              "source_revision": COMMIT, "license": "CC-BY-NC-SA-4.0", "license_sha256": EXPECTED_LICENSE_SHA,
              "count": len(rows), "bytes": sum(r["bytes"] for r in rows), "duration_seconds": sum(r["duration_seconds"] for r in rows),
              "minimum_duration_seconds": min(r["duration_seconds"] for r in rows), "maximum_duration_seconds": max(r["duration_seconds"] for r in rows),
              "sample_rates": dict(Counter(r["sample_rate"] for r in rows)), "channels": dict(Counter(r["channels"] for r in rows)),
              "sample_width_bytes": dict(Counter(r["sample_width_bytes"] for r in rows)), "groups": groups,
              "all_lfs_size_and_sha256_verified": True, "all_pcm_frame_lengths_verified": True, "official_validation_split_exists": False,
              "official_validation_split_scope": "This false value applies only to this GitHub paper release. The same author's HF release has train/validation/test; see emotionalcanines_official_split_audit.json for its verified mapping and clean manifest.",
              "official_label_files": official_files, "manifest": {"path": str(manifest), "sha256": sha256(manifest.read_bytes())},
              "exact_file_duplicate_groups": summarize_groups(rows, "sha256"), "exact_pcm_duplicate_groups": summarize_groups(rows, "decoded_pcm_identity"),
              "grouping_fields": {"dog_id": "not_published", "owner_id": "not_published", "source_video_id": "not_published", "breed": "published_directory"},
              "official_split_claim": "Paper reports disjoint dogs between train and test; animal identifiers are absent from released CSVs, so this audit cannot independently verify that claim.",
              "label_interpretation": "Arousal and valence are human ratings of video/audio behavior cues. They are neither directly measured subjective animal states nor intent labels.",
              "source_annotation_evidence": {"annotators_per_sample_reported": 3, "aggregation_reported": "majority agreement on both dimensions", "preliminary_100_sample_fleiss_kappa_reported": {"arousal": 0.30, "valence": 0.42}},
              "limitations": ["Do not feed filenames, numerical audio IDs, directory names, breed, or split metadata as audio-model predictors.",
                              "Test IDs are ordered by rating combinations; shuffled metadata-only validation would leak labels if IDs were predictors.",
                              "No project animal-identity-isolated internal validation can be certified without the unpublished dog/source mapping.",
                              "Exact file/PCM duplicate checks do not rule out near duplicates, related video segments, shared dogs, owners, or recording backgrounds.",
                              "Annotation agreement and labels represent human judgments; no automatic pseudo labels were created here.",
                              "No model training, test threshold fitting, or GPU use is performed by this audit."],
              "transfer": transfer, "elapsed_seconds": round(time.monotonic() - started, 3)}
    write_json(args.report, report)
    print(json.dumps({"status": "complete", "count": len(rows), "bytes": report["bytes"], "duration_seconds": report["duration_seconds"],
                      "file_duplicates": len(report["exact_file_duplicate_groups"]), "pcm_duplicates": len(report["exact_pcm_duplicate_groups"]), "report": str(args.report)}), flush=True)


if __name__ == "__main__":
    main()

"""Read-only CatMeows archive audit and leakage-aware split proposals.

Archive contents are never extracted, imported, or executed. Contexts describe
experimental conditions; this tool never maps them to emotion/intent truth.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import urllib.request
import wave
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://zenodo.org/records/4008297"
DOWNLOAD_URL = SOURCE_URL + "/files/dataset.zip?download=1"
OFFICIAL_MD5 = "b5fa911bcd6514e39dfef6876f747df4"
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
CONTEXTS = {"B": "brushing_by_owner_at_home", "F": "waiting_for_food", "I": "isolation_in_unfamiliar_environment"}
BREEDS = {"MC": "Maine Coon", "EU": "European Shorthair"}
SEX = {"FI": "female_intact", "FN": "female_neutered", "MI": "male_intact", "MN": "male_neutered"}
NAME = re.compile(r"(?P<context>[BFI])_(?P<cat>[A-Z0-9]{5})_(?P<breed>MC|EU)_(?P<sex>FI|FN|MI|MN)_(?P<owner>[A-Z0-9]{5})_(?P<session>[0-9])(?P<counter>0[1-9]|[1-9][0-9])\.wav\Z")


def digest(data, algorithm="sha256"):
    return hashlib.new(algorithm, data).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_filename(member):
    match = NAME.fullmatch(PurePosixPath(member).name)
    if not match:
        raise ValueError("Filename does not match the published convention: " + member)
    fields = match.groupdict()
    return {"context_code": fields["context"], "context": CONTEXTS[fields["context"]], "cat_id": fields["cat"],
            "breed_code": fields["breed"], "breed": BREEDS[fields["breed"]], "sex_code": fields["sex"], "sex": SEX[fields["sex"]],
            "owner_id": fields["owner"], "recording_session": int(fields["session"]), "vocalization_counter": int(fields["counter"]),
            "session_index_within_published_range": fields["session"] in ("1", "2", "3"),
            "recording_group": "|".join((fields["cat"], fields["owner"], fields["context"], fields["session"]))}


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def join(self, left, right):
        first, second = self.find(left), self.find(right)
        if first != second:
            self.parent[max(first, second)] = min(first, second)


def owner_components(rows):
    connected = Components()
    for row in rows:
        connected.join("cat:" + row["cat_id"], "owner:" + row["owner_id"])
        connected.join("cat:" + row["cat_id"], "pcm:" + row["pcm_signature"])
    members = defaultdict(list)
    for row in rows:
        members[connected.find("cat:" + row["cat_id"])].append(row["filename"])
    names = {root: "owner_cat_pcm_" + digest("\n".join(sorted(files)).encode())[:12] for root, files in members.items()}
    return {row["filename"]: names[connected.find("cat:" + row["cat_id"])] for row in rows}


def propose_folds(rows, group_for_file, folds=5, seed=20261016):
    grouped = defaultdict(list)
    for row in rows:
        grouped[group_for_file[row["filename"]]].append(row)
    if len(grouped) < folds:
        raise ValueError("Too few independent groups for requested folds")
    totals = Counter(row["context_code"] for row in rows)
    target_count = len(rows) / folds
    count = [0] * folds
    contexts = [Counter() for _ in range(folds)]
    assignments = {}
    rank = lambda key: digest(f"{seed}:{key}".encode())
    ordered = sorted(grouped, key=lambda key: (-len(grouped[key]), rank(key)))
    for key in ordered:
        size = len(grouped[key])
        group_contexts = Counter(row["context_code"] for row in grouped[key])
        def cost(fold):
            counts = [*count]
            counts[fold] += size
            score = sum(((value - target_count) / max(1, target_count)) ** 2 for value in counts)
            for context, total in totals.items():
                target = total / folds
                score += sum(((contexts[index][context] + (group_contexts[context] if index == fold else 0) - target) / max(1, target)) ** 2 for index in range(folds))
            return score, count[fold], fold
        chosen = min(range(folds), key=cost)
        assignments[key] = chosen
        count[chosen] += size
        contexts[chosen].update(group_contexts)
    return {row["filename"]: assignments[group_for_file[row["filename"]]] for row in rows}


def summarize_folds(rows, assignment):
    folds = sorted(set(assignment.values()))
    result = []
    for fold in folds:
        group = [row for row in rows if assignment[row["filename"]] == fold]
        result.append({"fold": fold, "clips": len(group), "cats": len({row["cat_id"] for row in group}),
                       "owners": len({row["owner_id"] for row in group}), "contexts": dict(Counter(row["context_code"] for row in group)),
                       "breeds": dict(Counter(row["breed_code"] for row in group)), "duration_seconds": sum(row["duration_seconds"] for row in group)})
    leakage = {}
    for field in ("cat_id", "owner_id", "recording_group", "file_sha256", "pcm_signature"):
        values = defaultdict(set)
        for row in rows:
            values[row[field]].add(assignment[row["filename"]])
        crossing = {key: sorted(value) for key, value in values.items() if len(value) > 1}
        leakage[field] = {"cross_fold_count": len(crossing), "cross_fold_values": crossing}
    return {"folds": result, "leakage": leakage, "largest_fold_fraction": max(row["clips"] for row in result) / len(rows),
            "all_contexts_present_in_every_fold": all(set(row["contexts"]) == set(CONTEXTS) for row in result)}


def download(path, proxy_url=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy_url, "http": proxy_url})) if proxy_url else urllib.request.build_opener()
    errors = []
    for attempt in range(2):
        try:
            with opener.open(urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "animal-voice-lab-catmeows-audit/1.0"}), timeout=20) as response:
                if int(response.headers.get("Content-Length", "0")) > MAX_ARCHIVE_BYTES:
                    raise ValueError("Archive exceeds byte budget")
                data = response.read(MAX_ARCHIVE_BYTES + 1)
            if len(data) > MAX_ARCHIVE_BYTES or digest(data, "md5") != OFFICIAL_MD5:
                raise ValueError("Archive byte budget or official MD5 mismatch")
            temporary = path.with_suffix(".zip.part")
            temporary.write_bytes(data)
            temporary.replace(path)
            return errors
        except Exception as error:
            errors.append({"attempt": attempt + 1, "error": type(error).__name__ + ": " + str(error)})
    raise RuntimeError(json.dumps(errors))


def audit(path, output_dir):
    data = path.read_bytes()
    if len(data) > MAX_ARCHIVE_BYTES or digest(data, "md5") != OFFICIAL_MD5:
        raise ValueError("Archive differs from published MD5 or byte limit")
    rows, invalid = [], []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        if len(members) > 2000 or sum(row.file_size for row in members) > 128 * 1024 * 1024 or any(row.file_size > 8 * 1024 * 1024 or row.flag_bits & 1 for row in members):
            raise ValueError("Unexpected archive expansion or encrypted member")
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC check failed")
        for entry in members:
            if entry.is_dir():
                continue
            name = PurePosixPath(entry.filename)
            if name.is_absolute() or ".." in name.parts or name.suffix.lower() != ".wav":
                raise ValueError("Unexpected archive member: " + entry.filename)
            try:
                parsed = parse_filename(entry.filename)
            except ValueError as error:
                invalid.append({"member": entry.filename, "reason": str(error)})
                continue
            raw = archive.read(entry)
            with wave.open(io.BytesIO(raw), "rb") as handle:
                rate, channels, width, frames = handle.getframerate(), handle.getnchannels(), handle.getsampwidth(), handle.getnframes()
                pcm = handle.readframes(frames)
                if handle.getcomptype() != "NONE" or not frames or len(pcm) != frames * channels * width:
                    raise ValueError("Invalid PCM WAV: " + entry.filename)
            pcm_sha = digest(pcm)
            rows.append({"source_dataset": "CatMeows-v1.0.2", "source_record_url": SOURCE_URL, "archive_file": "dataset.zip", "archive_sha256": digest(data),
                         "archive_member": entry.filename, "filename": name.name, "file_sha256": digest(raw), "pcm_sha256": pcm_sha,
                         "pcm_signature": f"{rate}|{channels}|{width}|{pcm_sha}", "zip_crc32": f"{entry.CRC:08x}", "zip_crc32_verified": True,
                         **parsed, "sample_rate": rate, "channels": channels, "sample_width_bytes": width, "frames": frames, "duration_seconds": frames / rate,
                         "source_context_annotation": True, "emotion_label": None, "intent_label": None, "manually_verified": False,
                         "use_scope": "scientific_research_and_noncommercial_only", "acknowledgement_and_publication_citation_required": True,
                         "split_status": "proposal_only_no_training"})
    rows.sort(key=lambda row: row["filename"])
    if len({row["filename"] for row in rows}) != len(rows):
        raise ValueError("Duplicate filenames")
    if invalid:
        raise ValueError("Published filename convention mismatch: " + json.dumps(invalid))
    cats = defaultdict(list)
    owners = defaultdict(list)
    duplicates = defaultdict(list)
    for row in rows:
        cats[row["cat_id"]].append(row)
        owners[row["owner_id"]].append(row)
        duplicates[row["pcm_signature"]].append(row["filename"])
    cat_owner_anomalies = [{"cat_id": cat, "owner_ids": sorted({row["owner_id"] for row in values}),
                            "counts_by_owner": dict(Counter(row["owner_id"] for row in values)),
                            "filenames_by_owner": {owner: [row["filename"] for row in values if row["owner_id"] == owner] for owner in sorted({row["owner_id"] for row in values})},
                            "interpretation": "inconsistent owner ID in filenames; preserve source values, do not silently correct"}
                           for cat, values in cats.items() if len({row["owner_id"] for row in values}) > 1]
    session_findings = [{"filename": row["filename"], "recording_session": row["recording_session"], "published_range": [1, 2, 3],
                         "interpretation": "session index outside published range; original index preserved"}
                        for row in rows if not row["session_index_within_published_range"]]
    components = owner_components(rows)
    cat_folds = propose_folds(rows, {row["filename"]: row["cat_id"] for row in rows})
    owner_folds = propose_folds(rows, components)
    component_table = []
    for component in sorted(set(components.values())):
        values = [row for row in rows if components[row["filename"]] == component]
        component_table.append({"component": component, "clips": len(values), "cats": sorted({row["cat_id"] for row in values}),
                                "owners": sorted({row["owner_id"] for row in values}), "contexts": dict(Counter(row["context_code"] for row in values)),
                                "breeds": dict(Counter(row["breed_code"] for row in values))})
    cat_summary, owner_summary = summarize_folds(rows, cat_folds), summarize_folds(rows, owner_folds)
    if any(item["cross_fold_count"] for item in owner_summary["leakage"].values()):
        raise ValueError("Owner-component proposal unexpectedly leaks identifiers/PCM")
    for row in rows:
        row.update(suggested_cat_only_fold=cat_folds[row["filename"]], suggested_owner_component_fold=owner_folds[row["filename"]],
                   owner_component=components[row["filename"]])
    manifest = output_dir / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    fields = ["filename", "cat_id", "owner_id", "context_code", "breed_code", "sex_code", "recording_session", "vocalization_counter", "recording_group", "owner_component", "suggested_cat_only_fold", "suggested_owner_component_fold", "sample_rate", "channels", "sample_width_bytes", "duration_seconds", "file_sha256", "pcm_sha256", "split_status"]
    with (output_dir / "split_proposals.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return {"schema_version": "animal-voice-catmeows-audit-v1", "status": "complete_with_source_findings" if cat_owner_anomalies or session_findings else "complete",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_record_url": SOURCE_URL, "download_url": DOWNLOAD_URL,
            "archive": {"path": str(path), "bytes": len(data), "official_md5": OFFICIAL_MD5, "md5_verified": True, "sha256": digest(data), "all_zip_crc_verified": True},
            "source_claims": {"clips": 440, "cats": 21, "breeds": 2},
            "observed": {"clips": len(rows), "cats": len(cats), "owner_ids": len(owners), "breeds": dict(Counter(row["breed_code"] for row in rows)),
                         "contexts": dict(Counter(row["context_code"] for row in rows)), "sex_codes": dict(Counter(row["sex_code"] for row in rows)),
                         "session_numbers": dict(Counter(row["recording_session"] for row in rows)), "recording_groups": len({row["recording_group"] for row in rows}),
                         "sample_rates": dict(Counter(row["sample_rate"] for row in rows)), "channels": dict(Counter(row["channels"] for row in rows)),
                         "sample_width_bytes": dict(Counter(row["sample_width_bytes"] for row in rows)), "total_duration_seconds": sum(row["duration_seconds"] for row in rows),
                         "minimum_duration_seconds": min(row["duration_seconds"] for row in rows), "maximum_duration_seconds": max(row["duration_seconds"] for row in rows)},
            "published_counts_match": len(rows) == 440 and len(cats) == 21 and len({row["breed_code"] for row in rows}) == 2,
            "context_definitions": CONTEXTS, "filename_convention": "C_NNNNN_BB_SS_OOOOO_RXX.wav",
            "session_interpretation": "R is only a per-filename session index; grouping uses cat+owner+context+R, not globally shared session numbers",
            "source_owner_id_findings": cat_owner_anomalies, "source_session_index_findings": session_findings,
            "exact_pcm_duplicate_groups": [files for files in duplicates.values() if len(files) > 1],
            "owners": [{"owner_id": owner, "clips": len(values), "cats": sorted({row["cat_id"] for row in values}), "breeds": dict(Counter(row["breed_code"] for row in values))} for owner, values in sorted(owners.items())],
            "owner_cat_pcm_components": component_table, "split_proposals": {"method": "deterministic largest-group-first greedy balance of clip count and B/F/I counts; seed 20261016", "fold_count": 5,
                       "cat_only": {"recommended_for_owner_generalization": False, **cat_summary},
                       "owner_cat_pcm_components": {"identifier_and_exact_pcm_isolation_verified": True, **owner_summary},
                       "use": "Proposals only. For a future CV run, hold out one complete owner component/fold and choose validation only from remaining groups. Never random-split clips.",
                       "caveat": "Large shared-owner components may make balanced folds impossible and confound owner with breed; do not report a single held-out fold as broad breed-independent performance."},
            "manifest_path": str(manifest), "manifest_sha256": digest(manifest.read_bytes()),
            "terms": {"source_url": SOURCE_URL, "use_scope": "scientific research and non-commercial purposes", "acknowledgement_required": True, "publication_citation_required": True,
                      "source_does_not_establish": "commercial permission or a generic Creative Commons license", "included_extras_zip": False},
            "recommended_citations": ["Ludovico et al., CatMeows: A Publicly-Available Dataset of Cat Vocalizations, MMM 2021, LNCS 12573, pp.230-243.",
                                      "Ntalampiras et al., Automatic Classification of Cat Vocalizations Emitted in Different Contexts, Animals 9(8), 543, 2019."],
            "training_performed": False, "audio_listened_or_manually_relabelled": False, "emotion_or_intent_ground_truth_claimed": False,
            "limitations": ["B/F/I are elicitation/recording contexts, not verified emotional states or communicative intent.",
                            "Filename metadata, identity and context have not been independently validated with the authors.",
                            "Owner ID inconsistencies are preserved and conservatively connected through cat identity.",
                            "Exact PCM checks do not detect near duplicates or recording-session acoustic similarity.",
                            "The 8 kHz original audio has a 4 kHz Nyquist limit; resampling to a higher rate cannot restore missing high-frequency information.",
                            "No extraction, execution, training, fine-tuning or model evaluation occurred in this audit."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/catmeows_research")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/catmeows_audit.json")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--proxy-url")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    path = args.data_dir / "dataset.zip"
    if not path.exists():
        try:
            if not args.download:
                raise FileNotFoundError("Archive not present; use --download for the official public file")
            download(path, args.proxy_url)
        except Exception as error:
            result = {"schema_version": "animal-voice-catmeows-audit-v1", "status": "download_unavailable", "source_record_url": SOURCE_URL,
                      "error": type(error).__name__ + ": " + str(error), "training_performed": False, "current_application_blocked": False}
            write_json(args.report, result)
            print(json.dumps(result))
            return
    report = audit(path, args.data_dir)
    write_json(args.report, report)
    print(json.dumps({"status": report["status"], "observed": report["observed"], "owner_id_findings": report["source_owner_id_findings"],
                      "owner_component_count": len(report["owner_cat_pcm_components"]), "owner_fold_summary": report["split_proposals"]["owner_cat_pcm_components"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Prepare weak CEB soundscapes while preserving the released single-bird model.

All metadata rows contribute to overlap screening, including out-of-scope birds.
Multiple observed birds are retained in a separate multilabel manifest. Missing
or conflicting type labels remain unsupervised. Project directories define
conservative source groups; the existing XC split remains fixed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from birdcall.data import load_records, pcm_sha256, sha256_file, utc_now, write_jsonl
from birdcall.labels import normalize_types
from download_ceb_soundscape import FILES, md5

URL = "https://zenodo.org/records/21821133"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


def safe_relative(value):
    raw = str(value)
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or "\\" in raw or ":" in raw or raw != path.as_posix():
        raise ValueError(f"Unsafe soundscape path {value!r}")
    # The checksum-pinned CSV uses TR001/000001.flac. The record description
    # also documents train_soundscape_project_001/audio_000001.flac.
    actual = re.fullmatch(r"TR\d{3,}/\d{6,}\.flac", raw)
    documented = re.fullmatch(r"train_soundscape_project_\d{3,}/audio_\d{6,}\.flac", raw)
    if not (actual or documented):
        raise ValueError(f"Unexpected soundscape source path {value!r}")
    return path


def project_identity(project):
    match = re.fullmatch(r"(?:TR|train_soundscape_project_)(\d{3,})", str(project))
    if not match:
        raise ValueError(f"Unexpected soundscape project {project!r}")
    return f"TR{int(match.group(1)):03d}"


def source_identity(value):
    path = safe_relative(value)
    number = int(path.stem.removeprefix("audio_"))
    return f"{project_identity(path.parts[0])}/{number:06d}.flac"


def interval(row):
    try:
        start, end = float(row["start_time"]), float(row["end_time"])
    except (KeyError, ValueError, TypeError):
        return None
    if not all(map(math.isfinite, (start, end))) or end <= start or end <= 0:
        return None
    if row.get("label_status") in {"zero_area_box", "invalid_time_removed"}:
        return None
    # Fixed centered weak windows can extend slightly beyond the recording.
    return max(0.0, start), end


def species_labels(row):
    return sorted({s.strip() for s in row.get("scientific_name", "").split("|") if s.strip()})


def explicit_type(row):
    if len(species_labels(row)) != 1:
        return None
    value = row.get("ebird#voc_type", "")
    if "|" in value or "#" not in value:
        return None
    raw = value.partition("#")[2].strip()
    if raw in {"", "something", "(missing)"}:
        return None
    known, unknown = normalize_types(raw)
    return known[0] if len(known) == 1 and not unknown else None


def window_labels(row, siblings):
    bounds = interval(row)
    if bounds is None:
        raise ValueError("Target row has invalid bounds")
    overlapping = [r for r in siblings if interval(r) is not None
                   and min(bounds[1], interval(r)[1]) > max(bounds[0], interval(r)[0])]
    observed = sorted({s for other in overlapping for s in species_labels(other)})
    kinds = {explicit_type(other) for other in overlapping}
    # An unnamed overlapping event also makes single-bird supervision ambiguous.
    unnamed = any(not species_labels(other) for other in overlapping)
    single = len(observed) == 1 and not unnamed
    kind = next(iter(kinds)) if single and len(kinds) == 1 and None not in kinds else None
    return observed, ([kind] if kind else []), single, len(overlapping)


def project_split(project, seed=20261207):
    # Group identity and seed alone determine the split, independently of scores.
    project = project_identity(project)
    value = int(hashlib.sha256(f"{seed}:{project}".encode()).hexdigest()[:16], 16) / 2**64
    return "train" if value < .70 else "validation" if value < .85 else "test"


def select_candidates(rows, supported, per_species_type=40, seed=20261207):
    groups = defaultdict(list)
    for i, row in enumerate(rows, 2):
        if row.get("dataset_name") != "train_soundscape":
            raise ValueError("Only train_soundscape metadata is accepted")
        row = dict(row, _csv_row=i)
        safe_relative(row["filepath"])
        groups[source_identity(row["filepath"])].append(row)
    eligible, multilabel, reasons = [], [], Counter()
    for path, siblings in sorted(groups.items()):
        project = project_identity(safe_relative(path).parts[0])
        for row in siblings:
            bounds = interval(row)
            if bounds is None:
                reasons["invalid_interval"] += 1
                continue
            labels, types, single, count = window_labels(row, siblings)
            record = {"id": f"CEB-SC-ann{row['_csv_row']}", "source_relative_path": row["filepath"],
                      "source_group": project, "parent_id": "CEB-SC:" + path,
                      "species_labels": labels, "annotated_types": types, "types": [], "types_complete": False,
                      "start_seconds": bounds[0], "end_seconds": bounds[1],
                      "overlapping_annotation_count": count, "source_metadata": row,
                      "annotation_quality": "weak", "split": project_split(project, seed)}
            if not single:
                multilabel.append(record)
                reasons["multiple_species_or_unnamed_overlap"] += 1
            elif labels[0] not in supported:
                reasons["species_outside_release"] += 1
            elif row.get("license") != "CC-BY 4.0":
                reasons["unexpected_license"] += 1
            else:
                record["species"] = labels[0]
                eligible.append(record)
    # Round-robin projects within each species/type cell to spread source coverage.
    cells = defaultdict(lambda: defaultdict(list))
    for row in eligible:
        cells[(row["species"], row["annotated_types"][0] if row["annotated_types"] else "missing_or_mixed")][row["source_group"]].append(row)
    selected = []
    for cell, projects in sorted(cells.items()):
        queues = []
        for project, values in sorted(projects.items()):
            queues.append(sorted(values, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest()))
        count = 0
        while any(queues) and count < per_species_type:
            for queue in queues:
                if queue and count < per_species_type:
                    selected.append(queue.pop(0)); count += 1
    return selected, multilabel, {"metadata_rows": len(rows), "parent_recordings": len(groups),
        "eligible_single_species_windows": len(eligible), "selected_windows": len(selected),
        "selected_parent_recordings": len({source_identity(r["source_relative_path"]) for r in selected}),
        "multilabel_or_unnamed_windows": len(multilabel), "excluded": dict(reasons),
        "selected_species": dict(Counter(r["species"] for r in selected)),
        "selected_annotated_types": dict(Counter(r["annotated_types"][0] if r["annotated_types"] else "missing_or_mixed" for r in selected)),
        "selected_splits": dict(Counter(r["split"] for r in selected)),
        "source_projects": {p: project_split(p, seed) for p in sorted({r["source_group"] for r in selected})}}


def extract_selected(archive, destination, wanted):
    archive = Path(archive)
    if not archive.is_file():
        raise FileNotFoundError(f"Audio archive is not ready: {archive}. Finish the download, then pass its full path with --archive.")
    if md5(archive) != FILES["train_soundscape.tar.gz"]:
        raise ValueError("Audio archive checksum differs from the official CEB v1.1 archive")
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    found, extracted_bytes = set(), 0
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            name = member.name.removeprefix("./")
            if name not in wanted:
                continue
            relative = safe_relative(name)
            target = root / str(relative)
            if not member.isfile() or not target.resolve().is_relative_to(root):
                raise ValueError("Unsafe archive member")
            free = shutil.disk_usage(root).free
            if free < member.size + 256 * 1024**2:
                raise OSError(f"Insufficient extraction space at {root}: free={free} bytes, next_member={member.size} bytes plus 256 MiB reserve")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".flac.part")
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError("Archive member is unreadable")
            with source, temporary.open("wb") as output:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(block)
            if temporary.stat().st_size != member.size:
                raise OSError("Truncated source audio")
            temporary.replace(target)
            found.add(name)
            extracted_bytes += member.size
            if found == set(wanted):
                break
    if found != set(wanted):
        raise ValueError(f"Archive lacks {len(set(wanted) - found)} selected files")
    return {"archive_path": str(archive.resolve()), "archive_md5": FILES["train_soundscape.tar.gz"],
            "archive_bytes": archive.stat().st_size, "extracted_files": len(found),
            "extracted_bytes": extracted_bytes}


def materialize(selected, audio_root, output, frozen_records, *, archive_verified):
    import numpy as np
    import soundfile as sf
    if not archive_verified:
        raise ValueError("A checksum-verified archive is required for training export")
    output, audio_root = Path(output), Path(audio_root)
    crops = output / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    frozen_sha, frozen_pcm = set(), set()
    for row in frozen_records:
        frozen_sha.update(row[k] for k in ("sha256", "parent_sha256") if row.get(k))
        frozen_pcm.update(row[k] for k in ("pcm_sha256", "parent_pcm_sha256") if row.get(k))
    by_parent = defaultdict(list)
    for row in selected:
        by_parent[row["source_relative_path"]].append(row)
    records, rejected, seen = [], Counter(), {}
    # Evaluate all audio identities before allowing any cross-split reuse.
    for relative, windows in sorted(by_parent.items()):
        parent = audio_root / str(safe_relative(relative))
        data, rate = sf.read(parent, always_2d=True, dtype="float32")
        parent_sha, parent_pcm = sha256_file(parent), pcm_sha256(parent)
        if parent_sha in frozen_sha or parent_pcm in frozen_pcm:
            rejected["frozen_data_parent_overlap"] += len(windows)
            continue
        if not data.size or not np.isfinite(data).all() or rate < 1000:
            rejected["invalid_audio"] += len(windows)
            continue
        for row in windows:
            start, end = row["start_seconds"], row["end_seconds"]
            if end > len(data) / rate + 2.5 + 1 / rate:
                rejected["interval_exceeds_documented_rounding"] += 1
                continue
            first, last = max(0, round(start * rate)), min(len(data), round(end * rate))
            clip = data[first:last]
            if len(clip) < .15 * rate or not np.any(clip):
                rejected["short_or_silent"] += 1
                continue
            target = crops / (row["id"] + ".flac")
            sf.write(target, clip, rate, subtype="PCM_16")
            sha, pcm = sha256_file(target), pcm_sha256(target)
            if sha in frozen_sha or pcm in frozen_pcm:
                rejected["frozen_data_crop_overlap"] += 1
                target.unlink(); continue
            record = dict(row, audio_path=str(target.resolve()), sha256=sha, pcm_sha256=pcm,
                          parent_audio_path=str(parent.resolve()), parent_sha256=parent_sha,
                          parent_pcm_sha256=parent_pcm, start_seconds=first / rate, end_seconds=last / rate,
                          duration_seconds=(last - first) / rate, sample_rate=rate, recorder="",
                          negative_types=[], source="CEB v1.1 train_soundscape", dataset_url=URL,
                          url=URL, license=LICENSE, annotation_license=LICENSE,
                          attribution="CEB dataset authors, Zenodo record 21821133",
                          archive_integrity_verified=True, retrieved_at=utc_now())
            records.append(record)
    # Same PCM or parent across project aliases joins groups. Drop entire affected
    # components if the fixed assignments conflict, preserving the held-out split.
    from birdcall.splitting import leakage_groups
    groups = leakage_groups(records)
    assignments = defaultdict(set)
    for row, group in zip(records, groups):
        assignments[group].add(row["split"])
    keep = []
    for row, group in zip(records, groups):
        if len(assignments[group]) > 1:
            rejected["cross_split_identity_component"] += 1
        elif row["pcm_sha256"] in seen:
            previous = seen[row["pcm_sha256"]]
            if (previous["species"], previous["types"]) != (row["species"], row["types"]):
                raise ValueError("Identical decoded crops have conflicting labels")
            rejected["duplicate_crop"] += 1
        else:
            seen[row["pcm_sha256"]] = row
            keep.append(row)
    return keep, dict(rejected)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/ceb/train_soundscape.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--per-species-type", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261207)
    return parser


def main(argv=None):
    args = argument_parser().parse_args(argv)
    if args.per_species_type < 1:
        raise ValueError("per-species-type must be positive")
    if args.output.exists():
        raise FileExistsError("Use a new output directory to preserve prepared evidence")
    if args.archive and not args.archive.is_file():
        raise FileNotFoundError(f"Audio archive is not ready: {args.archive}. Finish the download, then pass its full path with --archive.")
    if md5(args.metadata) != FILES["train_soundscape.csv"]:
        raise ValueError("Metadata checksum differs from the official CEB v1.1 file")
    report = json.loads((ROOT / "runs/ceb_full_birdnet_v2/report.json").read_text(encoding="utf-8"))
    supported = {s for s, info in report["training_support"]["species"].items() if info["supported"]}
    with args.metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected, multilabel, survey = select_candidates(rows, supported, args.per_species_type, args.seed)
    extraction = None
    if args.archive:
        # Archive existence and the complete checksum are checked before
        # extract_selected creates any output. Hash the full archive once.
        audio_root = args.output / "audio"
        extraction = extract_selected(args.archive, audio_root, {r["source_relative_path"] for r in selected})
    else:
        args.output.mkdir(parents=True)
    write_jsonl(args.output / "selection.jsonl", selected)
    write_jsonl(args.output / "multilabel_metadata.jsonl", multilabel)
    survey.update(source=URL, metadata_md5=md5(args.metadata), seed=args.seed,
                  label_policy="All weak soundscapes supervise species only; parsed types retained for review; overlapping species retained separately",
                  project_split_policy="SHA256 seed+canonical TR project; 70/15/15 percent hash intervals",
                  source_path_policy="Preserve CSV paths for extraction; TR and documented project aliases share identities",
                  validation_scope="Project-disjoint within published training soundscapes; recorder/site identities unavailable",
                  release_unchanged=True, gpu_required=False, audio_status="pending")
    if args.archive:
        frozen = load_records(ROOT / "data/ceb_manifest.jsonl")
        external_manifest = ROOT / "runs/ceb_external_v1/external_manifest.jsonl"
        protected = frozen + (load_records(external_manifest) if external_manifest.exists() else [])
        records, rejected = materialize(selected, audio_root, args.output, protected, archive_verified=True)
        write_jsonl(args.output / "soundscape_manifest.jsonl", records)
        for split in ("train", "validation", "test"):
            write_jsonl(args.output / f"soundscape_{split}.jsonl", [r for r in records if r["split"] == split])
        old_split = json.loads((ROOT / "data/ceb/split_full_v1.json").read_text(encoding="utf-8"))["assignment"]
        # Keep the original train/validation roles. The test role contains only
        # newly reserved soundscape projects; historical test files stay outside.
        combined = [dict(r, split=old_split[r["id"]]) for r in frozen if old_split[r["id"]] != "test"] + records
        write_jsonl(args.output / "combined_manifest.jsonl", combined)
        from birdcall.training import load_manifest, manifest_identity
        from birdcall.splitting import audit_split
        actual, identity_audit = load_manifest(args.output / "combined_manifest.jsonl", project_root=ROOT)
        assignment = {r["id"]: r.get("split", "train") for r in actual}
        audit = audit_split(actual, assignment)
        if audit["leakage_detected"]:
            raise ValueError("Combined source split failed its leakage audit")
        split = {"dataset_identity": manifest_identity(actual), "assignment": assignment, "audit": audit}
        (args.output / "combined_split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
        survey.update(audio_status="prepared", materialized_windows=len(records), rejected_audio=rejected,
                      extraction=extraction,
                      combined_identity_audit=identity_audit, split_audit=audit)
    (args.output / "preparation.json").write_text(json.dumps(survey, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(survey, ensure_ascii=False, indent=2))


def file_status(path):
    """Inspect failure evidence without allowing diagnostic I/O to fail again."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return {"state": "missing", "bytes": 0}
    except OSError as exc:
        return {"state": "unavailable", "bytes": None, "error": str(exc)}
    if not stat.S_ISREG(info.st_mode):
        return {"state": "other", "bytes": None}
    return {"state": "file", "bytes": info.st_size}


def cli(argv=None):
    """Keep direct main() errors for callers; render expected CLI failures as JSON."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        main(arguments)
    except (OSError, ValueError) as exc:
        args = argument_parser().parse_args(arguments)
        report = {"status": "preparation_pending", "error": str(exc),
                  "output_directory": str(args.output), "gpu_training_started": False}
        if args.archive:
            part = args.archive.with_name(args.archive.name + ".part")
            archive_state, partial_state = file_status(args.archive), file_status(part)
            report.update(archive=str(args.archive), partial_file=str(part),
                          archive_state=archive_state["state"], partial_state=partial_state["state"],
                          downloaded_bytes=partial_state["bytes"], archive_bytes=archive_state["bytes"])
            if isinstance(exc, FileNotFoundError) and archive_state["state"] == "missing":
                report["status"] = "download_pending"
                report["next_step"] = "Resume the download; preparation starts automatically after the archive checksum passes."
                command = [sys.executable, str(ROOT / "tools/download_ceb_soundscape.py"),
                           "--audio", "--output", str(args.metadata.parent),
                           "--audio-output", str(args.archive.parent), "--prepare-output", str(args.output)]
                report["resume_command"] = subprocess.list2cmdline(command)
            else:
                report["next_step"] = "Resolve the reported preparation issue, then run preparation with a new output directory when required."
            for kind, state in (("archive", archive_state), ("partial", partial_state)):
                if "error" in state:
                    report[kind + "_inspection_error"] = state["error"]
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())

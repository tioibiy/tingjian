"""Prepare real cat contexts / human-rated dog affect, never synthetic labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from conditions import caption, condition_id

ROOT = Path(__file__).resolve().parents[1]
STUDIO = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, write_json


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing data is preserved")
    cat_config = json.loads((ROOT / "configs/context_training_v1.json").read_text(encoding="utf-8"))
    dog_config = json.loads((ROOT / "configs/dog_emotion_training_v1.json").read_text(encoding="utf-8"))
    cat_manifest = ROOT / "data/catmeows_research/manifest.jsonl"
    dog_manifest = ROOT / "data/emotionalcanines_research/clean_manifest.jsonl"
    cat_archive = ROOT / "data/catmeows_research/dataset.zip"
    assert file_hash(cat_manifest) == cat_config["manifest_expected_sha256"]
    assert file_hash(cat_archive) == cat_config["archive_expected_sha256"]
    assert file_hash(dog_manifest) == dog_config["clean_manifest_sha256"]
    excluded = {r["filename"] for r in cat_config["exclusions"]}
    cats = [json.loads(s) for s in cat_manifest.read_text(encoding="utf-8").splitlines() if s.strip()]
    dogs = [json.loads(s) for s in dog_manifest.read_text(encoding="utf-8").splitlines() if s.strip()]
    output.mkdir(parents=True)
    (output / "audio").mkdir()
    prepared, skipped = [], []
    group_splits, pcm_splits = {}, {}

    def add(row, raw, identity, split, condition, group, license_name, source):
        wave, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        if not np.isfinite(wave).all() or rate < 8000 or not len(wave):
            raise ValueError("Invalid source audio: " + identity)
        mono = wave.mean(axis=1)
        if len(wave) / rate < .2:
            skipped.append({"audio_id": identity, "split": split, "reason": "under_0.2_seconds"})
            return
        pcm = hashlib.sha256(str(rate).encode() + b"\0" + mono.astype("<f4").tobytes()).hexdigest()
        if pcm in pcm_splits and pcm_splits[pcm] != split:
            raise ValueError("Cross-split PCM overlap: " + identity)
        pcm_splits[pcm] = split
        if group:
            if group in group_splits and group_splits[group] != split:
                raise ValueError("Cross-split known identity overlap")
            group_splits[group] = split
        width = min(len(mono), 5 * rate)
        # Fixed center crop, not selected using a classifier or outcome.
        start = (len(mono) - width) // 2
        clip = mono[start:start + width]
        divisor = math.gcd(rate, 44100)
        clip = resample_poly(clip, 44100 // divisor, rate // divisor).astype(np.float32)
        dest = output / "audio" / (identity + ".wav")
        sf.write(dest, np.repeat(clip[:, None], 2, axis=1), 44100, subtype="FLOAT")
        prepared.append({"audio_id": identity, "split": split, "source_group": group,
                         "path": str(dest), "relative_path": dest.relative_to(output).as_posix(),
                         "sha256": file_hash(dest), "source_sha256": hashlib.sha256(raw).hexdigest(),
                         "source_pcm_sha256": pcm, "label": condition["animal"], "condition": condition,
                         "condition_id": condition_id(condition), "prompt": caption(condition),
                         "source": source, "license": license_name,
                         "source_duration_seconds": len(wave) / rate,
                         "crop_start_seconds": start / rate, "duration_seconds": len(clip) / 44100,
                         "sample_rate": 44100, "channels": 2, "gain": 1.0,
                         "subjective_emotion_ground_truth": False})

    with zipfile.ZipFile(cat_archive) as archive:
        for row in cats:
            if row["filename"] in excluded:
                continue
            raw = archive.read(row["archive_member"])
            if hashlib.sha256(raw).hexdigest() != row["file_sha256"]:
                raise ValueError("Cat source hash changed")
            # Prespecified existing identity folds: 0 test, 1 validation, 2/3/4 train.
            fold = row["suggested_owner_component_fold"]
            split = "test" if fold == 0 else "validation" if fold == 1 else "train"
            add(row, raw, "cat_" + Path(row["filename"]).stem, split,
                {"animal": "cat", "context": row["context_code"]}, row["owner_component"],
                "CatMeows scientific research and noncommercial; attribution required",
                {"dataset": "CatMeows-v1.0.2", "url": row["source_record_url"],
                 "archive_member": row["archive_member"], "fold": fold})
    for row in dogs:
        raw = (ROOT / "data/emotionalcanines_research" / row["member"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["file_sha256"]:
            raise ValueError("Dog source hash changed")
        add(row, raw, row["audio_id"], row["split"],
            {"animal": "dog", "breed": row["breed"], "arousal": row["arousal"], "valence": row["valence"]},
            None, row["license"], {"dataset": "EmotionalCanines", "url": row["source_url"],
                                   "split_source": row["split_source"], "identity_unavailable": True})
    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prepared), encoding="utf-8")
    # Small fixed stratified validation panel selected before training by source hash.
    val_by_condition = defaultdict(list)
    for row in prepared:
        if row["split"] == "validation":
            val_by_condition[row["condition_id"]].append(row)
    validation_ids = [r["audio_id"] for key in sorted(val_by_condition)
                      for r in sorted(val_by_condition[key], key=lambda x: x["source_sha256"])[:2]]
    train_counts = Counter(r["condition_id"] for r in prepared if r["split"] == "train")
    protocol = {"schema": "animal-conditional-data-v1", "status": "frozen_before_training",
                "manifest_sha256": file_hash(manifest), "counts": dict(Counter(r["split"] for r in prepared)),
                "counts_by_condition_and_split": dict(Counter(r["condition_id"] + "/" + r["split"] for r in prepared)),
                "train_counts": dict(train_counts), "known_identity_groups": len(group_splits),
                "source_manifests": {"cat": file_hash(cat_manifest), "dog": file_hash(dog_manifest)},
                "excluded_cat_duplicates": sorted(excluded), "excluded_short_audio": skipped,
                "validation_panel_ids": validation_ids, "validation_noise_seed": 20261102,
                "evaluation_seeds": [101, 211], "training_seed": 20261102,
                "crop_rule": "central at most 5 seconds, original amplitude, stereo 44100 Hz float WAV",
                "limitations": ["Cat conditions are collection contexts, not emotion labels.",
                    "Dog conditions are human-perceived video-based affect ratings, not subjective animal state.",
                    "Dog individual/owner/video IDs are missing; official split only, identity separation unverified.",
                    "Existing recognition classifiers saw development data; classifier agreement is a proxy, not independent validation.",
                    "Existing test labels have been examined in prior classifier projects; not a new independent confirmation set.",
                    "Long recordings are center-cropped and may contain background sounds; manual listening required."]}
    write_json(output / "protocol.json", protocol)
    print(json.dumps({"counts": protocol["counts"], "validation_panel": len(validation_ids),
                      "training_conditions": len(train_counts), "excluded_short": len(skipped)}, indent=2))
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDIO / "data/condition_v1")
    prepare(parser.parse_args().output)

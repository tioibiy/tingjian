"""Create a traceable, weakly labelled pilot from downloaded FSD50K candidates.

This checks audio validity and exact decoded duplicates. It does not claim that
a human verified the animal, caption, cleanliness, or absence of near duplicates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    torch.set_num_threads(4)
    if args.output_dir.exists():
        raise ValueError("Output directory already exists; preserve prior preparation")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf8").splitlines() if line.strip()]
    args.output_dir.mkdir(parents=True)
    prepared, rejected, seen_pcm = [], [], {}
    for row in rows:
        identity = str(row["audio_id"])
        try:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identity):
                raise ValueError("Unsafe audio ID")
            source = Path(row["path"])
            if not source.is_absolute():
                source = args.manifest.parent / source
            source_hash = file_hash(source)
            if source_hash != row["sha256"]:
                raise ValueError("source SHA256 mismatch")
            audio, rate = sf.read(source, always_2d=True, dtype="float32")
            if rate < 8000 or len(audio) < rate * 0.2 or not np.isfinite(audio).all():
                raise ValueError("invalid sample rate, length, or non-finite audio")
            mono = audio.mean(axis=1)
            rms = float(np.sqrt(np.mean(mono.astype("float64") ** 2)))
            peak = float(np.abs(audio).max())
            if rms < 1e-4 or peak > 2:
                raise ValueError("silent or out-of-range recording")
            # Canonical decoded PCM detects container/metadata-only duplicates.
            decoded_hash = hashlib.sha256(mono.astype("<f4").tobytes()).hexdigest()
            if decoded_hash in seen_pcm:
                raise ValueError("exact decoded duplicate of " + seen_pcm[decoded_hash])
            seen_pcm[decoded_hash] = identity
            # Deterministic highest-energy five-second crop, independent of models.
            width = min(len(audio), int(rate * 5))
            starts = range(0, max(1, len(audio) - width + 1), max(1, rate))
            start = max(starts, key=lambda s: float(np.mean(mono[s:s+width].astype("float64") ** 2)))
            clip = audio[start:start+width]
            if clip.shape[1] == 1:
                clip = np.repeat(clip, 2, axis=1)
            elif clip.shape[1] > 2:
                clip = np.repeat(clip.mean(axis=1, keepdims=True), 2, axis=1)
            tensor = torch.from_numpy(clip.T.copy())
            if rate != 44100:
                tensor = torchaudio.functional.resample(tensor, rate, 44100)
            dest = args.output_dir / "audio" / (identity + ".wav")
            dest.parent.mkdir(exist_ok=True)
            sf.write(dest, tensor.T.numpy(), 44100, subtype="FLOAT")
            item = dict(row)
            # Do not leave aliases describing the original WAV beside fields
            # describing its prepared derivative.
            for legacy in ("audio_path", "audio_sha256", "waveform"):
                if legacy in item:
                    item["source_" + legacy] = item.pop(legacy)
            item.update(path=str(dest.resolve()), audio_relpath=str(dest.relative_to(args.output_dir)),
                        source_path=str(source), source_sha256=source_hash, sha256=file_hash(dest),
                        decoded_source_sha256=decoded_hash, sample_rate=44100, channels=2,
                        duration_seconds=tensor.shape[-1]/44100, crop_start_seconds=start/rate,
                        source_rms=rms, source_peak=peak, gain_applied=1.0,
                        preparation="finite/rate/length/energy checks; deterministic maximum-energy crop; stereo 44.1kHz",
                        manually_verified=False, label_verified=False)
            prepared.append(item)
        except Exception as exc:
            rejected.append({"audio_id": identity, "reason": str(exc)})
    # Hash/author isolation remains mandatory after preparation.
    owners = {}
    for row in prepared:
        split = row["split"]
        for kind, value in [("author", row["author"]), ("audio", row["audio_id"]), ("hash", row["decoded_source_sha256"])]:
            key = (kind, str(value))
            if key in owners and owners[key] != split:
                raise ValueError(f"Cross-split leakage: {kind} {value}")
            owners[key] = split
    manifest = args.output_dir / "prepared.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prepared), encoding="utf8")
    counts = {}
    for row in prepared:
        key = row["label"] + "/" + row["split"]
        counts[key] = counts.get(key, 0) + 1
    report = {"status": "weak_label_pilot_prepared", "source_manifest_sha256": file_hash(args.manifest),
              "preparation_script_sha256": file_hash(__file__),
              "prepared_manifest_sha256": file_hash(manifest), "accepted": len(prepared),
              "rejected": rejected, "counts": counts, "cross_split_overlap": 0,
              "near_duplicate_review": "not_completed", "human_listening_review": "not_completed",
              "warning": "FSD50K metadata labels remain weak labels; this pilot is not a manually curated benchmark."}
    write_json(args.output_dir / "preparation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

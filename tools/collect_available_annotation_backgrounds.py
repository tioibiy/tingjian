"""Offline recovery of verified audio from an interrupted bounded download.

Writes a separate manifest; does not overwrite download checkpoints or reports.
Selection reflects download availability only, never model scores or listening.
"""
import csv
import json
import sys
import wave
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import fetch_fsd50k_audio as fetch


def main():
    output = ROOT / "data/annotation_backgrounds_v1"
    fetch.GROUP_LABELS = {"rain": {"Rain"}, "wind": {"Wind"}, "traffic": {"Traffic_noise_and_roadway_noise"}}
    client = fetch.RangeClient(0, 1, False)  # Any network attempt fails the budget.
    archives = {name: fetch.SplitZip(name, client, output / "archive_index") for name in ("dev", "eval")}
    rows = list(csv.DictReader((output / "metadata_candidates.csv").open(encoding="utf-8-sig", newline="")))
    selected = fetch.choose_candidates(rows, archives, {key: 2 for key in fetch.SPLITS}, 4 * 1024 * 1024, 20261016)
    records, missing = [], []
    for row in selected:
        entry = row["zip_entry"]
        path = output / "audio" / row["source_archive"] / (row["source_id"] + ".wav")
        if not path.is_file():
            missing.append({"source_id": row["source_id"], "label": row["selection_group"], "split": row["split"]})
            continue
        data = path.read_bytes()
        if len(data) != entry["uncompressed_size"] or zlib.crc32(data) & 0xffffffff != entry["crc32"]:
            raise ValueError("Source archive CRC mismatch")
        with wave.open(str(path), "rb") as handle:
            pcm = handle.readframes(handle.getnframes())
            waveform = {"sample_rate": handle.getframerate(), "channels": handle.getnchannels(), "sample_width_bytes": handle.getsampwidth(),
                        "frames": handle.getnframes(), "duration_seconds": handle.getnframes() / handle.getframerate(), "pcm_sha256": fetch.digest(pcm)}
        record = {key: value for key, value in row.items() if key != "zip_entry"}
        record.update(audio_path=str(path), audio_sha256=fetch.digest(data), waveform=waveform, label=row["selection_group"],
                      manually_verified=False, source_zip_crc32_verified=True, source_zip_crc32=f"{entry['crc32']:08x}",
                      selection_group_is_ground_truth=False, audio_available=True, source_record_url=fetch.RECORD_URL,
                      source_archive_member=entry["name"], full_archive_checksum_verified=False,
                      attribution=f"{row['title']} by {row['author']}, {row['source_url']}, licensed {row['license']} ({row['license_url']}); original WAV from FSD50K v1.0.")
        records.append(record)
    (output / "available_candidates.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    report = {"available_count": len(records), "requested_count": len(selected), "missing": missing, "network_bytes": client.bytes_received,
              "selection_basis": "download availability only; no listening or model-score filtering", "all_manually_verified": False}
    (output / "availability_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

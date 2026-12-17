"""Fetch a small, attributed FSD50K candidate set using verified ZIP byte ranges.

Only the selected members and the official ZIP central directories are fetched.
This does not create a reviewed training set. It never uses collection labels to
select or label audio, and every output record has manually_verified=False.
Standard library only; original WAV bytes are preserved.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import struct
import threading
import time
import urllib.error
import urllib.request
import wave
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


RECORD_URL = "https://zenodo.org/records/4060432"
GROUP_LABELS = {
    "bird": {"Bird_vocalization_and_bird_call_and_bird_song", "Chirp_and_tweet"},
    "dog": {"Bark"},
    "cat": {"Meow"},
    "frog": {"Frog"},
    "cricket": {"Cricket"},
}
PROMPTS = {"bird": "Birds singing and chirping.", "dog": "A dog barking.", "cat": "A cat meowing.", "frog": "A frog croaking.", "cricket": "A cricket chirping."}
SPLITS = ("train", "validation", "test")
CENTRAL = struct.Struct("<4s6H3I5H2I")
LOCAL = struct.Struct("<4s5H3I2H")
EOCD = struct.Struct("<4s4H2IH")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class RangeClient:
    def __init__(self, budget: int, timeout: float, use_proxy: bool = False):
        self.budget = budget
        self.timeout = timeout
        self.bytes_received = 0
        self.requests = []
        self.lock = threading.Lock()
        self.pending_bytes = 0
        self.opener = urllib.request.build_opener() if use_proxy else urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(self, url: str, start: int | None, length: int) -> tuple[bytes, int, int]:
        with self.lock:
            if length <= 0 or self.bytes_received + self.pending_bytes + length > self.budget:
                raise ValueError("Range request would exceed the configured byte budget")
            self.pending_bytes += length
        try:
            return self._get_reserved(url, start, length)
        finally:
            with self.lock:
                self.pending_bytes -= length

    def _get_reserved(self, url: str, start: int | None, length: int) -> tuple[bytes, int, int]:
        range_value = f"bytes=-{length}" if start is None else f"bytes={start}-{start + length - 1}"
        request = urllib.request.Request(url, headers={"Range": range_value, "User-Agent": "animal-voice-lab-fsd50k-range-fetch/1.0", "Accept-Encoding": "identity"})
        for attempt in range(5):
            try:
                with self.lock:
                    if self.bytes_received + self.pending_bytes > self.budget:
                        raise ValueError("Retry would exceed the configured byte budget")
                with self.opener.open(request, timeout=self.timeout) as response:
                    # Inspect headers BEFORE reading, so a server ignoring Range
                    # cannot unexpectedly send a multi-gigabyte archive.
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if response.status != 206 or not match:
                        raise ValueError(f"Range not honored: status={response.status}, Content-Range={content_range!r}")
                    left, right, total = map(int, match.groups())
                    expected_left = max(0, total - length) if start is None else start
                    if left != expected_left or right != min(total - 1, expected_left + length - 1):
                        raise ValueError(f"Unexpected Content-Range: {content_range}")
                    expected_length = right - left + 1
                    body = response.read(expected_length + 1)
                    with self.lock:
                        self.bytes_received += len(body)
                    if len(body) < expected_length:
                        raise ConnectionError(f"Truncated range body: expected {expected_length}, received {len(body)}")
                    if len(body) > expected_length:
                        raise ValueError("Range response exceeds advertised body length")
                    self.requests.append({"url": url, "range": range_value, "content_range": content_range, "bytes": len(body), "sha256": digest(body)})
                    return body, left, total
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == 4:
                    raise RuntimeError(f"Range request failed: {url} {range_value}") from error
                print(json.dumps({"stage": "retry", "attempt": attempt + 1, "range": range_value, "reason": str(error)}), flush=True)
                time.sleep(min(8, 2 ** attempt))
        raise AssertionError("Unreachable")


class SplitZip:
    def __init__(self, name: str, client: RangeClient, cache_dir: Path):
        self.name = name
        self.client = client
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tail, _, total = self.cached_range("tail", self.url(None), None, 65557)
        marker = tail.rfind(b"PK\x05\x06")
        if marker < 0 or len(tail) - marker < EOCD.size:
            raise ValueError("ZIP end-of-central-directory record missing")
        fields = EOCD.unpack_from(tail, marker)
        _, self.last_disk, central_disk, entries_disk, count, cd_length, cd_offset, comment_length = fields
        if marker + EOCD.size + comment_length != len(tail):
            raise ValueError("Unexpected trailing bytes in ZIP archive")
        if 65535 in (self.last_disk, central_disk, count) or 0xFFFFFFFF in (cd_length, cd_offset):
            raise ValueError("ZIP64 archives are not supported")
        if central_disk != self.last_disk or count != entries_disk:
            raise ValueError("Central directory spanning disks is not supported")
        self.disk_sizes = {self.last_disk: total}
        central, _, _ = self.cached_range("central", self.url(self.last_disk), cd_offset, cd_length)
        self.index_sha256 = digest(central)
        self.entries = self.parse_central(central, count)

    def url(self, disk: int | None) -> str:
        extension = ".zip" if disk is None or disk == self.last_disk else f".z{disk + 1:02d}"
        return f"{RECORD_URL}/files/FSD50K.{self.name}_audio{extension}?download=1"

    def cached_range(self, kind: str, url: str, start: int | None, length: int) -> tuple[bytes, int, int]:
        path = self.cache_dir / f"{self.name}.{kind}.bin"
        metadata_path = path.with_suffix(".json")
        if path.exists() and metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            body = path.read_bytes()
            if metadata["url"] != url or metadata["requested_start"] != start or metadata["requested_length"] != length or metadata["sha256"] != digest(body):
                raise ValueError(f"Cached range verification failed: {path}")
            return body, metadata["start"], metadata["total"]
        body, actual_start, total = self.client.get(url, start, length)
        path.write_bytes(body)
        metadata_path.write_text(json.dumps({"url": url, "requested_start": start, "requested_length": length, "start": actual_start, "total": total, "sha256": digest(body)}, indent=2) + "\n", encoding="utf-8")
        return body, actual_start, total

    @staticmethod
    def parse_central(data: bytes, count: int) -> dict[str, dict]:
        entries = {}
        pos = 0
        for _ in range(count):
            values = CENTRAL.unpack_from(data, pos)
            if values[0] != b"PK\x01\x02":
                raise ValueError("Invalid central directory signature")
            _, version_made, version_needed, flags, method, mtime, mdate, crc, compressed, uncompressed, nlen, elen, clen, disk, iattr, eattr, offset = values
            name_bytes = data[pos + CENTRAL.size:pos + CENTRAL.size + nlen]
            name = name_bytes.decode("utf-8" if flags & 0x800 else "cp437")
            pos += CENTRAL.size + nlen + elen + clen
            if pos > len(data) or name in entries or flags & 1:
                raise ValueError("Truncated, duplicated, or encrypted ZIP entry")
            if disk == 65535 or 0xFFFFFFFF in (compressed, uncompressed, offset):
                raise ValueError("ZIP64 entry not supported")
            if name.endswith("/"):
                continue
            if method not in (0, 8):
                raise ValueError(f"Unsupported ZIP compression: {method}")
            entries[name] = {"name": name, "flags": flags, "method": method, "crc32": crc, "compressed_size": compressed, "uncompressed_size": uncompressed, "disk": disk, "offset": offset}
        if pos != len(data):
            raise ValueError("Unparsed central directory bytes")
        return entries

    def size(self, disk: int) -> int:
        if disk > self.last_disk:
            raise ValueError("ZIP member extends past the last disk")
        if disk not in self.disk_sizes:
            _, _, total = self.client.get(self.url(disk), 0, 1)
            self.disk_sizes[disk] = total
        return self.disk_sizes[disk]

    def read(self, disk: int, offset: int, length: int) -> bytes:
        chunks = []
        while length:
            size = self.size(disk)
            if offset < 0 or offset > size:
                raise ValueError("ZIP offset outside disk")
            take = min(length, size - offset)
            if take:
                chunk, _, _ = self.client.get(self.url(disk), offset, take)
                chunks.append(chunk)
                length -= len(chunk)
            disk += 1
            offset = 0
        return b"".join(chunks)

    def member(self, source_id: str) -> dict:
        return self.entries[f"FSD50K.{self.name}_audio/{source_id}.wav"]

    def extract(self, entry: dict) -> bytes:
        header = self.read(entry["disk"], entry["offset"], LOCAL.size)
        values = LOCAL.unpack(header)
        if values[0] != b"PK\x03\x04" or values[2] != entry["flags"] or values[3] != entry["method"]:
            raise ValueError("Local ZIP header does not match central directory")
        nlen, elen = values[-2:]
        # Reading from the original disk offset also handles a local header
        # crossing a volume boundary.
        payload = self.read(entry["disk"], entry["offset"], LOCAL.size + nlen + elen + entry["compressed_size"])
        member_name = payload[LOCAL.size:LOCAL.size + nlen].decode("utf-8" if entry["flags"] & 0x800 else "cp437")
        if member_name != entry["name"]:
            raise ValueError("Local ZIP member name mismatch")
        compressed = payload[LOCAL.size + nlen + elen:]
        if entry["method"] == 0:
            result = compressed
        else:
            decoder = zlib.decompressobj(-15)
            result = decoder.decompress(compressed, entry["uncompressed_size"] + 1)
            if not decoder.eof or decoder.unused_data:
                raise ValueError("Invalid deflate stream")
        if len(result) != entry["uncompressed_size"] or zlib.crc32(result) & 0xFFFFFFFF != entry["crc32"]:
            raise ValueError("ZIP member size/CRC32 integrity mismatch")
        return result


def choose_candidates(rows: list[dict], archives: dict[str, SplitZip], quotas: dict[str, int], maximum_bytes: int, seed: int) -> list[dict]:
    eligible = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["license_group"] not in ("CC0", "CC-BY"):
            continue
        labels = set(row["formal_labels"].split("|"))
        groups = [group for group, required in GROUP_LABELS.items() if labels & required]
        if len(groups) != 1:
            continue
        archive = "eval" if row["official_split"] == "eval" else "dev"
        entry = archives[archive].member(row["source_id"])
        if entry["uncompressed_size"] > maximum_bytes:
            continue
        eligible[(groups[0], row["split"])][row["candidate_author_group"]].append(dict(row, selection_group=groups[0], source_archive=archive, zip_entry=entry))
    selected = []
    rank = lambda text: hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()
    for group in GROUP_LABELS:
        for split in SPLITS:
            authors = eligible[(group, split)]
            for records in authors.values():
                records.sort(key=lambda record: rank(record["source_id"]))
            author_names = sorted(authors, key=rank)
            count = 0
            while count < quotas[split] and author_names:
                remaining = []
                for author in author_names:
                    if count >= quotas[split]:
                        break
                    selected.append(authors[author].pop(0))
                    count += 1
                    if authors[author]:
                        remaining.append(author)
                author_names = remaining
    return selected


def run(args) -> dict:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    client = RangeClient(args.max_download_mib * 1024 * 1024, args.timeout, args.use_proxy)
    archives = {name: SplitZip(name, client, output / "archive_index") for name in ("dev", "eval")}
    rows = list(csv.DictReader(args.candidates.open(encoding="utf-8-sig", newline="")))
    quotas = {"train": args.train_per_group, "validation": args.validation_per_group, "test": args.test_per_group}
    selected = choose_candidates(rows, archives, quotas, args.max_member_mib * 1024 * 1024, args.seed)
    selection_summary = {group: {split: sum(r["selection_group"] == group and r["split"] == split for r in selected) for split in SPLITS} for group in GROUP_LABELS}
    planned_bytes = sum(r["zip_entry"]["compressed_size"] + 65600 for r in selected)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_record_url": RECORD_URL,
        "candidate_csv": str(args.candidates.resolve()), "candidate_csv_sha256": digest(args.candidates.read_bytes()),
        "selection_seed": args.seed, "selection_policy": "formal-label-only; exactly one requested group; uploader-round-robin; CC0 or CC-BY; original audio preserved",
        "requested_per_group": quotas, "selected_counts": selection_summary, "selected_total": len(selected),
        "planned_additional_bytes_upper_bound": planned_bytes, "max_download_bytes": client.budget,
        "central_directory_sha256": {name: archive.index_sha256 for name, archive in archives.items()},
        "audio_download_started": not args.plan_only,
        "limitations": ["Metadata-selected audio has not been manually reviewed.", "ZIP member CRC32 and local SHA256 are verified; full multi-volume archive MD5 is not verified.", "Selection groups are retrieval hints, not verified species labels or training captions.", "Uploader-disjoint project splits do not imply absence from pretrained model data."],
    }
    print(json.dumps({"stage": "plan", **{k: summary[k] for k in ("selected_counts", "selected_total", "planned_additional_bytes_upper_bound")}}, ensure_ascii=False), flush=True)
    (output / "selection_plan.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.plan_only:
        summary.update(network_bytes_received=client.bytes_received, range_requests=client.requests)
        (output / "download_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return summary
    if client.bytes_received + planned_bytes > client.budget:
        raise ValueError("Planned audio exceeds byte budget; reduce quotas or increase --max-download-mib")
    manifest = []
    def fetch_record(row):
        archive = archives[row["source_archive"]]
        entry = row["zip_entry"]
        path = output / "audio" / row["source_archive"] / f"{row['source_id']}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            data = path.read_bytes()
            if len(data) != entry["uncompressed_size"] or zlib.crc32(data) & 0xFFFFFFFF != entry["crc32"]:
                raise ValueError(f"Existing audio fails source CRC32: {path}")
        else:
            data = archive.extract(entry)
            temporary = path.with_suffix(".wav.part")
            temporary.write_bytes(data)
            temporary.replace(path)
        with wave.open(str(path), "rb") as wav:
            waveform = {"sample_rate": wav.getframerate(), "channels": wav.getnchannels(), "sample_width_bytes": wav.getsampwidth(), "frames": wav.getnframes()}
            waveform["duration_seconds"] = waveform["frames"] / waveform["sample_rate"]
            frame_data = wav.readframes(waveform["frames"])
            decoded_bytes = len(frame_data)
            if decoded_bytes != waveform["frames"] * waveform["channels"] * waveform["sample_width_bytes"]:
                raise ValueError(f"Truncated WAV frame payload: {path}")
            waveform["pcm_sha256"] = digest(frame_data)
        record = {key: value for key, value in row.items() if key != "zip_entry"}
        record.update(audio_available=True, manually_verified=False, audio_path=str(path), audio_relpath=path.relative_to(output).as_posix(), audio_sha256=digest(data), audio_bytes=len(data), waveform=waveform,
                      audio_id=f"fsd50k-{row['source_id']}", path=str(path), path_base="absolute; audio_relpath is relative to manifest parent", sha256=digest(data), label=row["selection_group"], label_verified=False, prompt=PROMPTS[row["selection_group"]], prompt_source="template_from_formal_metadata_unreviewed",
                      source_record_url=RECORD_URL, source_archive_member=entry["name"], source_volume_url=archive.url(entry["disk"]), source_zip_disk=entry["disk"], source_zip_offset=entry["offset"], source_zip_compressed_bytes=entry["compressed_size"], source_zip_crc32=f"{entry['crc32']:08x}", source_zip_crc32_verified=True, full_archive_checksum_verified=False,
                      selection_group_is_ground_truth=False, review_status="pending_manual_audio_review", attribution=f"{row['title']} by {row['author']}, {row['source_url']}, licensed {row['license']} ({row['license_url']}); original WAV from FSD50K v1.0.")
        return record
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, record in enumerate(executor.map(fetch_record, selected), 1):
            manifest.append(record)
            print(json.dumps({"stage": "audio", "completed": index, "total": len(selected), "source_id": record["source_id"], "group": record["selection_group"], "split": record["split"], "seconds": round(record["waveform"]["duration_seconds"], 3), "network_bytes_received": client.bytes_received}), flush=True)
            # Atomic checkpoint means interrupted downloads still leave a usable
            # manifest containing only fully verified local files.
            temp_manifest = output / "downloaded_candidates.jsonl.part"
            temp_manifest.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in manifest), encoding="utf-8")
            temp_manifest.replace(output / "downloaded_candidates.jsonl")
    author_sets = {split: {row["candidate_author_group"] for row in manifest if row["split"] == split} for split in SPLITS}
    overlaps = {f"{a}__{b}": sorted(author_sets[a] & author_sets[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    if any(overlaps.values()):
        raise ValueError("Selected data has uploader leakage across splits")
    pcm_groups = defaultdict(list)
    for record in manifest:
        wav = record["waveform"]
        signature = (wav["sample_rate"], wav["channels"], wav["sample_width_bytes"], wav["pcm_sha256"])
        pcm_groups[signature].append({"source_id": record["source_id"], "split": record["split"]})
    duplicates = [items for items in pcm_groups.values() if len(items) > 1]
    cross_split_duplicates = [items for items in duplicates if len({item["split"] for item in items}) > 1]
    summary.update(downloaded_total=len(manifest), downloaded_audio_bytes=sum(r["audio_bytes"] for r in manifest), total_audio_seconds=sum(r["waveform"]["duration_seconds"] for r in manifest), network_bytes_received=client.bytes_received, range_requests=client.requests, author_split_overlaps=overlaps,
                   license_counts=dict(Counter(r["license_group"] for r in manifest)), all_manually_verified=False, manually_reviewed_count=0, network_bytes_scope="current invocation only; cached indexes and audio are reused",
                   unique_authors_by_group_split={group: {split: len({r["candidate_author_group"] for r in manifest if r["selection_group"] == group and r["split"] == split}) for split in SPLITS} for group in GROUP_LABELS},
                   exact_pcm_duplicate_groups=duplicates, cross_split_exact_pcm_duplicate_groups=cross_split_duplicates,
                   output_manifest_sha256=digest((output / "downloaded_candidates.jsonl").read_bytes()))
    (output / "download_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("reports/fsd50k_candidate_split.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/fsd50k_selected"))
    parser.add_argument("--train-per-group", type=int, default=20)
    parser.add_argument("--validation-per-group", type=int, default=5)
    parser.add_argument("--test-per-group", type=int, default=5)
    parser.add_argument("--max-download-mib", type=int, default=256)
    parser.add_argument("--max-member-mib", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--use-proxy", action="store_true", help="Honor proxy environment variables (default: direct official Zenodo requests)")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if min(args.train_per_group, args.validation_per_group, args.test_per_group) < 0 or max(args.train_per_group, args.validation_per_group, args.test_per_group) == 0:
        parser.error("Quotas must be nonnegative and at least one must be positive")
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    summary = run(args)
    print(json.dumps({key: value for key, value in summary.items() if key != "range_requests"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

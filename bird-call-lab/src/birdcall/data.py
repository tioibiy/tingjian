"""Auditable, resumable xeno-canto data ingestion; no webpage scraping."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from .labels import CANONICAL_TYPES, core_type_label, normalize_types, single_type_label

API_URL = "https://xeno-canto.org/api/3/recordings"
USER_AGENT = "bird-call-lab/0.1 (bounded academic research collection)"
REQUIRED_FIELDS = ("id", "species", "types", "raw_type", "recorder", "url", "audio_path",
                   "license", "quality", "date", "location", "sha256")
_database = os.environ.get("TINGJIAN_DATABASE")
MIGRATED_DATA = (Path(_database).expanduser().absolute() / "AnimalVoiceLab/bird-call-lab/data"
                 if _database else None)


def dataset_root(project_root: Path) -> Path:
    """Trust only the registered dataset junction, never arbitrary redirects."""
    folder = Path(project_root).resolve() / "data"
    if hasattr(os.path, "isjunction") and os.path.isjunction(folder) and folder.resolve() == MIGRATED_DATA:
        return MIGRATED_DATA
    return folder


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_recorder(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def recorder_group(value: str, recording_id: str) -> str:
    # Missing uploader cannot safely be treated as a new independent contributor.
    key = normalized_recorder(value) or "UNKNOWN_RECORDER"
    return "recorder:" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]


def license_allowed(value: str, allow_noncommercial: bool = True) -> bool:
    """Conservative allowlist for a course research dataset; exclude ND/unknown."""
    parsed = urlparse(value)
    if parsed.scheme not in {"https", "http"} or parsed.hostname not in {"creativecommons.org", "www.creativecommons.org"}:
        return False
    path = parsed.path.lower().strip("/")
    if re.fullmatch(r"publicdomain/(zero|mark)/1\.0", path):
        return True
    match = re.fullmatch(r"licenses/(by|by-sa|by-nc|by-nc-sa)/(1\.0|2\.0|2\.5|3\.0|4\.0)(?:/[a-z-]+)?", path)
    return bool(match and (allow_noncommercial or "nc" not in match.group(1)))


def duration_seconds(value: str | float | int | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        parts = str(value).split(":")
        return sum(float(v) * 60 ** i for i, v in enumerate(reversed(parts)))
    except (TypeError, ValueError):
        return None


def normalize_xc_record(raw: dict, *, query: str = "", retrieved_at: str | None = None) -> dict:
    recording_id = str(raw.get("id", "")).removeprefix("XC")
    if not recording_id.isdigit():
        raise ValueError("xeno-canto recording id must be numeric")
    species = " ".join(str(raw.get(k) or "").strip() for k in ("gen", "sp")).strip()
    raw_type = raw.get("type") or ""
    types, unmatched = normalize_types(raw_type)
    recorder = str(raw.get("rec") or "").strip()
    audio_url = str(raw.get("file") or "")
    if audio_url.startswith("//"):
        audio_url = "https:" + audio_url
    return {
        "id": "XC" + recording_id, "species": species, "common_name": raw.get("en", ""),
        "types": types, "raw_type": raw_type, "unmapped_types": unmatched,
        "core_type_label": core_type_label(types), "single_type_label": single_type_label(types), "types_complete": False, "negative_types": [],
        "recorder": recorder, "source_group": recorder_group(recorder, recording_id),
        "url": str(raw.get("url") or "https://xeno-canto.org/" + recording_id),
        "download_url": audio_url, "audio_path": "", "license": str(raw.get("lic") or ""),
        "quality": str(raw.get("q") or ""), "date": str(raw.get("date") or ""),
        "location": str(raw.get("loc") or ""), "country": str(raw.get("cnt") or ""),
        "sha256": "", "duration_seconds": duration_seconds(raw.get("length")),
        "background_species": raw.get("also", []), "retrieved_at": retrieved_at or utc_now(),
        "source": "xeno-canto", "query": query, "source_metadata": raw,
    }


def load_records(path: str | Path) -> list[dict]:
    """Accept our JSONL, a list of records, or a saved official API JSON response."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(value, dict) and "recordings" in value:
        return [normalize_xc_record(row) for row in value["recordings"]]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        raise ValueError("Expected JSON list, API response, or JSONL")
    return [normalize_xc_record(row) if "gen" in row and "sp" in row else row for row in value]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


class XCClient:
    """Sequential authenticated v3 calls. Never prints or persists credential URLs."""
    def __init__(self, key: str | None = None, delay: float = 3.0, timeout: float = 60):
        self.key = key or os.environ.get("XENO_CANTO_API_KEY", "")
        if not self.key:
            raise ValueError("XENO_CANTO_API_KEY is missing; get your own key at https://xeno-canto.org/account")
        self.delay, self.timeout = max(delay, 1.0), timeout
        self.last_request = 0.0

    def search(self, query: str, page: int = 1, per_page: int = 500) -> dict:
        if not 50 <= per_page <= 500:
            raise ValueError("XC per_page must be between 50 and 500")
        if not query.strip() or ":" not in query:
            raise ValueError("XC v3 requires tagged queries")
        pause = self.delay - (time.monotonic() - self.last_request)
        if pause > 0:
            time.sleep(pause)
        url = API_URL + "?" + urlencode({"query": query, "key": self.key, "page": page, "per_page": per_page})
        try:
            self.last_request = time.monotonic()
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}), timeout=self.timeout) as response:
                payload = json.load(response)
        except HTTPError as exc:
            # urllib exception strings contain the URL; deliberately never forward them.
            raise RuntimeError(f"XC API HTTP {exc.code}; check account access or try again later") from None
        except (URLError, TimeoutError, json.JSONDecodeError):
            raise RuntimeError("XC API network/JSON error; no credentials were logged") from None
        if "recordings" not in payload:
            raise RuntimeError("XC API did not return recordings; inspect query and account access")
        return payload


def collection_query(species: str, sound_type: str, quality: str = "AB") -> str:
    if not re.fullmatch(r"[A-Za-z]+ [a-z-]+", species):
        raise ValueError("Use an unambiguous scientific binomial")
    if sound_type not in CANONICAL_TYPES:
        raise ValueError("Unsupported collection type")
    predefined = {"song", "call", "alarm call", "begging call", "distress call", "flight call",
                  "nocturnal flight call", "social call", "courtship song", "dawn song",
                  "female song", "flight song", "rivalry song", "subsong", "drumming",
                  "duet", "imitation", "aberrant"}
    type_tag = "type" if sound_type in predefined else "othertype"
    quality_tag = "q:A" if quality == "A" else 'q:">C"'
    return f'grp:birds status:identified sp:"{species}" {type_tag}:"{sound_type}" {quality_tag} len:3-60'


def select_records(records: list[dict], per_cell: int = 60, max_per_recorder_cell: int = 4,
                   allow_noncommercial: bool = True, min_seconds: float = 3, max_seconds: float = 60) -> tuple[list[dict], dict]:
    """Favor quality, uploader diversity and explicit single broad labels.

    Selection is independent of train/validation/test. Do not select against results.
    """
    rejected = Counter()
    candidates = defaultdict(list)
    seen = set()
    for row in records:
        if row["id"] in seen:
            rejected["duplicate_id"] += 1
            continue
        seen.add(row["id"])
        reason = None
        duration = row.get("duration_seconds")
        raw = row.get("source_metadata", {})
        if not re.fullmatch(r"[A-Z][A-Za-z]+ [a-z-]+", row.get("species", "")):
            reason = "uncertain_species"
        elif raw.get("grp") not in (None, "birds", "1", 1):
            reason = "not_birds"
        elif raw.get("status") not in (None, "", "identified"):
            reason = "unresolved_identification"
        elif not license_allowed(row.get("license", ""), allow_noncommercial):
            reason = "excluded_license"
        elif row.get("quality") not in {"A", "B"}:
            reason = "low_or_unknown_quality"
        elif duration is None or not min_seconds <= duration <= max_seconds:
            reason = "duration"
        elif not row.get("download_url"):
            reason = "no_download_available"
        elif not row.get("recorder"):
            reason = "missing_recorder"
        elif single_type_label(row.get("types", [])) is None or row.get("unmapped_types"):
            reason = "mixed_or_unspecified_type"
        if reason:
            rejected[reason] += 1
        else:
            candidates[(row["species"], single_type_label(row["types"]))].append(row)
    selected = []
    for cell, items in sorted(candidates.items()):
        # Round-robin recordists so newest XC records do not dominate the sample.
        uploaders = defaultdict(list)
        for row in sorted(items, key=lambda r: (r["quality"], len(r.get("background_species", [])), r["id"])):
            uploaders[normalized_recorder(row["recorder"])].append(row)
        count = 0
        for round_index in range(max_per_recorder_cell):
            for uploader in sorted(uploaders, key=lambda s: hashlib.sha256(s.encode()).hexdigest()):
                if len(uploaders[uploader]) > round_index and count < per_cell:
                    selected.append(uploaders[uploader][round_index])
                    count += 1
        rejected["cell_or_uploader_cap"] += len(items) - count
    return selected, {"input": len(records), "selected": len(selected), "rejected": dict(rejected)}


def pcm_sha256(path: Path) -> str | None:
    """Exact decoded PCM hash, no resampling: different containers can still match."""
    try:
        import soundfile as sf
        import numpy as np
    except ImportError:
        return None
    with sf.SoundFile(path) as audio:
        digest = hashlib.sha256(f"{audio.samplerate}:{audio.channels}:float32le".encode())
        for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
            digest.update(np.ascontiguousarray(block, dtype="<f4").tobytes())
        return digest.hexdigest()


def download_record(record: dict, project_root: Path, *, timeout: float = 90,
                    max_bytes: int = 128 * 1024 * 1024, opener=urlopen) -> dict:
    """Atomic bounded download. Authentication is never used for audio downloads."""
    if not license_allowed(record.get("license", "")):
        raise ValueError("Recording license excluded by dataset policy")
    url = record.get("download_url", "")
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {"xeno-canto.org", "www.xeno-canto.org"}:
        raise ValueError("Only official HTTPS xeno-canto download URLs are accepted")
    recording_id = record.get("id", "")
    if not re.fullmatch(r"XC[0-9]+", recording_id):
        raise ValueError("Invalid XC identifier")
    raw_name = str(record.get("source_metadata", {}).get("file-name", ""))
    ext = Path(raw_name).suffix.lower()
    if ext not in {".mp3", ".wav", ".ogg", ".flac", ".m4a"}:
        ext = ".audio"
    relative = Path("data") / "audio" / (recording_id + ext)
    destination = project_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and record.get("sha256") and sha256_file(destination) == record["sha256"]:
        return dict(record, audio_path=relative.as_posix())
    temp = destination.with_suffix(destination.suffix + ".part")
    try:
        request = Request(url, headers={"User-Agent": USER_AGENT})
        with opener(request, timeout=timeout) as response, temp.open("wb") as output:
            content_type = response.headers.get("Content-Type", "").lower()
            if "html" in content_type or "json" in content_type or "text/" in content_type:
                raise ValueError("Download returned a page instead of audio")
            size = 0
            for block in iter(lambda: response.read(1024 * 1024), b""):
                size += len(block)
                if size > max_bytes:
                    raise ValueError("Audio exceeds maximum download size")
                output.write(block)
            if size == 0:
                raise ValueError("Empty audio download")
        # Decode before publishing when decoder is installed. Hash absence is explicit otherwise.
        pcm = pcm_sha256(temp)
        checksum = sha256_file(temp)
        temp.replace(destination)
        result = dict(record, audio_path=relative.as_posix(), sha256=checksum, downloaded_at=utc_now())
        if pcm:
            result["pcm_sha256"] = pcm
        return result
    finally:
        if temp.exists():
            temp.unlink()


def audit_records(rows: list[dict], project_root: Path | None = None) -> dict:
    counts, recorders, errors, ids = Counter(), defaultdict(set), [], set()
    if project_root is not None:
        roots = (project_root.resolve(), dataset_root(project_root))
    for row in rows:
        missing = [key for key in REQUIRED_FIELDS if key not in row]
        if missing:
            errors.append({"id": row.get("id"), "missing": missing})
        if row.get("id") in ids:
            errors.append({"id": row["id"], "error": "duplicate_id"})
        ids.add(row.get("id"))
        cell = row.get("species", "") + " | " + str(single_type_label(row.get("types", [])))
        counts[cell] += 1
        recorders[cell].add(normalized_recorder(row.get("recorder", "")))
        if project_root is not None:
            relative = Path(row.get("audio_path", ""))
            path = (project_root / relative).resolve()
            if not row.get("audio_path") or not any(path.is_relative_to(r) for r in roots) or not path.is_file():
                errors.append({"id": row.get("id"), "error": "audio_missing_or_outside_project"})
            elif not row.get("sha256") or sha256_file(path) != row["sha256"]:
                errors.append({"id": row.get("id"), "error": "sha256_mismatch"})
    return {"recordings": len(rows), "species": len({r.get("species") for r in rows}),
            "cells": {k: {"recordings": v, "recorders": len(recorders[k])} for k, v in sorted(counts.items())},
            "errors": errors, "passed": not errors, "audit_time": utc_now()}

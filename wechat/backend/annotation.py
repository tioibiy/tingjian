"""WeChat adapter for the same CPU sound-event detector and editor as the web app."""
from __future__ import annotations

import atexit
import io
import json
import re
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from animal_voice import annotation as detector
from animal_voice.common import file_hash, safe_data_path, write_json
from animal_voice.web import ANNOTATION_PATTERN, AnnotationService

ARCHIVE = ROOT / "runs" / "annotations"
JOBS = ROOT / "wechat" / "runtime" / "annotations"
_service = None
_lock = threading.Lock()
_route = re.compile(r"/annotation/(annotation-[a-f0-9]{32})(?:/(audio\.wav|export\.json|export\.csv|events|cancel))?")


class _Annotations(AnnotationService):
    """Existing browser sessions own their files. Keep mini program edits separate."""

    def __init__(self, *args, **kwargs):
        self._legacy = {}
        super().__init__(*args, **kwargs)
        for job in ARCHIVE.glob("annotation-*/job.json"):
            identity = job.parent.name
            if (not ANNOTATION_PATTERN.fullmatch(identity) or identity in self._records
                    or not job.resolve().is_relative_to(ARCHIVE.resolve())):
                continue
            try:
                row = json.loads(job.read_text(encoding="utf-8"))
                if row["id"] != identity or row["status"] != "completed":
                    continue
                audio = safe_data_path(job.parent / "output", row["_audio_relative"])
                if not audio.is_relative_to(ARCHIVE.resolve()) or file_hash(audio) != row["playback_sha256"]:
                    continue
                edited = self._edit_path(identity)
                if edited.is_file():
                    saved = json.loads(edited.read_text(encoding="utf-8"))
                    if saved["id"] == identity and saved["playback_sha256"] == row["playback_sha256"]:
                        row = saved
                self._legacy[identity] = audio
                self._records[identity] = row
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def _edit_path(self, identity):
        return self.data_dir / "edits" / (identity + ".json")

    def _save(self, row):
        if row["id"] in self._legacy:
            write_json(self._edit_path(row["id"]), row)
        else:
            super()._save(row)

    def audio_path(self, identity):
        if identity not in self._legacy:
            return super().audio_path(identity)
        audio = self._legacy[identity]
        if not audio.is_file() or file_hash(audio) != self._records[identity]["playback_sha256"]:
            raise KeyError("历史音频已变化，请重新载入")
        return audio


def _get_service():
    global _service
    with _lock:
        if _service is None:
            caps = detector.get_capabilities()
            _service = _Annotations(
                JOBS, processor=detector.analyze_audio, capabilities=caps,
                max_bytes=caps["max_bytes"], max_duration_seconds=caps["max_duration_seconds"],
            )
        return _service


@atexit.register
def close():
    global _service
    with _lock:
        if _service is not None:
            _service.close()
            _service = None


def _links(row):
    base = "/annotation/" + row["id"]
    return {**row, "audio_url": base + "/audio.wav" if row["status"] == "completed" else None,
            "json_url": base + "/export.json", "csv_url": base + "/export.csv"}


def _summary(row):
    # Keep the full initial proposals and provenance in the JSON export only.
    record = _links(row)
    analysis = record.pop("analysis", {})
    record["manual_reason"] = analysis.get("model", {}).get("reason", "")
    record["method"] = analysis.get("method", {})
    record["limitations"] = analysis.get("limitations", [])
    return record


def handle(method, path, query, body, upload):
    """Return JSON data, a named download, or None for another route."""
    if path == "/annotation" and method == "GET":
        service = _get_service()
        listing = service.listing()
        listing["jobs"] = [_links(row) for row in listing["jobs"]]
        listing["config"] = service.configuration()
        return listing
    if path == "/annotation" and method == "POST":
        if not upload:
            raise ValueError("请选择音频文件")
        filename, payload = upload
        name = query.get("filename") or body.get("filename") or filename
        return _summary(_get_service().upload(io.BytesIO(payload), len(payload), name))
    match = _route.fullmatch(path)
    if not match:
        return None
    identity, action = match.groups()
    service = _get_service()
    if method == "GET":
        if action is None:
            return _summary(service.get(identity))
        if action == "audio.wav":
            return "audio/wav", service.audio_path(identity).read_bytes(), identity + ".wav"
        if action == "export.csv":
            return "text/csv; charset=utf-8", service.export(identity, "csv"), identity + ".csv"
        if action == "export.json":
            record = _links(json.loads(service.export(identity, "json")))
            data = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
            return "application/json; charset=utf-8", data, identity + ".json"
    if method == "POST":
        if action == "events":
            return _summary(service.save_events(identity, body))
        if action == "cancel":
            return _summary(service.cancel(identity))
    return None

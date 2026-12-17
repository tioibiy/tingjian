"""Exercise the mini program adapter, with temporary jobs and a real recording."""
import csv
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import annotation


def request(path="", body=None, upload=None, query=None):
    verb = "GET" if body is None and upload is None else "POST"
    return annotation.handle(verb, "/annotation" + path, query or {}, body or {}, upload)


class AnnotationTest(unittest.TestCase):
    def setUp(self):
        annotation.close()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        change = patch.multiple(annotation, JOBS=self.root / "jobs", ARCHIVE=self.root / "archive")
        change.start()
        self.addCleanup(change.stop)
        self.addCleanup(annotation.close)

    def test_bad_request(self):
        self.assertIsNone(request("/../../secrets"))
        with self.assertRaises(ValueError):
            request(upload=("../s.wav", b"x" * 100))
        self.assertEqual(request()["total_jobs"], 0)

    def test_manual_fallback_and_cancel(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(bytes(16000))
        raw = buf.getvalue()
        started = threading.Event()
        proceed = threading.Event()

        def no_model(_):
            started.set()
            proceed.wait(5)
            raise annotation.detector.ModelUnavailable("手动标注测试")

        with patch.object(annotation.detector, "load_model", no_model):
            first = "/" + request(upload=("manual.wav", raw))["id"]
            self.assertTrue(started.wait(5))
            second = "/" + request(upload=("queued.wav", raw))["id"]
            self.assertEqual(request(second + "/cancel", {})["status"], "cancelled")
            proceed.set()
            deadline = time.monotonic() + 5
            while request(first)["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.02)
            manual = request(first)
        self.assertEqual(manual["annotation_mode"], "manual_only")
        self.assertEqual(manual["manual_reason"], "手动标注测试")
        self.assertEqual(manual["events"], [])
        saved = request(first + "/events", {"revision": 0, "events": [
            dict(id="manual", label="静音", category="silence", start_seconds=0, end_seconds=1)
        ]})
        self.assertEqual(saved["events"][0]["source"], "human")

    def test_full_round_trip(self):
        path = next((annotation.ROOT / "runs" / "annotations").glob("annotation-*/input.wav"), None)
        if not path or not request()["config"]["automatic_available"]:
            self.skipTest("This integration check uses the local WAV example and PANNs model.")
        raw = path.read_bytes()
        record = request(upload=("tmp", raw), query={"filename": "雨林录音.wav"})
        route = "/" + record["id"]
        deadline = time.monotonic() + 150
        while record["status"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(0.2)
            record = request(route)
        self.assertEqual(record["status"], "completed", record.get("error"))
        self.assertEqual(record["annotation_mode"], "automatic")
        self.assertEqual(request()["jobs"][0]["filename"], "雨林录音.wav")
        self.assertEqual(request(route + "/audio.wav")[1], raw)
        fields = {"id", "label", "category", "display_name", "start_seconds", "end_seconds"}
        events = [{k: e[k] for k in fields} for e in record["events"]]
        print("Automatic proposals:", len(events), "duration:", record["duration_seconds"])
        for i in (1, 2):
            events.append(dict(id=f"manual-{i}", label=f"猫叫{i}", display_name=f"猫叫{i}",
                               category="animal", start_seconds=0, end_seconds=record["duration_seconds"]))
        payload = {"revision": record["revision"], "events": events}
        saved = request(route + "/events", payload)
        self.assertEqual(saved["revision"], 1)
        self.assertEqual(len(saved["events"]), len(events))
        with self.assertRaises(ValueError):
            request(route + "/events", payload)
        exported = json.loads(request(route + "/export.json")[1])
        self.assertEqual(exported["events"], saved["events"])
        self.assertEqual(exported["analysis"]["events"], record["events"])
        table = csv.DictReader(io.StringIO(request(route + "/export.csv")[1].decode("utf-8-sig")))
        self.assertEqual(sum(row["source"] == "human" for row in table), 2)
        annotation.close()
        self.assertEqual(request(route)["events"], saved["events"])

        # Simulate a pre-existing desktop recording. Editing it must leave the browser's job untouched.
        annotation.close()
        annotation.JOBS.rename(annotation.ARCHIVE)
        original_path = annotation.ARCHIVE / record["id"] / "job.json"
        before = original_path.read_bytes()
        self.assertEqual(request(route + "/audio.wav")[1], raw)
        removed = request(route + "/events", {"revision": saved["revision"], "events": []})
        annotation.close()
        self.assertEqual(request(route)["revision"], removed["revision"])
        self.assertEqual(request(route)["events"], [])
        self.assertEqual(original_path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()

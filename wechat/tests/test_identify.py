"""Recognition checks using the project's real clips, with an isolated task store."""
import hashlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import identify


def request(path="/identify", body=None, upload=None):
    method = "POST" if body is not None or upload is not None else "GET"
    return identify.handle(method, path, {}, body or {}, upload)


class RecognitionTest(unittest.TestCase):
    def setUp(self):
        identify.close()
        store = tempfile.TemporaryDirectory()
        self.addCleanup(store.cleanup)
        self.directory = Path(store.name)
        config = patch.object(identify, "JOBS", self.directory)
        config.start()
        self.addCleanup(config.stop)
        self.addCleanup(identify.close)

    def test_rejects_invalid_request(self):
        self.assertIsNone(request("/identify/../../README.md"))
        self.assertIsNone(request("/identify/example/../../README.md"))
        with self.assertRaises(ValueError):
            request(body={"animal": "dog", "breed": "other"}, upload=("test.wav", b""))
        with self.assertRaises(ValueError):
            request(body={"animal": "bird", "model": "../other"}, upload=("test.wav", b""))
        with self.assertRaises(ValueError):
            request(body={"animal": "cat"}, upload=("test.wav", b"invalid audio"))
        with self.assertRaises(ValueError):
            request(body={"example": "bird"}, upload=("test.wav", b"x"))
        self.assertFalse(list(self.directory.iterdir()))

    def test_catalogue(self):
        listing = request()
        self.assertEqual(len(listing["coverage"]), 34)
        for item in listing["coverage"]:
            self.assertIn("段", item["types"])
        for row in listing["jobs"]:
            self.assertEqual(row["kind"], "recognize")
            self.assertNotIn("_audio", row)
            self.assertEqual(row, request("/identify/" + row["id"]))
        self.assertFalse(list(self.directory.iterdir()))

    def test_offline(self):
        folder = identify.ROOT / "wechat/miniprogram/demo"
        for key in ("cat", "husky", "shiba", "bird"):
            record = json.loads((folder / (key + ".json")).read_text(encoding="utf-8"))
            self.assertTrue(record["offline"])
            self.assertEqual(record["status"], "completed")
            self.assertTrue(record["result"]["summary"])
            self.assertEqual(record["playback_info"]["sha256"],
                             identify.studio.digest(folder / (key + ".wav")))
            self.assertNotIn(str(identify.ROOT), str(record))

    def test_models(self):
        if not (identify.ROOT / ".venv-analysis/Scripts/python.exe").exists():
            self.skipTest("Install the local CPU models and recognition environment first.")
        for key in ("bird", "cat", "shiba", "husky", "original"):
            example = "bird" if key == "original" else key
            _, raw, name = request("/identify/example/" + example)
            if key == "original":
                row = request(body={"animal": "bird", "model": "original"}, upload=(name, raw))
            else:
                row = request(body={"example": example})
            url = "/identify/" + row["id"]
            deadline = time.monotonic() + 180
            while row["status"] in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(.2)
                row = request(url)
            self.assertEqual(row["status"], "completed", key)
            self.assertEqual(row["audio_info"]["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(request(row["audio_url"])[1], raw)
            data = json.loads(request(row["record_url"])[1])
            self.assertEqual(data["job"], row)
            if key != "original":
                self.assertTrue(row["audio_info"]["source"]["recording"].startswith("https://"))
            self.assertEqual(len(row["audio_info"]["waveform"]), 48)
            self.assertNotIn(str(identify.ROOT), str(data))
            self.assertTrue(row["result"]["summary"])
            if example == "bird":
                model = "original" if key == "original" else "soundscape"
                release = identify.read(identify.BIRD / "reports" / identify.MODELS[model])
                self.assertEqual(data["model_output"]["raw"]["model_sha256"], release["model_sha256"])
            identify.close()
            self.assertEqual(request(url), row)
            (self.directory / row["id"] / "source.audio").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                request(row["audio_url"])


if __name__ == "__main__":
    unittest.main()

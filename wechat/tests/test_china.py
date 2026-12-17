"""Exercise the removable-drive adapter without needing the user's drive."""
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import china


def get(path="/china", **query):
    return china.handle("GET", path, query, {}, None)


def wait():
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = get()
        if result["status"] != "indexing":
            return result
        time.sleep(0.02)
    raise AssertionError("The catalogue thread did not complete")


class TestChina(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "Bird_audio_in_China"
        self.catalogue = china.Catalogue(self.root)
        p = patch.object(china, "catalogue", self.catalogue)
        p.start()
        self.addCleanup(p.stop)
        self.audio = np.array([0.25] * 8000 + [-0.25] * 40000, dtype="float32")

    def test_unplug_and_remount(self):
        self.assertEqual(get()["status"], "indexing")
        self.assertEqual(wait()["status"], "unavailable")
        self.root.mkdir()
        sf.write(self.root / "Tragopan.89866585.wav", self.audio, 8000)
        self.assertEqual(get(refresh="1")["status"], "indexing")
        item = wait()["items"][0]
        self.assertEqual(item["name"], "Tragopan.89866585.wav")
        self.assertNotIn(":", item["folder"])
        self.assertRegex(item["id"], r"^[a-f0-9]{32}$")
        clip = f'/china/{item["id"]}/clip.wav'
        self.assertEqual(get(f'/china/{item["id"]}/info'), dict(duration=6, channels=1, sampleRate=8000))
        mime, data, name = get(clip, start="1")
        self.assertEqual(mime, "audio/wav")
        self.assertTrue(name.endswith(".wav"))
        samples, sr = sf.read(io.BytesIO(data))
        self.assertEqual(sr, 8000)
        np.testing.assert_array_equal(samples, self.audio[8000:])
        self.assertEqual(sf.info(io.BytesIO(get(clip, start="5.5")[1])).frames, 4000)
        for bad in ("inf", "-1", "nan", "6", "5.99", "1e9999", "a"):
            with self.assertRaises(ValueError):
                get(clip, start=bad)

    def test_filter_pagination_and_skips(self):
        (self.root / "A").mkdir(parents=True)
        (self.root / ".git").mkdir()
        sf.write(self.root / ".git" / "ignore.wav", self.audio, 8000)
        for i in range(13):
            sf.write(self.root / "A" / f"Abroscopus.33700{i:02d}.wav", self.audio[:800], 8000)
        pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"1" * 64 + b"\nsize 138271\n"
        (self.root / "pointer.wav").write_bytes(pointer)
        (self.root / "empty.wav").write_bytes(b"")
        (self.root / "birds_list.json").write_text(json.dumps({"Parus major": "大山雀"}))
        sf.write(self.root / "Parus_major.flac", self.audio, 8000)
        result = wait()
        self.assertIn("1 个 Git LFS", result["message"])
        self.assertEqual(result["total"], 14)
        self.assertEqual(len(result["items"]), 10)
        self.assertEqual(get(q="Abroscopus.3370001.wav")["total"], 1)
        self.assertEqual(get(q="大山雀")["total"], 1)
        result = get(q="ABROSCOPUS", page="2")
        self.assertEqual(result["pages"], 2)
        self.assertEqual(result["total"], 13)
        self.assertEqual(len(result["items"]), 3)
        self.assertEqual(get(q="Unknown")["items"], [])
        with self.assertRaises(ValueError):
            get(page="-1")
        with self.assertRaises(ValueError):
            get(q="a" * 101)

    def test_guard(self):
        self.root.mkdir()
        outside = self.root.parent / "outside.wav"
        sf.write(outside, self.audio, 8000)
        self.catalogue._build()
        self.assertIsNone(get("/china/../outside.wav/clip.wav"))
        self.assertIsNone(china.handle("POST", "/china", {}, {}, None))
        identifier = "4" * 32
        route = f"/china/{identifier}/clip.wav"
        with self.assertRaises(KeyError):
            get(route)
        # Even a corrupted in-memory index cannot select a parent or absolute path.
        for rel in ("../outside.wav", str(outside)):
            self.catalogue.rows[identifier] = (rel, "")
            with self.assertRaises(ValueError):
                get(route)

    def test_real_bird_clip(self):
        source = Path(__file__).resolve().parents[2] / "bird-call-lab/data/ceb/crops/CEB-XC817770-ann14572.flac"
        if not source.is_file():
            self.skipTest("Local CEB recording unavailable")
        self.root.mkdir()
        (self.root / source.name).write_bytes(source.read_bytes())
        item = wait()["items"][0]
        info = sf.info(io.BytesIO(get(f'/china/{item["id"]}/clip.wav')[1]))
        self.assertEqual(info.subtype, "PCM_16")
        self.assertEqual(info.frames, min(sf.info(source).frames, info.samplerate * 5))


if __name__ == "__main__":
    unittest.main()

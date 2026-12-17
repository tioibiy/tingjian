"""Verify the frozen public listening panels without modifying any grading records."""
import io
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from backend import review


class ReviewTests(unittest.TestCase):
    def test_offline_audio_matches_online(self):
        data, _ = review.panel("codec")
        for clip in data["items"][-1]["clips"]:
            path = HERE.parent / "miniprogram" / "demo" / ("codec_" + clip["trial_id"] + ".wav")
            _, wave, _ = review.handle("GET", clip["src"], {}, {}, None)
            self.assertEqual(path.read_bytes(), wave)

    def test_public_lists(self):
        cases = {"priority": (234, 234), "full": (250, 250), "rare": (132, 136),
                 "codec": (6, 12), "paired": (48, 96), "lora": (62, 372), "soundscape": (2, 2)}
        for kind, counts in cases.items():
            with self.subTest(kind=kind):
                data, files = review.panel(kind)
                self.assertEqual((len(data["items"]), len(files)), counts)
                self.assertTrue(all(isinstance(src, bytes) or src.is_file() for src, _ in files))
                public = json.dumps(data)
                self.assertNotIn("organizer_key", public)
                self.assertNotIn("private/", public)
                self.assertNotIn("source_archive_member", public)
                self.assertNotIn("School", public)
                self.assertNotIn('"split": "test"', public)
                mime, audio, _ = review.handle("GET", f"/review/{kind}/0.wav", {}, {}, None)
                self.assertEqual(mime, "audio/wav")
                self.assertEqual(sf.info(io.BytesIO(audio)).subtype, "PCM_16")

    def test_only_manifest_media(self):
        for path in ("/review/codec/12.wav", "/review/rare/-1.wav", "/review/unknown",
                     "/review/lora/../../organizer_key.json", "/review/codec/00000.wav/.."):
            self.assertIsNone(review.handle("GET", path, {}, {}, None))
        self.assertIsNone(review.handle("POST", "/review/codec", {}, {}, None))
        with self.assertRaises(ValueError):
            review._file(review.FSD / "audio", "../other.wav")
        with self.assertRaises(ValueError):
            review._audio(b"tampered", "f" * 64)

    @unittest.skipUnless(shutil.which("node"), "Node is needed for mini program review logic")
    def test_native_exports(self):
        panels = {kind: review.panel(kind)[0] for kind in review.KINDS}
        run = subprocess.run(["node", str(HERE / "review_page.js")],
                             input=json.dumps(panels), capture_output=True, encoding="utf8")
        self.assertEqual(run.returncode, 0, run.stderr)
        record = json.loads(run.stdout)["reviews"][0]
        # Have the original training tool validate the in-memory export. Never write this fixture.
        sys.path.insert(0, str(review.ROOT / "tools"))
        from prepare_generation_data_v3 import approved_crop
        row = next(x for x in review._lines(review.FSD / "available_candidates.jsonl")
                   if x["audio_id"] == record["audio_id"])
        self.assertEqual(approved_crop(row, record), (record["start_seconds"], record["end_seconds"], record["caption"]))


if __name__ == "__main__":
    unittest.main()

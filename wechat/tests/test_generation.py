"""Exercise native generation routes without touching existing task records."""
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import generation as g


def call(route, data=None, **query):
    return g.handle("GET" if data is None else "POST", "/generation/" + route, query, data or {}, None)


class GenerationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        g._instance = g.Generation(self.temporary.name, archive=False)
        self.addCleanup(g.close)

    def test_configuration_and_validation(self):
        config = call("config")
        self.assertEqual(len(config["labels"]), 13)
        self.assertEqual(len(config["cat_emotions"]), 10)
        self.assertEqual(len(config["scenarios"]), 4)
        self.assertEqual(config["max_seconds"], 120)
        self.assertIsNone(call("jobs/../../run.json"))
        self.assertIsNone(call("compare/strength/4/../source.wav"))
        self.assertIsNone(call("compare/main/1/audioXwav"))
        for data in [
            dict(label="frog", duration_seconds=121), dict(label="horse", seed=-1),
            dict(label="cat", config="somewhere"), dict(label="dog", description="x"*401),
            dict(condition={"animal": "cat", "context": "F"}, duration_seconds=6),
            dict(condition={"animal": "cat", "context": "B"}, strength=.2),
            dict(condition={"animal": "dog", "breed": "unknown"}),
        ]:
            with self.assertRaises(ValueError):
                call("jobs", data)
        with self.assertRaises(ValueError):
            call("jobs", seed="abc")

    def test_queue_pair_filter_cancel(self):
        with patch.object(g._instance.pools["generate"], "submit") as submit:
            pair = call("jobs", {"condition": {"animal": "dog", "breed": "shiba", "arousal": "High", "valence": "Positive"},
                                 "seed": 0, "duration_seconds": 2, "variant": "both"})["ids"]
            self.assertEqual(len(pair), 2)
            first = call("jobs/" + pair[0])
            self.assertEqual(first["request"]["variant"], "base")
            self.assertEqual(first["identify"], {"kind": "dog", "breed": "shiba"})
            cat = call("jobs", {"condition": {"animal": "cat", "emotion": "Happy"}, "seed": 0})["ids"][0]
            self.assertNotIn("identify", call("jobs/" + cat))
            frog = call("jobs", dict(label="frog", scenario="spaced", seed=2, description="quiet", duration_seconds=120))["ids"][0]
            self.assertIn("quiet", call("jobs/" + frog)["task"]["prompt"])
            self.assertEqual(submit.call_count, 4)
            self.assertEqual(call("jobs", seed="0", label="dog")["matched"], 2)
            self.assertEqual(call("jobs", model=first["model_id"])["matched"], 1)
            self.assertEqual(call("jobs")["active"], 4)
            call("jobs/" + frog + "/cancel", {})
            self.assertEqual(call("jobs/" + frog)["status"], "cancelled")
            self.assertEqual(call("jobs")["active"], 3)
            with self.assertRaises(ValueError):
                call("jobs/" + frog + "/cancel", {})

    def test_original_study_panels(self):
        for profile, groups, distinct in [("main", 42, 84), ("pilot", 20, 40), ("strength", 62, 310)]:
            base = "compare/" + profile
            panel = call(base)
            self.assertEqual(len(panel["groups"]), groups)
            self.assertEqual(panel["count"], distinct)
            original = call(base + "/0/source.wav")
            playback = call(base + "/0/audio.wav")
            self.assertEqual(original[0], "audio/wav")
            self.assertEqual(sf.info(io.BytesIO(playback[1])).subtype, "PCM_16")
            self.assertEqual(sf.info(io.BytesIO(original[1])).frames, sf.info(io.BytesIO(playback[1])).frames)
            self.assertTrue(json.loads(call(base + "/record.json")[1]))

    def test_readonly_history(self):
        g._instance._index()
        self.assertFalse(g._instance.archive_error)
        listing = call("jobs")
        self.assertGreaterEqual(listing["total"], 303)
        self.assertEqual(len(listing["jobs"]), 12)
        self.assertNotEqual(listing["jobs"][0]["id"], call("jobs", offset="12")["jobs"][0]["id"])
        for label in ("dog", "frog", "cat", "songbird"):
            jobs = call("jobs", label=label)["jobs"]
            job = next(r for r in jobs if r["status"] == "completed")
            record = call("jobs/" + job["id"])
            self.assertEqual(len(record["wave"]), 72)
            self.assertEqual(record["label"], label)
            self.assertTrue(json.loads(call("jobs/" + job["id"] + "/record.json")[1]))
            self.assertEqual(call("jobs/" + job["id"] + "/audio.wav")[1][:4], b"RIFF")


if __name__ == "__main__":
    unittest.main()

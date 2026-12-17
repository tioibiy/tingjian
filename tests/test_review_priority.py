"""Verify ranking, isolation and compatibility with the human-gated exporter."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_review_priority as queue

LABELS = ["cat", "dog", "speech", "music"]


class PriorityTests(unittest.TestCase):
    def test_speech_music_or_other_animal_penalty(self):
        for index in range(1, 4):
            frames = np.zeros((20, 4))
            frames[:, 0] = .8
            frames[:10, index] = .6
            best = queue.windows(frames, LABELS, "cat", 6.4)[0]
            self.assertEqual((best["start_seconds"], best["end_seconds"]), (3.2, 6.4))
            self.assertAlmostEqual(best["score"], .8)

    def test_short_clip_and_partial_final_bin(self):
        w = queue.windows([[.8, 0, 0, 0], [.2, 0, 0, 0]], LABELS, "cat", .40001)[0]
        self.assertAlmostEqual(w["target_mean"], .68)
        self.assertEqual(w["end_seconds"], .4)
        self.assertEqual(queue.windows([[0]*4], LABELS, "cat", .299), [])

    def test_bad_time_grid_and_nonfinite_rejected(self):
        for values, duration in (([0]*4, 1.5), ([float("nan")]*4, .32)):
            with self.assertRaises(ValueError):
                queue.windows([values], LABELS, "cat", duration)

    def test_first_batch_prefers_distinct_uploaders_and_pcm(self):
        rows = [dict(audio_id=str(i), label=animal, split="train", score=1-i/100,
                     candidate_author_group=author, source_pcm_sha256=pcm)
                for i, (animal, author, pcm) in enumerate([
                    ("cat", "A", "1"), ("cat", "A", "2"), ("cat", "B", "3"),
                    ("cat", "B", "3"), ("dog", "C", "4"), ("dog", "D", "5")])]
        first = queue.prioritize(rows, {"train": 2})
        self.assertEqual(len(first), 5)
        self.assertEqual(len({r["candidate_author_group"] for r in first[:4]}), 4)
        self.assertEqual([r["first_batch"] for r in first], [True]*4+[False])

    def test_test_split_cannot_enter(self):
        with patch.object(queue.source, "load_jsonl", return_value=[{"split": "test"}]):
            with self.assertRaisesRegex(ValueError, "split"):
                queue.inputs()

    def test_changed_source_rejected(self):
        with patch.object(queue.annotation, "sha256", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "Audio changed"):
                queue.checked_path({"audio_id": "fixture", "audio_relpath": "audio/x.wav", "sha256": "old"})

    @unittest.skipUnless((queue.DATA / "priority_queue.jsonl").exists(), "Local priority queue required")
    def test_local_sources_hashes_bounds_and_split(self):
        available = {r["audio_id"]: r for r in queue.inputs() if r["automatic_technical_checks_passed"]}
        rows = queue.source.load_jsonl(queue.DATA / "priority_queue.jsonl")
        queue.source.audit_isolation(rows)
        self.assertEqual(len({r["source_pcm_sha256"] for r in rows}), len(rows))
        first = [r for r in rows if r["first_batch"]]
        self.assertEqual(first, rows[:26])
        self.assertEqual(len({r["candidate_author_group"] for r in first}), 26)
        for split, quota in queue.QUOTAS.items():
            for animal in queue.ANIMALS:
                self.assertEqual(sum(r["label"] == animal and r["split"] == split for r in first), quota)
        for r in rows:
            record = available[r["audio_id"]]
            self.assertEqual(r["sha256"], record["sha256"])
            queue.checked_path(r)
            self.assertTrue(0 <= r["start_seconds"] < r["end_seconds"] <= record["duration_seconds"])
            self.assertTrue(.3 <= r["end_seconds"]-r["start_seconds"] <= 5)
            self.assertFalse({"decision", "reviewer", "caption", "naturalness"} & r.keys())

    @unittest.skipUnless(shutil.which("node"), "Node required for the offline UI test")
    def test_mock_page_review_export(self):
        command = ["node", str(Path(__file__).with_suffix(".js"))]
        example = json.loads(subprocess.check_output(command, encoding="utf-8"))
        self.assertEqual(example["schema"], "generation-quality-human-review-v3")
        self.assertEqual(len(example["reviews"]), 2)
        yes, no = example["reviews"]
        row = {"split": "train", "label": "cat", "audio_id": "fake0", "sha256": "hash0",
               "duration_seconds": 4., "automatic_technical_checks_passed": True}
        self.assertEqual(queue.source.approved_crop(row, yes), (.32, 3.52, "fixture description"))
        self.assertIsNone(queue.source.approved_crop(dict(row, sha256="hash1"), no))


if __name__ == "__main__":
    unittest.main()

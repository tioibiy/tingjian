import importlib.util
import json
import math
import struct
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice import annotation as a


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="annotation_", dir=ROOT / "tests")
        self.root = Path(self.temp.name)
        self.wav = self.root / "source.wav"
        with wave.open(str(self.wav), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(b"\x00\x00" * 16000)
        self.config = a.load_config(ROOT / "configs/annotation_panns.json")

    def tearDown(self):
        self.temp.cleanup()

    def test_manual_only_preserves_original_and_has_no_fabricated_events(self):
        before = self.wav.read_bytes()
        with patch.object(a, "load_model", side_effect=a.ModelUnavailable("missing")):
            result = a.analyze_audio(self.wav, self.root / "output")
        self.assertEqual(result["annotation_mode"], "manual_only")
        self.assertFalse(result["automatic_annotation_available"])
        self.assertEqual(result["events"], [])
        self.assertEqual((self.root / "output/audio.wav").read_bytes(), before)
        self.assertEqual(self.wav.read_bytes(), before)
        self.assertFalse(result["method"]["human_review_completed"])

    def test_corrupt_wav_never_becomes_manual_success(self):
        self.wav.write_bytes(self.wav.read_bytes()[:-3])
        with self.assertRaises(ValueError):
            a.analyze_audio(self.wav, self.root / "output")
        self.assertFalse((self.root / "output/annotation.json").exists())

    def test_float_nan_rejected_before_model(self):
        samples = struct.pack("<ff", .1, float("nan"))
        fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
        body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(samples)) + samples
        self.wav.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        with self.assertRaisesRegex(ValueError, "NaN"):
            a.analyze_audio(self.wav, self.root / "output")

    def test_cancel_does_not_publish_completed_annotation(self):
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(a.AnnotationCancelled):
            a.analyze_audio(self.wav, self.root / "output", cancel_event=cancelled)
        self.assertFalse((self.root / "output/annotation.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy unavailable")
    def test_overlapping_classes_are_preserved_and_unknown_is_not_probability(self):
        import numpy as np
        scores = np.zeros((100, len(self.config["taxonomy"])), dtype=np.float32)
        scores[10:60, 0] = .8
        scores[40:90, 1] = .9
        events = a.segment_scores(scores, 1, self.config, np.ones(32000) * .01)
        dog, cat = [event for event in events if event["source"] == "model"]
        self.assertEqual((dog["start_seconds"], dog["end_seconds"]), (.1, .6))
        self.assertEqual((cat["start_seconds"], cat["end_seconds"]), (.4, .9))
        self.assertLess(cat["start_seconds"], dog["end_seconds"])
        silent_scores = np.zeros_like(scores)
        unknown = a.segment_scores(silent_scores, 1, self.config, np.ones(32000) * .01)[0]
        self.assertEqual(unknown["label"], "unknown")
        self.assertIsNone(unknown["score"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy unavailable")
    def test_hysteresis_rejects_weak_only_and_clamps_end(self):
        import numpy as np
        scores = np.zeros((103, len(self.config["taxonomy"])), dtype=np.float32)
        scores[:40, 0] = .2
        scores[70:, 1] = .8
        events = a.segment_scores(scores, 1.025, self.config)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["label"], "cat")
        self.assertEqual(events[0]["end_seconds"], 1.025)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy unavailable")
    def test_invalid_nonfinite_or_wrong_length_score_matrix_rejected(self):
        import numpy as np
        scores = np.zeros((100, len(self.config["taxonomy"])))
        scores[1, 2] = float("nan")
        with self.assertRaises(ValueError):
            a.segment_scores(scores, 1, self.config)
        with self.assertRaises(ValueError):
            a.segment_scores(np.zeros((99, scores.shape[1])), 1, self.config)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy unavailable")
    def test_fractional_44100hz_tail_never_exceeds_duration_for_any_event_kind(self):
        import numpy as np
        from animal_voice.web import validate_events
        duration = 44101 / 44100
        scores = np.zeros((101, len(self.config["taxonomy"])), dtype=np.float32)
        for values, waveform in ((scores + .8, None), (scores, np.ones(32001) * .01), (scores, np.zeros(32001))):
            events = a.segment_scores(values, duration, self.config, waveform)
            self.assertTrue(events)
            self.assertTrue(all(event["end_seconds"] <= duration for event in events))
            editable = [{key: event[key] for key in ("id", "start_seconds", "end_seconds", "label", "display_name", "category")} for event in events]
            validate_events(editable, duration)


if __name__ == "__main__":
    unittest.main()

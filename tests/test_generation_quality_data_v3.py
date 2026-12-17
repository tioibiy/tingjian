"""Behavioral checks for source isolation and human-gated generation data."""
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("generation_quality_data_v3", ROOT / "tools/prepare_generation_data_v3.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class QualityDataTests(unittest.TestCase):
    def source(self):
        return {"audio_id": "fsd50k-1", "source_id": "1", "sha256": "abc", "label": "cat", "split": "train",
                "candidate_author_group": "freesound-uploader:a", "duration_seconds": 6., "automatic_technical_checks_passed": True}

    def review(self):
        return {"audio_id": "fsd50k-1", "source_sha256": "abc", "decision": "accept", "target_confirmed": True,
                "observed_animal": "cat", "call_type": "purr", "naturalness": 4, "speech_contamination": 0,
                "music_contamination": 0, "start_seconds": .5, "end_seconds": 4.5,
                "caption": "A cat purring steadily.", "reviewer": "test-fixture", "reviewed_at": "2026-12-07T00:00:00Z"}

    def test_pending_review_does_not_produce_training_item(self):
        review = self.review()
        review["decision"] = "pending"
        self.assertIsNone(module.approved_crop(self.source(), review))

    def test_source_hash_binds_review(self):
        review = self.review()
        review["source_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            module.approved_crop(self.source(), review)

    def test_test_split_is_held_out(self):
        row = self.source()
        row["split"] = "test"
        with self.assertRaisesRegex(ValueError, "evaluation"):
            module.approved_crop(row, self.review())

    def test_blank_or_boolean_quality_scores_are_rejected(self):
        for field in ("naturalness", "speech_contamination", "music_contamination"):
            for value in ("", False, None):
                review = self.review()
                review[field] = value
                with self.assertRaises(ValueError):
                    module.approved_crop(self.source(), review)

    def test_mismatched_animal_and_missing_type_rejected(self):
        for field, value in (("observed_animal", "dog"), ("call_type", "")):
            review = self.review()
            review[field] = value
            with self.assertRaises(ValueError):
                module.approved_crop(self.source(), review)

    def test_crop_bounds_and_length(self):
        for start, end in ((-1, 2), (0, 6), (1, 1.1), (float("nan"), 2)):
            review = self.review()
            review.update(start_seconds=start, end_seconds=end)
            with self.assertRaises(ValueError):
                module.approved_crop(self.source(), review)

    def test_author_and_pcm_cross_split_leakage(self):
        a = self.source()
        b = dict(a, audio_id="fsd50k-2", source_id="2", split="validation")
        with self.assertRaisesRegex(ValueError, "author"):
            module.audit_isolation([a, b])
        a["source_pcm_sha256"] = "same"
        b.update(candidate_author_group="freesound-uploader:b", source_pcm_sha256="same")
        with self.assertRaisesRegex(ValueError, "pcm"):
            module.audit_isolation([a, b])

    def test_low_frequency_purr_like_wave_remains_eligible(self):
        rate = 44100
        audio = .1*np.sin(2*np.pi*60*np.arange(rate)/rate)
        buffer = io.BytesIO()
        sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
        quality = module.analyze_wave(buffer.getvalue())
        self.assertTrue(quality["automatic_technical_checks_passed"])
        self.assertLess(quality["spectral_energy_99pct_hz"], 100)

    def test_export_respects_manual_crop_and_trainer_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "original.wav"
            rate = 44100
            sf.write(path, .1*np.sin(2*np.pi*500*np.arange(rate*6)/rate), rate, subtype="PCM_16")
            row = self.source()
            row.update(path=str(path), sha256=module.digest(path.read_bytes()), source_pcm_sha256="fixture-source",
                       author="a", license="CC0")
            module.write_jsonl(output / "available_candidates.jsonl", [row])
            review = self.review()
            review["source_sha256"] = row["sha256"]
            module.write_json(output / "reviews.json", {"reviews": [review]})
            module.export_reviewed(SimpleNamespace(output=output, report=output / "reports", reviews=output / "reviews.json"))
            result = module.load_jsonl(output / "reviewed_combined.jsonl")
            self.assertEqual(len(result), 1)
            audio, actual_rate = sf.read(result[0]["path"], always_2d=True)
            self.assertEqual(actual_rate, 44100)
            self.assertEqual(audio.shape, (4*44100, 2))
            self.assertEqual(result[0]["frames"], 4*44100)
            self.assertEqual(result[0]["prompt"], review["caption"])
            self.assertTrue(result[0]["manually_verified"])
            for field in ("path", "sha256", "audio_id", "author", "label", "prompt", "license"):
                self.assertTrue(result[0][field])
            self.assertEqual(module.load_jsonl(output / "reviewed_balanced.jsonl"), [])

    def test_silent_reviewed_crop_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "original.wav"
            rate = 44100
            source = np.concatenate([np.zeros(3*rate), .1*np.sin(2*np.pi*500*np.arange(3*rate)/rate)])
            sf.write(path, source, rate, subtype="PCM_16")
            row = self.source()
            row.update(module.analyze_wave(path.read_bytes()))
            self.assertTrue(row["automatic_technical_checks_passed"])
            row.update(path=str(path), sha256=module.digest(path.read_bytes()), author="a", license="CC0")
            module.write_jsonl(output / "available_candidates.jsonl", [row])
            review = self.review()
            review.update(source_sha256=row["sha256"], start_seconds=0, end_seconds=2)
            module.write_json(output / "reviews.json", {"reviews": [review]})
            with self.assertRaisesRegex(ValueError, "crop fails technical"):
                module.export_reviewed(SimpleNamespace(output=output, report=output / "reports", reviews=output / "reviews.json"))
            self.assertFalse((output / "reviewed_combined.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
TEST_TMP = Path(__file__).resolve().parents[1] / ".test-tmp"
TEST_TMP.mkdir(exist_ok=True)

from birdcall.features import FeatureConfig, FeatureExtractor
from birdcall.inference import predict_audio
from birdcall.model import BirdClassifier, ModelConfig, select_rejection_threshold
from birdcall.training import _metrics, finalize_test, load_manifest, manifest_identity, train


class ModelTests(unittest.TestCase):
    def test_no_missing_type_negative_and_advanced_type_support(self):
        rng = np.random.default_rng(10)
        records, features = [], []
        for i in range(30):
            sp, kind = i % 2, (i // 2) % 3
            records.append({"id": str(i), "species": ["Species alpha", "Species beta"][sp],
                            "types": [["song"], ["alarm call"], []][kind], "recorder": f"r{i}"})
            features.append([sp * 5, kind * 5, rng.normal(scale=.1)])
        model = BirdClassifier(ModelConfig(min_train_count=2, min_train_groups=2)).fit(features, records)
        self.assertEqual(set(model.type_classes), {"song", "alarm call"})
        self.assertEqual(model.training_policy["type_excluded_count"], 10)
        self.assertNotIn("call", model.type_classes)
        scores = model.scores(features)
        self.assertEqual(scores["type"].shape, (30, 2))
        np.testing.assert_allclose(scores["type"].sum(axis=1), 1)

    def test_support_counts_independent_recorders_not_crop_count(self):
        rows = [{"id": str(i), "species": "Species alpha", "types": ["begging call"],
                 "recorder": "one recorder", "source_group": "one original"} for i in range(100)]
        with self.assertRaisesRegex(ValueError, "No class meets"):
            BirdClassifier().fit(np.ones((100, 3)), rows)

    def test_validation_threshold_rejects_low_scores_and_unachievable_target(self):
        scores = np.array([[.9, .1], [.8, .2], [.45, .55], [.4, .6]])
        threshold, audit = select_rejection_threshold(scores, ["song", "song", "song", "song"],
                                                       ["song", "call"], target_accuracy=1, min_accepted=2)
        self.assertEqual(threshold, .8)
        self.assertEqual(audit["accepted_count"], 2)
        threshold, audit = select_rejection_threshold(scores, ["call"] * 4,
                                                       ["song", "call"], target_accuracy=1, min_accepted=4)
        self.assertGreater(threshold, 1)
        self.assertEqual(audit["status"], "reject_all")

    def test_confusion_matrix_preserves_unknown_failures(self):
        result = _metrics(["song", "call"], ["unknown", "unknown"], [])
        self.assertEqual(np.asarray(result["confusion_matrix"]).sum(), 2)
        self.assertEqual(result["accuracy"], 0)

    def test_short_audio_features_finite_and_cache_bound_to_content(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temporary:
            root = Path(temporary)
            path = root / "sample.wav"
            rate = 16000
            sf.write(path, np.sin(np.arange(1600) * 2 * np.pi * 1200 / rate).astype(np.float32) * .1, rate)
            extractor = FeatureExtractor(FeatureConfig(kind="logmel", max_chunks=2))
            before, audit = extractor.extract_file(path, cache_directory=root / "cache")
            self.assertTrue(np.isfinite(before).all())
            self.assertEqual(audit["window_count"], 1)
            repeated, _ = extractor.extract_file(path, cache_directory=root / "cache")
            np.testing.assert_array_equal(before, repeated)
            sf.write(path, np.sin(np.arange(1600) * 2 * np.pi * 3000 / rate).astype(np.float32) * .1, rate)
            changed, changed_audit = extractor.extract_file(path, cache_directory=root / "cache")
            self.assertNotEqual(audit["audio_sha256"], changed_audit["audio_sha256"])
            self.assertFalse(np.allclose(before, changed))

    def test_end_to_end_train_freeze_finalize_once_and_silence_rejection(self):
        # Synthesized tones exercise engineering contracts only. Their numerical
        # accuracy is never used as bird-recognition evidence.
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temporary:
            root, rows = Path(temporary), []
            rate = 16000
            rng = np.random.default_rng(5)
            for recorder in range(9):
                for species in range(2):
                    for kind in range(2):
                        record_id = f"r{recorder}-s{species}-t{kind}"
                        t = np.arange(3200) / rate
                        tone = .2 * np.sin(2 * np.pi * (1500 + species * 3000 + kind * 400) * t)
                        waveform = tone + rng.normal(0, .001, len(tone))
                        sf.write(root / f"{record_id}.wav", waveform, rate)
                        rows.append({"id": record_id, "species": ["Species alpha", "Species beta"][species],
                                     "types": [["song"], ["contact call"]][kind], "recorder": f"recorder-{recorder}",
                                     "audio_path": f"{record_id}.wav"})
            manifest = root / "manifest.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            report = train(manifest, root / "run", project_root=root, regularizations=(.1, 1),
                           min_train_count=2, min_train_groups=2, min_accepted=2, progress=lambda _: None)
            self.assertEqual(report["test"]["status"], "not_evaluated")
            self.assertTrue((root / "run/effective_manifest.jsonl").is_file())
            test = finalize_test(manifest, root / "run", project_root=root, progress=lambda _: None)
            self.assertEqual(test["status"], "final_evaluation_complete")
            self.assertFalse(test["selection_uses_test"])
            with self.assertRaisesRegex(RuntimeError, "already has"):
                finalize_test(manifest, root / "run", project_root=root, progress=lambda _: None)
            sf.write(root / "silence.wav", np.zeros(rate), rate)
            prediction = predict_audio(root / "run/model.joblib", root / "silence.wav")
            self.assertEqual(prediction["species"]["label"], "unknown")
            self.assertIn("near_silent_audio", prediction["type"]["abstention_reasons"])

    def test_audio_hash_and_label_mask_are_frozen(self):
        rows = [{"id": "a", "species": "Species alpha", "types": ["song"], "sha256": "abc"}]
        changed = [dict(rows[0], unmapped_types=["not understood"])]
        self.assertNotEqual(manifest_identity(rows), manifest_identity(changed))
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temporary:
            root = Path(temporary)
            sf.write(root / "x.wav", np.zeros(1600), 16000)
            record = {"id": "x", "species": "Species alpha", "types": ["song"], "audio_path": "x.wav", "sha256": "wrong"}
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                load_manifest(manifest, project_root=root)


if __name__ == "__main__":
    unittest.main()

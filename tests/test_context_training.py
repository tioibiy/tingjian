"""Checks for the supervised-context experiment's leakage and numeric contracts."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from animal_voice.context_training import (
    ACOUSTIC_FEATURE_NAMES, CLASS_ORDER, ROOT, acoustic_features, build_protocol,
    classification_metrics, fit_head, fit_temperature, head_logits,
    owner_equal_weights, predict_saved_head, probabilities_from_logits,
    save_head, validate_group_splits,
)


class ContextTrainingTests(unittest.TestCase):
    def test_audio_features_are_finite_and_preserve_native_duration_and_rms(self):
        for sample_rate in (8000, 16000):
            samples = (0.25 * np.sin(2 * np.pi * 400 * np.arange(sample_rate) / sample_rate)).astype(np.float32)
            values = acoustic_features(samples, sample_rate)
            self.assertEqual(values.shape, (83,))
            self.assertEqual(len(ACOUSTIC_FEATURE_NAMES), 83)
            self.assertTrue(np.isfinite(values).all())
            self.assertAlmostEqual(float(values[-4]), 1.0)
            self.assertAlmostEqual(float(values[-2]), 0.25 / np.sqrt(2), places=6)
            np.testing.assert_allclose(values, acoustic_features(np.column_stack([samples, samples]), sample_rate))
        self.assertTrue(np.isfinite(acoustic_features(np.zeros(9000), 8000)).all())
        with self.assertRaises(ValueError):
            acoustic_features([0., float("nan")], 8000)

    def test_owner_weights_equalize_groups_and_metrics_match_known_cases(self):
        weights = owner_equal_weights(["a", "a", "b"])
        np.testing.assert_equal(weights, [0.5, 0.5, 1.0])
        perfect = classification_metrics([0, 1, 2], np.eye(3))
        for key in ("macro_f1", "balanced_accuracy", "accuracy"):
            self.assertAlmostEqual(perfect[key], 1.0)
        for key in ("log_loss", "brier_score", "ece"):
            self.assertAlmostEqual(perfect[key], 0.0)
        uniform = classification_metrics([0, 1, 2], np.ones((3, 3)) / 3)
        self.assertAlmostEqual(uniform["balanced_accuracy"], 1/3)
        self.assertAlmostEqual(uniform["macro_f1"], 1/6)
        self.assertAlmostEqual(uniform["log_loss"], np.log(3))
        self.assertAlmostEqual(uniform["brier_score"], 2/3)
        self.assertAlmostEqual(uniform["ece"], 0.0)
        with self.assertRaises(ValueError):
            classification_metrics([0], [[1., 1., 1.]])

    def test_temperature_uses_supplied_oof_and_cannot_worsen_its_objective(self):
        logits = np.array([[12., 0., -2.], [12., 0., -2.], [-2., 12., 0.], [-2., 12., 0.], [0., -2., 12.], [0., -2., 12.]])
        temperature, record = fit_temperature(logits, np.array([0, 1, 1, 2, 2, 0]), np.array(["a", "a", "b", "b", "c", "c"]))
        self.assertGreater(temperature, 1.0)
        self.assertLessEqual(record["after_log_loss"], record["before_log_loss"])
        self.assertEqual(record["fit_groups"], 3)
        np.testing.assert_equal(probabilities_from_logits(logits).argmax(1), probabilities_from_logits(logits, temperature).argmax(1))

    def test_split_validator_rejects_identity_leak_even_with_different_groups(self):
        rows = [{"owner_component": f"g{i//3}", "cat_id": f"c{i//3}", "owner_id": f"o{i//3}", "context_code": CLASS_ORDER[i%3]} for i in range(6)]
        splits = [(np.array([0, 1, 2]), np.array([3, 4, 5])), (np.array([3, 4, 5]), np.array([0, 1, 2]))]
        validate_group_splits(rows, splits)
        rows[3]["cat_id"] = rows[0]["cat_id"]
        with self.assertRaisesRegex(ValueError, "cat_id"):
            validate_group_splits(rows, splits)

    def test_head_export_reloads_without_pickle_and_keeps_train_only_scaler(self):
        rng = np.random.default_rng(541)
        train = rng.normal(size=(45, 4)).astype(np.float32)
        labels = np.tile(np.arange(3), 15)
        config = {"classifier": {"solver": "lbfgs", "max_iter": 1000, "tol": 1e-8}, "optimizer_seed": 15}
        scaler, estimator = fit_head(train, labels, {"C": 0.1, "class_weight": None}, config)
        heldout = train[:3] + 1000
        np.testing.assert_allclose(scaler.mean_, train.astype(np.float64).mean(axis=0), atol=1e-14)
        expected = probabilities_from_logits(head_logits(scaler, estimator, heldout), 2.0)
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as temporary:
            directory = Path(temporary)
            save_head(directory, "head", scaler, estimator, 2.0, {"feature_family": "test"})
            np.testing.assert_allclose(predict_saved_head(directory / "head.npz", heldout), expected, rtol=1e-12, atol=1e-12)
            with self.assertRaises(FileExistsError):
                save_head(directory, "head", scaler, estimator, 2.0, {})
            metadata = json.loads((directory / "head.json").read_text())
            metadata["model_sha256"] = "0" * 64
            (directory / "head.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "hash"):
                predict_saved_head(directory / "head.npz", heldout)

    def test_actual_protocol_covers_439_once_and_excludes_known_exact_crop(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as temporary:
            config, rows, protocol = build_protocol(ROOT / "configs/context_training_v1.json", Path(temporary) / "experiment")
            self.assertEqual(len(rows), 439)
            self.assertEqual(protocol["group_count"], 11)
            self.assertNotIn("I_BAC01_MC_MN_SIM01_102.wav", protocol["included_filenames"])
            self.assertEqual([len(fold["test_filenames"]) for fold in protocol["outer_folds"]], [187, 68, 69, 58, 57])
            all_test = [name for fold in protocol["outer_folds"] for name in fold["test_filenames"]]
            self.assertEqual(sorted(all_test), sorted(protocol["included_filenames"]))
            for fold in protocol["outer_folds"]:
                inner_validation = [name for split in fold["inner_splits"] for name in split["test_filenames"]]
                self.assertEqual(sorted(inner_validation), sorted(fold["train_filenames"]))
                self.assertFalse(set(inner_validation) & set(fold["test_filenames"]))
            with self.assertRaises(FileExistsError):
                build_protocol(ROOT / "configs/context_training_v1.json", Path(temporary) / "experiment")


if __name__ == "__main__":
    unittest.main()

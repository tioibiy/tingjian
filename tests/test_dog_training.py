"""Numeric and isolation contracts for the canine official-split experiment."""
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
READY = all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "sklearn"))


@unittest.skipUnless(READY, "requires numerical analysis dependencies")
class DogTrainingTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from animal_voice import dog_training
        self.np, self.m = np, dog_training

    def test_exported_linear_arrays_match_sklearn(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        np = self.np
        rng = np.random.default_rng(7)
        x, y = rng.normal(size=(90, 5)), np.tile(np.arange(3), 30)
        x[:, 0] += y
        scaler = StandardScaler().fit(x)
        reference = LogisticRegression(C=.1, max_iter=2000, solver="lbfgs", random_state=4).fit(scaler.transform(x), y)
        model = self.m.fit_linear(x, y, .1, None, 4, 2000)
        with tempfile.TemporaryDirectory(dir=ROOT / "reports") as directory:
            path = Path(directory) / "model.npz"
            np.savez_compressed(path, **model)
            with np.load(path, allow_pickle=False) as archive:
                restored = {key: archive[key] for key in archive.files}
        np.testing.assert_allclose(self.m.linear_logits(restored, x), reference.decision_function(scaler.transform(x)), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(self.m.probabilities(self.m.linear_logits(restored, x)), reference.predict_proba(scaler.transform(x)), rtol=1e-12, atol=1e-12)

    def test_ece_counts_each_boundary_once(self):
        np = self.np
        p = np.asarray([[v, (1-v)/2, (1-v)/2] for v in (.4, .5, .6, .7, .8, .9, 1.)])
        result = self.m.metric_summary(np.zeros(len(p), dtype=int), p)
        self.assertEqual(sum(row["count"] for row in result["calibration_bins"]), len(p))
        self.assertAlmostEqual(result["ece_10_bins"], float(1 - p[:, 0].mean()))

    def test_rejects_invalid_probabilities(self):
        np = self.np
        for p in ([[.5, .5]], [[.2, .2, .2]], [[float("nan"), 0, 1]], [[-1, 1, 1]]):
            with self.assertRaises(ValueError):
                self.m.metric_summary([0], p)
        with self.assertRaises(ValueError):
            self.m.probabilities(np.zeros((1, 3)), 0)

    def test_selection_and_scaling_accept_training_only_and_do_not_mutate(self):
        from sklearn.model_selection import StratifiedKFold
        np = self.np
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=(60, 4)), np.tile(np.arange(3), 20)
        original = x.copy()
        folds = list(StratifiedKFold(3, shuffle=True, random_state=5).split(x, y))
        config = {"C_grid": [.01, .1], "class_weight_grid": [None], "seed": 4, "max_iter": 2000, "temperature_grid": [1., 2.]}
        model, selection, logits = self.m.tune_and_fit(x, y, folds, config)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_allclose(model["mean"], x.mean(axis=0), atol=1e-12)
        self.assertEqual(selection["selection_data"], "official_train_only")
        self.assertEqual(logits.shape, (60, 3))
        # Arbitrary external test samples cannot enter this fitting interface.
        huge_external_test = np.full((12, 4), 1e9)
        self.m.linear_logits(model, huge_external_test)
        model2, selection2, logits2 = self.m.tune_and_fit(x, y, folds, copy.deepcopy(config))
        np.testing.assert_array_equal(model["mean"], model2["mean"])
        np.testing.assert_array_equal(logits, logits2)
        self.assertEqual(selection, selection2)

    def test_low_confidence_rule_handles_empty_acceptance(self):
        np = self.np
        result = self.m.confidence_summary([0, 1], np.full((2, 3), 1/3), .6)
        self.assertEqual(result["accepted"], 0)
        self.assertIsNone(result["accepted_accuracy"])

    def test_official_validation_cannot_enter_scaler_or_classifier_fit(self):
        np = self.np
        rng = np.random.default_rng(33)
        x, y = rng.normal(size=(90, 4)), np.tile(np.arange(3), 30)
        validation = rng.normal(size=(30, 4)) + 100
        y_validation = np.tile(np.arange(3), 10)
        config = {"C_grid": [.01], "class_weight_grid": [None], "seed": 7, "max_iter": 2000, "temperature_grid": [1., 2.]}
        model, selection, logits = self.m.select_on_validation(x, y, validation, y_validation, config)
        reference = self.m.fit_linear(x, y, .01, None, 7, 2000)
        for key in reference:
            np.testing.assert_array_equal(model[key], reference[key])
        np.testing.assert_allclose(model["mean"], x.mean(axis=0))
        self.assertEqual(selection["selection_data"], "official_validation_only")
        self.assertFalse(selection["validation_was_refitted"])
        self.assertEqual(logits.shape, (30, 3))

    def test_artifact_hash_and_invalid_scale_are_rejected(self):
        import json
        from animal_voice.affect_inference import load_linear_artifact
        np = self.np
        with tempfile.TemporaryDirectory(dir=ROOT / "reports") as directory:
            path = Path(directory)
            arrays = {"mean": np.zeros(2), "scale": np.ones(2), "coef": np.zeros((3, 2)), "intercept": np.zeros(3)}
            np.savez_compressed(path / "weights.npz", **arrays)
            metadata = {"schema_version": "animal-voice-dog-linear-model-v1", "input_feature_count": 2,
                        "weights_sha256": self.m.digest(path / "weights.npz")}
            (path / "model.json").write_text(json.dumps(metadata), encoding="utf-8")
            load_linear_artifact(path)
            metadata["weights_sha256"] = "0" * 64
            (path / "model.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash"):
                load_linear_artifact(path)
            arrays["scale"][0] = 0
            np.savez_compressed(path / "weights.npz", **arrays)
            metadata["weights_sha256"] = self.m.digest(path / "weights.npz")
            (path / "model.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid exported"):
                load_linear_artifact(path)


if __name__ == "__main__":
    unittest.main()

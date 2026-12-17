"""Behavioral contracts for V2 without training on real held-out data."""
import json
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from animal_voice import affect_benchmark_v2 as benchmark


class AffectBenchmarkV2Tests(unittest.TestCase):
    def test_frozen_scope_has_fourteen_groups_and_three_neural_seeds(self):
        self.assertEqual(len(benchmark.MODEL_SPECS), 14)
        self.assertEqual(len({row["model_id"] for row in benchmark.MODEL_SPECS}), 14)
        self.assertEqual(len(set(benchmark.SEEDS)), 3)
        self.assertEqual(len(benchmark.finite_grid("svm")), 3)
        self.assertEqual(len(benchmark.finite_grid("mlp")), 2)
        self.assertEqual(len(benchmark.finite_grid("tcn")), 2)
        self.assertTrue(all(row["probability"] is False for row in benchmark.finite_grid("svm")))

    def test_imputation_and_standardization_fit_training_only(self):
        training = np.array([[1., np.nan, np.nan], [3., 5., np.nan], [5., 7., np.nan]])
        preprocessor = benchmark.fit_preprocessor(training)
        np.testing.assert_equal(preprocessor["median"], [3., 6., 0.])
        np.testing.assert_equal(preprocessor["all_missing_columns"], [2])
        original_mean = preprocessor["mean"].copy()
        transformed = benchmark.transform([[1000., np.nan, 500.]], preprocessor)
        self.assertTrue(np.isfinite(transformed).all())
        np.testing.assert_equal(preprocessor["mean"], original_mean)
        self.assertGreater(transformed[0, 0], 100)

    def test_linear_and_rbf_svm_export_replay_margin_and_argmax(self):
        rng = np.random.default_rng(46)
        features = rng.normal(size=(36, 7))
        labels = np.tile(np.arange(3), 12)
        features[labels == 0, 0] += 1.5
        for head in ("linear", "svm"):
            model = benchmark.fit_model(head, features, labels, benchmark.finite_grid(head)[1], 41, cpu_threads=1)
            query = rng.normal(size=(8, 7))
            expected = benchmark.model_logits(model, query)
            with tempfile.TemporaryDirectory(dir=benchmark.ROOT / "tests") as temporary:
                benchmark.save_model(temporary, model, temperature=2.3, provenance={"class_order": ["x", "y", "z"]})
                scores, logits = benchmark.predict_exported(temporary, query, return_logits=True)
                np.testing.assert_allclose(logits, expected, rtol=1e-10, atol=1e-10)
                np.testing.assert_array_equal(logits.argmax(axis=1), expected.argmax(axis=1))
                np.testing.assert_allclose(scores, benchmark.probabilities(expected, 2.3), rtol=1e-12, atol=1e-12)
                metadata_path = Path(temporary) / "model.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata["model_sha256"] = "0" * 64
                metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "hash"):
                    benchmark.predict_exported(temporary, query)

    def test_neural_same_seed_is_reproducible_and_saved_mlp_matches(self):
        rng = np.random.default_rng(17)
        features = rng.normal(size=(18, 5))
        labels = np.tile(np.arange(3), 6)
        parameters = {**benchmark.finite_grid("mlp")[0], "epochs": 3, "hidden": 8}
        first = benchmark.fit_model("mlp", features, labels, parameters, 1001, cpu_threads=1)
        second = benchmark.fit_model("mlp", features, labels, parameters, 1001, cpu_threads=1)
        np.testing.assert_array_equal(benchmark.model_logits(first, features), benchmark.model_logits(second, features))
        with tempfile.TemporaryDirectory(dir=benchmark.ROOT / "tests") as temporary:
            benchmark.save_model(temporary, first, temperature=1.7, provenance={"cpu_threads": 1})
            np.testing.assert_allclose(benchmark.predict_exported(temporary, features), benchmark.probabilities(benchmark.model_logits(first, features), 1.7), atol=1e-12)

    def test_tcn_prediction_ignores_padding_and_other_batch_sequence_length(self):
        rng = np.random.default_rng(32)
        sequences = [rng.normal(size=(1 + i % 4, 6)).astype(np.float32) for i in range(18)]
        labels = np.tile(np.arange(3), 6)
        parameters = {**benchmark.finite_grid("tcn")[0], "epochs": 2, "channels": 4}
        fitted = benchmark.fit_model("tcn", sequences, labels, parameters, 21, cpu_threads=1)
        short = sequences[0]
        solo = benchmark.model_logits(fitted, [short])
        padded = benchmark.model_logits(fitted, [short], explicit_padding=35)
        alongside = benchmark.model_logits(fitted, [short, np.ones((29, 6), dtype=np.float32)])[0]
        np.testing.assert_allclose(solo, padded, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(solo[0], alongside, rtol=1e-6, atol=1e-6)
        with tempfile.TemporaryDirectory(dir=benchmark.ROOT / "tests") as temporary:
            benchmark.save_model(temporary, fitted, temperature=1., provenance={"cpu_threads": 1})
            np.testing.assert_allclose(benchmark.predict_exported(temporary, [short]), benchmark.probabilities(solo), atol=1e-6)

    def test_temporal_pooling_preserves_order_and_limits_valid_frames(self):
        values = np.arange(128, dtype=np.float32)[:, None]
        result = benchmark.pool_sequence(values)
        self.assertEqual(result.shape, (64, 1))
        np.testing.assert_allclose(result[:, 0], np.arange(64) * 2 + .5)
        np.testing.assert_equal(benchmark.pool_sequence(values[:3]), values[:3])
        with self.assertRaises(ValueError):
            benchmark.pool_sequence(np.empty((0, 5)))

    def test_bootstrap_vectorized_metrics_match_hand_weighted_metrics(self):
        labels = np.array([0, 1, 2, 0, 2])
        scores = np.array([[.8,.1,.1],[.5,.4,.1],[.1,.2,.7],[.2,.3,.5],[.1,.7,.2]])
        weights = np.array([.5,.5,1.,.5,.5])
        observation = benchmark._bootstrap_observations(labels, scores)
        values = benchmark._metrics_from_observation_sums((weights @ observation)[None, :], np.array([weights.sum()]))[0]
        expected = benchmark.metrics(labels, scores, ["a","b","c"], weights)
        np.testing.assert_allclose(values, [expected[key] for key in benchmark.SCALAR_METRICS], atol=1e-14)
        result, samples = benchmark.paired_bootstrap(labels, {"panns__linear": scores, "identical": scores.copy()}, ["a","a","b","c","c"], repetitions=40, owner_equal=True)
        np.testing.assert_array_equal(samples["panns__linear"], samples["identical"])
        for value in result["paired_difference_intervals"]["identical_minus_panns__linear"].values():
            self.assertEqual(value, [0., 0.])

    def test_original_owner_memberships_and_dog_author_splits_are_reused(self):
        tasks = benchmark.load_tasks()
        self.assertEqual(len(tasks), 5)
        cat = tasks[0]
        original = json.loads((benchmark.ROOT / "runs/catmeows_context_v1/protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(cat["folds"], original["outer_folds"])
        self.assertEqual(cat["ids"], original["included_filenames"])
        for dog in tasks[1:]:
            fold = dog["folds"][0]
            self.assertEqual(len(fold["train_filenames"]), 498)
            self.assertEqual(len(fold["test_filenames"]), 98)
            self.assertFalse(set(fold["train_filenames"]) & set(fold["validation_filenames"]))
            self.assertFalse(set(fold["train_filenames"]) & set(fold["test_filenames"]))
            self.assertIn("seen_test_exploratory", dog["evaluation_status"])
        for task in tasks:
            reference = benchmark._v1_reference(task)
            self.assertIsNotNone(reference)
            self.assertEqual(set(reference[1]), {"v1_panns", "v1_acoustic"})

    def test_training_does_not_touch_outer_test_features_and_resumes_completed_fit(self):
        rng = np.random.default_rng(301)
        ids = [f"sample_{i}" for i in range(18)]
        task = {"task": "synthetic", "dataset": "cat", "ids": ids, "labels": np.tile(np.arange(3), 6).tolist(),
                "groups": [f"group_{i//3}" for i in range(18)], "class_order": ["a", "b", "c"],
                "target_interpretation": "synthetic test only", "evaluation_status": "synthetic"}
        fold = {"outer_fold": 0, "train_filenames": ids[:12], "test_filenames": ids[12:],
                "inner_splits": [{"train_filenames": ids[:6], "test_filenames": ids[6:12]},
                                  {"train_filenames": ids[6:12], "test_filenames": ids[:6]}]}
        values = rng.normal(size=(18, 4))
        values[12:] = np.inf  # Any accidental outer prediction/transform must fail.
        spec = {"model_id": "synthetic__linear", "feature": "synthetic", "head": "linear"}
        protocol = {"seeds": list(benchmark.SEEDS), "deterministic_head_seed": 1,
                    "grids": {"linear": [benchmark.finite_grid("linear")[0]]}, "cpu_threads": 1}
        with tempfile.TemporaryDirectory(dir=benchmark.ROOT / "tests") as temporary:
            output = Path(temporary)
            (output / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                record = benchmark.train_one(task, spec, fold, values, "synthetic-feature-hash", output, protocol)
                with patch.object(benchmark, "fit_model", side_effect=AssertionError("completed fits must not rerun")):
                    resumed = benchmark.train_one(task, spec, fold, values, "synthetic-feature-hash", output, protocol)
            self.assertFalse(record["test_logits_computed"])
            self.assertEqual(record["selected_parameters"], resumed["selected_parameters"])
            self.assertEqual(record["test_ids"], ids[12:])
            self.assertEqual(record["train_ids"], ids[:12])


if __name__ == "__main__":
    unittest.main()

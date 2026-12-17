"""Source conservation and training-only preprocessing contracts for V3."""
import contextlib
from collections import Counter
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from animal_voice import affect_augmentation_v3 as augmentation
from animal_voice import affect_benchmark_v2 as v2


class AffectAugmentationV3Tests(unittest.TestCase):
    def test_unequal_copy_counts_conserve_original_mass_and_class_balance(self):
        ids = ["a", "a", "b", "c", "c", "c", "d"]
        labels = [0, 0, 0, 1, 1, 1, 2]
        base, loss, metadata = augmentation.source_equal_weights(ids, labels, class_weight="balanced")
        for source in set(ids):
            self.assertAlmostEqual(base[np.array(ids) == source].sum(), 1.0)
        for category in range(3):
            self.assertAlmostEqual(loss[np.array(labels) == category].sum(), 4 / 3)
        self.assertAlmostEqual(base.sum(), 4)
        self.assertAlmostEqual(loss.sum(), 4)
        self.assertEqual(metadata["original_class_counts"], [2, 1, 1])
        self.assertFalse(metadata["preprocessor_class_weighted"])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            augmentation.source_equal_weights(["a", "a", "b", "c"], [0, 1, 1, 2])

    def test_source_and_identity_boundaries_reject_heldout_copies(self):
        options = dict(allowed_source_ids=["a", "b"], forbidden_source_ids=["test"],
                       source_groups={"a": "owner1", "b": "owner2"}, forbidden_groups=["owner3"])
        augmentation.validate_source_partition(["a", "a", "b"], variant_ids=["clean", "gain", "clean"], **options)
        with self.assertRaisesRegex(ValueError, "allowed"):
            augmentation.validate_source_partition(["a", "b", "test"], **options)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            augmentation.validate_source_partition(["a", "a", "b"], variant_ids=["clean", "clean", "clean"], **options)
        with self.assertRaisesRegex(ValueError, "identity"):
            augmentation.validate_source_partition(["a", "b"], **{**options, "forbidden_groups": ["owner2"]})

    def test_weighted_median_midpoint_missing_and_duplicate_invariance(self):
        self.assertEqual(augmentation.weighted_median([0, 1, 1, 2], [1, 1, 1, 1]), 1)
        self.assertEqual(augmentation.weighted_median([0, 0, 2, 2], [1, 1, 1, 1]), 1)
        self.assertEqual(augmentation.weighted_median([1, 3, 9, 11], [1, 1, 1, 1]), 6)
        self.assertEqual(augmentation.weighted_median([1, 3, 3, 9, 11], [1, .3, .7, 1, 1]), 6)
        self.assertEqual(augmentation.weighted_median([1, np.nan, 9], [1, 100, 1]), 5)
        self.assertEqual(augmentation.weighted_median([np.nan, np.nan], [1, 2]), 0)
        with self.assertRaisesRegex(ValueError, "positive"):
            augmentation.weighted_median([1, 2], [0, 1])

    def test_clean_preprocessing_matches_v2_and_does_not_read_queries(self):
        values = np.array([[1., np.nan, np.nan], [3., 5., np.nan], [5., 7., np.nan], [7., 9., np.nan]])
        fitted = augmentation.fit_weighted_preprocessor(values, np.ones(4))
        baseline = v2.fit_preprocessor(values)
        for field in baseline:
            np.testing.assert_allclose(fitted[field], baseline[field], atol=1e-12, rtol=0)
        before = {key: value.copy() for key, value in fitted.items()}
        self.assertTrue(np.isfinite(v2.transform([[1e8, np.nan, -1e8]], fitted)).all())
        for key in fitted:
            np.testing.assert_array_equal(before[key], fitted[key])

    def test_cloned_sources_do_not_change_preprocessing_regularization_or_predictions(self):
        rng = np.random.default_rng(70)
        values = rng.normal(size=(18, 5))
        values[[1, 4], 2] = np.nan
        values[:, 4] = np.nan
        labels = np.array([0] * 8 + [1] * 6 + [2] * 4)
        ids = [f"source_{index}" for index in range(18)]
        copies = np.array([1 + index % 5 for index in range(18)])
        repeated = np.repeat(np.arange(18), copies)
        query = rng.normal(size=(7, 5))
        for class_weight in (None, "balanced"):
            parameters = {**v2.finite_grid("linear")[0], "class_weight": class_weight, "tol": 1e-9}
            clean = augmentation.fit_weighted_linear(values, labels, ids, parameters, 71)
            v2_clean = v2.fit_model("linear", values, labels, parameters, 71, cpu_threads=1)
            np.testing.assert_allclose(v2.model_logits(clean, query), v2.model_logits(v2_clean, query), atol=1e-10, rtol=1e-10)
            augmented = augmentation.fit_weighted_linear(values[repeated], labels[repeated],
                [ids[index] for index in repeated], parameters, 71)
            for key in clean["preprocessor"]:
                np.testing.assert_allclose(clean["preprocessor"][key], augmented["preprocessor"][key], atol=1e-12, rtol=0)
            np.testing.assert_allclose(v2.model_logits(clean, query), v2.model_logits(augmented, query), atol=1e-9, rtol=1e-9)
            self.assertEqual(clean["source_weighting"]["original_recordings"], 18)
            with tempfile.TemporaryDirectory(dir=v2.ROOT / "tests") as temporary:
                v2.save_model(temporary, augmented, temperature=1.3,
                    provenance={"source_weighting": augmented["source_weighting"], "schema_version": "animal-affect-model-v3"})
                np.testing.assert_allclose(v2.predict_exported(temporary, query),
                    v2.probabilities(v2.model_logits(augmented, query), 1.3), atol=1e-12, rtol=0)

    def test_temperature_checks_exact_endpoints_and_keeps_all_candidates(self):
        labels = np.tile(np.arange(3), 4)
        correct = np.eye(3)[labels]
        temperature, metadata = augmentation.fit_temperature(correct, labels)
        self.assertEqual(temperature, .1)
        self.assertEqual(metadata["selected_candidate"], "lower_endpoint")
        self.assertEqual(len(metadata["candidates"]), 4)
        incorrect = np.eye(3)[(labels + 1) % 3] * 4
        temperature, metadata = augmentation.fit_temperature(incorrect, labels, np.arange(1, 13))
        self.assertEqual(temperature, 10.)
        self.assertEqual(metadata["selected_candidate"], "upper_endpoint")
        self.assertLessEqual(metadata["after_log_loss"], metadata["before_log_loss"])

    def test_stability_measurements_match_explicit_hand_values(self):
        labels = [0, 1]
        clean = np.array([[.8, .1, .1], [.6, .3, .1]])
        changed = np.array([[.2, .7, .1], [.2, .7, .1]])
        observations = augmentation.stability_observations(labels, clean, changed)
        np.testing.assert_allclose(observations, [[1, .6, .1, -1, 1, 0], [1, .4, .1, 1, 0, 1]], atol=1e-12)
        np.testing.assert_array_equal(observations[:, 3], observations[:, 5] - observations[:, 4])
        np.testing.assert_array_equal(augmentation.stability_observations(labels, clean, clean), np.zeros((2, 6)))

    def test_frozen_matrix_and_cache_counts(self):
        self.assertEqual(len(augmentation.MODEL_SPECS), 21)
        self.assertEqual(len({row["model_id"] for row in augmentation.MODEL_SPECS}), 21)
        self.assertEqual(len(augmentation.expected_cache_paths()), 36)
        self.assertEqual(len(augmentation.expected_cache_paths(stress=True)), 108)
        self.assertEqual(len(augmentation.controlled_pairs()), 22)
        self.assertEqual(len(set(augmentation.controlled_pairs())), 22)
        for spec in augmentation.MODEL_SPECS:
            if spec["augmentation"] == "combined":
                self.assertEqual(spec["training_conditions"], ["clean", "gain", "noise", "silence"])
                self.assertEqual(spec["processor"], "right_uniform")
            if spec["stage"] == "boundary":
                self.assertEqual(spec["augmentation"], "clean")
                self.assertEqual(spec["training_conditions"], [spec["processor"]])

    def test_actual_cat_runner_never_reads_outer_audio_and_resume_never_refits(self):
        ids = [f"source_{index}" for index in range(12)]
        labels = np.tile(np.arange(3), 4).tolist()
        groups = [f"owner_{index // 3}" for index in range(12)]
        task = {"task": "synthetic_cat", "dataset": "cat", "ids": ids, "labels": labels,
                "groups": groups, "class_order": ["B", "F", "I"], "target_interpretation": "unit test",
                "evaluation_status": "synthetic", "rows": [{"duration_seconds": .5}] * 12}
        inner = []
        for group in range(3):
            validation = ids[group * 3:group * 3 + 3]
            inner.append({"train_filenames": [source for source in ids[:9] if source not in validation],
                          "test_filenames": validation})
        fold = {"outer_fold": 0, "train_filenames": ids[:9], "test_filenames": ids[9:], "inner_splits": inner}
        task["folds"] = [fold]
        rng = np.random.default_rng(94)
        values = rng.normal(size=(12, 5))
        values[:, :3] += np.eye(3)[labels] * 2
        values[9:] = np.inf
        reads = []
        class Store:
            def get(self, dataset, feature, condition, source_ids, **kwargs):
                reads.append((condition, list(source_ids)))
                result = values[[ids.index(source) for source in source_ids]].copy()
                return result + {"clean": 0., "gain": .02, "noise": -.03, "silence": .01}[condition]
        spec = {"model_id": "test__combined", "feature": "test", "augmentation": "combined", "processor": "right_uniform",
                "training_conditions": ["clean", "gain", "noise", "silence"], "clean_condition": "clean", "stage": "augmentation"}
        protocol = {"seed": 17, "grid": v2.finite_grid("linear")[:2], "cpu_threads": 1, "main_cache_snapshot_sha256": "test"}
        fitted_sources = []
        actual_fit = augmentation.fit_weighted_linear
        def tracked_fit(x, y, sources, parameters, seed):
            fitted_sources.append(list(sources))
            self.assertFalse(set(sources) & set(ids[9:]))
            return actual_fit(x, y, sources, parameters, seed)
        with tempfile.TemporaryDirectory(dir=v2.ROOT / "tests") as temporary:
            output = Path(temporary)
            (output / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
            with patch.object(augmentation, "fit_weighted_linear", side_effect=tracked_fit), contextlib.redirect_stdout(io.StringIO()):
                selected = augmentation.train_one(task, spec, fold, Store(), output, protocol)
            self.assertEqual(len(fitted_sources), 7)
            self.assertEqual(selected["selection_scope"], "clean_inner_oof_of_outer_training")
            self.assertFalse(selected["test_logits_computed"])
            self.assertTrue(all(not (set(source_ids) & set(ids[9:])) for _, source_ids in reads))
            self.assertTrue(all(set(Counter(sources).values()) == {4} for sources in fitted_sources))
            reads_before = len(reads)
            with patch.object(augmentation, "fit_weighted_linear", side_effect=AssertionError("Resume attempted training")), contextlib.redirect_stdout(io.StringIO()):
                resumed = augmentation.train_one(task, spec, fold, Store(), output, protocol)
            self.assertEqual(resumed["selected_parameters"], selected["selected_parameters"])
            self.assertEqual(len(reads), reads_before)


if __name__ == "__main__":
    unittest.main()

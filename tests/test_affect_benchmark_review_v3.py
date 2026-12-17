import importlib.util
from pathlib import Path
import unittest

import numpy as np


MODULE = Path(__file__).resolve().parents[1] / "tools" / "audit_affect_benchmark_v3.py"
SPEC = importlib.util.spec_from_file_location("independent_review_v3", MODULE)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class AffectBenchmarkReviewV3Tests(unittest.TestCase):
    def test_uniform_copy_fast_oracle_matches_rational_oracle(self):
        x = np.array([[0., np.nan, 3.], [2., 8., 3.], [4., 5., np.nan],
                      [6., 2., 3.], [8., 9., 1.], [10., 7., 3.]])
        sources = ["a", "b", "c", "a", "b", "c"]
        expected = audit.independent_preprocessing(x, sources)
        actual = audit.uniform_copy_preprocessing(x, sources)
        for name, key in [("median", "imputer_median"), ("mean", "scaler_mean"), ("scale", "scaler_scale")]:
            np.testing.assert_allclose(actual[name], expected[key], rtol=0, atol=1e-14)
        with self.assertRaises(ValueError):
            audit.uniform_copy_preprocessing(x, ["a", "b", "c", "a", "b", "d"])

    def test_calibration_exact_upper_endpoint_and_wrong_choice(self):
        logits = np.array([[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]])
        labels = np.array([1, 2, 0])
        oracle = audit.legacy_oracle()
        entries = []
        for name, t in [("identity", 1.), ("lower_endpoint", .1), ("upper_endpoint", 10.), ("bounded_optimizer", 9.999999)]:
            loss = oracle.independent_metrics(labels, oracle._softmax(logits, t))["log_loss"]
            entries.append({"name": name, "temperature": t, "log_loss": loss})
        calibration = {"candidates": entries, "selected_candidate": "upper_endpoint", "temperature": 10.,
                       "before_log_loss": entries[0]["log_loss"], "after_log_loss": entries[2]["log_loss"],
                       "selection_clips": 3, "scope": "clean selection logits only"}
        actual = audit.verify_calibration(logits, labels, None, calibration, oracle)
        np.testing.assert_array_equal(actual, oracle._softmax(logits, 10.))
        with self.assertRaises(ValueError):
            audit.verify_calibration(logits, labels, None, {**calibration, "selected_candidate": "bounded_optimizer"}, oracle)

    def test_fit_record_rejects_crossing_original_identity(self):
        ids = ["a", "b"]
        record = {"train_ids_sha256": audit.canonical_hash(ids),
                  "expanded_source_condition_sha256": audit.canonical_hash([("a", "clean"), ("b", "clean"), ("a", "gain"), ("b", "gain")]),
                  "training_rows": 4, "original_recordings": 2, "training_conditions": ["clean", "gain"],
                  "base_weight_sum": 2., "loss_weight_sum": 2.}
        audit.verify_fit_record(record, ids, ["clean", "gain"], {"a": "x", "b": "y", "c": "z"}, ["a", "b", "c"])
        with self.assertRaises(ValueError):
            audit.verify_fit_record(record, ids, ["clean", "gain"], {"a": "x", "b": "y", "c": "x"}, ["a", "b", "c"])

    def test_different_copy_counts_preserve_each_source_mass(self):
        ids = ["a", "b", "b", "c", "c", "c"]
        actual = audit.source_base_weights(ids)
        np.testing.assert_allclose(actual, [1, .5, .5, 1/3, 1/3, 1/3], rtol=0, atol=1e-15)
        for source in set(ids):
            self.assertAlmostEqual(sum(w for s, w in zip(ids, actual) if s == source), 1.0)

    def test_balance_counts_original_sources_not_augmented_rows(self):
        ids = ["a", "b", "b", "b", "c", "d", "e", "e"]
        labels = ["x", "x", "x", "x", "y", "y", "z", "z"]
        actual = audit.source_class_weights(ids, labels, ["x", "y", "z"], True)
        for label in ["x", "y", "z"]:
            self.assertAlmostEqual(sum(w for y, w in zip(labels, actual) if y == label), 5/3)
        self.assertAlmostEqual(sum(actual), 5.0)

    def test_inconsistent_copy_labels_and_missing_classes_fail(self):
        with self.assertRaises(ValueError):
            audit.source_class_weights(["a", "a"], ["x", "y"], ["x", "y"], False)
        with self.assertRaises(ValueError):
            audit.source_class_weights(["a"], ["x"], ["x", "y"], True)

    def test_weighted_median_ties_and_duplicate_values(self):
        x = [[0, 0], [1, 0], [1, 2], [2, 2]]
        actual = audit.independent_preprocessing(x, ["a", "b", "c", "d"])
        np.testing.assert_array_equal(actual["imputer_median"], [1, 1])
        np.testing.assert_array_equal(actual["scaler_mean"], [1, 1])
        np.testing.assert_allclose(actual["scaler_scale"], [np.sqrt(.5), 1], rtol=0, atol=1e-15)

    def test_all_missing_column_and_impute_then_scale(self):
        x = [[0, np.nan], [2, np.nan], [np.nan, np.nan], [8, np.nan]]
        actual = audit.independent_preprocessing(x, ["a", "b", "c", "d"])
        np.testing.assert_array_equal(actual["imputer_median"], [2, 0])
        np.testing.assert_array_equal(actual["scaler_mean"], [3, 0])
        np.testing.assert_allclose(actual["scaler_scale"], [3, 1], rtol=0, atol=1e-15)

    def test_identical_copy_weight_splitting_does_not_change_preprocessing(self):
        x = np.array([[0, 2], [1, np.nan], [8, 3]], dtype=float)
        plain = audit.independent_preprocessing(x, ["a", "b", "c"])
        expanded = audit.independent_preprocessing(x[[0, 1, 1, 1, 2, 2]], ["a", "b", "b", "b", "c", "c"])
        for key in ["imputer_median", "scaler_mean", "scaler_scale"]:
            np.testing.assert_allclose(expanded[key], plain[key], rtol=0, atol=1e-15)

    def test_clean_uniform_weights_match_literal_numpy_statistics(self):
        x = np.array([[0, 8], [2, 4], [4, np.nan], [8, 0]], dtype=float)
        expected_median = np.nanmedian(x, axis=0)
        filled = np.where(np.isnan(x), expected_median, x)
        actual = audit.independent_preprocessing(x, ["a", "b", "c", "d"])
        np.testing.assert_array_equal(actual["imputer_median"], expected_median)
        np.testing.assert_array_equal(actual["scaler_mean"], filled.mean(axis=0))
        np.testing.assert_array_equal(actual["scaler_scale"], filled.std(axis=0))

    def test_train_copy_gate_rejects_heldout_missing_and_wrong_weights(self):
        rows = [{"source_id": s, "variant": v, "label": "x", "base_weight": .5}
                for s in ["a", "b"] for v in ["clean", "gain"]]
        self.assertEqual(audit.verify_training_copies(rows, ["a", "b"], {"a": "x", "b": "x"}, ["clean", "gain"])["copies"], 4)
        cases = [rows[:-1], rows + [dict(rows[0])], [{**rows[0], "source_id": "heldout"}] + rows[1:],
                 [{**rows[0], "base_weight": 1.0}] + rows[1:]]
        for case in cases:
            with self.assertRaises(ValueError):
                audit.verify_training_copies(case, ["a", "b"], {"a": "x", "b": "x"}, ["clean", "gain"])

    def test_perturbed_validation_or_calibration_is_rejected(self):
        audit.verify_clean_selection_rows([{"source_id": "a", "variant": "clean"}], ["a"])
        with self.assertRaises(ValueError):
            audit.verify_clean_selection_rows([{"source_id": "a", "variant": "noise"}], ["a"])

    def test_identity_gate_rejects_same_animal_across_sessions(self):
        records = [{"source_id": "a", "animal_id": "dog1", "session_id": "dog1_session1"},
                   {"source_id": "b", "animal_id": "dog1", "session_id": "dog1_session2"}]
        with self.assertRaises(ValueError):
            audit.verify_identity_partition(records, {"train": ["a"], "test": ["b"]})
        records[1]["animal_id"] = "dog2"
        actual = audit.verify_identity_partition(records, {"train": ["a"], "test": ["b"]})
        self.assertEqual(actual, {"animal_id": 2, "session_id": 2})

    def test_identity_gate_requires_known_ids_and_exact_partition(self):
        records = [{"source_id": "a", "animal_id": "dog1", "session_id": "s1"},
                   {"source_id": "b", "animal_id": "", "session_id": "s2"}]
        with self.assertRaises(ValueError):
            audit.verify_identity_partition(records, {"train": ["a"], "test": ["b"]})
        records[1]["animal_id"] = "dog2"
        with self.assertRaises(ValueError):
            audit.verify_identity_partition(records, {"train": ["a"]})

    def test_sound_type_cannot_be_claimed_as_affect(self):
        records = [{"raw_label": "Cough/woof\u00a0", "target_label": "Cough/woof"}]
        mapping = {"Cough/woof": "Cough/woof"}
        audit.verify_target_mapping(records, mapping, "vocalization_type", "vocalization_type")
        with self.assertRaises(ValueError):
            audit.verify_target_mapping(records, mapping, "vocalization_type", "perceived_affect")

    def test_zero_waveform_noise_retained_with_undefined_snr(self):
        wave, record = audit.independent_perturb(np.zeros(17), 16000, "dog", "zero", "noise20", "stress")
        np.testing.assert_array_equal(wave, np.zeros(17, dtype=np.float32))
        self.assertEqual(record["requested_snr_db"], 20)
        self.assertIsNone(record["snr_db"])
        self.assertIsNone(record["measured_snr_db"])
        self.assertTrue(record["zero_signal_snr_undefined"])

    def test_composite_order_noise_uses_gained_content_and_silence_is_zero(self):
        x = np.linspace(-1, 1, 1600, dtype=np.float32)
        wave, record = audit.independent_perturb(x, 16000, "dog", "a", "composite", "stress")
        np.testing.assert_array_equal(wave[:2400], np.zeros(2400))
        np.testing.assert_array_equal(wave[-4800:], np.zeros(4800))
        reference = x * np.float32(.35)
        snr = 20 * np.log10(np.linalg.norm(reference.astype(float)) /
                            np.linalg.norm(wave[2400:-4800].astype(float) - reference))
        self.assertAlmostEqual(snr, 20, places=5)
        self.assertEqual(record["transformed_samples"], 8800)

    def test_center_support_and_one_token_weight_cancellation(self):
        cov = audit.independent_coverage(2, 2560, 2800, 1320, 2720)
        np.testing.assert_allclose(cov, [1480/2800, 1480/2800], rtol=0, atol=1e-7)
        vector = np.array([[.12345678, 4.321]], dtype=np.float32)
        np.testing.assert_array_equal(audit.independent_pool(vector, [.001]), vector[0])
        with self.assertRaises(ValueError):
            audit.independent_pool(vector, [0])

    def test_matrix_keeps_augmentation_and_boundary_orthogonal(self):
        specs = []
        for feature in ["egemaps88", "panns_mean", "beats_mean"]:
            for kind in ["clean", "gain", "noise", "silence", "combined"]:
                variants = ["clean"] if kind == "clean" else (["clean", "gain", "noise", "silence"] if kind == "combined" else ["clean", kind])
                specs.append(dict(model_id=feature+"__"+kind, feature=feature, augmentation=kind,
                                  processor="right_uniform", training_conditions=variants, clean_condition="clean", stage="augmentation"))
        for feature in ["panns_mean", "beats_mean"]:
            for processor in ["center_uniform", "right_coverage", "center_coverage"]:
                specs.append(dict(model_id=feature+"__"+processor, feature=feature, augmentation="clean",
                                  processor=processor, training_conditions=[processor], clean_condition=processor, stage="boundary"))
        self.assertEqual(audit.verify_matrix(specs)["groups"], 21)
        specs[-1]["augmentation"] = "noise"
        with self.assertRaises(ValueError):
            audit.verify_matrix(specs)


if __name__ == "__main__":
    unittest.main()

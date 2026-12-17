import copy
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_context_training as audit


def rows():
    return [{"filename": f"{label}_{index}.wav", "context_code": label, "cat_id": f"cat{index}",
             "owner_id": f"owner{index}", "recording_group": f"session{index}", "pcm_signature": f"pcm{index}",
             "owner_component": f"group{index}", "suggested_owner_component_fold": index}
            for index, label in enumerate(("B", "F", "I"))]


def predictions(source):
    return [{"filename": row["filename"], "context_code": row["context_code"], "owner_component": row["owner_component"],
             "outer_fold": row["suggested_owner_component_fold"], "y_pred": row["context_code"],
             "probabilities": np.eye(3)[index].tolist()} for index, row in enumerate(source)]


class ContextAuditTests(unittest.TestCase):
    def test_partition_rejects_all_five_leakage_identifiers(self):
        for field in audit.GROUP_FIELDS:
            with self.subTest(field=field):
                source = rows()
                source[1][field] = source[0][field]
                with self.assertRaisesRegex(ValueError, field):
                    audit.verify_partition(source, [source[0]["filename"]], [item["filename"] for item in source[1:]])

    def test_partition_rejects_incomplete_duplicate_unknown_and_overlapping_ids(self):
        source = rows()
        names = [item["filename"] for item in source]
        for train, test in [([names[0]], [names[1]]), ([names[0]] * 2, names[1:]), (["unknown"], names[1:]), (names[:2], names[1:])]:
            with self.subTest(train=train, test=test), self.assertRaises(ValueError):
                audit.verify_partition(source, train, test)
        self.assertTrue(audit.verify_partition(source, names[:1], names[1:])["group_isolation"])

    def test_oof_requires_exact_manifest_coverage_and_truth(self):
        source = rows()
        valid = predictions(source)
        self.assertEqual(len(audit.validate_oof(source, valid, audit.CLASSES)), 3)
        for invalid in (valid[:-1], valid + valid[:1]):
            with self.assertRaises(ValueError):
                audit.validate_oof(source, invalid, audit.CLASSES)
        for field, value in (("filename", "unknown"), ("context_code", "I"), ("owner_component", "wrong"), ("outer_fold", 17)):
            invalid = copy.deepcopy(valid)
            invalid[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.validate_oof(source, invalid, audit.CLASSES)

    def test_oof_rejects_invalid_probability_and_prediction_vectors(self):
        source = rows()
        for values in ([float("nan"), 0, 0], [.5, .1, .1], [1., -1., 1.], [0., 1.], [0, 1, 0]):
            invalid = predictions(source)
            invalid[0]["probabilities"] = values
            with self.subTest(values=values), self.assertRaises(ValueError):
                audit.validate_oof(source, invalid, audit.CLASSES)
        with self.assertRaises(ValueError):
            audit.validate_oof(source, predictions(source), ["I", "F", "B"])

    def test_metrics_match_hand_computed_multiclass_confusion(self):
        y = [0, 0, 1, 2]
        probabilities = np.eye(3)[[0, 1, 1, 2]]
        result = audit.classification_metrics(y, probabilities)
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        self.assertAlmostEqual(result["accuracy"], .75)
        self.assertAlmostEqual(result["macro_f1_fixed_three_classes"], 7 / 9)
        self.assertAlmostEqual(result["balanced_accuracy_fixed_three_classes"], 5 / 6)
        self.assertEqual(result["multiclass_brier"], .5)

    def test_owner_equal_weight_is_distinct_from_clip_weight(self):
        aligned = [(str(index), true, np.eye(3)[predicted], group) for index, (true, predicted, group) in enumerate([(0, 0, "a"), (0, 1, "a"), (1, 1, "a"), (2, 2, "b")])]
        result = audit.summarize_oof(aligned)
        self.assertAlmostEqual(result["pooled"]["accuracy"], .75)
        self.assertAlmostEqual(result["equal_owner_component_weight"]["accuracy"], 5 / 6)
        self.assertEqual(result["per_owner_component"]["b"]["absent_true_classes"], ["B", "F"])

    def test_shift_gain_offset_and_phase_inversion_are_detected(self):
        signal = np.random.default_rng(4).normal(size=1000)
        changed = np.r_[np.zeros(100), -.4 * signal + .25, np.zeros(50)]
        result = audit.maximal_overlap_correlation(signal, changed, 1000)
        self.assertGreater(result["absolute_correlation"], .999999)
        self.assertEqual(result["lag_samples"], -100)
        self.assertEqual(result["overlap_samples"], 1000)

    def test_crop_detection_and_silence_guard(self):
        signal = np.random.default_rng(8).normal(size=1200)
        result = audit.maximal_overlap_correlation(signal, signal[200:1100], 1000)
        self.assertGreater(result["absolute_correlation"], .999999)
        self.assertEqual(result["overlap_samples"], 900)
        self.assertEqual(audit.maximal_overlap_correlation(np.zeros(1200), np.zeros(900), 1000)["absolute_correlation"], 0)
        self.assertEqual(audit.maximal_overlap_correlation(signal, signal[:500], 1000)["overlap_samples"], 0)

    def test_independent_noise_is_not_a_near_duplicate(self):
        rng = np.random.default_rng(12)
        result = audit.maximal_overlap_correlation(rng.normal(size=2000), rng.normal(size=1800), 1000)
        self.assertLess(result["absolute_correlation"], .2)

    def test_cluster_bootstrap_matches_hand_computed_group_multiplicities(self):
        y = np.array([0, 1, 1, 2])
        p = np.eye(3)[[0, 1, 0, 2]]
        groups = ["a", "b", "b", "b"]
        result = audit.bootstrap_from_group_sums(y, p, groups, seed=19, repetitions=30)
        draws = np.random.default_rng(19).integers(0, 2, size=(30, 2))
        for index, draw in enumerate(draws):
            if (draw == 0).all():
                expected = {"clip_weighted": (1., 1 / 3, 0.), "owner_equal_weighted": (1., 1 / 3, 0.)}
            elif (draw == 1).all():
                expected = {"clip_weighted": (2 / 3, 5 / 9, 1 / 3), "owner_equal_weighted": (2 / 3, 5 / 9, 1 / 3)}
            else:
                expected = {"clip_weighted": (.75, 7 / 9, .25), "owner_equal_weighted": (5 / 6, 53 / 63, 1 / 6)}
            for weighting, (accuracy, f1, ece) in expected.items():
                with self.subTest(index=index, weighting=weighting):
                    self.assertAlmostEqual(result[weighting]["accuracy"][index], accuracy)
                    self.assertAlmostEqual(result[weighting]["macro_f1"][index], f1)
                    self.assertAlmostEqual(result[weighting]["ece"][index], ece)


if __name__ == "__main__":
    unittest.main()

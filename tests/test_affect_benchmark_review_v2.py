import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools/audit_affect_benchmark_v2.py"
SPEC = importlib.util.spec_from_file_location("independent_affect_review_v2", MODULE_PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def tiny_folds():
    names = [f"clip_{index}" for index in range(10)]
    folds = []
    for outer in range(5):
        test = names[outer * 2: outer * 2 + 2]
        train = [name for name in names if name not in test]
        inner = []
        for inner_fold in range(3):
            val = train[inner_fold::3]
            inner.append({"inner_fold": inner_fold, "train_filenames": [name for name in train if name not in val], "test_filenames": val})
        folds.append({"outer_fold": outer, "train_filenames": train, "test_filenames": test, "inner_splits": inner})
    return folds


def ensemble_rows():
    base = {"task": "cat_context", "model_id": "beats__mlp", "fold": 1, "source_id": "a", "class_order": ["B", "F", "I"], "true_label": "B"}
    records = [{**base, "seed": seed, "probabilities": values} for seed, values in ((11, [.6, .2, .2]), (12, [.3, .4, .3]), (13, [.6, .1, .3]))]
    records.append({**base, "seed": "ensemble", "probabilities": np.mean([row["probabilities"] for row in records], axis=0).tolist()})
    return records


class AffectBenchmarkReviewV2Tests(unittest.TestCase):
    def test_exact_v1_memberships_pass_and_reordered_rows_allowed(self):
        reference = tiny_folds()
        proposed = copy.deepcopy(reference)
        proposed[0]["train_filenames"].reverse()
        self.assertEqual(len(audit.verify_cat_splits(proposed, reference)), 5)

    def test_reshuffled_inner_memberships_fail_even_with_no_leakage(self):
        reference = tiny_folds()
        proposed = copy.deepcopy(reference)
        first, second = proposed[0]["inner_splits"][:2]
        first["test_filenames"], second["test_filenames"] = second["test_filenames"], first["test_filenames"]
        with self.assertRaisesRegex(ValueError, "differs from V1"):
            audit.verify_cat_splits(proposed, reference)

    def test_cat_and_owner_disjointness_both_required(self):
        rows = [dict(filename=name, owner_component=owner, cat_id=name, owner_id=owner, recording_group=name, pcm_signature=name) for name, owner in (("a", "same_owner"), ("b", "same_owner"))]
        with self.assertRaisesRegex(ValueError, "owner_component"):
            audit.verify_group_isolation(rows, ["a"], ["b"])

    def test_dog_official_partition_cannot_be_reassigned(self):
        rows = [{"breed": "husky", "audio_id": name, "split": split} for name, split in (("a", "train"), ("b", "validation"), ("c", "test"))]
        correct = {"husky": {"train": ["a"], "validation": ["b"], "test": ["c"]}}
        self.assertEqual(audit.verify_dog_splits(correct, rows)["husky"]["test"], 1)
        correct["husky"]["validation"], correct["husky"]["test"] = ["c"], ["b"]
        with self.assertRaises(ValueError):
            audit.verify_dog_splits(correct, rows)

    def test_independent_seeds_are_required(self):
        for seeds in ([1, 2], [1, 1, 2], [1, 2, True], [1, 2, -1]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                audit.verify_neural_seeds(seeds)

    def test_preprocessing_cannot_see_validation(self):
        audit.verify_preprocessing_fit_ids(["a", "b"], ["b", "a"], stage="scaler")
        for stage in ("imputer", "scaler", "pca", "frame_scaler"):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                audit.verify_preprocessing_fit_ids(["a", "b", "validation"], ["a", "b"], stage=stage)

    def test_ensemble_must_average_all_calibrated_seeds(self):
        rows = ensemble_rows()
        self.assertEqual(audit.verify_seed_ensemble(rows, [11, 12, 13])["sources"], 1)
        rows[-1]["probabilities"] = rows[0]["probabilities"]
        with self.assertRaisesRegex(ValueError, "mean of all"):
            audit.verify_seed_ensemble(rows, [11, 12, 13])

    def test_missing_seed_duplicate_seed_and_label_permutation_fail(self):
        for mutation in ("missing", "duplicate", "class_order", "truth"):
            rows = ensemble_rows()
            if mutation == "missing":
                rows.pop(1)
            elif mutation == "duplicate":
                rows.append(copy.deepcopy(rows[0]))
            elif mutation == "class_order":
                rows[0]["class_order"] = ["F", "B", "I"]
            else:
                rows[0]["true_label"] = "F"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                audit.verify_seed_ensemble(rows, [11, 12, 13])

    def test_partial_temporal_frame_and_invalid_padding(self):
        result = audit.verify_sequence_payload(np.ones((3, 2)), np.array([True, True, False]), [1, .4, 0], [[0, .175], [.16, .23], [.32, .32]], .23)
        self.assertEqual(result["partial_frames"], 1)
        with self.assertRaisesRegex(ValueError, "outside original"):
            audit.verify_sequence_payload(np.ones((1, 2)), np.array([True]), [.4], [[0, .175]], .064)

    def test_zero_coverage_token_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "coverage disagree"):
            audit.verify_sequence_payload(np.ones((2, 2)), np.array([True, True]), [1, 0], [[0, .1], [.1, .1]], .1)

    def test_padding_invariance_detects_unmasked_temporal_pool(self):
        values, valid = np.array([[1., 2.], [3., 4.]]), np.ones(2, dtype=bool)
        def softmax(x):
            exp = np.exp(x - x.max(axis=1, keepdims=True))
            return exp / exp.sum(axis=1, keepdims=True)
        def correct(x, mask):
            return softmax((x * mask[:, :, None]).sum(1) / mask.sum(1)[:, None])
        def incorrect(x, mask):
            return softmax(x.mean(1))
        self.assertEqual(audit.verify_padding_invariance(correct, values, valid)["maximum_probability_error"], 0)
        with self.assertRaisesRegex(ValueError, "padding changes"):
            audit.verify_padding_invariance(incorrect, values, valid)

    def test_sensitivity_counts_wrong_to_wrong_flips(self):
        metrics = audit.paired_stability_metrics([0, 2, 0], [[.8, .1, .1], [.1, .8, .1], [.1, .8, .1]], [[.1, .8, .1], [.8, .1, .1], [.1, .8, .1]])
        self.assertAlmostEqual(metrics["flip_rate"], 2 / 3)
        self.assertEqual(metrics["correct_to_incorrect"], 1)
        self.assertEqual(metrics["incorrect_to_other_incorrect"], 1)
        self.assertEqual(metrics["unchanged_prediction"], 1)
        self.assertAlmostEqual(metrics["accuracy_change"], -1 / 3)

    def test_stability_owner_equal_weights_do_not_reward_large_owner(self):
        clean = [[1., 0, 0]] * 4
        changed = [[0, 1., 0], [1., 0, 0], [1., 0, 0], [1., 0, 0]]
        weighted = audit.paired_stability_metrics([0] * 4, clean, changed, ["small", "large", "large", "large"])
        self.assertAlmostEqual(weighted["flip_rate"], .5)
        self.assertAlmostEqual(weighted["perturbed_accuracy"], .5)
        self.assertAlmostEqual(weighted["mean_probability_l1_sum"], 1.)
        self.assertAlmostEqual(weighted["transition_mass"]["correct_to_wrong"], .5)
        self.assertAlmostEqual(audit.paired_stability_metrics([0] * 4, clean, changed)["flip_rate"], .25)

    def test_probability_inputs_require_normalization_and_finite_values(self):
        for probabilities in ([.3, .3, .3], [float("nan"), .5, .5], [-.1, .5, .6], [.5, .5]):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                audit.verify_probability_vector(probabilities, ["B", "F", "I"])

    def test_independent_metrics_match_literal_confusion_example(self):
        metrics = audit.independent_metrics([0, 1, 2], [[1, 0, 0], [1, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["macro_f1"], 5 / 9)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["ece"], 1 / 3)
        self.assertAlmostEqual(metrics["brier_score"], 2 / 3)
        weighted = audit.independent_metrics([0, 1, 2], [[1, 0, 0], [1, 0, 0], [0, 0, 1]], [1, 2, 1])
        self.assertAlmostEqual(weighted["accuracy"], .5)
        self.assertAlmostEqual(weighted["macro_f1"], .5)
        self.assertAlmostEqual(weighted["ece"], .5)


if __name__ == "__main__":
    unittest.main()

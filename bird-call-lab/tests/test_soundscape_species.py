"""Regression tests for paired species training and validation-only decisions."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

path = Path(__file__).resolve().parents[1] / "tools/soundscape_species.py"
spec = importlib.util.spec_from_file_location("species_experiment", path)
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)


class SpeciesChecks(unittest.TestCase):
    def test_native_and_learned_logit_fusion(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(24, 8))
        x[0] = 0
        w, b = rng.normal(size=(3, 4)), rng.normal(size=3)
        y = ["a", "b", "c"] * 8
        prior = x[:, :4] @ w.T + b
        for dims in (4, 8):
            z = normalize(x[:, :dims])
            lr = LogisticRegression().fit(z, y)
            for weight in (0, .5, 4):
                head = ss.compile_head(x, lr.classes_, lr, dims, (w, b), weight)
                np.testing.assert_allclose(head.predict_proba(x), softmax(
                    lr.decision_function(z) + weight * prior, axis=1), atol=1e-10)
            native = ss.compile_head(x, lr.classes_, None, dims, (w, b), 1)
            np.testing.assert_allclose(native.predict_proba(x), softmax(prior, axis=1))

    def test_refuse_misaligned_classes(self):
        x = np.eye(3)
        with self.assertRaisesRegex(ValueError, "order"):
            ss.compile_head(x, ["c", "a", "b"], LogisticRegression().fit(x, ["a", "b", "c"]),
                            3, (x, np.zeros(3)), .5)

    def test_threshold_requires_both_domains(self):
        domains = np.array(["xc", "xc", "sc", "sc"])
        s = np.array([[.6, .4], [.9, .1], [.66, .34], [.8, .2]])
        policy = {"minimum_score": .55, "min_accepted": 1, "target_accuracy": .75}
        threshold = ss.domain_threshold(s, ["a", "a", "b", "a"], ["a", "b"], domains, policy)
        self.assertTrue(.66 < threshold < .8)
        policy["min_accepted"] = 2
        self.assertGreater(ss.domain_threshold(s, ["a", "a", "b", "a"], ["a", "b"], domains, policy), 1)

    def test_roles_exclude_old_test(self):
        with self.assertRaisesRegex(ValueError, "XC role"):
            ss.validate_roles([dict(id="XC1", split="train")], {"XC1": "train"}, {"XC1": "test"})

    def test_weak_types_rejected(self):
        with self.assertRaisesRegex(ValueError, "Weak type"):
            ss.validate_roles([dict(id="CEB-SC-1", split="train", types=["song"], annotation_quality="weak")],
                              {"CEB-SC-1": "train"}, {})

    def test_macro_f1_counts_only_truth_labels(self):
        m = ss.metrics(["a", "b"], ["c", "b"], [.9, .91], .98)
        self.assertEqual(m["macro_f1"], .5)
        self.assertIsNone(m["accepted_accuracy"])

    def test_domain_weights_and_regression_floor(self):
        release = {"xc": {"macro_f1": .8}, "sc": {"macro_f1": .4}}
        item = {"xc": {"macro_f1": .76}, "sc": {"macro_f1": .99}}
        self.assertEqual(ss.rank_candidate(item, release, .02), -1.)
        self.assertAlmostEqual(ss.rank_candidate(item, release, .05), .875)


if __name__ == "__main__":
    unittest.main()

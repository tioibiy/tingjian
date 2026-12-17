import unittest
import importlib.util
from pathlib import Path

import numpy as np

from animal_voice.affect_stability_v2 import choose_subset, perturb_wave, sensitivity_metrics


class AffectStabilityV2Tests(unittest.TestCase):
    def test_selection_is_order_and_label_independent(self):
        rows = [{"id": str(i), "group": str(i % 3), "label": i % 2} for i in range(20)]
        first = [r["id"] for r in choose_subset(rows, "group", "id", 2)]
        changed = [{**r, "label": 99} for r in reversed(rows)]
        self.assertEqual(first, [r["id"] for r in choose_subset(changed, "group", "id", 2)])
        self.assertEqual(len(first), 6)

    def test_noise_is_exact_snr_reproducible_and_does_not_mutate(self):
        original = np.sin(np.arange(16000) * .03).astype(np.float32) * .5
        snapshot = original.copy()
        result, audit = perturb_wave(original, 16000, "white_noise_snr25", "same")
        repeated, _ = perturb_wave(original, 16000, "white_noise_snr25", "same")
        other, _ = perturb_wave(original, 16000, "white_noise_snr25", "other")
        np.testing.assert_array_equal(original, snapshot)
        np.testing.assert_array_equal(result, repeated)
        self.assertFalse(np.array_equal(result, other))
        self.assertAlmostEqual(audit["actual_snr_db"], 25, places=4)

    def test_gain_and_silence_preserve_content(self):
        wave = np.array([.4, -.2, 1.2], dtype=np.float32)
        gain, _ = perturb_wave(wave, 8000, "gain_half", "x")
        np.testing.assert_array_equal(gain, wave * .5)
        padded, audit = perturb_wave(wave, 8000, "silence_100ms_each_side", "x")
        np.testing.assert_array_equal(padded[800:-800], wave)
        self.assertEqual(len(padded), 1603)
        self.assertTrue(audit["peak_exceeds_one"])
        self.assertTrue(audit["added_silence_is_valid_input_audio"])

    def test_silent_noise_is_explicit_noop(self):
        wave = np.zeros(100, np.float32)
        result, audit = perturb_wave(wave, 8000, "white_noise_snr25", "x")
        np.testing.assert_array_equal(wave, result)
        self.assertTrue(audit["snr_undefined"])
        self.assertIsNone(audit["actual_snr_db"])

    def test_flips_include_wrong_stable_predictions(self):
        clean = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .8, .1]])
        changed = np.array([[.1, .8, .1], [.1, .1, .8], [.1, .8, .1]])
        metrics = sensitivity_metrics([0, 2, 0], clean, changed)
        self.assertAlmostEqual(metrics["prediction_flip_rate"], 2/3)
        self.assertEqual(metrics["transition_clip_counts"], {"correct_to_correct": 0, "correct_to_wrong": 1, "wrong_to_correct": 1, "wrong_to_wrong": 1})
        self.assertAlmostEqual(sum(metrics["transition_mass"].values()), 1)
        self.assertAlmostEqual(metrics["accuracy_change"], 0)

    def test_invalid_probabilities_fail(self):
        with self.assertRaises(ValueError):
            sensitivity_metrics([0], [[1, 1, 1]], [[.5, .2, .3]])

    def test_replay_uses_legacy_mean_and_drops_only_invalid_sequence_frames(self):
        path = Path(__file__).resolve().parents[1] / "tools/evaluate_affect_stability_v2.py"
        spec = importlib.util.spec_from_file_location("sensitivity_replay_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        arrays = {"legacy_panns_mean": np.array([1., 2.]), "panns_valid_mean": np.array([9., 9.]),
                  "egemaps": np.array([np.nan, 3.]), "panns_sequence": np.array([[1., 2.], [3., 4.], [1e20, 1e20]]),
                  "panns_valid": np.array([True, True, False])}
        np.testing.assert_array_equal(module.feature_input(arrays, "panns"), [1., 2.])
        np.testing.assert_array_equal(module.feature_input(arrays, "panns_sequence"), [[1., 2.], [3., 4.]])
        np.testing.assert_equal(module.feature_input(arrays, "egemaps_panns"), [np.nan, 3., 1., 2.])


if __name__ == "__main__":
    unittest.main()

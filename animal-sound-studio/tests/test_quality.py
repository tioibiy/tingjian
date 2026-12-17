from pathlib import Path
import sys
import unittest

import numpy as np

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO), str(STUDIO.parent / "src")]
from quality_audio import safe_playback, wave_stats, capture_decoder
from analyze_quality import match_loudness


class QualityAudio(unittest.TestCase):
    def setUp(self):
        self.rate = 44100
        t = np.arange(self.rate) / self.rate
        self.wave = np.repeat((1.4 * np.sin(2 * np.pi * 997 * t))[:, None], 2, axis=1).astype(np.float32)

    def test_preserves_overshoots_by_constant_gain(self):
        original = self.wave.copy()
        result, gain = safe_playback(self.wave, self.rate)
        self.assertLess(gain, 1)
        self.assertTrue(np.array_equal(self.wave, original))
        np.testing.assert_allclose(result, original * gain, rtol=2e-7, atol=1e-7)
        self.assertGreater(wave_stats(original, self.rate)["samples_over_one"], 0)
        self.assertEqual(wave_stats(result, self.rate)["samples_at_one"], 0)
        self.assertLess(wave_stats(result, self.rate)["peak_4x_estimate"], 10 ** (-1 / 20) + 1e-6)
        self.assertGreater(np.max(np.abs(result - np.clip(original, -1, 1) * gain)), .1)

    def test_quiet_audio_is_not_changed(self):
        quiet = self.wave * .01
        result, gain = safe_playback(quiet, self.rate)
        self.assertEqual(gain, 1)
        self.assertTrue(np.array_equal(result, quiet))

    def test_loudness_match_is_independent_of_input_gain(self):
        matched, info, target = match_loudness([self.wave * .1, self.wave * .5], self.rate)
        np.testing.assert_allclose(matched[0], matched[1], atol=1e-7)
        self.assertLessEqual(target, -23)
        self.assertLess(abs(info[0]["matched_lufs"] - info[1]["matched_lufs"]), .05)

    def test_rejects_invalid_or_unmeasurable_audio(self):
        for value in (np.full((10, 2), np.nan), np.empty((0, 2))):
            with self.assertRaises(ValueError):
                safe_playback(value, self.rate)
        with self.assertRaises(ValueError):
            match_loudness([np.zeros((self.rate, 2), dtype=np.float32)], self.rate)

    def test_capture_restores_upstream_on_error(self):
        class Module:
            sample_diffusion = object()
        module = Module()
        original = module.sample_diffusion
        with self.assertRaises(RuntimeError):
            with capture_decoder(module):
                self.assertIsNot(module.sample_diffusion, original)
                raise RuntimeError("generation failed")
        self.assertIs(module.sample_diffusion, original)


if __name__ == "__main__":
    unittest.main()

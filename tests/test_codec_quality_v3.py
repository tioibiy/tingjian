import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import analyze_codec_quality_v3 as module


class CodecQualityTests(unittest.TestCase):
    def row(self, identity, label, split="train", okay=True):
        return {"source_id": str(identity), "label": label, "split": split,
                "automatic_technical_checks_passed": okay,
                "duration_seconds": 1.0, "release_sample_rate": 44100}

    def test_panel_excludes_test_and_technical_failures(self):
        rows = [self.row(i, label) for label in ("cat", "dog") for i in (20, 30, 40)]
        for row in rows[3:]:
            row["source_id"] = str(int(row["source_id"]) + 100)
        rows += [self.row(1, "cat", "test"), self.row(2, "dog", okay=False)]
        selected = module.select_sources(rows[::-1])
        self.assertEqual([r["source_id"] for r in selected], ["20", "30", "40", "120", "130", "140"])

    def test_incomplete_panel_fails(self):
        with self.assertRaises(ValueError):
            module.select_sources([self.row(1, "cat")])

    def test_difference_uses_actual_gain(self):
        t = np.arange(44100)/44100
        x = np.column_stack([np.sin(2*np.pi*440*t)]*2)
        result = module.differences(x, x/2, 44100)
        self.assertAlmostEqual(result["sample_aligned_snr_db"], 6.020599913, places=6)
        self.assertAlmostEqual(result["spectral_convergence"], .5, places=6)
        self.assertAlmostEqual(result["rms_ratio"], .5, places=6)

    def test_nonfinite_or_shape_mismatch_fails(self):
        x = np.ones((1024, 2))
        for bad in (x[:500], x*np.nan):
            with self.assertRaises(ValueError):
                module.differences(x, bad, 44100)


if __name__ == "__main__":
    unittest.main()

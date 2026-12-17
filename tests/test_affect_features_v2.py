import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.affect_features_v2 import digest, sequence_statistics, time_support, validate_cache, write_json


class AffectFeatureContractTests(unittest.TestCase):
    def test_short_beats_token_is_partial_and_full_padding_excluded(self):
        times, coverage, valid = time_support(3, .16, .175, .064)
        np.testing.assert_allclose(times[0], [0, .064])
        self.assertAlmostEqual(float(coverage[0]), .064/.175, places=6)
        self.assertEqual(valid.tolist(), [True, False, False])
        self.assertEqual(times[1:].tolist(), [[.064, .064], [.064, .064]])

    def test_tail_not_divisible_by_patch_is_accounted_for(self):
        times, coverage, valid = time_support(3, .16, .175, .333)
        self.assertEqual(valid.tolist(), [True, True, True])
        self.assertAlmostEqual(times[-1, 1], .333)
        self.assertAlmostEqual(float(coverage[-1]), .013/.175, places=6)

    def test_padding_does_not_affect_statistics(self):
        x = np.array([[1, 3], [3, 7], [999, -999]], dtype=np.float32)
        mean, std, maximum = sequence_statistics(x, [True, True, False])
        np.testing.assert_allclose(mean, [2, 5])
        np.testing.assert_allclose(std, [1, 2])
        np.testing.assert_allclose(maximum, [3, 7])
        with self.assertRaises(ValueError):
            sequence_statistics(x, [False, False, False])

    def test_time_frequency_flatten_order(self):
        # Official Conv2D grid is [batch, channel, time, frequency].
        grid = np.arange(2*3*8).reshape(1, 2, 3, 8)
        flattened = grid.reshape(1, 2, -1).transpose(0, 2, 1)
        time_sequence = flattened[0].reshape(3, 8, 2).mean(axis=1)
        np.testing.assert_array_equal(time_sequence, grid[0].mean(axis=2).T)
        self.assertEqual(time_sequence.shape, (3, 2))

    def test_cache_rejects_changed_contract_and_modified_bytes(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p = Path(d)
            np.savez_compressed(p / "artifact.npz", values=np.ones((2, 3)))
            contract = {"config_sha256": "a", "source_manifest_sha256": "b", "model_sha256": "c"}
            write_json(p / "metadata.json", {**contract, "artifact_sha256": digest(p/"artifact.npz")})
            validate_cache(p, contract)
            with self.assertRaisesRegex(ValueError, "provenance"):
                validate_cache(p, {**contract, "model_sha256": "changed"})
            with (p / "artifact.npz").open("ab") as f:
                f.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                validate_cache(p, contract)


if __name__ == "__main__":
    unittest.main()

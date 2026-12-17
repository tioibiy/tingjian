import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animal_voice.affect_features_v3 import perturb, coverage_mean, shifted_support, seed_for


class AugmentationFeatureTests(unittest.TestCase):
    def setUp(self):
        self.x = np.sin(np.arange(1600, dtype=np.float32)*.07)*.4

    def test_train_determinism_and_identity_separation(self):
        for condition in ("gain", "noise", "silence"):
            a, audit = perturb(self.x,16000,"cat","a",condition)
            b, _ = perturb(self.x,16000,"cat","a",condition)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(audit["seed"],seed_for("cat","a",condition,"train"))
            self.assertNotEqual(audit["seed"],seed_for("cat","b",condition,"train"))
            self.assertFalse(audit["clipping_applied"])

    def test_noise_actual_snr(self):
        a, audit = perturb(self.x,16000,"cat","a","noise20",phase="stress")
        actual = 20*np.log10(np.linalg.norm(self.x.astype(float))/np.linalg.norm(a.astype(float)-self.x))
        self.assertAlmostEqual(actual,20.,places=5)

    def test_silence_preserves_original(self):
        a, audit = perturb(self.x,16000,"dog","a","silence",phase="stress")
        self.assertEqual(len(a),len(self.x)+7200)
        np.testing.assert_array_equal(a[2400:-4800],self.x)
        self.assertFalse(np.any(a[:2400]));self.assertFalse(np.any(a[-4800:]))

    def test_gain_no_clipping(self):
        a,_=perturb(np.ones(10,dtype=np.float32),16000,"dog","a","gain_high",phase="stress")
        np.testing.assert_array_equal(a,np.full(10,1.6,dtype=np.float32))

    def test_composite_silence_not_noised(self):
        a,audit=perturb(self.x,16000,"dog","a","composite",phase="stress")
        self.assertFalse(np.any(a[:2400]));self.assertFalse(np.any(a[-4800:]))
        active=a[2400:-4800]; ref=self.x*np.float32(.35)
        self.assertAlmostEqual(20*np.log10(np.linalg.norm(ref.astype(float))/np.linalg.norm(active.astype(float)-ref)),20.,places=5)

    def test_shifted_support_and_pooling(self):
        cov,valid=shifted_support(2,.16,.175,.17,.0825)
        np.testing.assert_allclose(cov,[.0925/.175,.0925/.175],atol=1e-7)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(coverage_mean(np.array([[1,2],[3,4]],dtype=np.float32),[.25,.75]),[2.5,3.5])

    def test_one_token_exact_and_invalid_coverage(self):
        x=np.array([[.12345678,9.876543]],dtype=np.float32)
        np.testing.assert_array_equal(coverage_mean(x,[.0001]),x[0])
        with self.assertRaises(ValueError):coverage_mean(x,[0])
        with self.assertRaises(ValueError):coverage_mean(x,[1.01])


if __name__ == "__main__":unittest.main()

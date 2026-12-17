import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import analyze_affect_augmentation_v3 as analysis


class AnalysisContractTests(unittest.TestCase):
    def test_pairs_preserve_all_treatments_and_directions(self):
        pairs=analysis.declared_pairs()
        self.assertEqual(len(pairs),23)
        self.assertEqual(len(set(pairs)),23)
        self.assertEqual(pairs[-1],("selected_primary","clean_selected"))
        self.assertIn(("panns_mean__center_coverage","panns_mean__right_coverage"),pairs)
        self.assertNotIn(("panns_mean__clean","panns_mean__gain"),pairs)

    def test_resampling_preserves_units_and_reuses_draws(self):
        a=analysis.resampling(["a","a","b"],True)
        b=analysis.resampling(["a","a","b"],True)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(a[2].sum(1),np.full(2000,2))
        np.testing.assert_array_equal(a[3],[1,1])

    def test_constant_failure_detected_despite_stability(self):
        y=np.array([0,1,2]);p=np.tile([.8,.1,.1],(3,1))
        result,draws=analysis.stability(y,p,p,np.ones(3)/3,analysis.resampling(["a","b","c"],False),False)
        self.assertEqual(result["prediction_flip_rate"],0)
        self.assertEqual(result["mean_total_variation"],0)
        self.assertEqual(int((p.argmax(1)==y).sum()),1)
        np.testing.assert_array_equal(draws,np.zeros((2000,5)))

    def test_owner_equal_transitions_are_not_clip_equal(self):
        y=np.array([0,0,1]);clean=np.array([[.8,.1,.1],[.8,.1,.1],[.1,.8,.1]])
        changed=clean.copy();changed[2]=[.8,.1,.1]
        result,_=analysis.stability(y,clean,changed,np.array([.25,.25,.5]),analysis.resampling(["a","a","b"],True),True)
        self.assertAlmostEqual(result["prediction_flip_rate"],.5)
        self.assertAlmostEqual(result["correct_to_wrong_rate"],.5)
        self.assertAlmostEqual(result["mean_total_variation"],.35)
        self.assertEqual(result["clip_counts"]["flipped"],1)

    def test_paired_difference_cancels_shared_uncertainty(self):
        draws=np.arange(2000,dtype=float)[:,None]
        result=analysis.difference({"m":4.},{"m":2.},draws+2,draws,["m"])
        self.assertEqual(result["m"],{"delta":2.,"ci95":[2.,2.]})


if __name__=="__main__":unittest.main()

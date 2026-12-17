"""Verify playback media without the source drive or a running inference service."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.signal import correlate
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "miniprogram/demo"


class MediaTest(unittest.TestCase):
    def test_clips(self):
        refs = json.loads((ROOT / "tools/pet_sources.json").read_text(encoding="utf-8"))
        self.assertEqual({r["file"] for r in refs}, {p.name for p in DEMO.glob("pet-*.mp3")})
        self.assertEqual(len({r["sha256"] for r in refs}), 33)
        for ref in refs:
            p = DEMO / ref["file"]
            with self.subTest(file=p.name):
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), ref["mp3_sha256"])
                x, rate = sf.read(p)
                self.assertEqual((x.ndim, rate), (1, 24000))
                self.assertTrue(.75 < len(x) / rate < 4)
                self.assertTrue(np.isfinite(x).all() and x.std() > .003)
                self.assertLess(np.max(np.abs(x)), .4)

    def test_annotation_alignment(self):
        wav, rate = sf.read(ROOT / "tests/fixtures/annotation.wav")
        mp3, result_rate = sf.read(DEMO / "annotation.mp3")
        self.assertEqual(rate, result_rate)
        self.assertEqual(len(wav), 8 * rate)
        self.assertEqual(wav.shape, mp3.shape)
        self.assertEqual(correlate(mp3, wav, method="fft").argmax() - len(wav) + 1, 0)
        self.assertGreater(np.corrcoef(wav, mp3)[0, 1], .99)


if __name__ == "__main__":
    unittest.main()

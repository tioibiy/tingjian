"""Numerical parity of the packaged JS acoustic models with the trained Python heads."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "wechat/miniprogram"
sys.path.insert(0, str(ROOT / "src"))

from animal_voice.affect_inference import load_linear_artifact
from animal_voice.context_training import acoustic_features, predict_saved_head
from animal_voice.dog_training import linear_logits, probabilities


# Pass exactly the same mono Float32 samples to both extractors without a WAV round-trip.
NODE = """
const { acousticFeatures, predict } = require('./utils/petModel')
const pcm = require('fs').readFileSync(0)
const samples = new Float32Array(pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + pcm.length))
const rate = Number(process.argv[1])
const features = Array.from(acousticFeatures(samples, rate))
const results = process.argv.slice(2).map(key => predict(samples, rate, key).summary)
process.stdout.write(JSON.stringify({features, results}))
"""


def reference_heads(features, key):
    if key == "cat":
        model = ROOT / "runs/catmeows_context_v1/models/acoustic_final.npz"
        yield predict_saved_head(model, features)[0], None
        return
    for attribute in ("arousal", "valence"):
        folder = ROOT / f"runs/dog_emotion_v1/models/{key}_{attribute}_acoustic"
        meta, model = load_linear_artifact(folder)
        logits = linear_logits(model, features[None])
        yield probabilities(logits, meta["temperature"])[0], meta["config"]["low_confidence_threshold"]


class PetModelTest(unittest.TestCase):
    def compare(self, samples, rate, *keys):
        node = subprocess.run(["node", "-e", NODE, str(rate), *keys], cwd=APP,
                              input=samples.astype("<f4", copy=False).tobytes(),
                              capture_output=True, timeout=30)
        self.assertEqual(node.returncode, 0, node.stderr.decode("utf-8", "replace"))
        actual = json.loads(node.stdout)
        features = acoustic_features(samples, rate)
        self.assertEqual(len(actual["features"]), 83)
        np.testing.assert_allclose(actual["features"], features, rtol=1e-5, atol=1e-6)
        self.assertEqual(len(actual["results"]), len(keys))
        for key, rows in zip(keys, actual["results"]):
            heads = list(reference_heads(features, key))
            self.assertEqual(len(rows), len(heads), key)
            # Keep the display vocabulary of the full models, but use the acoustic scores.
            demo = json.loads((Path(__file__).parent / f"fixtures/{key}.json").read_text(encoding="utf-8"))
            display = demo["result"]["summary"]
            self.assertEqual(len(rows), len(display))
            for row, (expected, threshold), original in zip(rows, heads, display):
                scores = row["scores"]
                self.assertEqual(row["title"], original["title"])
                self.assertEqual([r["label"] for r in scores], [r["label"] for r in original["scores"]])
                np.testing.assert_allclose([r["score"] for r in scores], expected,
                                           rtol=1e-5, atol=1e-6, err_msg=key)
                self.assertEqual(row["label"], scores[expected.argmax()]["label"])
                if threshold is not None:
                    self.assertIs(row["low_confidence"], bool(expected.max() < threshold))

    def test_packaged_recordings(self):
        for key in ("cat", "husky", "shiba"):
            with self.subTest(key=key):
                samples, rate = sf.read(APP / f"demo/{key}.wav", dtype="float32")
                self.compare(samples, rate, key)

    def test_five_second_recording(self):
        rate = 16000
        t = np.arange(5 * rate) / rate
        chirp = 0.3 * np.sin(2 * np.pi * (310 * t + 90 * t**2))
        samples = (chirp + np.random.default_rng(19).normal(0, 0.01, len(t))).astype("float32")
        samples[:rate // 4] = 0  # Include silence before a call and a partially silent frame.
        self.compare(samples, rate, "cat", "husky", "shiba")

    def test_non_power_of_two_window_and_partial_tail(self):
        samples = np.random.default_rng(20).uniform(-0.2, 0.2, 31357).astype("float32")
        self.compare(samples, 44100, "husky")


if __name__ == "__main__":
    unittest.main()

"""Evidence-boundary tests; no model weights, GPU work, or synthetic deliverables."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generation_v2_common import prepare_device, save_clamp_comparison
from generation_v2_raw_capture import capture_once, validate_jobs
from animal_voice.tangoflux_backend import duration_generation_parameters, generate_tangoflux

try:
    import torch
    import numpy as np
    import soundfile as sf
except ImportError:
    torch = None


class PlanTests(unittest.TestCase):
    def test_issue_keeps_reported_sample(self):
        issue = json.loads((ROOT / "reports/generation_v2_cat_issue_plan.json").read_text())
        self.assertEqual(len(issue["jobs"]), 1)
        job = validate_jobs(issue)[0]
        self.assertEqual((job["label"], job["scenario"], job["seed"], job["duration_seconds"]), ("cat", "spaced", 29, 5))

    def test_confirmation_seeds_are_disjoint(self):
        dev = json.loads((ROOT / "reports/generation_v2_cat_development_plan.json").read_text())
        holdout = json.loads((ROOT / "reports/generation_v2_cat_confirmation_plan.json").read_text())
        self.assertFalse({j["seed"] for j in dev["jobs"]} & {j["seed"] for j in holdout["jobs"]})
        self.assertEqual({j["seed"] for j in holdout["jobs"]}, {101, 211, 307, 419})

    def test_unsafe_job_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            validate_jobs({"jobs": [{"job_id": "../overwrite", "seed": 29, "prompt": "cat", "duration_seconds": 5}]})

    def test_cuda_requires_allocation(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "allocated"):
                prepare_device("cuda")


class TangoDurationContractTests(unittest.TestCase):
    def setUp(self):
        self.network = SimpleNamespace(audio_seq_len=645, max_duration=30)
        self.vae = SimpleNamespace(config=SimpleNamespace(sampling_rate=44100, downsampling_ratios=[2, 4, 4, 8, 8]))

    def test_only_native_capacity_boundary_adds_a_real_latent(self):
        for duration in (5, 15, 29.95):
            row = duration_generation_parameters(self.network, self.vae, {"duration_seconds": duration})
            self.assertEqual((row["effective_latent_length"], row["extra_generated_latents"]), (645, 0))
        row = duration_generation_parameters(self.network, self.vae, {"duration_seconds": 30})
        self.assertEqual((row["requested_frames"], row["effective_latent_length"], row["extra_generated_latents"]), (1323000, 646, 1))
        self.assertEqual((row["padding_frames"], row["copied_tail_frames"]), (0, 0))

    def test_unverified_decoder_configuration_rejected(self):
        self.vae.config.sampling_rate = 48000
        with self.assertRaisesRegex(ValueError, "verified"):
            duration_generation_parameters(self.network, self.vae, {"duration_seconds": 30})


@unittest.skipIf(torch is None, "CPU tensor/audio packages not installed")
class TangoDurationGenerationTests(unittest.TestCase):
    def test_extra_latent_enters_full_inference_and_decoding_then_crops(self):
        calls = []
        class Network:
            audio_seq_len, max_duration = 645, 30
            def inference_flow(self, prompt, **kwargs):
                calls.append((self.audio_seq_len, kwargs))
                return torch.zeros(1, self.audio_seq_len, 64)
        class Vae:
            config = SimpleNamespace(sampling_rate=44100, downsampling_ratios=[2, 4, 4, 8, 8])
            def decode(self, latents):
                values = torch.arange(latents.shape[-1] * 2048, dtype=torch.float32)
                return SimpleNamespace(sample=values.repeat(2, 1).unsqueeze(0))
        network = Network()
        audio, metadata = generate_tangoflux(network, Vae(), {"prompt": "test", "seed": 17, "duration_seconds": 30},
            {"num_inference_steps": 50, "guidance_scale": 4.5}, torch, return_metadata=True)
        self.assertEqual(calls[0][0], 646)
        self.assertEqual(calls[0][1]["num_inference_steps"], 50)
        self.assertEqual(audio.shape, (1323000, 2))
        self.assertEqual(audio[-1, 0], 1322999)
        self.assertEqual(metadata["decoded_frames"], 1323008)
        self.assertEqual(metadata["cropped_final_frames"], 8)
        self.assertEqual(network.audio_seq_len, 645)

    def test_latent_length_restored_on_inference_failure(self):
        class Network:
            audio_seq_len, max_duration = 645, 30
            def inference_flow(self, *args, **kwargs):
                raise RuntimeError("expected test failure")
        network = Network()
        vae = SimpleNamespace(config=SimpleNamespace(sampling_rate=44100, downsampling_ratios=[2, 4, 4, 8, 8]))
        with self.assertRaisesRegex(RuntimeError, "expected test failure"):
            generate_tangoflux(network, vae, {"prompt": "test", "seed": 17, "duration_seconds": 30},
                {"num_inference_steps": 50, "guidance_scale": 4.5}, torch)
        self.assertEqual(network.audio_seq_len, 645)


@unittest.skipIf(torch is None, "CPU tensor/audio packages not installed")
class CaptureTests(unittest.TestCase):
    def test_same_call_raw_capture_and_restoration(self):
        original = lambda **kwargs: torch.tensor([[[1.25, -1.5, 0.2]]])
        module = SimpleNamespace(sample_diffusion=original)
        class Model:
            def generate(self, **kwargs):
                return module.sample_diffusion(decode=True).float().clamp(-1, 1)
        raw, returned = capture_once(Model(), module, {}, torch)
        self.assertIs(module.sample_diffusion, original)
        self.assertEqual(raw[0, 0], 1.25)
        self.assertEqual(returned[0, 0], 1.0)

    def test_restore_wrapper_after_error(self):
        original = lambda **kwargs: None
        module = SimpleNamespace(sample_diffusion=original)
        class Model:
            def generate(self, **kwargs):
                raise RuntimeError("test exception")
        with self.assertRaisesRegex(RuntimeError, "test exception"):
            capture_once(Model(), module, {}, torch)
        self.assertIs(module.sample_diffusion, original)

    def test_reject_changed_return_wave(self):
        module = SimpleNamespace(sample_diffusion=lambda **kwargs: torch.tensor([[[0.5]]]))
        class Model:
            def generate(self, **kwargs):
                return module.sample_diffusion(decode=True) * 0.5
        with self.assertRaisesRegex(ValueError, "reproduce"):
            capture_once(Model(), module, {}, torch)

    def test_float_preservation_and_common_gain(self):
        with tempfile.TemporaryDirectory(prefix="generation_v2_", dir=ROOT / "tests") as temporary:
            directory = Path(temporary) / "comparison"
            raw = np.array([[1.25, -1.5], [0.5, -0.25]], dtype=np.float32)
            clamped = np.clip(raw, -1, 1)
            result = save_clamp_comparison(directory, raw, clamped, 44100)
            saved, _ = sf.read(directory / "raw_decoder.wav", dtype="float32", always_2d=True)
            self.assertTrue(np.array_equal(raw, saved))
            self.assertEqual(result["clamp_changed_sample_count"], 2)
            self.assertAlmostEqual(result["common_preview_gain"], 0.95 / 1.5)
            preview, _ = sf.read(directory / "clamped_common_gain.wav", dtype="float32", always_2d=True)
            self.assertTrue(np.array_equal(preview, clamped * result["common_preview_gain"]))

    def test_invalid_raw_is_not_saved(self):
        with tempfile.TemporaryDirectory(prefix="generation_v2_", dir=ROOT / "tests") as temporary:
            with self.assertRaises(ValueError):
                save_clamp_comparison(Path(temporary) / "nan", np.array([[np.nan]]), np.array([[np.nan]]), 44100)


if __name__ == "__main__":
    unittest.main()

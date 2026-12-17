"""CPU fixtures verify saved samples, attenuation, and both production entry points."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from animal_voice.audio_output import save_generated_audio
from animal_voice.common import file_hash

ROOT = Path(__file__).resolve().parents[1]
try:
    import numpy as np
    import soundfile as sf
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(np is None, "Requires CPU array/audio packages")
class AudioOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="audio_output_", dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def test_overrange_raw_is_preserved_and_playback_uses_one_gain(self):
        raw = np.array([[1.413656, -1.2], [0.4, -0.1], [0, 0]], dtype=np.float32)
        untouched = raw.copy()
        path = self.directory / "audio.wav"
        result = save_generated_audio(path, raw, 44100, backend="tangoflux")
        source, _ = sf.read(self.directory / result["raw_path"], dtype="float32", always_2d=True)
        played, rate = sf.read(path, dtype="float32", always_2d=True)
        self.assertTrue(np.array_equal(raw, untouched))
        self.assertTrue(np.array_equal(source, raw))
        self.assertGreater(source.max(), 1)
        self.assertEqual(played.shape, raw.shape)
        self.assertEqual(rate, 44100)
        self.assertLess(result["playback_constant_gain"], 1)
        expected = (raw.astype(np.float64) * result["playback_constant_gain"]).astype(np.float32)
        self.assertTrue(np.array_equal(played, expected))
        self.assertLessEqual(float(np.abs(played).max()), 0.95)
        self.assertEqual(result["peak_amplitude"], float(np.abs(played).max()))
        self.assertEqual(result["rms_amplitude"], float(np.sqrt(np.mean(played.astype(np.float64) ** 2))))
        self.assertEqual(result["raw_sha256"], file_hash(self.directory / result["raw_path"]))
        self.assertEqual(result["sha256"], file_hash(path))

    def test_quiet_and_silent_inputs_are_not_amplified(self):
        for index, raw in enumerate((np.array([0.2, -0.1, 0], dtype=np.float32), np.zeros(3, dtype=np.float32))):
            path = self.directory / f"quiet{index}.wav"
            result = save_generated_audio(path, raw, 44100, backend="tangoflux")
            played, _ = sf.read(path, dtype="float32")
            self.assertEqual(result["playback_constant_gain"], 1)
            self.assertTrue(np.array_equal(raw, played))

    def test_float_rounding_never_exceeds_advertised_ceiling(self):
        raw = np.array([0.95000005, -2.7, 1.1], dtype=np.float32)
        result = save_generated_audio(self.directory / "rounding.wav", raw, 44100, backend="tangoflux")
        self.assertLessEqual(result["peak_amplitude"], 0.95)

    def test_other_backends_keep_original_samples_without_extra_raw_file(self):
        raw = np.array([1.4, -1.2, 0], dtype=np.float32)
        for backend in ("stable-audio-3", "audioldm2"):
            path = self.directory / f"{backend}.wav"
            result = save_generated_audio(path, raw, 44100, backend=backend)
            played, _ = sf.read(path, dtype="float32")
            self.assertTrue(np.array_equal(raw, played))
            self.assertNotIn("raw_path", result)
            self.assertFalse(path.with_name(path.stem + ".raw.wav").exists())

    def test_invalid_input_or_existing_evidence_is_not_published(self):
        path = self.directory / "invalid.wav"
        for raw in (np.array([np.nan]), np.array([]), np.zeros((2, 0))):
            with self.assertRaises(ValueError):
                save_generated_audio(path, raw, 44100, backend="tangoflux")
            self.assertFalse(path.exists())
            self.assertFalse(path.with_name("invalid.raw.wav").exists())
        original = b"existing evidence"
        path.write_bytes(original)
        with self.assertRaises(FileExistsError):
            save_generated_audio(path, np.zeros(3), 44100, backend="tangoflux")
        self.assertEqual(path.read_bytes(), original)

    @unittest.skipIf(torch is None, "Requires CPU torch for entry-point integration")
    def test_runner_and_demo_publish_identical_attenuated_samples_and_metrics(self):
        from animal_voice import demo_executor, runner
        from animal_voice.benchmark import make_benchmark
        from animal_voice.planning import make_plan
        config = json.loads((ROOT / "configs/tangoflux_v2.json").read_text(encoding="utf-8"))
        job = dict(make_benchmark()[0], job_id="unit-output", duration_seconds=1)
        raw = np.tile(np.array([[1.413656, -1.2]], dtype=np.float32), (44100, 1))
        generate = lambda _: raw
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ))
            for module in (runner, demo_executor):
                stack.enter_context(patch.object(module, "select_gpu", return_value="GPU-unit-test"))
                stack.enter_context(patch.object(module, "_load_backend", return_value=(generate, 44100, {"fixture": "CPU test only"})))
            stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
            stack.enter_context(patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(name="CPU fixture", total_memory=0)))
            for name in ("set_device", "reset_peak_memory_stats", "synchronize"):
                stack.enter_context(patch.object(torch.cuda, name, return_value=None))
            for name in ("max_memory_allocated", "max_memory_reserved"):
                stack.enter_context(patch.object(torch.cuda, name, return_value=0))
            run_dir, demo_dir = self.directory / "runner", self.directory / "demo"
            run = runner.run_plan(make_plan([job], config), run_dir)
            execute = demo_executor.create_executor(config=config)
            published = execute(job, demo_dir, lambda _: None, threading.Event())
        run_row, demo_row = run["completed_jobs"][0], published["metrics"]
        a, _ = sf.read(run_dir / run_row["path"], dtype="float32", always_2d=True)
        b, _ = sf.read(demo_dir / published["audio_path"], dtype="float32", always_2d=True)
        self.assertTrue(np.array_equal(a, b))
        for row, directory in ((run_row, run_dir), (demo_row, demo_dir)):
            self.assertLessEqual(row["peak_amplitude"], 0.95)
            self.assertGreater(row["raw_peak_amplitude"], 1)
            self.assertEqual(row["sha256"], file_hash(directory / row["path"]))
            self.assertEqual(row["raw_sha256"], file_hash(directory / row["raw_path"]))
        self.assertEqual(run_row["playback_constant_gain"], demo_row["playback_constant_gain"])


if __name__ == "__main__":
    unittest.main()

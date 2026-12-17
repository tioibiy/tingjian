import copy
from functools import wraps
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from animal_voice.benchmark import make_benchmark, validate_jobs
from animal_voice.common import file_hash, object_hash, safe_data_path
from animal_voice.data import validate_manifest
from animal_voice.planning import make_plan, validate_plan
from animal_voice.runner import select_gpu

ROOT = Path(__file__).resolve().parents[1]


def isolated_gpu_policy_test(method):
    """Exercise the real pre-import guard in a fresh process, independent of discovery order."""
    @wraps(method)
    def run(self):
        test_id = self.id()
        if os.environ.get("ANIMAL_VOICE_GPU_POLICY_TEST_ID") == test_id:
            self.assertNotIn("torch", sys.modules)
            return method(self)
        environment = dict(os.environ)
        environment["ANIMAL_VOICE_GPU_POLICY_TEST_ID"] = test_id
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONPATH"] = os.pathsep.join([
            str(ROOT / "src"), str(ROOT / "tests"), str(ROOT), environment.get("PYTHONPATH", "")])
        result = subprocess.run([sys.executable, "-m", "unittest", test_id, "-v"],
            cwd=ROOT, env=environment, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    return run


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.jobs = make_benchmark()
        self.config = json.loads((ROOT / "configs/audioldm2.json").read_text())

    def test_full_factorial_and_determinism(self):
        self.assertEqual(len(self.jobs), 192)
        self.assertEqual(len({row["label"] for row in self.jobs}), 12)
        self.assertEqual({row["animal_group"] for row in self.jobs}, {"bird", "mammal", "amphibian", "insect"})
        for label in {row["label"] for row in self.jobs}:
            subset = [row for row in self.jobs if row["label"] == label]
            self.assertEqual(len(subset), 16)
            self.assertEqual(len({(row["scenario"], row["seed"]) for row in subset}), 16)
        self.assertEqual(object_hash(self.jobs), object_hash(make_benchmark()))
        validate_jobs(self.jobs)

    def test_plan_has_no_generation_claim(self):
        plan = make_plan(self.jobs, self.config)
        self.assertEqual(plan["status"], "planned_not_generated")
        self.assertEqual(plan["total_requested_audio_seconds"], 960)
        self.assertEqual(plan, make_plan(make_benchmark(), self.config))
        validate_plan(plan)

    def test_tampered_plan_detected(self):
        plan = make_plan(self.jobs, self.config)
        plan["jobs"][0]["prompt"] = "Changed prompt"
        with self.assertRaisesRegex(ValueError, "benchmark_sha256"):
            validate_plan(plan)

    def test_unsafe_job_id_and_duplicates(self):
        jobs = copy.deepcopy(self.jobs)
        jobs[0]["job_id"] = "../escape"
        with self.assertRaises(ValueError):
            validate_jobs(jobs)
        with self.assertRaisesRegex(ValueError, "重复"):
            validate_jobs([self.jobs[0], self.jobs[0]])

    def test_invalid_numeric_fields(self):
        for field, value in (("seed", True), ("seed", -1), ("duration_seconds", float("nan")), ("duration_seconds", 0)):
            with self.subTest(field=field, value=value):
                jobs = copy.deepcopy(self.jobs[:1])
                jobs[0][field] = value
                with self.assertRaises(ValueError):
                    validate_jobs(jobs)

    def test_stable_audio_plan(self):
        config = json.loads((ROOT / "configs/stable_audio_3_small_sfx.json").read_text())
        validate_plan(make_plan(self.jobs, config))
        config["revision"] = "main"
        with self.assertRaisesRegex(ValueError, "revision"):
            make_plan(self.jobs, config)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="animal_voice_test_", dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "record.wav").write_bytes(b"test data is not represented as real audio")
        self.row = {
            "recording_id": "dataset-original-1", "recording_group": "original-recorder-session-1", "label": "dog",
            "source_dataset": "test-fixture", "source_url": "https://example.org/recording/1", "license": "CC0-1.0",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/", "split": "train", "path": "record.wav",
            "sha256": file_hash(self.root / "record.wav"),
        }

    def test_valid_metadata_and_hash(self):
        report = validate_manifest([self.row], self.root)
        self.assertTrue(report["valid"], report)

    def test_group_leak_detected_even_with_different_hash(self):
        other = dict(self.row, recording_id="2", split="test", sha256="0" * 64)
        report = validate_manifest([self.row, other], self.root, check_files=False)
        self.assertFalse(report["valid"])
        self.assertTrue(any("录音组" in error for error in report["errors"]))

    def test_hash_leak_detected_across_different_groups(self):
        other = dict(self.row, recording_id="2", recording_group="another-source", split="validation")
        report = validate_manifest([self.row, other], self.root, check_files=False)
        self.assertTrue(any("sha256 跨 split" in error for error in report["errors"]))

    def test_missing_license_and_unknown_license(self):
        for value in (None, "unknown"):
            report = validate_manifest([dict(self.row, license=value)], self.root)
            self.assertFalse(report["valid"])

    def test_actual_hash_mismatch(self):
        report = validate_manifest([dict(self.row, sha256="a" * 64)], self.root)
        self.assertTrue(any("不符" in error for error in report["errors"]))

    def test_traversal_on_both_platforms(self):
        for path in ("../escape.wav", "..\\escape.wav", "/etc/passwd", "C:\\file.wav", "C:file.wav", "\\\\server\\share\\a.wav", "audio.wav:hidden"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                safe_data_path(self.root, path)

    def test_missing_file_is_not_success(self):
        report = validate_manifest([dict(self.row, path="missing.wav")], self.root)
        self.assertFalse(report["valid"])
        meta = validate_manifest([dict(self.row, path="missing.wav")], self.root, check_files=False)
        self.assertTrue(meta["valid"])
        self.assertFalse(meta["file_hashes_checked"])


class OperationalTests(unittest.TestCase):
    @isolated_gpu_policy_test
    def test_gpu_inherits_first_reserved_device(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}):
            self.assertEqual(select_gpu(), "2")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")

    @isolated_gpu_policy_test
    def test_scheduler_uuid_is_preserved(self):
        device = "GPU-12345678-1234-5678-9012-123456789abc"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": device}):
            self.assertEqual(select_gpu(), device)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], device)
            self.assertEqual(select_gpu(device), device)

    @isolated_gpu_policy_test
    def test_scheduler_uuid_cannot_be_overridden_by_physical_index(self):
        device = "GPU-12345678-1234-5678-9012-123456789abc"
        for requested in ("0", "1", "GPU-unallocated", "MIG-unallocated/1/0"):
            with self.subTest(requested=requested), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": device}):
                with self.assertRaisesRegex(ValueError, "调度分配"):
                    select_gpu(requested)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], device)

    @isolated_gpu_policy_test
    def test_existing_mask_only_allows_narrowing(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}):
            with self.assertRaises(ValueError):
                select_gpu("0")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2,3")
            self.assertEqual(select_gpu("3"), "3")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")

    @isolated_gpu_policy_test
    def test_disabled_or_invalid_allocation_cannot_be_reenabled(self):
        for allocation in ("", "-1", "0,-1", "GPU-good,", " "):
            for requested in (None, "0"):
                with self.subTest(allocation=allocation, requested=requested), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": allocation}):
                    with self.assertRaises(ValueError):
                        select_gpu(requested)
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], allocation)

    @isolated_gpu_policy_test
    def test_no_allocation_allows_single_explicit_device(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(select_gpu("2"), "2")

    @isolated_gpu_policy_test
    def test_mig_allocation_is_preserved(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "MIG-GPU-abc123/1/0"}):
            self.assertEqual(select_gpu(), "MIG-GPU-abc123/1/0")

    @isolated_gpu_policy_test
    def test_gpu_refuses_multi_device_and_disabled_device(self):
        for value in ("0,1", "-1", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_gpu(value)

    @isolated_gpu_policy_test
    def test_gpu_selection_still_rejects_after_torch_import(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-reserved"}), patch.dict(sys.modules, {"torch": object()}):
            with self.assertRaisesRegex(RuntimeError, "torch"):
                select_gpu("GPU-reserved")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-reserved")

    def test_cli_has_no_heavy_imports(self):
        code = "import sys; import animal_voice.cli; import animal_voice.runner; assert 'torch' not in sys.modules; assert 'diffusers' not in sys.modules; assert 'stable_audio_3' not in sys.modules"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()

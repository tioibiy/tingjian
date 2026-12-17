"""Regression checks for frozen-panel integrity and independent listening scores."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lora_strength_v3", ROOT / "tools/analyze_lora_strength_v3.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LoraStrengthAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_record = module.read(ROOT / "animal-sound-studio/runs/quality_v1/run.json")
        cls.protocol = module.read(ROOT / "animal-sound-studio/runs/quality_v1/protocol.json")

    def test_existing_panel_exactly_covers_protocol(self):
        self.assertEqual(len(module.validate_panel(self.run_record, self.protocol)), 248)

    def test_duplicate_output_rejected(self):
        run = copy.deepcopy(self.run_record)
        run["completed_jobs"][1] = copy.deepcopy(run["completed_jobs"][0])
        with self.assertRaisesRegex(ValueError, "duplicated"):
            module.validate_panel(run, self.protocol)

    def test_prompt_and_protocol_changes_rejected(self):
        run = copy.deepcopy(self.run_record)
        run["completed_jobs"][0]["job"]["prompt"] += " changed"
        with self.assertRaisesRegex(ValueError, "metadata"):
            module.validate_panel(run, self.protocol)
        protocol = copy.deepcopy(self.protocol)
        protocol["strengths"].append(0.75)
        with self.assertRaisesRegex(ValueError, "hash"):
            module.validate_panel(self.run_record, protocol)

    def test_loudness_handles_absolute_gating_change(self):
        records = {r["id"]: r for r in self.run_record["completed_jobs"]}
        wave, rate = module.validate_audio(records["dog_husky_High_Neutral-s101-s000"])
        matched, levels, target = module.match_loudness([wave["safe"]], rate)
        self.assertLess(abs(levels[0]["matched_lufs"] - target), 0.001)
        self.assertGreater(levels[0]["measurement_iterations"], 1)

    def test_loudness_matches_without_clipping(self):
        rate = 16000
        time = module.np.arange(rate) / rate
        a = (0.2 * module.np.sin(2 * module.np.pi * 440 * time)).astype("float32")
        a = module.np.column_stack([a, a])
        matched, levels, target = module.match_loudness([a, a * 2], rate)
        self.assertLess(abs(levels[0]["matched_lufs"] - levels[1]["matched_lufs"]), 1e-5)
        self.assertLessEqual(target, -23)
        self.assertTrue(module.np.allclose(matched[0], matched[1], atol=1e-7))

    def test_clamping_metrics_detect_actual_exceedance(self):
        rate = 16000
        time = module.np.arange(rate) / rate
        wave = (1.2 * module.np.sin(2 * module.np.pi * 440 * time)).astype("float32")
        wave = module.np.column_stack([wave, wave])
        result = module.acoustic_metrics(wave, module.np.clip(wave, -1, 1), rate)
        self.assertGreater(result["overrange_sample_fraction"], 0)
        self.assertGreater(result["clamp_error_power_fraction"], 0)

    def test_existing_output_is_protected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "reports") as temp:
            with self.assertRaises(FileExistsError):
                module.run_analysis(ROOT / "animal-sound-studio/runs/quality_v1", Path(temp), 0)

    def test_page_escapes_embedded_payload(self):
        page = module.make_page({"groups": [], "prompt": "</script><script>alert(1)</script>"})
        self.assertNotIn("</script><script>alert(1)", page)
        self.assertIn("condition_match", page)
        self.assertIn("background_contamination", page)


if __name__ == "__main__":
    unittest.main()

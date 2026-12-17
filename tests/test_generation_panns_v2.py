import copy
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_generation_panns_v2 as evaluator
from animal_voice.benchmark import make_benchmark
from animal_voice.common import object_hash
from animal_voice.planning import make_plan


class GenerationPannsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="generation_panns_", dir=ROOT / "tests")
        self.root = Path(self.temp.name)
        self.config = evaluator.a.load_config()
        source = [row for row in make_benchmark() if row["label"] == "cat" and row["scenario"] == "spaced"]
        jobs = [dict(row, job_id=f"cat-spaced-d{seconds}-s{row['seed']}", duration_seconds=float(seconds)) for seconds in (5, 15, 30) for row in source]
        generation = {"backend": "stable-audio-3", "model_id": "small-sfx-base", "revision": "resolved-by-upstream", "num_inference_steps": 50,
                      "guidance_scale": 7, "negative_prompt": "", "max_duration_seconds": 30}
        plan = make_plan(jobs, generation)
        self.run = {"schema_version": "animal-voice-run-v1", "status": "complete", "plan": plan, "plan_sha256": object_hash(plan),
                    "requested_jobs": 12, "completed_jobs": [], "human_quality_confirmed": False}
        for job in jobs:
            path = self.root / (job["job_id"] + ".wav")
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"\x00\x00" * round(job["duration_seconds"] * 8000))
            self.run["completed_jobs"].append({"job_id": job["job_id"], "path": path.name, "sha256": evaluator.a.sha256(path),
                                               "seed": job["seed"], "duration_seconds": job["duration_seconds"], "sample_rate": 8000, "channels": 1,
                                               "preview_constant_gain": 1, "raw_peak_amplitude": 0, "peak_amplitude": 0, "rms_amplitude": 0})
        self.path = self.root / "run.json"
        self.save()

    def tearDown(self):
        self.temp.cleanup()

    def save(self):
        self.path.write_text(json.dumps(self.run), encoding="utf-8")

    def test_complete_grid_is_required_even_when_metadata_counts_claim_twelve(self):
        audit, items = evaluator.audit_run(self.path, self.config)
        self.assertTrue(audit["complete_grid_verified"])
        self.assertEqual(len(items), 12)
        self.run["completed_jobs"][-1] = copy.deepcopy(self.run["completed_jobs"][0])
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluator.audit_run(self.path, self.config)

    def test_changed_audio_and_changed_plan_are_rejected(self):
        path = self.root / self.run["completed_jobs"][0]["path"]
        path.write_bytes(path.read_bytes() + b"corruption")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            evaluator.audit_run(self.path, self.config)
        self.run["plan"]["jobs"][0]["seed"] = 99
        self.save()
        with self.assertRaises(ValueError):
            evaluator.audit_run(self.path, self.config)

    def test_false_recorded_gain_is_rejected(self):
        self.run["completed_jobs"][0]["preview_constant_gain"] = .5
        self.save()
        with self.assertRaisesRegex(ValueError, "gain/peak"):
            evaluator.audit_run(self.path, self.config)

    def test_cat_coverage_and_off_target_are_independent_labels(self):
        import numpy as np
        labels = [row["label"] for row in self.config["taxonomy"]]
        scores = np.zeros((500, len(labels)), dtype=np.float32)
        scores[100:200, labels.index("cat")] = .8
        scores[150:250, labels.index("dog")] = .9
        row = evaluator.metrics_from_scores(scores, 5, self.config)
        self.assertTrue(row["cat_detected"])
        self.assertAlmostEqual(row["cat_coverage_seconds"], 1)
        self.assertAlmostEqual(row["cat_coverage_fraction"], .2)
        self.assertEqual(row["off_target_animal_labels"], ["dog"])


if __name__ == "__main__":
    unittest.main()

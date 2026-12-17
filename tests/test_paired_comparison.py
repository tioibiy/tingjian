"""Integrity and aggregation tests using synthetic report metadata, never model scores."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

from animal_voice.common import file_hash, object_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from compare_lora_evaluations import load_paired, summarize_pairs


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="paired_fixture_", dir=ROOT / "tests")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.job = {"job_id": "synthetic-fixture", "benchmark_version": "unit-test-only", "label": "dog", "scenario": "single", "prompt": "Synthetic unit test fixture", "duration_seconds": 5.0, "seed": 17}

    def fixture(self, model, *, job=None, evaluator_hash="unit-test-source", scored=True):
        job = copy.deepcopy(job or self.job)
        config = {"model_id": "unit-test-no-model", "num_inference_steps": 50}
        if model == "lora":
            config.update(adapter_path="fixture-not-a-real-adapter", adapter_sha256="c" * 64, adapter_strength=1.0)
        plan = {"jobs": [job], "config": config}
        audio_hash = ("a" if model == "base" else "b") * 64
        run = {"schema_version": "animal-voice-run-v1", "status": "complete", "requested_jobs": 1, "plan": plan, "plan_sha256": object_hash(plan), "completed_jobs": [{"job_id": job["job_id"], "seed": job["seed"], "sha256": audio_hash}]}
        run["model"] = {"files_sha256": {"unit-test-no-model": "fixture"}, "resolved_revision": "fixture", "effective_config_sha256": "fixture", "upstream_model_module_sha256": "fixture"}
        run_path = self.root / f"{model}-run.json"
        write_json(run_path, run)
        row = {key: job[key] for key in ("job_id", "label", "scenario", "prompt")}
        row.update(status="analyzed", actual_audio_sha256=audio_hash, recorded_audio_sha256=audio_hash, semantic={"status": "scored" if scored else "failed", "cosine_similarity": 0.2, "classification": {"status": "scored", "target_label": "dog", "top1_label": "dog", "target_is_top1": True, "target_rank": 1, "target_margin": 0.1, "target_similarity": 0.2, "candidate_set_sha256": "unit-test-candidates"}}, technical={"near_full_scale_sample_fraction": 0, "overrange_sample_fraction": 0, "quality_flags": []})
        evaluation = {"schema_version": "animal-voice-evaluation-v2", "status": "completed", "input_run_sha256": file_hash(run_path), "analysis_parameters": {"unit_test": True}, "evaluator_source_sha256": evaluator_hash, "semantic_evaluation": {"classification": {"candidate_set_sha256": "unit-test-candidates"}}, "results": [row]}
        evaluation_path = self.root / f"{model}-evaluation.json"
        write_json(evaluation_path, evaluation)
        return evaluation_path, run_path

    def compare(self, base, lora):
        return load_paired(base[0], lora[0], base[1], lora[1])

    def test_accepts_exact_pairs_and_retains_audio_change_evidence(self):
        pairs, _ = self.compare(self.fixture("base"), self.fixture("lora"))
        summary = summarize_pairs(pairs)
        self.assertEqual(summary["paired_clip_count"], 1)
        self.assertEqual(summary["different_audio_hash_pairs"], 1)
        self.assertEqual(summary["top1_transitions"]["both_match"], 1)

    def test_same_job_id_with_different_seed_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "seeds"):
            self.compare(self.fixture("base"), self.fixture("lora", job=dict(self.job, seed=29)))

    def test_evaluator_change_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Evaluator mismatch"):
            self.compare(self.fixture("base"), self.fixture("lora", evaluator_hash="changed-evaluator"))

    def test_changed_base_weights_are_rejected(self):
        import json
        base, lora = self.fixture("base"), self.fixture("lora")
        run = json.loads(lora[1].read_text(encoding="utf-8"))
        run["model"]["files_sha256"] = {"unit-test-no-model": "different"}
        write_json(lora[1], run)
        evaluation = json.loads(lora[0].read_text(encoding="utf-8"))
        evaluation["input_run_sha256"] = file_hash(lora[1])
        write_json(lora[0], evaluation)
        with self.assertRaisesRegex(ValueError, "Base model provenance"):
            self.compare(base, lora)

    def test_missing_real_score_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing actual"):
            self.compare(self.fixture("base"), self.fixture("lora", scored=False))

    def test_macro_balancing_and_paired_transitions(self):
        original, _ = self.compare(self.fixture("base"), self.fixture("lora"))
        rows = [copy.deepcopy(original[0]) for _ in range(4)]
        rows[3]["label"] = "cat"
        rows[3]["base"].update(top1_label="dog", target_is_top1=False)
        rows[0]["lora"].update(top1_label="cat", target_is_top1=False)
        summary = summarize_pairs(rows)
        self.assertEqual(summary["base"]["clip_top1_consistency"], 0.75)
        self.assertEqual(summary["base"]["macro_top1_consistency"], 0.5)
        self.assertAlmostEqual(summary["lora"]["macro_top1_consistency"], 5 / 6)
        self.assertEqual(summary["top1_transitions"], {"both_match": 2, "base_only_matches": 1, "lora_only_matches": 1, "neither_matches": 0})


if __name__ == "__main__":
    unittest.main()

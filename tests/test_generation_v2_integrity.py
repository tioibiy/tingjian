"""Isolated audio fixtures test evidence integrity, never model quality."""
from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from animal_voice.benchmark import make_benchmark
from animal_voice.common import file_hash, object_hash, write_json
from audit_generation_v2 import audit
from evaluate_generation_v2_windows import evaluate_sources
from export_generation_v2 import export
from generation_v2_validation import load_diagnostic, read_verified_audio, validate_diagnostic

HAS_AUDIO = all(importlib.util.find_spec(name) for name in ("numpy", "soundfile"))


class FixtureScorer:
    provenance = {"unit_test_fixture_only": True, "model_inference": False}

    def __init__(self):
        self.calls = []

    def score(self, path, prompt, *, target_label):
        import soundfile as sf
        info = sf.info(path)
        self.calls.append((info.frames, info.samplerate, prompt, target_label))
        return {"status": "scored", "cosine_similarity": .25, "prompt": prompt,
                "resampled_frames": math.ceil(info.frames * 48000 / info.samplerate), "sample_rate": 48000,
                "classification": {"target_label": target_label}}


@unittest.skipUnless(HAS_AUDIO, "Requires numpy and soundfile; no model dependencies")
class GenerationIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="v2_integrity_", dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "diagnostic" / "diagnostic.json"
        self.preview = self.root / "preview"
        self.evaluation = self.root / "evaluation.json"
        self.report = self.fixture()

    def fixture(self, count=1, duration=7.25):
        import numpy as np
        import soundfile as sf
        config = {"backend": "stable-audio-3", "model_id": "small-sfx-base", "revision": "a" * 40,
                  "local_model_dir": "models/unit-test-only", "num_inference_steps": 50,
                  "guidance_scale": 3., "negative_prompt": ""}
        jobs, completed = [], []
        for index in range(count):
            job = {**make_benchmark()[0], "job_id": f"isolated-fixture-{index}", "duration_seconds": duration,
                   "prompt": "Isolated integrity fixture, not an animal recording."}
            path = self.source.parent / job["job_id"] / "raw_decoder.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            audio = np.full((int(duration * 8000), 2), .125, dtype="float32")
            sf.write(path, audio, 8000, subtype="FLOAT")
            artifact = {"file": path.name, "sha256": file_hash(path), "sample_rate": 8000,
                        "channels": 2, "frames": len(audio), "duration_seconds": len(audio) / 8000,
                        "subtype": "FLOAT"}
            jobs.append(job)
            completed.append({"job": deepcopy(job), "artifacts": {"raw_decoder": artifact}, "elapsed_seconds": 1.5,
                              "effective_generate_kwargs": {"prompt": job["prompt"], "negative_prompt": None,
                                  "duration": duration, "steps": 50, "cfg_scale": 3., "seed": job["seed"], "batch_size": 1}})
        plan = {"schema_version": "animal-voice-isolated-plan-v2", "jobs": jobs}
        report = {"schema_version": "animal-voice-raw-capture-v2", "status": "complete", "config": config,
                  "plan": plan, "plan_sha256": object_hash(plan), "started_at_utc": "unit-test-only",
                  "completed_jobs": completed}
        write_json(self.source, report)
        return report

    def save(self):
        write_json(self.source, self.report)

    def build(self, *, legacy=False):
        export(self.source, self.preview, "isolated test fixture")
        scorer = FixtureScorer()
        evaluate_sources([self.source], self.evaluation, scorer)
        if legacy:
            path = self.preview / "run.json"
            preview = json.loads(path.read_text(encoding="utf-8"))
            for item in preview["completed_jobs"]:
                item["generation_seconds"] = item.pop("diagnostic_job_seconds")
                item["real_time_factor"] = item["generation_seconds"] / item["duration_seconds"]
            preview.pop("timing_note")
            write_json(path, preview)
        return scorer

    def test_original_plan_hash_is_required(self):
        self.report["plan"]["jobs"][0]["seed"] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "plan_sha256"):
            export(self.source, self.preview, "fixture")
        self.assertFalse(self.preview.exists())

    def test_missing_and_duplicate_completed_jobs_rejected(self):
        original = self.fixture(count=2)
        for completed in (original["completed_jobs"][:1], [original["completed_jobs"][0]] * 2):
            with self.subTest(completed=len(completed)):
                changed = deepcopy(original); changed["completed_jobs"] = completed
                with self.assertRaises(ValueError):
                    validate_diagnostic(changed)

    def test_full_job_metadata_must_match_plan(self):
        for field, value in (("prompt", "changed"), ("seed", 99), ("label", "cat"), ("duration_seconds", 5), ("extra_metadata", "not-in-plan")):
            with self.subTest(field=field):
                changed = deepcopy(self.report); changed["completed_jobs"][0]["job"][field] = value
                with self.assertRaisesRegex(ValueError, "metadata"):
                    validate_diagnostic(changed)

    def test_duplicate_planned_ids_rejected_even_with_matching_hash(self):
        self.report["plan"]["jobs"] *= 2
        self.report["plan_sha256"] = object_hash(self.report["plan"])
        with self.assertRaises(ValueError):
            validate_diagnostic(self.report)

    def test_effective_sampling_parameters_must_match_plan(self):
        self.report["completed_jobs"][0]["effective_generate_kwargs"]["steps"] = 100
        with self.assertRaisesRegex(ValueError, "Effective"):
            validate_diagnostic(self.report)

    def test_actual_frames_rate_channels_and_finite_are_enforced(self):
        import numpy as np
        import soundfile as sf
        for change in ("frames", "rate", "channels", "nonfinite"):
            with self.subTest(change=change):
                report = self.fixture()
                row = report["completed_jobs"][0]
                artifact = row["artifacts"]["raw_decoder"]
                path = self.source.parent / row["job"]["job_id"] / artifact["file"]
                audio, rate = sf.read(path, dtype="float32", always_2d=True)
                if change == "frames": audio = audio[:-1]
                if change == "rate": rate *= 2
                if change == "channels": audio = audio[:, :1]
                if change == "nonfinite": audio[0, 0] = np.nan
                sf.write(path, audio, rate, subtype="FLOAT")
                artifact["sha256"] = file_hash(path)
                with self.assertRaises(ValueError):
                    read_verified_audio(self.source, row)

    def test_artifact_frames_cannot_disagree_with_job_duration(self):
        row = self.report["completed_jobs"][0]
        row["artifacts"]["raw_decoder"]["frames"] -= 1
        with self.assertRaisesRegex(ValueError, "requested duration"):
            read_verified_audio(self.source, row)

    def test_export_preserves_plan_and_labels_diagnostic_time(self):
        export(self.source, self.preview, "中文测试方案")
        result = json.loads((self.preview / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(result["plan"]["jobs"], self.report["plan"]["jobs"])
        self.assertEqual(result["source_diagnostic"]["plan_sha256"], self.report["plan_sha256"])
        self.assertEqual(result["completed_jobs"][0]["diagnostic_job_seconds"], 1.5)
        self.assertNotIn("generation_seconds", result["completed_jobs"][0])
        self.assertNotIn("real_time_factor", result["completed_jobs"][0])

    def test_export_rejects_per_job_overrides_that_standard_runner_cannot_replay(self):
        self.report["plan"]["jobs"][0]["num_inference_steps"] = 100
        self.report["completed_jobs"][0]["job"]["num_inference_steps"] = 100
        self.report["completed_jobs"][0]["effective_generate_kwargs"]["steps"] = 100
        self.report["plan_sha256"] = object_hash(self.report["plan"])
        self.save()
        with self.assertRaisesRegex(ValueError, "per-job"):
            export(self.source, self.preview, "fixture")
        self.assertFalse(self.preview.exists())

    def test_new_explicit_generation_timer_and_boundary_metadata_are_preserved(self):
        row = self.report["completed_jobs"][0]
        row.update(generation_seconds=.75, generation_timing_scope="isolated fixture measured separately from writes",
                   generation_metadata={"padding_frames": 0, "copied_tail_frames": 0, "requested_frames": 58000})
        self.save()
        export(self.source, self.preview, "fixture")
        item = json.loads((self.preview / "run.json").read_text(encoding="utf-8"))["completed_jobs"][0]
        for field in ("generation_seconds", "generation_timing_scope", "generation_metadata"):
            self.assertEqual(item[field], row[field])
        self.assertEqual(item["diagnostic_job_seconds"], 1.5)

    def test_generation_timer_without_measured_scope_is_rejected(self):
        self.report["completed_jobs"][0]["generation_seconds"] = .75
        with self.assertRaisesRegex(ValueError, "measured scope"):
            validate_diagnostic(self.report)

    def test_evaluation_covers_full_windows_and_partial_tail_exactly(self):
        scorer = FixtureScorer()
        result = evaluate_sources([self.source], self.evaluation, scorer)
        clip = result["runs"][0]["clips"][0]
        self.assertEqual([call[0] for call in scorer.calls], [40000, 18000])
        self.assertEqual(clip["coverage"]["expected_frames"], 58000)
        self.assertEqual(clip["coverage"]["covered_frames"], 58000)
        self.assertEqual(clip["coverage"]["partial_tail_frames"], 18000)
        self.assertTrue(clip["windows"][-1]["partial_tail"])
        self.assertEqual(clip["windows"][-1]["end_frame"], 58000)

    def test_evaluation_rejects_inconsistent_metrics_before_scoring(self):
        scorer = FixtureScorer()
        with patch("evaluate_generation_v2_windows.analyze_audio_file", return_value={"finite": False, "nonfinite_samples": 1}):
            with self.assertRaisesRegex(ValueError, "finite"):
                evaluate_sources([self.source], self.evaluation, scorer)
        self.assertEqual(scorer.calls, [])

    def test_evaluation_rejects_duplicate_sources(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            evaluate_sources([self.source, self.source], self.evaluation, FixtureScorer())

    def test_audit_accepts_legacy_windows_and_reconstructs_exact_coverage(self):
        self.build()
        old = json.loads(self.evaluation.read_text(encoding="utf-8"))
        for clip in old["runs"][0]["clips"]:
            clip.pop("coverage")
            for window in clip["windows"]:
                for field in ("start_frame", "end_frame", "frames", "source_sample_rate", "partial_tail"):
                    window.pop(field)
        write_json(self.evaluation, old)
        result = audit(self.evaluation, [self.preview / "run.json"])
        self.assertEqual((result["verified_jobs"], result["verified_windows"], result["covered_frames"]), (1, 2, 58000))
        self.assertFalse(result["model_inference_rerun"])

    def test_audit_rejects_missing_duplicate_gap_and_wrong_tail_windows(self):
        self.build()
        original = json.loads(self.evaluation.read_text(encoding="utf-8"))
        for change in ("missing", "duplicate", "gap", "tail", "resampling"):
            with self.subTest(change=change):
                altered = deepcopy(original)
                windows = altered["runs"][0]["clips"][0]["windows"]
                if change == "missing": windows.pop()
                if change == "duplicate": windows.append(deepcopy(windows[0]))
                if change == "gap": windows[-1]["start_seconds"] += .01
                if change == "tail": windows[-1]["end_seconds"] -= .01
                if change == "resampling": windows[-1]["resampled_frames"] -= 1
                write_json(self.evaluation, altered)
                with self.assertRaises(ValueError):
                    audit(self.evaluation, [self.preview / "run.json"])

    def test_timing_correction_only_after_audit_preserves_all_audio_and_sources(self):
        self.build(legacy=True)
        path = self.preview / "run.json"
        before = path.read_bytes()
        sources = {p: file_hash(p) for p in [self.source, self.evaluation, *self.root.rglob("*.wav")]}
        result = audit(self.evaluation, [path], correct_preview_timing=True)
        corrected = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(Path(result["previews"][0]["backup"]).read_bytes(), before)
        self.assertEqual(corrected["completed_jobs"][0]["diagnostic_job_seconds"], 1.5)
        self.assertNotIn("generation_seconds", corrected["completed_jobs"][0])
        self.assertNotIn("real_time_factor", corrected["completed_jobs"][0])
        self.assertTrue(all(file_hash(p) == digest for p, digest in sources.items()))

    def test_failed_audit_never_corrects_any_preview(self):
        self.build(legacy=True)
        path = self.preview / "run.json"
        before = path.read_bytes()
        altered = json.loads(self.evaluation.read_text(encoding="utf-8"))
        altered["runs"][0]["clips"][0]["windows"].pop()
        write_json(self.evaluation, altered)
        with self.assertRaises(ValueError):
            audit(self.evaluation, [path], correct_preview_timing=True)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.preview.glob("run.before_timing_correction.*")), [])

    def test_correcting_legacy_total_time_preserves_a_real_separate_source_timer(self):
        row = self.report["completed_jobs"][0]
        row.update(generation_seconds=.75, generation_timing_scope="isolated fixture excludes file writes",
                   generation_metadata={"padding_frames": 0, "copied_tail_frames": 0})
        self.save()
        self.build(legacy=True)
        path = self.preview / "run.json"
        audit(self.evaluation, [path], correct_preview_timing=True)
        corrected = json.loads(path.read_text(encoding="utf-8"))["completed_jobs"][0]
        self.assertEqual(corrected["diagnostic_job_seconds"], 1.5)
        for field in ("generation_seconds", "generation_timing_scope", "generation_metadata"):
            self.assertEqual(corrected[field], row[field])
        self.assertNotIn("real_time_factor", corrected)

    def test_read_only_source_copy_keeps_original_hash_and_recorded_path(self):
        self.build()
        relocated = self.root / "downloaded-runs"
        shutil.copytree(self.source.parent, relocated / self.source.parent.name)
        result = audit(self.evaluation, [self.preview / "run.json"], source_root=relocated)
        summary = result["runs"][0]
        self.assertEqual(summary["recorded_source"], str(self.source.resolve()))
        self.assertEqual(summary["source_sha256"], file_hash(self.source))
        self.assertEqual(Path(summary["source"]), relocated / self.source.parent.name / self.source.name)


if __name__ == "__main__":
    unittest.main()

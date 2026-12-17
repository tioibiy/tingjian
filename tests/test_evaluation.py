import csv
import importlib.util
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

from animal_voice.common import file_hash, object_hash, write_json
from animal_voice.evaluation import (
    CLAP_CANDIDATES, CLAP_CANDIDATE_SHA256, LISTENING_COLUMNS, SCORE_FIELDS,
    MetricConfig, analyze_audio_file, analyze_samples, classify_cosines,
    create_listening_pack, evaluate_run, load_run_items, summarize_classification,
    summarize_listening,
)

ROOT = Path(__file__).resolve().parents[1]
HAS_SOUNDFILE = importlib.util.find_spec("soundfile") is not None


class ClassificationTests(unittest.TestCase):
    def scores(self, **changes):
        return dict({label: -0.5 for label, _ in CLAP_CANDIDATES}, **changes)

    def row(self, target, **changes):
        return {"label": target, "semantic": {"status": "scored", "classification": classify_cosines(self.scores(**changes), target)}}

    def test_rank_margin_and_distractor_are_raw_cosines(self):
        result = classify_cosines(self.scores(cricket=0.4, generic_bird=0.7, wind=0.5), "cricket")
        self.assertEqual(result["top1_label"], "generic_bird")
        self.assertEqual(result["target_rank"], 3)
        self.assertAlmostEqual(result["target_margin"], -0.3)
        self.assertAlmostEqual(result["top1_margin"], 0.2)
        self.assertFalse(result["target_is_top1"])
        self.assertEqual(len(result["cosines_by_label"]), 16)
        self.assertEqual(result["cosines_by_label"]["cat"], -0.5)

    def test_exact_ties_follow_frozen_order_and_have_zero_margin(self):
        result = classify_cosines(self.scores(cat=0.8, dog=0.8), "cat")
        self.assertEqual(result["top1_label"], "dog")
        self.assertEqual(result["target_rank"], 2)
        self.assertEqual(result["target_margin"], 0)
        self.assertEqual(result["top1_margin"], 0)

    def test_missing_target_is_not_invented(self):
        result = classify_cosines(self.scores(dog=0.1), "unknown_species")
        self.assertEqual(result["status"], "scored_unknown_target")
        self.assertIsNone(result["target_rank"])
        self.assertIsNone(result["target_margin"])
        self.assertIsNone(result["target_is_top1"])

    def test_invalid_candidate_scores_are_rejected(self):
        cases = [self.scores(dog=float("nan")), self.scores(dog=True), {"dog": 0.5}, self.scores(extra=0.1)]
        for scores in cases:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                classify_cosines(scores, "dog")

    def test_macro_is_class_balanced_and_confusion_includes_distractors(self):
        rows = [self.row("dog", dog=0.9) for _ in range(3)] + [self.row("cat", music=0.9)]
        result = summarize_classification(rows)
        self.assertEqual(result["clip_top1_consistency"], 0.75)
        self.assertEqual(result["macro_top1_consistency"], 0.5)
        self.assertEqual(result["macro_class_count"], 2)
        self.assertEqual(result["status"], "partial_coverage")
        self.assertEqual(result["confusion_counts"]["cat"]["music"], 1)
        self.assertEqual(result["confusion_counts"]["dog"]["dog"], 3)
        self.assertEqual(result["by_target_label"]["cow"]["top1_consistency"], None)

    def test_failed_or_foreign_candidate_scores_remain_unscored(self):
        foreign = self.row("dog", dog=0.9)
        foreign["semantic"]["classification"]["candidate_set_sha256"] = "different_prompt_set"
        result = summarize_classification([self.row("dog", dog=0.9), foreign, {"label": "cat", "semantic": {"status": "failed"}}, {"label": "unlisted"}])
        self.assertEqual(result["classified_clip_count"], 1)
        self.assertEqual(result["unscored_task_clip_count"], 2)
        self.assertEqual(result["non_task_target_clip_count"], 1)
        self.assertEqual(result["macro_top1_consistency"], 1.0)
        self.assertIn("cat", result["missing_target_labels"])

    def test_no_scores_have_no_fabricated_summary(self):
        result = summarize_classification([{"label": "dog", "semantic": {"status": "not_requested"}}])
        self.assertEqual(result["status"], "not_scored")
        self.assertEqual(result["classified_clip_count"], 0)
        self.assertIsNone(result["clip_top1_consistency"])
        self.assertIsNone(result["macro_top1_consistency"])


class MetricTests(unittest.TestCase):
    def test_sine_peak_and_rms(self):
        samples = [0.5 * math.sin(2 * math.pi * 50 * i / 1000) for i in range(1000)]
        result = analyze_samples(samples, 1000)
        self.assertAlmostEqual(result["peak_amplitude"], 0.5)
        self.assertAlmostEqual(result["rms_amplitude"], 0.5 / math.sqrt(2))
        self.assertEqual(result["duration_seconds"], 1.0)
        self.assertTrue(result["finite"])

    def test_stereo_energy_does_not_cancel(self):
        result = analyze_samples([[0.5, -0.5] for _ in range(100)], 1000)
        self.assertEqual(result["rms_amplitude"], 0.5)
        self.assertEqual(result["channel_dc_offsets"], [0.5, -0.5])
        self.assertEqual(result["envelope_event_count"], 1)

    def test_silence_has_no_invented_db_or_events(self):
        result = analyze_samples([0.0] * 100, 1000)
        self.assertEqual(result["rms_amplitude"], 0)
        self.assertIsNone(result["rms_dbfs"])
        self.assertEqual(result["envelope_event_count"], 0)
        self.assertEqual(result["silent_window_fraction"], 1)
        self.assertIn("silent_or_very_quiet_audio", result["quality_flags"])

    def test_partial_last_window_preserves_actual_silence_duration(self):
        result = analyze_samples([0.0] * 100 + [0.5] * 5, 1000)
        self.assertAlmostEqual(result["duration_seconds"], 0.105)
        self.assertAlmostEqual(result["silence_duration_seconds"], 0.1)
        self.assertEqual(result["window_count"], 6)
        self.assertEqual(result["envelope_event_count"], 0)

    def test_nonfinite_samples_are_not_replaced_or_scored(self):
        result = analyze_samples([0.1, float("nan"), float("inf"), -float("inf")], 1000)
        self.assertFalse(result["finite"])
        self.assertEqual(result["nonfinite_samples"], 3)
        self.assertIsNone(result["rms_amplitude"])
        self.assertIsNone(result["envelope_event_count"])
        json.dumps(result, allow_nan=False)

    def test_no_normalization_and_amplitude_risk(self):
        result = analyze_samples([1.2, -1.2, 0.0, 0.5], 1000)
        self.assertEqual(result["peak_amplitude"], 1.2)
        self.assertEqual(result["overrange_sample_fraction"], 0.5)
        self.assertEqual(result["near_full_scale_sample_fraction"], 0.5)
        self.assertIn("out_of_nominal_range", result["quality_flags"])

    def test_separated_envelope_regions(self):
        result = analyze_samples([0.5] * 100 + [0.0] * 100 + [0.5] * 100, 1000)
        self.assertEqual(result["envelope_event_count"], 2)
        self.assertAlmostEqual(result["event_onset_interval_median_seconds"], 0.2)

    def test_fade_is_reported_as_envelope_ratio(self):
        result = analyze_samples([0.8] * 100 + [0.6] * 100 + [0.4] * 100 + [0.2] * 100, 1000)
        self.assertAlmostEqual(result["last_minus_first_quarter_db"], 20 * math.log10(0.25))

    def test_expected_metadata_mismatch_flags(self):
        result = analyze_samples([0.1] * 100, 1000, expected_duration=0.2, expected_sample_rate=2000)
        self.assertIn("duration_mismatch", result["quality_flags"])
        self.assertIn("sample_rate_mismatch", result["quality_flags"])

    def test_invalid_shape_rate_and_thresholds(self):
        for samples, rate in (([], 1000), ([[1, 2], [3]], 1000), ([1], 0), ([1], True)):
            with self.subTest(samples=samples, rate=rate), self.assertRaises(ValueError):
                analyze_samples(samples, rate)
        for config in (MetricConfig(window_ms=0), MetricConfig(silence_dbfs=1), MetricConfig(near_full_scale_threshold=float("nan"))):
            with self.subTest(config=config), self.assertRaises(ValueError):
                analyze_samples([0.1], 1000, config=config)

    def test_import_needs_no_torch_or_soundfile(self):
        code = "import sys; import animal_voice.evaluation; assert 'torch' not in sys.modules; assert 'soundfile' not in sys.modules; assert 'transformers' not in sys.modules"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class RunAndListeningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eval_fixture_", dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.jobs = []
        self.completed = []
        for index, label in enumerate(("dog", "cat")):
            filename = f"{label}-test-fixture.wav"
            with wave.open(str(self.root / filename), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(8000)
                stream.writeframes(struct.pack("<800h", *([1000 + index] * 800)))
            job = {"job_id": f"fixture-{index}", "label": label, "animal_group": "mammal", "scenario": "single", "prompt": f"Test fixture description of a {label} sound.", "duration_seconds": 0.1}
            self.jobs.append(job)
            self.completed.append({"job_id": job["job_id"], "path": filename, "sample_rate": 8000, "sha256": file_hash(self.root / filename)})
        plan = {"jobs": self.jobs, "config": {"model_id": "synthetic_test_fixture_not_a_model_run"}}
        self.run = {"schema_version": "animal-voice-run-v1", "status": "complete", "requested_jobs": 2, "plan": plan, "plan_sha256": object_hash(plan), "completed_jobs": self.completed}
        self.run_file = self.root / "run.json"
        write_json(self.run_file, self.run)

    def pack(self):
        create_listening_pack([self.run_file], self.root / "blind", randomization_seed=19)
        path = self.root / "blind/participant/listening.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return path, rows, self.root / "blind/organizer_key.json"

    def write_ratings(self, filename, rows):
        path = self.root / filename
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=LISTENING_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_blind_pack_preserves_audio_and_hides_source_identity(self):
        path, rows, key_path = self.pack()
        key = json.loads(key_path.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 2)
        for row, item in zip(rows, key["trials"]):
            self.assertTrue(row["audio_file"].startswith("audio/clip_"))
            self.assertNotIn("test-fixture", row["audio_file"])
            self.assertTrue(all(row[field] == "" for field in SCORE_FIELDS))
            self.assertEqual(file_hash(path.parent / row["audio_file"]), item["audio_sha256"])
        create_listening_pack([self.run_file], self.root / "blind2", randomization_seed=19)
        second = json.loads((self.root / "blind2/organizer_key.json").read_text(encoding="utf-8"))
        self.assertEqual([item["job_id"] for item in key["trials"]], [item["job_id"] for item in second["trials"]])

    def test_blank_ratings_do_not_become_zero_scores(self):
        path, _, key_path = self.pack()
        result = summarize_listening([path], key_path)
        self.assertEqual(result["status"], "not_scored")
        self.assertEqual(result["scored_rows"], 0)
        self.assertIsNone(result["by_run"][0]["metrics_over_trial_means"][SCORE_FIELDS[0]]["mean"])

    def test_summary_weights_clips_equally_not_number_of_raters(self):
        _, rows, key_path = self.pack()
        records = []
        for original, rater, score in ((rows[0], "rater-a", "5"), (rows[0], "rater-b", "1"), (rows[1], "rater-a", "1")):
            row = dict(original, rater_id=rater)
            row.update({field: score for field in SCORE_FIELDS})
            records.append(row)
        result = summarize_listening([self.write_ratings("filled.csv", records)], key_path)
        self.assertEqual(result["scored_rows"], 3)
        self.assertEqual(result["raters"], 2)
        self.assertEqual(result["by_run"][0]["metrics_over_trial_means"][SCORE_FIELDS[0]]["mean"], 2.0)

    def test_partial_ratings_keep_missing_dimensions_missing(self):
        _, rows, key_path = self.pack()
        rows[0].update(rater_id="rater-a", semantic_match_1_5="4")
        result = summarize_listening([self.write_ratings("partial.csv", rows)], key_path)
        self.assertEqual(result["partial_rows"], 1)
        self.assertIsNone(result["by_run"][0]["metrics_over_trial_means"]["naturalness_1_5"]["mean"])

    def test_duplicate_ratings_rejected(self):
        _, rows, key_path = self.pack()
        rows[0].update(rater_id="rater-a", semantic_match_1_5="4")
        ratings = self.write_ratings("duplicate.csv", [rows[0], rows[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate rating"):
            summarize_listening([ratings], key_path)

    def test_invalid_scores_rejected(self):
        _, rows, key_path = self.pack()
        for value in ("0", "6", "1.5", "nan"):
            rows[0].update(rater_id="rater-a", semantic_match_1_5=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize_listening([self.write_ratings("invalid.csv", rows)], key_path)

    def test_changed_prompt_or_missing_rater_rejected(self):
        _, rows, key_path = self.pack()
        rows[0]["semantic_match_1_5"] = "3"
        with self.assertRaisesRegex(ValueError, "rater_id"):
            summarize_listening([self.write_ratings("missing-rater.csv", rows)], key_path)
        rows[0].update(rater_id="rater-a", prompt="changed")
        with self.assertRaisesRegex(ValueError, "prompt changed"):
            summarize_listening([self.write_ratings("changed.csv", rows)], key_path)

    def test_audio_hash_mismatch_is_a_failure(self):
        (self.root / self.completed[0]["path"]).write_bytes(b"not original audio")
        result = evaluate_run(self.run_file, self.root / "hash_eval")
        self.assertEqual(result["results"][0]["status"], "failed")
        self.assertIn("SHA256", result["results"][0]["error"])
        self.assertEqual(result["semantic_scored_count"], 0)

    def test_run_path_escape_and_plan_tamper_rejected(self):
        self.run["completed_jobs"][0]["path"] = "../outside.wav"
        write_json(self.run_file, self.run)
        with self.assertRaises(ValueError):
            load_run_items(self.run_file)
        self.run["plan"]["jobs"][0]["prompt"] = "tampered"
        write_json(self.run_file, self.run)
        with self.assertRaisesRegex(ValueError, "plan"):
            load_run_items(self.run_file)

    @unittest.skipUnless(HAS_SOUNDFILE, "soundfile is required for real file decoding")
    def test_pcm_file_and_run_metrics_are_real(self):
        result = evaluate_run(self.run_file, self.root / "real_eval")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["analyzed_count"], 2)
        self.assertEqual(result["semantic_scored_count"], 0)
        self.assertAlmostEqual(result["results"][0]["technical"]["rms_amplitude"], 1000 / 32768)

    @unittest.skipUnless(HAS_SOUNDFILE, "soundfile is required for FLOAT WAV decoding")
    def test_float_wav_is_supported_without_normalization(self):
        # A real IEEE_FLOAT WAV, generated independently of soundfile's writer.
        samples = [1.25, -0.5, 0.25, 0.0] * 200
        payload = struct.pack("<800f", *samples)
        fmt = struct.pack("<HHIIHH", 3, 1, 8000, 32000, 4, 32)
        body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(payload)) + payload
        path = self.root / "float.wav"
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        result = analyze_audio_file(path)
        self.assertEqual(result["audio_subtype"], "FLOAT")
        self.assertEqual(result["peak_amplitude"], 1.25)
        self.assertAlmostEqual(result["duration_seconds"], 0.1)

    @unittest.skipUnless(HAS_SOUNDFILE, "soundfile is required for semantic-failure boundary test")
    def test_optional_semantic_failure_never_produces_scores(self):
        class FailingScorer:
            provenance = {"status": "test_error_fixture"}

            def score(self, *args, **kwargs):
                raise RuntimeError("deliberate fixture failure")

        result = evaluate_run(self.run_file, self.root / "semantic_failure", semantic_scorer=FailingScorer())
        self.assertEqual(result["status"], "completed_with_errors")
        self.assertEqual(result["semantic_scored_count"], 0)
        self.assertEqual(result["semantic_failed_or_skipped_count"], 2)


if __name__ == "__main__":
    unittest.main()

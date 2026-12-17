import csv
import json
from pathlib import Path
import tempfile
import unittest

from animal_voice.common import file_hash, object_hash
from animal_voice.evaluation import SCORE_FIELDS, summarize_listening
from tools.prepare_listening_review import prepare, select_pairs


WORKSPACE = Path(__file__).resolve().parents[1]


class PairedListeningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=WORKSPACE / "reports")
        self.root = Path(self.temp.name).resolve()

    def tearDown(self):
        self.assertTrue(self.root.is_relative_to(WORKSPACE))
        self.temp.cleanup()

    def fixture(self):
        files = []
        for role in ("base", "lora"):
            folder = self.root / role
            folder.mkdir()
            config = {"backend": "stable-audio-3", "model_id": "small-sfx-base", "revision": "frozen", "num_inference_steps": 50, "guidance_scale": 7.0, "negative_prompt": ""}
            model = {"source_repo": "publisher/model", "resolved_revision": "frozen", "effective_config_sha256": "b" * 64}
            if role == "lora":
                config.update(adapter_path="private/trained.safetensors", adapter_sha256="a" * 64)
                model["adapter"] = {"path": "private/trained.safetensors", "sha256": "a" * 64, "strength": 1.0}
            jobs, completed = [], []
            for label in range(12):
                for scenario in range(4):
                    for seed in (17, 29, 43, 71):
                        job_id = f"label{label}-scenario{scenario}-s{seed}"
                        audio = folder / f"{job_id}.wav"
                        audio.write_bytes(f"test fixture {role} {job_id}".encode())
                        prompt = f"animal {label} control {scenario}"
                        if label == scenario == 0:
                            prompt += ' </script><script>alert("test")</script>'
                        jobs.append({"job_id": job_id, "label": f"label{label}", "scenario": f"scenario{scenario}", "seed": seed, "duration_seconds": 5.0, "prompt": prompt})
                        completed.append({"job_id": job_id, "seed": seed, "duration_seconds": 5.0, "path": audio.name, "sha256": file_hash(audio)})
            plan = {"jobs": jobs, "config": config}
            run = {"schema_version": "animal-voice-run-v1", "status": "complete", "plan": plan, "plan_sha256": object_hash(plan), "requested_jobs": len(jobs), "completed_jobs": completed, "model": model}
            filename = folder / "run.json"
            filename.write_text(json.dumps(run), encoding="utf-8")
            files.append(filename)
        return files

    def change_run(self, filename, change):
        run = json.loads(filename.read_text(encoding="utf-8"))
        change(run)
        run["plan_sha256"] = object_hash(run["plan"])
        filename.write_text(json.dumps(run), encoding="utf-8")

    def test_default_has_one_pair_per_stratum_balanced_private_allocation_and_blank_scores(self):
        files = self.fixture()
        result = prepare(*files, self.root / "pack", allocation_seed=973412084931)
        self.assertEqual(result["pair_count"], 48)
        self.assertEqual(result["selected_strata"], 48)
        participant = self.root / "pack/participant"
        private = self.root / "pack/private/answer_key.json"
        key = json.loads(private.read_text(encoding="utf-8"))
        self.assertEqual(key["coverage"]["base_in_slot_A"], 24)
        self.assertEqual(key["coverage"]["base_in_slot_B"], 24)
        self.assertTrue(all(row["pairs"] == 1 for row in key["coverage"]["by_label_scenario"]))
        self.assertFalse(key["human_ratings_available"])
        with (participant / "listening.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 96)
        self.assertTrue(all(row[field] == "" for row in rows for field in (*SCORE_FIELDS, "rater_id", "pair_preference")))
        self.assertEqual(summarize_listening([participant / "listening.csv"], private)["status"], "not_scored")
        for trial in key["trials"]:
            self.assertEqual(file_hash(participant / trial["audio_file"]), trial["audio_sha256"])
        for path in participant.iterdir():
            if path.is_file():
                text = path.read_text(encoding="utf-8-sig")
                for secret in ("973412084931", "private/trained", "adapter_sha256", "run_sha256", str(self.root)):
                    self.assertNotIn(secret, text)
        html = (participant / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('</script><script>alert("test")', html)
        self.assertIn("\\u003c/script>", html)

    def test_selection_is_metadata_only_and_nondefault_count_is_explicit(self):
        files = self.fixture()
        first = prepare(*files, self.root / "first", pairs=7, selection_seed=12, allocation_seed=55)
        prepare(*files, self.root / "second", pairs=7, selection_seed=12, allocation_seed=55)
        one = json.loads(Path(first["private_key"]).read_text(encoding="utf-8"))
        two = json.loads((self.root / "second/private/answer_key.json").read_text(encoding="utf-8"))
        self.assertEqual(one["pairs"], two["pairs"])
        self.assertTrue(one["explicit_nondefault_pair_count"])
        self.assertEqual(len(one["coverage"]["missing_strata"]), 41)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            select_pairs([(str(i), "one", "p", 1, 5) for i in range(4)], 48, 12)

    def test_incomplete_run_mismatched_prompt_config_or_adapter_rejected(self):
        files = self.fixture()
        original = files[1].read_bytes()
        changes = [lambda run: run.update(status="generating"),
                   lambda run: run["plan"]["jobs"][0].update(prompt="different"),
                   lambda run: run["plan"]["config"].update(guidance_scale=8),
                   lambda run: run["model"]["adapter"].update(sha256="c" * 64)]
        for change in changes:
            files[1].write_bytes(original)
            self.change_run(files[1], change)
            with self.assertRaises(ValueError):
                prepare(*files, self.root / "rejected")
            self.assertFalse((self.root / "rejected").exists())

    def test_selected_hash_change_rejected_before_output_creation(self):
        files = self.fixture()
        run = json.loads(files[0].read_text(encoding="utf-8"))
        for item in run["completed_jobs"]:
            (files[0].parent / item["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "hash"):
            prepare(*files, self.root / "rejected")
        self.assertFalse((self.root / "rejected").exists())


if __name__ == "__main__":
    unittest.main()

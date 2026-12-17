import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave

from tools.verify_artifacts import Auditor, file_hash, object_hash, wav_info


WORKSPACE = Path(__file__).resolve().parents[1]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def save_wave(path, value=1000, frames=800):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(struct.pack("<h", value) * frames)


class ArtifactAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=WORKSPACE / "reports")
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(WORKSPACE))

    def tearDown(self):
        self.assertTrue(self.root.is_relative_to(WORKSPACE))
        self.temporary.cleanup()

    def make_run(self, status="complete", limit=1):
        path = self.root / "runs/example/run.json"
        audio = path.parent / "dog.wav"
        save_wave(audio)
        config = {"backend": "fixture", "revision": "fixed-fixture"}
        jobs = [{"job_id": f"job{i}", "label": "dog", "seed": i, "duration_seconds": .1} for i in range(2)]
        plan = {"config": config, "jobs": jobs, "job_count": 2, "config_sha256": object_hash(config), "benchmark_sha256": object_hash(jobs)}
        record = {"status": status, "plan": plan, "plan_sha256": object_hash(plan), "requested_jobs": limit,
                  "model": {"resolved_revision": "fixed-fixture"},
                  "completed_jobs": [{"job_id": "job0", "path": "dog.wav", "sha256": file_hash(audio), "sample_rate": 8000, "channels": 1, "duration_seconds": .1, "seed": 0}]}
        save_json(path, record)
        return path, record

    def codes(self, auditor, severity=None):
        return {item["code"] for item in auditor.findings if severity is None or item["severity"] == severity}

    def test_complete_smoke_prefix_is_valid(self):
        path, _ = self.make_run()
        auditor = Auditor(self.root)
        auditor.audit_run(path)
        self.assertEqual(self.codes(auditor, "error"), set())
        self.assertEqual(auditor.runs[0]["verified_audio_count"], 1)

    def test_running_future_audio_is_pending_not_missing(self):
        path, _ = self.make_run(status="running", limit=2)
        auditor = Auditor(self.root)
        auditor.audit_run(path)
        self.assertEqual(self.codes(auditor, "error"), set())
        self.assertIn("run_in_progress", self.codes(auditor, "pending"))

    def test_hash_and_duration_corruption_are_detected(self):
        path, record = self.make_run()
        record["completed_jobs"][0]["sha256"] = "0" * 64
        record["completed_jobs"][0]["duration_seconds"] = .2
        save_json(path, record)
        auditor = Auditor(self.root)
        auditor.audit_run(path)
        self.assertIn("audio_hash_mismatch", self.codes(auditor, "error"))
        self.assertIn("audio_duration_mismatch", self.codes(auditor, "error"))

    def test_float_wave_and_truncated_payload(self):
        path = self.root / "float.wav"
        data = struct.pack("<8f", *([.125] * 8))
        fmt = struct.pack("<HHIIHH", 3, 2, 44100, 44100 * 8, 8, 32)
        body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        self.assertEqual(wav_info(path)["frames"], 4)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            wav_info(path)

    def test_missing_evaluation_coverage_detected(self):
        path, record = self.make_run()
        evaluation = self.root / "reports/example/evaluation.json"
        save_json(evaluation, {"input_run_sha256": file_hash(path), "input_run": str(path), "completed_audio_count": 0, "results": [], "generator": record["plan"]["config"]})
        auditor = Auditor(self.root)
        auditor.audit_run(path)
        auditor.audit_evaluation(evaluation)
        self.assertIn("evaluation_coverage_mismatch", self.codes(auditor, "error"))

    def test_casefolded_authors_leak_across_splits(self):
        path = self.root / "data/pilot/prepared.jsonl"
        rows = []
        for index, split in enumerate(("train", "validation", "test")):
            audio = path.parent / f"audio/{split}.wav"
            save_wave(audio, value=1000 + index)
            rows.append({"audio_id": str(index), "author": "Same Author" if index == 0 else "same author" if index == 1 else "other", "path": str(audio), "sha256": file_hash(audio), "source_sha256": file_hash(audio), "decoded_source_sha256": str(index) * 64, "source_path": str(audio), "label": "dog", "prompt": "A dog barking", "license": "CC0", "license_url": "https://example.invalid/license", "source_url": "https://example.invalid/audio", "split": split, "sample_rate": 8000, "channels": 1, "duration_seconds": .1, "manually_verified": False, "label_verified": False})
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        save_json(path.parent / "preparation.json", {"accepted": 3, "prepared_manifest_sha256": file_hash(path), "human_listening_review": "not_completed"})
        auditor = Auditor(self.root)
        auditor.audit_dataset(path)
        self.assertIn("dataset_cross_split_leakage", self.codes(auditor, "error"))

    def test_unreviewed_data_cannot_be_claimed_verified(self):
        path = self.root / "runs/training/training.json"
        save_json(path, {"status": "training", "manifest_sha256": "a" * 64, "split_counts": {"train": 1}, "test_data_used_for_optimization": False, "label_quality": "human verified", "manually_verified": True})
        auditor = Auditor(self.root)
        auditor.datasets = [{"path": "data/pilot/prepared.jsonl", "sha256": "a" * 64, "split_counts": {"train": 1}, "manually_verified_rows": 0, "rows": 1, "labels": ["dog"]}]
        auditor.audit_training(path)
        self.assertIn("training_human_review_claim_mismatch", self.codes(auditor, "error"))
        self.assertIn("training_false_review_flag", self.codes(auditor, "error"))

    def test_source_pcm_leak_detected_despite_distinct_containers_and_crops(self):
        manifest = self.root / "data/pilot/prepared.jsonl"
        rows = []
        for index, split in enumerate(("train", "test")):
            source = manifest.parent / f"source{index}.wav"
            prepared = manifest.parent / f"prepared{index}.wav"
            save_wave(source, value=1000)
            if index:
                raw = source.read_bytes() + b"JUNK" + struct.pack("<I", 4) + b"abcd"
                raw = raw[:4] + struct.pack("<I", len(raw) - 8) + raw[8:]
                source.write_bytes(raw)
            save_wave(prepared, value=2000 + index)
            rows.append({"audio_id": str(index), "author": f"author{index}", "path": str(prepared), "sha256": file_hash(prepared), "source_sha256": file_hash(source), "decoded_source_sha256": str(index) * 64, "source_path": str(source), "label": "dog", "prompt": "A dog barking", "license": "CC0", "license_url": "https://example.invalid/license", "source_url": "https://example.invalid/audio", "split": split, "sample_rate": 8000, "channels": 1, "duration_seconds": .1, "manually_verified": False, "label_verified": False})
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        auditor = Auditor(self.root)
        auditor.audit_dataset(manifest)
        self.assertIn("actual_source_pcm", auditor.datasets[0]["cross_split_overlaps"])
        self.assertIn("dataset_cross_split_leakage", self.codes(auditor, "error"))

    def test_self_consistent_replacement_candidates_are_rejected(self):
        source = self.root / "src/animal_voice/evaluation.py"
        source.parent.mkdir(parents=True)
        source.write_text("CLAP_CANDIDATES = (('dog', 'Original dog prompt'),)\nCLAP_CANDIDATE_VERSION = 'fixed-v1'\n", encoding="utf-8")
        mapping = self.root / "tools/evaluate_reference.py"
        mapping.parent.mkdir(parents=True)
        mapping.write_text("LABEL_MAP = {'dog': 'dog'}\n", encoding="utf-8")
        changed = [["dog", "Changed after observing results"]]
        path = self.root / "reports/reference/reference_evaluation.json"
        save_json(path, {"status": "running", "selected_split": "validation", "test_audio_opened": False, "threshold_fitting": "none", "candidate_set": [{"label": label, "prompt": prompt} for label, prompt in changed], "candidate_set_version": "fixed-v1", "candidate_set_sha256": object_hash({"version": "fixed-v1", "candidates": changed}), "label_mapping": {"dog": "dog"}, "results": []})
        auditor = Auditor(self.root)
        auditor.audit_reference(path)
        self.assertIn("reference_frozen_contract_changed", self.codes(auditor, "error"))

    def test_path_escape_is_not_read_and_explicit_rebase_works(self):
        auditor = Auditor(self.root, ["/remote/project"])
        self.assertIsNone(auditor.resolve("../outside-secret"))
        self.assertEqual(auditor.resolve("/remote/project/data/example.wav"), self.root / "data/example.wav")
        self.assertIsNone(auditor.resolve("/another-project/data/example.wav"))

    def test_requested_adapter_must_be_recorded_even_without_model_copy(self):
        auditor = Auditor(self.root)
        auditor.audit_model({"resolved_revision": "fixed"}, {"revision": "fixed", "local_model_dir": "models/absent", "adapter_path": "runs/adapter.safetensors", "adapter_sha256": "a" * 64}, "run.json")
        self.assertIn("adapter_presence_mismatch", self.codes(auditor, "error"))


if __name__ == "__main__":
    unittest.main()

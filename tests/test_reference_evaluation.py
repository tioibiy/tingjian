import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools.evaluate_reference import CLAP_CANDIDATES, LABEL_MAP, evaluate, select_validation
from animal_voice.common import file_hash
from animal_voice.evaluation import classify_cosines
from tools.verify_artifacts import Auditor


WORKSPACE = Path(__file__).resolve().parents[1]


class FakeScorer:
    calls = []

    def __init__(self, *args, **kwargs):
        self.provenance = {"device": "cpu", "fake_test_fixture": True, "download_allowed": False,
                           "requested_revision": kwargs.get("revision"), "expected_model_sha256": kwargs.get("expected_model_sha256"),
                           "files_sha256": {"pytorch_model.bin": kwargs.get("expected_model_sha256")}}

    def score(self, path, prompt, target_label=None):
        self.calls.append((Path(path).name, target_label))
        scores = {label: 0.8 if label == target_label else 0.1 for label, _ in CLAP_CANDIDATES}
        return {"status": "scored", "classification": classify_cosines(scores, target_label)}


class ReferenceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=WORKSPACE / "reports")
        self.root = Path(self.temp.name).resolve()
        self.assertTrue(self.root.is_relative_to(WORKSPACE))
        FakeScorer.calls = []

    def tearDown(self):
        self.assertTrue(self.root.is_relative_to(WORKSPACE))
        self.temp.cleanup()

    def make_fixture(self):
        rows = []
        for label in LABEL_MAP:
            for index in range(5):
                audio = self.root / f"validation-{label}-{index}.wav"
                audio.write_bytes(f"fake audio {label} {index}".encode())
                rows.append({"audio_id": audio.stem, "label": label, "split": "validation", "path": str(audio), "sha256": file_hash(audio), "manually_verified": False, "label_verified": False})
        # Missing paths deliberately prove that these audio files are not opened.
        rows.extend([{"audio_id": "do-not-open-test", "split": "test", "path": "/not-present-test.wav"}, {"audio_id": "do-not-open-train", "split": "train", "path": "/not-present-train.wav"}])
        manifest = self.root / "prepared.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        config = self.root / "config.json"
        config.write_text(json.dumps({"device": "cpu", "model_id": "laion/clap-htsat-unfused", "local_model_dir": "models/fixture", "revision": "fixture", "expected_weight_sha256": "a" * 64}), encoding="utf-8")
        return rows, manifest, config

    def test_validation_only_and_generic_bird_included(self):
        _, manifest, config = self.make_fixture()
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(manifest, config, self.root / "output", FakeScorer)
        self.assertEqual(len(FakeScorer.calls), 25)
        self.assertTrue(all(name.startswith("validation-") for name, _ in FakeScorer.calls))
        self.assertEqual(sum(target == "generic_bird" for _, target in FakeScorer.calls), 5)
        self.assertEqual(result["summary"]["covered_class_count"], 5)
        self.assertEqual(result["summary"]["macro_top1_label_consistency"], 1.0)
        self.assertFalse(result["test_audio_opened"])

    def test_missing_validation_is_not_replaced_with_test(self):
        rows, _, _ = self.make_fixture()
        rows[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "exactly five validation"):
            select_validation(rows)
        self.assertEqual(FakeScorer.calls, [])

    def test_validation_alias_of_test_is_rejected_before_audio_read(self):
        rows, _, _ = self.make_fixture()
        rows[-1].update(path=rows[0]["path"], sha256=rows[0]["sha256"], split="test")
        with self.assertRaisesRegex(ValueError, "Cross-split metadata alias"):
            select_validation(rows)
        self.assertEqual(FakeScorer.calls, [])

    def test_bad_hash_is_not_scored_or_imputed(self):
        rows, manifest, config = self.make_fixture()
        rows[0]["sha256"] = "0" * 64
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(manifest, config, self.root / "output", FakeScorer)
        self.assertEqual(result["status"], "completed_with_errors")
        self.assertEqual(result["summary"]["scored_clip_count"], 24)
        self.assertEqual(result["summary"]["by_metadata_label"]["bird"]["scored_clips"], 4)
        self.assertEqual(len(FakeScorer.calls), 24)

    def reference_auditor(self, manifest):
        for relative in ("src/animal_voice/evaluation.py", "tools/evaluate_reference.py"):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text((WORKSPACE / relative).read_text(encoding="utf-8"), encoding="utf-8")
        auditor = Auditor(self.root)
        auditor.datasets = [{"path": manifest.relative_to(self.root).as_posix(), "sha256": file_hash(manifest)}]
        return auditor

    def test_auditor_detects_modified_summary_and_source_labels(self):
        _, manifest, config = self.make_fixture()
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(manifest, config, self.root / "output", FakeScorer)
        path = self.root / "output/reference_evaluation.json"
        auditor = self.reference_auditor(manifest)
        auditor.audit_reference(path)
        self.assertFalse([item for item in auditor.findings if item["severity"] == "error"])
        result["summary"]["macro_top1_label_consistency"] = .5
        result["results"][0]["metadata_label"] = "invented"
        result["results"][0].pop("actual_audio_sha256")
        path.write_text(json.dumps(result), encoding="utf-8")
        auditor.findings.clear()
        auditor.audit_reference(path)
        codes = {item["code"] for item in auditor.findings}
        self.assertIn("reference_consistency_summary_mismatch", codes)
        self.assertIn("reference_metadata_source_mismatch", codes)
        self.assertIn("reference_scored_audio_hash_missing", codes)

    def test_failed_reference_is_historical_warning_not_fake_completion(self):
        _, manifest, config = self.make_fixture()
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(manifest, config, self.root / "output", FakeScorer)
        result.update(status="failed", error="Example interruption", results=result["results"][:3])
        result.pop("summary")
        path = self.root / "output/reference_evaluation.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        auditor = self.reference_auditor(manifest)
        auditor.audit_reference(path)
        self.assertFalse([item for item in auditor.findings if item["severity"] == "error"])
        self.assertIn("recorded_reference_not_complete", {item["code"] for item in auditor.findings})
        result["human_review_completed"] = True
        path.write_text(json.dumps(result), encoding="utf-8")
        auditor.datasets.clear()
        auditor.findings.clear()
        auditor.audit_reference(path)
        self.assertIn("reference_false_human_review_claim", {item["code"] for item in auditor.findings})


if __name__ == "__main__":
    unittest.main()

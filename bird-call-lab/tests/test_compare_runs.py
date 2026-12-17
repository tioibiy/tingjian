from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_runs_tool", ROOT / "tools/compare_runs.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
TEST_TMP = ROOT / ".test-tmp"
TEST_TMP.mkdir(exist_ok=True)


def make_run(root, name, score, test_score, split="same"):
    run = root / name
    run.mkdir()
    model = b"test-only mock artifact bytes " + name.encode()
    (run / "model.joblib").write_bytes(model)
    report = {"schema": "birdcall-training-report-v1", "model_sha256": hashlib.sha256(model).hexdigest(),
              "training_support": {task: {"a": {"supported": True}, "b": {"supported": True}} for task in ("species", "type")},
              "validation": {task: {"count": 20, "accuracy": score, "macro_f1_present_truth_classes": score,
                                     "missing_trained_classes": []} for task in ("species", "type")},
              "selection": {"selected_score": score, "selected_candidate_index": 0, "candidates": [{"config": {"C": 1}}]},
              "feature_provenance": {"config": {"kind": name}}, "dataset_identity": "dataset", "split": {"assignment_sha256": split},
              "inference_source_hashes": {"model.py": "sourcehash"}, "test": {"accuracy": test_score}}
    report["validation"]["joint_species_and_type_accuracy"] = score
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return run


class ComparisonTests(unittest.TestCase):
    def test_test_accuracy_cannot_change_selection_and_tie_is_deterministic(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temporary:
            root = Path(temporary)
            low = make_run(root, "a", .6, 1.0)
            best = make_run(root, "b", .8, .0)
            tied = make_run(root, "c", .8, .99)
            result = module.compare_runs([tied, low, best], root / "selection.json")
            self.assertEqual(result["selected_run"], str(best.resolve()))
            self.assertFalse(result["decision_used_test"])
            self.assertNotIn("test", result["candidates"][0])
            with self.assertRaises(FileExistsError):
                module.compare_runs([best], root / "selection.json")

    def test_incomparable_split_refused(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temporary:
            root = Path(temporary)
            first = make_run(root, "a", .7, .8)
            other = make_run(root, "b", .8, .9, split="different")
            with self.assertRaisesRegex(ValueError, "split_sha256"):
                module.compare_runs([first, other])


if __name__ == "__main__":
    unittest.main()

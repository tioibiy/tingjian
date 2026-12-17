import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_annotation as benchmark
import evaluate_annotation_isolated as isolated


class BenchmarkTests(unittest.TestCase):
    def test_multilabel_overlap_recall_counts_both_animals(self):
        mixture = {"duration_seconds": 2, "tracks": [
            {"label": "dog", "start_seconds": 0, "end_seconds": 2},
            {"label": "cat", "start_seconds": 1, "end_seconds": 2}]}
        events = [{"label": "dog", "start_seconds": 0, "end_seconds": 2}]
        counts, overlap = benchmark.frame_counts(events, mixture)
        self.assertEqual(counts["dog"], {"tp": 20, "fp": 0, "fn": 0})
        self.assertEqual(counts["cat"], {"tp": 0, "fp": 0, "fn": 10})
        self.assertEqual(overlap["reference_label_frames"], 20)
        self.assertEqual(overlap["true_positive_label_frames"], 10)

    def test_false_positive_intervals_and_unmatched_reference_count(self):
        mixture = {"duration_seconds": 4, "tracks": [{"label": "dog", "start_seconds": 0, "end_seconds": 1}]}
        events = [{"label": "dog", "start_seconds": 2, "end_seconds": 3}]
        counts, _, errors = benchmark.event_counts(events, mixture)
        self.assertEqual(counts, {"tp": 0, "fp": 1, "fn": 1})
        self.assertEqual(errors, [])

    def test_one_prediction_cannot_match_two_references(self):
        mixture = {"duration_seconds": 4, "tracks": [
            {"label": "dog", "start_seconds": 0, "end_seconds": 1},
            {"label": "dog", "start_seconds": 1.1, "end_seconds": 2.1}]}
        events = [{"label": "dog", "start_seconds": 0, "end_seconds": 2.1}]
        counts, _, errors = benchmark.event_counts(events, mixture)
        self.assertEqual(counts, {"tp": 1, "fp": 0, "fn": 1})
        self.assertEqual(len(errors), 1)

    def test_paired_detection_does_not_credit_outside_source_support(self):
        import numpy as np
        config = benchmark.a.load_config(ROOT / "configs/annotation_panns.json")
        labels = [row["label"] for row in config["taxonomy"]]
        scores = np.zeros((200, len(labels)), dtype=np.float32)
        scores[150:200, labels.index("dog")] = .8
        self.assertTrue(isolated.target_detection(scores, 2, "dog", config)["detected"])
        self.assertFalse(isolated.target_detection(scores, 2, "dog", config, (0, 1))["detected"])


if __name__ == "__main__":
    unittest.main()

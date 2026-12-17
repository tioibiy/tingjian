from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from birdcall.splitting import audit_split, core_type, grouped_split, leakage_groups


class SplitTests(unittest.TestCase):
    def test_transitive_recorder_and_audio_join(self):
        records = [
            {"id": "a", "recorder": " Alice ", "sha256": "hash1"},
            {"id": "b", "recorder": "ALICE", "pcm_sha256": "pcm1"},
            {"id": "c", "recorder": "Bob", "pcm_sha256": "pcm1"},
            {"id": "d", "recorder": "Claire", "source_group": "parent-2"},
            {"id": "e", "recorder": "Deb", "source_group": "parent-2"},
            {"id": "f", "recorder": "Elsa", "parent_id": "xc123"},
            {"id": "g", "recorder": "Florence", "parent_id": "xc123"},
        ]
        groups = leakage_groups(records)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[1], groups[2])
        self.assertEqual(groups[3], groups[4])
        self.assertEqual(groups[5], groups[6])
        self.assertEqual(len(set(groups)), 3)

    def test_split_deterministic_no_recorder_leakage_and_complete_coverage(self):
        records = [{"id": f"{recorder}-{sp}-{kind}", "species": sp, "types": [kind],
                    "recorder": f"recorder-{recorder}"}
                   for recorder in range(12) for sp in ("Species alpha", "Species beta") for kind in ("song", "contact call")]
        assignment, report = grouped_split(records, seed=17, attempts=256)
        repeated, _ = grouped_split(records, seed=17, attempts=256)
        self.assertEqual(assignment, repeated)
        self.assertFalse(report["leakage_detected"])
        for split in report["splits"].values():
            self.assertEqual(split["missing_species"], [])
            self.assertEqual(split["missing_types"], [])
        bad = dict(assignment)
        bad[records[0]["id"]] = "test" if bad[records[0]["id"]] != "test" else "train"
        with self.assertRaisesRegex(ValueError, "leakage"):
            audit_split(records, bad)

    def test_insufficient_independent_groups_fails(self):
        records = [{"id": str(i), "species": "Species alpha", "types": ["song"], "recorder": "same person"} for i in range(100)]
        with self.assertRaisesRegex(ValueError, "at least 3"):
            grouped_split(records)

    def test_parent_and_original_use_same_identity_namespace(self):
        records = [{"id": "XC1", "recorder": "a", "sha256": "original"},
                   {"id": "crop", "recorder": "b", "parent_id": "XC1"},
                   {"id": "other crop", "recorder": "c", "parent_sha256": "original"}]
        self.assertEqual(len(set(leakage_groups(records))), 1)

    def test_single_type_conservative_policy(self):
        self.assertEqual(core_type({"types": ["fight"]}), "fight")
        self.assertEqual(core_type({"types": ["flight call"]}), "flight call")
        self.assertIsNone(core_type({"types": ["song", "alarm call"]}))
        self.assertIsNone(core_type({"types": ["song"], "unmapped_types": ["unknown annotation"]}))
        self.assertIsNone(core_type({"types": ["typo"]}))
        self.assertIsNone(core_type({"types": []}))
        with self.assertRaises(ValueError):
            core_type({"types": "song"})


if __name__ == "__main__":
    unittest.main()

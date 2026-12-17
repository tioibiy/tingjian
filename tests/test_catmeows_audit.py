import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_catmeows_contexts as audit


class CatMeowsAuditTests(unittest.TestCase):
    def test_session_four_is_preserved_and_flagged_not_silently_corrected(self):
        row = audit.parse_filename("dataset/I_BLE01_EU_FN_DEL01_404.wav")
        self.assertEqual(row["recording_session"], 4)
        self.assertEqual(row["vocalization_counter"], 4)
        self.assertFalse(row["session_index_within_published_range"])
        self.assertEqual(row["context"], "isolation_in_unfamiliar_environment")
        self.assertNotIn("emotion", row)

    def test_cat_with_two_owners_connects_both_owner_groups(self):
        rows = [{"filename": "a", "cat_id": "BAC01", "owner_id": "SIM01", "pcm_signature": "a"},
                {"filename": "b", "cat_id": "BAC01", "owner_id": "SIM10", "pcm_signature": "b"},
                {"filename": "c", "cat_id": "WHO01", "owner_id": "SIM01", "pcm_signature": "c"},
                {"filename": "d", "cat_id": "OTHER", "owner_id": "OTHER", "pcm_signature": "d"}]
        groups = audit.owner_components(rows)
        self.assertEqual(groups["a"], groups["b"])
        self.assertEqual(groups["b"], groups["c"])
        self.assertNotEqual(groups["c"], groups["d"])

    def test_exact_pcm_duplicates_connect_even_different_cats_and_owners(self):
        rows = [{"filename": "a", "cat_id": "CAT01", "owner_id": "OWN01", "pcm_signature": "same"},
                {"filename": "b", "cat_id": "CAT02", "owner_id": "OWN02", "pcm_signature": "same"}]
        groups = audit.owner_components(rows)
        self.assertEqual(groups["a"], groups["b"])


if __name__ == "__main__":
    unittest.main()

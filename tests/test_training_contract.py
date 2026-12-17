import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "tools" / "train_animal_lora.py"
spec = importlib.util.spec_from_file_location("training_contract", MODULE)
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


class TrainingContractTests(unittest.TestCase):
    def rows(self):
        return [{"audio_id": f"{split}{i}", "author": f"{split}-author{i}", "path": f"/{split}{i}.wav",
                 "sha256": f"{split}-hash{i}", "split": split, "label": "bird", "prompt": "Birds calling",
                 "license": "CC0"}
                for split, count in [("train", 20), ("validation", 5), ("test", 5)] for i in range(count)]

    def read(self, rows):
        with tempfile.TemporaryDirectory(dir=MODULE.parents[1] / "reports") as temp:
            manifest = Path(temp) / "data.jsonl"
            manifest.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf8")
            return training.read_manifest(manifest)

    def test_test_partition_is_separate(self):
        parts = self.read(self.rows())
        self.assertEqual([len(parts[k]) for k in ["train", "validation", "test"]], [20, 5, 5])
        self.assertTrue(all(row["split"] == "train" for row in parts["train"]))

    def test_reject_cross_partition_author(self):
        rows = self.rows()
        rows[20]["author"] = rows[0]["author"]
        with self.assertRaisesRegex(ValueError, "Cross-split author"):
            self.read(rows)

    def test_reject_cross_partition_audio_hash(self):
        rows = self.rows()
        rows[-1]["sha256"] = rows[0]["sha256"]
        with self.assertRaisesRegex(ValueError, "Cross-split sha256"):
            self.read(rows)

    def test_reject_unsupported_partition(self):
        rows = self.rows()
        rows[0]["split"] = "eval"
        with self.assertRaisesRegex(ValueError, "train/validation/test"):
            self.read(rows)

    def test_reject_missing_license_and_duplicates(self):
        rows = self.rows()
        rows[0].pop("license")
        with self.assertRaisesRegex(ValueError, "license"):
            self.read(rows)
        rows = self.rows()
        rows.append(rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.read(rows)


if __name__ == "__main__":
    unittest.main()

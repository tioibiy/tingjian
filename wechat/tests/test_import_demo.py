"""Exercise the public import and verify that a second pass preserves local files."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import import_demo


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.entries = import_demo.catalog(None)
        self.assertGreater(len(self.entries), 0)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        field = patch.object(import_demo, "APP", self.root)
        field.start()
        self.addCleanup(field.stop)

    def test_check_then_import(self):
        count = len(self.entries)
        self.assertEqual(import_demo.import_samples(self.entries), count)
        self.assertFalse(list(self.root.iterdir()))
        self.assertEqual(import_demo.import_samples(self.entries, True), count)
        self.assertEqual(import_demo.import_samples(self.entries, True), 0)
        for src, relative, _ in self.entries:
            self.assertEqual((self.root / relative).read_bytes(), src.read_bytes())

    def test_mismatch_prevents_all_writes(self):
        src, rel, _ = self.entries[-1]
        self.entries[-1] = src, rel, "0" * 64
        with self.assertRaises(ValueError):
            import_demo.import_samples(self.entries, True)
        self.assertFalse(list(self.root.iterdir()))

    def test_preserve_owner_file(self):
        path = self.root / self.entries[-1][1]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"local version")
        with self.assertRaises(ValueError):
            import_demo.import_samples(self.entries, True)
        self.assertEqual(path.read_bytes(), b"local version")
        self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()

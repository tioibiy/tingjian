"""CLI diagnostics preserve interrupted download bytes and avoid partial outputs."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_ceb_soundscape import cli, file_status, main


class PrepareDownloadStatusTests(unittest.TestCase):
    def test_incomplete_download_reports_bytes_and_continuation(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            archive = base / "archive folder" / "train_soundscape.tar.gz"
            archive.parent.mkdir()
            part = archive.with_name(archive.name + ".part")
            original = b"downloaded prefix"
            part.write_bytes(original)
            output = base / "prepared"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = cli(["--archive", str(archive), "--output", str(output)])
            report = json.loads(stdout.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "download_pending")
            self.assertEqual(report["downloaded_bytes"], len(original))
            self.assertIn("--prepare-output", report["resume_command"])
            self.assertIn(str(archive.parent), report["resume_command"])
            self.assertEqual(part.read_bytes(), original)
            self.assertFalse(output.exists())

    def test_missing_download_reports_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = cli(["--archive", str(base / "audio.tar.gz"), "--output", str(base / "output")])
            report = json.loads(stdout.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(report["downloaded_bytes"], 0)
            self.assertEqual(report["partial_state"], "missing")
            self.assertFalse((base / "output").exists())

    def test_direct_main_still_raises_for_programmatic_callers(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                main(["--archive", str(base / "missing.tar.gz"), "--output", str(base / "output")])

    def test_permission_failure_during_diagnostic_is_captured(self):
        with patch.object(Path, "stat", side_effect=PermissionError("access denied")):
            status = file_status(Path("audio.part"))
        self.assertEqual(status["state"], "unavailable")
        self.assertIsNone(status["bytes"])
        self.assertEqual(status["error"], "access denied")

    def test_cli_handles_error_and_inaccessible_archive_without_second_error(self):
        stdout = io.StringIO()
        with patch("prepare_ceb_soundscape.main", side_effect=PermissionError("read failed")), \
                patch.object(Path, "stat", side_effect=PermissionError("inspection failed")), \
                contextlib.redirect_stdout(stdout):
            code = cli(["--archive", "audio.tar.gz", "--output", "prepared"])
        report = json.loads(stdout.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "preparation_pending")
        self.assertIsNone(report["downloaded_bytes"])
        self.assertEqual(report["partial_inspection_error"], "inspection failed")
        self.assertNotIn("resume_command", report)

    def test_existing_output_does_not_suggest_download_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            archive = base / "audio.tar.gz"
            archive.write_bytes(b"archive placeholder")
            output = base / "prepared"
            output.mkdir()
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = cli(["--archive", str(archive), "--output", str(output)])
            report = json.loads(stdout.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "preparation_pending")
            self.assertNotIn("resume_command", report)
            self.assertEqual(archive.read_bytes(), b"archive placeholder")

    def test_existing_output_takes_priority_over_missing_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            output = base / "prepared"
            output.mkdir()
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = cli(["--archive", str(base / "missing.tar.gz"), "--output", str(output)])
            report = json.loads(stdout.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "preparation_pending")
            self.assertNotIn("resume_command", report)


if __name__ == "__main__":
    unittest.main()

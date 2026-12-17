"""Small, isolated Windows migration and recovery tests. No real dataset writes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import migrate_sound_data as migration


@unittest.skipUnless(os.name == "nt" and sys.version_info >= (3, 12), "Windows 3.12+")
class MigrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=migration.ROOT / "reports")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "project/data"
        self.dst = self.root / "database/data"
        self.job = migration.Dataset(self.src, self.dst, self.root / "receipts/main.json")
        (self.src / "声音").mkdir(parents=True)
        (self.src / "空目录").mkdir()
        (self.src / "声音/原始.flac").write_bytes(b"abc" * 800)
        (self.src / "empty").touch()
        self.entries = migration.scan(self.src)

    def test_transfer_resume_and_identical_copy(self):
        part = self.dst.with_name(".data.sound-incoming")
        (part / "声音").mkdir(parents=True)
        (part / "声音/原始.flac").write_bytes(b"abc")
        digest, verified = migration.transfer(self.src, self.dst, self.entries)
        self.assertEqual(digest["声音/原始.flac"], hashlib.sha256(b"abc" * 800).hexdigest())
        self.assertTrue((self.dst / "空目录").is_dir())
        self.assertFalse(part.exists())
        self.assertEqual(migration.scan(self.src), self.entries)
        self.assertEqual(migration.transfer(self.src, self.dst, self.entries), (digest, verified))

    def test_existing_conflict_survives(self):
        shutil.copytree(self.src, self.dst)
        other = self.dst / "声音/原始.flac"
        other.write_bytes(b"xyz" * 800)
        with self.assertRaisesRegex(RuntimeError, "冲突"):
            migration.move(self.job, self.entries)
        self.assertEqual(other.read_bytes(), b"xyz" * 800)
        self.assertEqual(migration.scan(self.src), self.entries)
        self.assertFalse(self.job.backup.exists())

    def test_additions_and_empty_folder_collision(self):
        shutil.copytree(self.src, self.dst)
        (self.dst / "额外文件").write_text("keep")
        with self.assertRaisesRegex(RuntimeError, "冲突"):
            migration.move(self.job, self.entries)
        self.assertTrue((self.dst / "额外文件").is_file())

    def test_explorer_copy_different_timestamp_and_file_id(self):
        shutil.copytree(self.src, self.dst)
        copy = self.dst / "声音/原始.flac"
        os.utime(copy, (1_700_000_000, 1_700_000_000))
        before = migration.scan(self.dst)
        self.assertNotEqual(before, self.entries)
        _, verified = migration.transfer(self.src, self.dst, self.entries)
        self.assertEqual(verified, before)
        self.assertEqual(migration.scan(self.dst), before)

    def test_hard_link_detection(self):
        shutil.copytree(self.src, self.dst)
        try:
            os.link(self.dst / "empty", self.root / "extra-link")
        except PermissionError:
            self.skipTest("Hard links denied by environment")
        with self.assertRaisesRegex(RuntimeError, "硬链接"):
            migration.move(self.job, self.entries)
        self.assertEqual(migration.scan(self.src), self.entries)

    def test_writer_prevents_move(self):
        with (self.src / "sample.part").open("wb") as f:
            f.write(b"partial")
            with self.assertRaises(OSError):
                with migration.protect_downloads(self.src, migration.scan(self.src)):
                    self.fail("concurrent writer not detected")
        with migration.protect_downloads(self.src, migration.scan(self.src)):
            with self.assertRaises(OSError):
                (self.src / "sample.part").open("ab").close()

    def test_concurrent_launch_blocked_then_released(self):
        with patch.object(migration, "DATABASE", self.root):
            with migration.transaction():
                with self.assertRaises(RuntimeError):
                    with migration.transaction():
                        self.fail("second transaction allowed")
            with migration.transaction():
                pass

    def test_bad_archive_fails_before_publication(self):
        (self.src / migration.ARCHIVE).write_bytes(b"broken")
        with self.assertRaisesRegex(RuntimeError, "MD5"):
            migration.transfer(self.src, self.dst, migration.scan(self.src), ceb=True)
        self.assertFalse(self.dst.exists())
        self.assertTrue((self.src / migration.ARCHIVE).exists())

    def test_source_changes_during_copy(self):
        (self.src / "声音/原始.flac").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "源文件变化"):
            migration.move(self.job, self.entries)
        self.assertFalse(self.dst.exists())
        self.assertEqual((self.src / "声音/原始.flac").read_bytes(), b"changed")

    def test_junction_permission_failure_leaves_original_untouched(self):
        with patch.object(migration, "junction", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                migration.move(self.job, self.entries)
        self.assertEqual(migration.scan(self.src), self.entries)
        self.assertFalse(self.job.backup.exists())

    def test_failed_link_switch_rolls_back(self):
        def fail_switch(link, target):
            pass  # Missing link forces rename to fail after the old directory moves.

        with patch.object(migration, "junction", side_effect=fail_switch):
            with self.assertRaises(OSError):
                migration.move(self.job, self.entries)
        self.assertEqual(migration.scan(self.src), self.entries)
        self.assertFalse(self.job.backup.exists())

    def test_transaction_with_simulated_link(self):
        # Sandbox may deny reparse points. A sentinel directory exercises copy,
        # rename, receipt, cleanup and restore independently of the NTFS API.
        def fake_link(link, target):
            link.mkdir()

        def linked(job):
            return job.source.is_dir() and not any(job.source.iterdir())

        with patch.object(migration, "junction", side_effect=fake_link), patch.object(migration, "is_link", side_effect=linked):
            migration.move(self.job, self.entries)
            self.assertFalse(self.job.backup.exists())
            self.assertTrue(linked(self.job))
            receipt = json.loads(self.job.receipt.read_text(encoding="utf-8"))
            self.assertEqual(receipt["files"], self.entries)
            migration.restore(self.job, migration.scan(self.dst))
        self.assertEqual((self.src / "声音/原始.flac").read_bytes(), b"abc" * 800)
        self.assertTrue(self.dst.is_dir())

    def stage_backup(self):
        with patch.object(migration, "junction", side_effect=lambda link, target: link.mkdir()), \
                patch.object(migration, "is_link", side_effect=lambda job: job.source.is_dir() and not any(job.source.iterdir())), \
                patch.object(migration, "release_backup", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                migration.move(self.job, self.entries)

    def test_target_file_id_change_requires_identical_content(self):
        self.stage_backup()
        target = self.dst / "声音/原始.flac"
        other = self.root / "replaced"
        other.write_bytes(b"xyz" * 800)
        other.replace(target)
        with patch.object(migration, "is_link", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "目标内容变化"):
                migration.release_backup(self.job)
            self.assertEqual(migration.scan(self.job.backup), self.entries)
            target.write_bytes(b"abc" * 800)
            migration.release_backup(self.job)
        self.assertFalse(self.job.backup.exists())
        self.assertTrue(target.is_file())

    def test_missing_original_recovery_checks_complete_backup(self):
        self.stage_backup()
        self.src.rmdir()
        original = self.job.backup / "empty"
        saved = self.root / "temporarily-missing"
        original.rename(saved)
        with self.assertRaisesRegex(RuntimeError, "部分数据"):
            migration.recover_interrupted(self.job)
        self.assertFalse(self.src.exists())
        saved.rename(original)
        migration.recover_interrupted(self.job)
        self.assertEqual(migration.scan(self.src), self.entries)

    def test_interrupted_restore_reinstates_parked_junction(self):
        self.stage_backup()
        self.job.backup.rename(self.job.restored)
        self.src.rename(self.job.parked)
        with self.assertRaisesRegex(RuntimeError, "意外的恢复路径"):
            migration.recover_interrupted(self.job)
        with patch.object(migration, "points_to", return_value=True):
            migration.recover_interrupted(self.job)
        self.assertFalse(self.job.parked.exists())
        self.assertTrue(self.src.is_dir())
        self.assertEqual(migration.scan(self.job.restored), self.entries)

    def test_native_junction_roundtrip(self):
        probe = self.root / "probe"
        try:
            migration.junction(probe, self.src)
        except PermissionError:
            self.skipTest("NTFS junction creation denied by environment")
        probe.rmdir()
        migration.move(self.job, self.entries)
        self.addCleanup(lambda: self.src.rmdir() if self.src.is_junction() else None)
        self.assertTrue(migration.is_link(self.job))
        self.assertEqual((self.src / "声音/原始.flac").read_bytes(), b"abc" * 800)
        migration.restore(self.job, migration.scan(self.dst))
        self.assertFalse(self.src.is_junction())
        self.assertEqual((self.src / "声音/原始.flac").read_bytes(), b"abc" * 800)


if __name__ == "__main__":
    unittest.main()

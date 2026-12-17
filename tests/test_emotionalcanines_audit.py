import io
from pathlib import Path
import tempfile
import unittest
import wave

from tools.audit_emotionalcanines import fetch_one, inspect_audio, sha256
from tools.prepare_emotionalcanines_official_split import duplicate_exclusions


class EmotionalCaninesAuditTests(unittest.TestCase):
    def test_official_hash_checked_before_pcm_is_accepted(self):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x01\x00\x02\x00" * 160)
        content = buffer.getvalue()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory) / "source.wav"
            path.write_bytes(content)
            result = inspect_audio(path, {"size": len(content), "oid": "sha256:" + sha256(content)})
            self.assertEqual(result["frames"], 320)
            self.assertEqual(result["duration_seconds"], .02)
            with self.assertRaisesRegex(ValueError, "differs"):
                inspect_audio(path, {"size": len(content), "oid": "sha256:" + "0" * 64})

    def test_corrupt_existing_file_is_preserved_without_network(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            path = root / "husky/train/husky_train_00000.wav"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"original invalid bytes")
            row = {"relative_path": "husky/train/husky_train_00000.wav", "lfs": {"size": 100, "oid": "sha256:" + "0" * 64}}
            with self.assertRaisesRegex(ValueError, "preserved"):
                fetch_one(root, row, proxy=None)
            self.assertEqual(path.read_bytes(), b"original invalid bytes")

    def test_every_duplicate_member_is_excluded_including_conflicting_labels(self):
        def row(name, split, arousal, pcm="same"):
            return {"audio_id": name, "github_audio_id": name, "breed": "husky", "split": split,
                    "github_official_split": split, "arousal": arousal, "valence": "Neutral",
                    "decoded_pcm_identity": pcm, "file_sha256": name + "_container", "pcm_sha256": pcm}
        source = [row("a", "train", "Low"), row("b", "validation", "High"), row("c", "test", "Low", "unique")]
        groups, excluded = duplicate_exclusions(source)
        self.assertEqual(excluded, {"a", "b"})
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0]["cross_hf_splits"])
        self.assertEqual(groups[0]["conflicting_label_dimensions"], ["arousal"])
        self.assertEqual(source[1]["arousal"], "High")


if __name__ == "__main__":
    unittest.main()

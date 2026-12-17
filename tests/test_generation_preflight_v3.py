"""Exercise reviewed data hand-off using synthetic audio, without model loading."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from preflight_generation_v3 import validate, sha256


class ReviewedPilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "reviewed_audio").mkdir()
        (self.root / "audio").mkdir()
        self.rows, sources = [], []
        for index in range(26):
            split = "train" if index < 20 else "validation"
            label = "cat" if index % 2 == 0 else "dog"
            audio_id = f"synthetic-{index}"
            audio = (np.sin(np.arange(13230) * (.05 + index * .0003)) * .1).astype("float32")
            source_path = self.root / "audio" / f"{index}.wav"
            sf.write(source_path, audio, 44100, subtype="FLOAT")
            source = {"audio_id": audio_id, "source_id": str(index), "path": str(source_path), "sha256": sha256(source_path),
                      "source_pcm_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
                      "author": f"synthetic-author-{index}", "source_group": f"synthetic-author-{index}",
                      "candidate_author_group": f"synthetic-author-{index}",
                      "label": label, "split": split, "license": "CC0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                      "automatic_technical_checks_passed": True, "duration_seconds": .3}
            sources.append(source)
            review = {"audio_id": audio_id, "source_sha256": source["sha256"], "decision": "accept",
                      "target_confirmed": True, "observed_animal": label, "call_type": "test fixture",
                      "naturalness": 4, "speech_contamination": 0, "music_contamination": 0,
                      "caption": "Synthetic fixture for testing validation.", "reviewer": "unit-test",
                      "reviewed_at": "2026-12-07", "start_seconds": 0, "end_seconds": .3}
            path = self.root / "reviewed_audio" / f"{index}.wav"
            sf.write(path, np.repeat(audio[:, None], 2, axis=1), 44100, subtype="FLOAT")
            row = dict(source, path=str(path), sha256=sha256(path), source_sha256=source["sha256"],
                       review_status="accepted", manually_verified=True, human_review=review,
                       crop_start_seconds=0, crop_end_seconds=.3, prompt=review["caption"],
                       prompt_source="human_listening_review")
            self.rows.append(row)
        self.manifest = self.root / "reviewed_balanced.jsonl"
        (self.root / "available_candidates.jsonl").write_text("\n".join(map(json.dumps, sources)), encoding="utf-8")
        self.write_rows(self.rows)

    def tearDown(self):
        self.temp.cleanup()

    def write_rows(self, rows):
        self.manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def test_ready_balanced_reviewed_dataset(self):
        result = validate(self.manifest)
        self.assertEqual(result["status"], "ready_for_gpu_pilot")
        self.assertEqual(result["counts"]["train"], {"cat": 10, "dog": 10})
        self.assertIs(result["gpu_training_started"], False)

    def test_missing_reviewed_manifest_is_pending(self):
        result = validate(self.root / "pending.jsonl")
        self.assertEqual(result["status"], "awaiting_human_review")

    def test_source_audio_mutation_is_rejected(self):
        path = self.root / "audio/0.wav"
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            validate(self.manifest)

    def test_wrong_crop_with_updated_file_hash_is_rejected(self):
        rows = deepcopy(self.rows)
        path = Path(rows[0]["path"])
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        sf.write(path, audio * .8, rate, subtype="FLOAT")
        rows[0]["sha256"] = sha256(path)
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "waveform"):
            validate(self.manifest)

    def test_silent_crop_is_rejected_even_with_consistent_hashes(self):
        rows = deepcopy(self.rows)
        source_file = self.root / "available_candidates.jsonl"
        sources = [json.loads(line) for line in source_file.read_text(encoding="utf-8").splitlines()]
        sf.write(sources[0]["path"], np.zeros(13230, dtype="float32"), 44100, subtype="FLOAT")
        sources[0]["sha256"] = sha256(sources[0]["path"])
        sf.write(rows[0]["path"], np.zeros((13230, 2), dtype="float32"), 44100, subtype="FLOAT")
        rows[0]["sha256"] = sha256(rows[0]["path"])
        rows[0]["source_sha256"] = sources[0]["sha256"]
        rows[0]["human_review"]["source_sha256"] = sources[0]["sha256"]
        source_file.write_text("\n".join(map(json.dumps, sources)), encoding="utf-8")
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "technical checks"):
            validate(self.manifest)

    def test_forged_accepted_flag_without_review_is_rejected(self):
        rows = deepcopy(self.rows)
        rows[0]["human_review"]["decision"] = "pending"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "decision"):
            validate(self.manifest)

    def test_original_partition_cannot_be_changed(self):
        rows = deepcopy(self.rows)
        rows[0]["split"] = "validation"
        self.write_rows(rows)
        with self.assertRaises(ValueError):
            validate(self.manifest)


if __name__ == "__main__":
    unittest.main()

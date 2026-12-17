"""Independent audit contracts; synthetic fixtures never establish real accuracy."""
import contextlib
import hashlib
import io
import json
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
from audit_dataset import audit_records, main, read_assignment, read_manifest


def recording(identifier, **kwargs):
    row = {"id": identifier, "species": "Parus major", "types": ["song"],
           "recorder": "recorder " + identifier, "source": "synthetic test fixture",
           "license": "synthetic fixture no actual audio", "types_complete": False,
           "sha256": hashlib.sha256(identifier.encode()).hexdigest()}
    row.update(kwargs)
    return row


def error_codes(report):
    return {item["code"] for item in report["errors"]}


class DatasetAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary_parent = PROJECT_ROOT / "reports/independent_review/test_temp"
        cls.temporary_parent.mkdir(parents=True, exist_ok=True)

    def test_clean_complete_split(self):
        records = [recording("a"), recording("b"), recording("c")]
        report = audit_records(records, {"a": "train", "b": "validation", "c": "test"})
        self.assertTrue(report["passed"])
        self.assertEqual(report["split_check"], "complete")
        self.assertEqual(report["independent_groups"], 3)
        self.assertFalse(report["leakage_components"])

    def test_transitive_recorder_and_pcm_leakage(self):
        checksum = "b" * 64
        records = [recording("a", recorder="Shared"),
                   recording("b", recorder="Shared", pcm_sha256=checksum),
                   recording("c", pcm_hash=checksum)]
        report = audit_records(records, {"a": "train", "b": "train", "c": "test"})
        self.assertIn("cross_split_identity_leakage", error_codes(report))
        self.assertEqual(report["independent_groups"], 1)
        self.assertEqual(set(report["leakage_components"][0]["ids"]), {"a", "b", "c"})

    def test_crop_connects_to_original_id_and_other_parent_crops(self):
        records = [recording("XC1"), recording("crop1", parent_id="XC1"),
                   recording("crop2", source_recording_id="XC1")]
        report = audit_records(records, {"XC1": "train", "crop1": "validation", "crop2": "test"})
        self.assertEqual(report["independent_groups"], 1)
        self.assertFalse(report["passed"])

    def test_parent_hash_connects_distinct_named_sources(self):
        records = [recording("a", parent_id="XC1", parent_sha256="a" * 64),
                   recording("b", parent_id="XC2", parent_sha256="a" * 64)]
        report = audit_records(records, {"a": "train", "b": "test"})
        self.assertIn("cross_split_identity_leakage", error_codes(report))
        self.assertFalse(report["duplicate_audio_groups"], "Different crop hashes must not be called identical audio")

    def test_unicode_case_whitespace_recorder_normalization(self):
        records = [recording("a", recorder=" ＡLICE  Lee "), recording("b", recorder="alice lee")]
        report = audit_records(records, {"a": "train", "b": "test"})
        self.assertEqual(report["independent_groups"], 1)
        self.assertFalse(report["passed"])

    def test_missing_public_metadata_warns_without_false_identity(self):
        records = [recording("a", recorder="unknown", license="", source="", sha256=""),
                   recording("b", recorder="anonymous", license="", source="", sha256="")]
        report = audit_records(records)
        self.assertTrue(report["passed"])
        self.assertEqual(report["independent_groups"], 2)
        self.assertEqual(report["split_check"], "not_fully_available")
        warnings = {item["code"] for item in report["warnings"]}
        self.assertIn("missing_license_metadata", warnings)
        self.assertIn("missing_source_provenance", warnings)

    def test_duplicate_id_and_exact_audio_label_disagreement(self):
        records = [recording("a", types=["song"]), recording("a", types=["call"])]
        report = audit_records(records)
        self.assertIn("duplicate_id", error_codes(report))
        self.assertIn("exact_audio_label_disagreement", error_codes(report))
        self.assertFalse(report["duplicate_audio_groups"][0]["labels_agree"])

    def test_malformed_and_conflicting_types_are_never_silently_accepted(self):
        records = [recording("a", types="song"), recording("b", types=["unrecognized"]),
                   recording("c", negative_types=["song"]), recording("d", types_complete="false")]
        report = audit_records(records)
        self.assertEqual(error_codes(report), {"types_not_string_list", "unknown_canonical_type",
                                               "positive_negative_type_conflict", "types_complete_not_boolean"})

    def test_mixed_unmapped_and_missing_types_keep_mask_information(self):
        records = [recording("a", types=["song", "call"]), recording("b", types=[]),
                   recording("c", types=["song"], unmapped_types=["unknown behavior"]), recording("d")]
        report = audit_records(records)
        self.assertTrue(report["passed"])
        self.assertEqual(report["support"]["all"]["single_type_eligible_rows"], 1)
        self.assertEqual(report["support"]["all"]["types_explicit_positives"]["song"]["rows"], 3)

    def test_parent_crop_coordinates_are_not_compared_to_crop_duration(self):
        row = recording("crop", parent_id="XC1", start_seconds=5, end_seconds=6,
                        duration_seconds=1, parent_duration_seconds=10)
        self.assertTrue(audit_records([row])["passed"])
        row["end_seconds"] = 12
        codes = error_codes(audit_records([row]))
        self.assertIn("crop_exceeds_source_duration", codes)
        self.assertIn("crop_duration_mismatch", codes)

    def test_nonfinite_reverse_and_incomplete_crops_fail(self):
        records = [recording("a", start_seconds=float("nan"), end_seconds=2),
                   recording("b", crop_start_seconds=3, crop_end_seconds=2),
                   recording("c", start_time=0)]
        report = audit_records(records)
        self.assertEqual(sum(item["code"] == "invalid_crop_bounds" for item in report["errors"]), 3)
        json.dumps(report, allow_nan=False)

    def test_split_coverage_and_embedded_conflict(self):
        records = [recording("a", split="test"), recording("b")]
        report = audit_records(records, {"a": "train", "extra": "test"})
        self.assertEqual(error_codes(report), {"embedded_split_conflict", "missing_split_assignment",
                                               "split_ids_absent_from_manifest"})
        self.assertIn("invalid_split", error_codes(audit_records([recording("a", split=["train"])])))

    def test_support_counts_groups_and_parents_without_counting_missing_negatives(self):
        rows = [recording("a", parent_id="XC1", recorder="one"),
                recording("b", parent_id="XC1", recorder="one"),
                recording("c", parent_id="XC2", recorder="two")]
        report = audit_records(rows, min_type_count=3, min_type_groups=2)
        support = report["support"]["all"]["types_explicit_positives"]
        self.assertEqual(set(support), {"song"})
        self.assertEqual(support["song"]["rows"], 3)
        self.assertEqual(support["song"]["parent_recordings"], 2)
        self.assertEqual(support["song"]["independent_groups"], 2)
        self.assertTrue(support["song"]["meets_support_threshold"])

    def test_actual_file_hash_and_path_containment(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_parent) as directory:
            root = Path(directory)
            audio = root / "audio.flac"
            audio.write_bytes(b"fixture data, no decoding requested")
            row = recording("a", audio_path="audio.flac", sha256=hashlib.sha256(audio.read_bytes()).hexdigest())
            good = audit_records([row], project_root=root, verify_files=True)
            self.assertTrue(good["passed"])
            self.assertEqual(good["file_checks"]["checked_unique_files"], 1)
            audio.write_bytes(b"changed")
            self.assertIn("audio_sha256_mismatch", error_codes(audit_records([row], project_root=root, verify_files=True)))
            row["audio_path"] = "../outside.flac"
            self.assertIn("audio_path_outside_project", error_codes(audit_records([row], project_root=root, verify_files=True)))

    def test_cli_jsonl_split_payload_and_saved_provenance(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_parent) as directory:
            root = Path(directory)
            manifest, split, output = (root / name for name in ("manifest.jsonl", "split.json", "audit.json"))
            records = [recording("a", source_group="shared"), recording("b", source_group="shared")]
            manifest.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
            split.write_text(json.dumps({"assignment": {"a": "train", "b": "test"}}), encoding="utf-8")
            self.assertEqual(read_manifest(manifest), records)
            self.assertEqual(read_assignment(split), {"a": "train", "b": "test"})
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([str(manifest), "--split", str(split), "--output", str(output)])
            self.assertEqual(code, 1)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["inputs"]["manifest_sha256"]), 64)
            self.assertEqual(report["status"], "failed")

    def test_feature_audit_rejects_hash_race_and_mixed_extractors(self):
        records = [recording("a", pcm_sha256="a" * 64), recording("b", pcm_sha256="b" * 64)]
        features = [{"id": row["id"], "audio_sha256": row["sha256"],
                     "pcm_sha256": row["pcm_sha256"], "extractor_signature": "frozen-v1"} for row in records]
        report = audit_records(records, feature_audit=features)
        self.assertTrue(report["passed"])
        self.assertEqual(report["feature_checks"]["rows_checked"], 2)
        features[0]["audio_sha256"] = "f" * 64
        features[1]["extractor_signature"] = "changed-v2"
        report = audit_records(records, feature_audit=features)
        self.assertIn("feature_identity_hash_mismatch", error_codes(report))
        self.assertIn("inconsistent_feature_extractor_signature", error_codes(report))

    def test_feature_audit_requires_exact_coverage(self):
        records = [recording("a", pcm_sha256="a" * 64), recording("b", pcm_sha256="b" * 64)]
        features = [{"id": "a", "audio_sha256": records[0]["sha256"], "pcm_sha256": "a" * 64,
                     "extractor_signature": "frozen-v1"}]
        self.assertIn("feature_audit_id_coverage_mismatch", error_codes(audit_records(records, feature_audit=features)))

    @unittest.skipUnless(importlib.util.find_spec("soundfile") and importlib.util.find_spec("numpy"), "optional PCM decoder dependencies absent")
    def test_independent_pcm_formats_duration_and_parent_skip_scope(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_parent) as directory:
            root = Path(directory)
            samples = [1000 if i % 2 else -1000 for i in range(3200)]
            audio = root / "crop.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(struct.pack("<" + "h" * len(samples), *samples))
            floats = struct.pack("<" + "f" * len(samples), *[v / 32768 for v in samples])
            full_hash = hashlib.sha256(b"16000:1:float32le" + floats).hexdigest()
            mono_hash = hashlib.sha256(b"16000\0" + floats).hexdigest()
            row = recording("a", audio_path="crop.wav", sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                            pcm_sha256=full_hash, duration_seconds=.2, sample_rate=16000,
                            parent_audio_path="not-local.wav", parent_id="XC1")
            report = audit_records([row], project_root=root, verify_files=True, verify_pcm=True, verify_parent_files=False)
            self.assertTrue(report["passed"])
            self.assertEqual(report["file_checks"]["verified_declared_pcm_hashes"], 1)
            self.assertFalse(report["file_checks"]["parent_audio_files_requested"])
            self.assertEqual(report["file_checks"]["pcm_hash_matched_policies"], {"native_channels_float32le": 1})
            row["pcm_sha256"] = mono_hash
            report = audit_records([row], project_root=root, verify_files=True, verify_pcm=True, verify_parent_files=False)
            self.assertEqual(report["file_checks"]["pcm_hash_matched_policies"], {"native_mono_float32le": 1})
            row["pcm_sha256"], row["duration_seconds"] = "c" * 64, .3
            report = audit_records([row], project_root=root, verify_files=True, verify_pcm=True, verify_parent_files=False)
            self.assertIn("decoded_pcm_sha256_mismatch", error_codes(report))
            self.assertIn("decoded_duration_mismatch", error_codes(report))


if __name__ == "__main__":
    unittest.main()

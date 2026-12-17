from __future__ import annotations
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from birdcall.data import (XCClient, audit_records, collection_query, download_record,
                          license_allowed, load_records, normalize_xc_record,
                          recorder_group, select_records, sha256_file, write_jsonl)
from birdcall.labels import core_type_label, masked_type_targets, normalize_types, single_type_label
from prepare_ceb import annotation_type, conflict_fraction, intervals, license_url
from evaluate_ceb_external import execution_feature_config, source_overlap

TEST_TMP = Path(__file__).resolve().parents[1] / ".test_tmp"
TEST_TMP.mkdir(exist_ok=True)


def example(index=1, recorder="Alice", types="song"):
    return normalize_xc_record({"id": str(index), "gen": "Parus", "sp": "major", "grp": "birds",
                                "status": "identified", "type": types, "rec": recorder,
                                "file": f"https://xeno-canto.org/{index}/download", "file-name": "sample.mp3",
                                "lic": "https://creativecommons.org/licenses/by-nc-sa/4.0/", "q": "A", "length": "0:20"})


class DataTests(unittest.TestCase):
    def test_labels_do_not_guess_context_or_flight_fight(self):
        known, unknown = normalize_types("flight call, fight, possible alarm, song?")
        self.assertEqual(known, ["flight call", "fight"])
        self.assertEqual(unknown, ["possible alarm", "song?"])
        self.assertIsNone(single_type_label(known))

    def test_only_explicit_specialized_types_are_scored(self):
        targets, mask = masked_type_targets({"types": ["call"]}, ["call", "alarm call", "fight"])
        self.assertEqual(targets, [1, 0, 0])
        self.assertEqual(mask, [1, 0, 0])
        with self.assertRaises(ValueError):
            masked_type_targets({"types": ["song"], "negative_types": ["song"]}, ["song"])

    def test_mixed_broad_annotations_not_forced_to_one_class(self):
        self.assertIsNone(core_type_label(["song", "call"]))
        self.assertIsNone(core_type_label(["alarm call"]))
        self.assertEqual(single_type_label(["alarm call"]), "alarm call")

    def test_license_requires_known_non_nd_creative_commons(self):
        self.assertTrue(license_allowed("https://creativecommons.org/licenses/by-nc-sa/4.0/"))
        self.assertFalse(license_allowed("https://creativecommons.org/licenses/by-nc-sa/4.0/", False))
        self.assertFalse(license_allowed("https://creativecommons.org/licenses/by-nd/4.0/"))
        self.assertFalse(license_allowed("https://evil.invalid/licenses/by/4.0/"))
        self.assertFalse(license_allowed(""))

    def test_recording_preserves_complete_provenance(self):
        record = example(types="call, flight call")
        self.assertEqual(record["raw_type"], "call, flight call")
        self.assertEqual(record["types"], ["call", "flight call"])
        self.assertEqual(record["source_metadata"]["rec"], "Alice")
        self.assertFalse(record["types_complete"])

    def test_recorder_normalization_is_independent_of_recording(self):
        self.assertEqual(recorder_group(" Alice  Smith ", "1"), recorder_group("alice smith", "2"))
        self.assertEqual(recorder_group("", "1"), recorder_group("", "2"))

    def test_selection_limits_uploader_and_keeps_special_types(self):
        records = [example(i, "Alice", "alarm call") for i in range(1, 10)]
        records += [example(10, "Bob", "alarm call"), example(11, "Carol", "call, song")]
        result, report = select_records(records, per_cell=8, max_per_recorder_cell=2)
        self.assertEqual(len(result), 3)
        self.assertEqual({r["single_type_label"] for r in result}, {"alarm call"})
        self.assertEqual(report["rejected"]["mixed_or_unspecified_type"], 1)

    def test_jsonl_and_official_json_import(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            path = Path(tmp) / "records.jsonl"
            write_jsonl(path, [example()])
            self.assertEqual(load_records(path)[0]["id"], "XC1")
            path.write_text(json.dumps({"recordings": [example()["source_metadata"]]}), encoding="utf-8")
            self.assertEqual(load_records(path)[0]["species"], "Parus major")

    def test_api_error_does_not_leak_key_or_request_url(self):
        secret = "private-secret-value"
        failure = HTTPError("https://xeno-canto.org/api?key=" + secret, 401, "blocked", {}, None)
        with patch("birdcall.data.urlopen", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                XCClient(key=secret).search('sp:"Parus major"')
        self.assertNotIn(secret, str(caught.exception))
        self.assertNotIn("https://", str(caught.exception))

    def test_query_requires_binomial_and_separates_fight(self):
        self.assertIn('othertype:"fight"', collection_query("Parus major", "fight"))
        self.assertIn('type:"flight call"', collection_query("Parus major", "flight call"))
        with self.assertRaises(ValueError):
            collection_query('Parus major" q:E', "song")

    def test_audio_download_is_bounded_and_html_rejected(self):
        class Response(io.BytesIO):
            headers = {"Content-Type": "audio/mpeg"}
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp, patch("birdcall.data.pcm_sha256", return_value=None):
            root = Path(tmp)
            with self.assertRaises(ValueError):
                download_record(example(), root, max_bytes=4, opener=lambda *a, **k: Response(b"123456"))
            self.assertFalse(list(root.rglob("*.part")))
            result = download_record(example(), root, opener=lambda *a, **k: Response(b"example-audio"))
            self.assertEqual(result["sha256"], sha256_file(root / result["audio_path"]))
            self.assertTrue(audit_records([result], root)["passed"])
            Response.headers = {"Content-Type": "text/html"}
            with self.assertRaises(ValueError):
                download_record(example(2), root, opener=lambda *a, **k: Response(b"<html>blocked"))

    def test_audit_rejects_path_escape_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            row = example()
            row["audio_path"] = "../outside.mp3"
            report = audit_records([row, row], Path(tmp))
            self.assertFalse(report["passed"])
            self.assertIn("duplicate_id", {x.get("error") for x in report["errors"]})

    def test_ceb_missing_or_zero_area_annotations_not_guessed(self):
        self.assertIsNone(annotation_type({"ebird#voc_type": "comcha#something"}))
        self.assertEqual(annotation_type({"ebird#voc_type": "comcha#contact call"}), "contact call")
        self.assertIsNone(intervals({"start_time": "3", "end_time": "3", "label_status": "zero_area_box"}))
        self.assertEqual(license_url("CC-BY-NC-SA 4.0"), "https://creativecommons.org/licenses/by-nc-sa/4.0/")

    def test_overlap_counts_union_not_duplicate_annotation_sum(self):
        target = {"scientific_name": "Parus major", "ebird#voc_type": "gretit1#song", "start_time": "0", "end_time": "4"}
        other = {"scientific_name": "Fringilla coelebs", "ebird#voc_type": "comcha#song", "start_time": "1", "end_time": "3"}
        self.assertEqual(conflict_fraction(0, 4, target, [target, other, other]), 0.5)

    def test_external_audit_finds_whole_recording_duplicate(self):
        report = source_overlap([{"sha256": "whole-file"}], [{"parent_id": "CEBtest:1", "parent_sha256": "whole-file"}])
        self.assertFalse(report["passed_exact_identity_check"])
        self.assertIn("unknown", report["recordist_independence"])

    def test_external_encoder_paths_allow_explicit_relocation(self):
        config = {"kind": "birdnet", "birdnet_checkpoint": "missing-local-model.tflite",
                  "beats_checkpoint": "missing-beats.pt", "beats_source": "missing-beats-source"}
        defaults = dict(config)
        actual = execution_feature_config(config, defaults, {"birdnet_checkpoint": "/remote/model.tflite"})
        self.assertEqual(actual["birdnet_checkpoint"], "/remote/model.tflite")
        self.assertEqual(config["birdnet_checkpoint"], "missing-local-model.tflite")


if __name__ == "__main__":
    unittest.main()

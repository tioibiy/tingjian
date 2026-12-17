from pathlib import Path
import io
import json
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
import soundfile as sf

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))
from conditions import all_conditions, cat_emotion_conditions, make_job, caption, condition_id
from server import Studio, make_server, check_audio, save_json
from train_model import read_manifest


def audio(seconds=1, silent=False, nonfinite=False):
    values = .2 * np.sin(np.arange(round(16000 * seconds)) * .04)
    if silent:
        values[:] = 0
    if nonfinite:
        values[0] = np.nan
    output = io.BytesIO()
    sf.write(output, values, 16000, format="WAV", subtype="FLOAT")
    return output.getvalue()


class Contracts(unittest.TestCase):
    def test_21_source_faithful_conditions(self):
        conditions = all_conditions()
        self.assertEqual(len(conditions), 21)
        self.assertEqual(len({make_job(c, 101)["job_id"] for c in conditions}), 21)
        self.assertNotIn("happy", caption({"animal": "cat", "context": "F"}))

    def test_reject_fabricated_emotion_or_paths(self):
        for value in ({"animal": "cat", "context": "happy"}, {"animal": "bird", "context": "song"},
                      {"animal": "dog", "breed": "poodle", "arousal": "High", "valence": "Positive"},
                      {"animal": "cat", "context": "B", "model": "unsafe"}):
            with self.assertRaises(ValueError):
                make_job(value, 101)

    def test_invalid_seeds_and_durations(self):
        condition = {"animal": "cat", "context": "B"}
        for seed in (-1, True, 2**32, 1.2):
            with self.assertRaises(ValueError):
                make_job(condition, seed)
        for duration in (0, 6, float("nan"), True):
            with self.assertRaises(ValueError):
                make_job(condition, 101, duration)

    def test_audio_validation(self):
        result = check_audio(audio())
        self.assertEqual(result["sample_rate"], 16000)
        self.assertEqual(result["duration_seconds"], 1)
        self.assertEqual(result["format"], "WAV")
        for raw in (b"", b"not audio", audio(silent=True), audio(nonfinite=True), audio(31)):
            with self.assertRaises((ValueError, sf.LibsndfileError)):
                check_audio(raw)

    def test_frozen_real_split_and_panel(self):
        parts = read_manifest(STUDIO / "data/condition_v1/manifest.jsonl")
        self.assertEqual(len(parts["train"]), 1145)
        self.assertEqual(len(parts["validation"]), 42)
        self.assertEqual(len(parts["test"]), 379)
        identifiers = [{r["audio_id"] for r in rows} for rows in parts.values()]
        self.assertFalse(identifiers[0] & identifiers[1] or identifiers[0] & identifiers[2] or identifiers[1] & identifiers[2])

    def test_cat_labels_have_separate_contract_and_split(self):
        conditions = cat_emotion_conditions()
        self.assertEqual(len(conditions), 10)
        self.assertFalse({condition_id(c) for c in conditions} & {condition_id(c) for c in all_conditions()})
        self.assertIn("labelled happy in the source dataset", caption({"animal": "cat", "emotion": "Happy"}))
        with self.assertRaises(ValueError):
            make_job({"animal": "cat", "emotion": "Happy", "context": "F"}, 101)
        parts = read_manifest(STUDIO / "data/cat_emotion_pilot_v1/manifest.jsonl")
        self.assertEqual({k: len(v) for k, v in parts.items()}, {"train": 40, "validation": 10, "test": 0})
        self.assertTrue(all(r["condition"]["emotion"] for r in parts["train"]))

    def test_pilot_routes_to_its_own_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            studio = Studio(folder)
            try:
                ready = {"base_ready": True, "trained_ready": True, "condition_counts": {"cat_emotion_Happy": 4, "cat_B": 5}}
                with patch.object(studio, "configuration", return_value={"generation": ready, "cat_emotion_generation": ready}), patch.object(studio, "_new", side_effect=lambda kind, request, title: request):
                    rows = studio.generate({"condition": {"animal": "cat", "emotion": "Happy"}, "variant": "both"})
                    self.assertEqual([Path(r["config"]).name for r in rows], ["base.json", "cat_emotion_v1.json"])
                    self.assertEqual(rows[0]["pair_id"], rows[1]["pair_id"])
                    row = studio.generate({"condition": {"animal": "cat", "context": "B"}})[0]
                    self.assertEqual(Path(row["config"]).name, "condition_v1.json")
                unavailable = {**ready, "trained_ready": False}
                with patch.object(studio, "configuration", return_value={"generation": ready, "cat_emotion_generation": unavailable}):
                    with self.assertRaises(RuntimeError):
                        studio.generate({"condition": {"animal": "cat", "emotion": "Happy"}})
                self.assertEqual(studio.listing(), [])
            finally:
                studio.close()

    def test_quality_controls_are_validated_and_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            studio = Studio(folder)
            try:
                ready = {"base_ready": True, "trained_ready": True, "condition_counts": {"cat_B": 5}}
                with patch.object(studio, "configuration", return_value={"generation": ready}), patch.object(studio, "_new", side_effect=lambda kind, request, title: request):
                    payload = {"condition": {"animal": "cat", "context": "B"}, "variant": "both", "strength": .25, "output_mode": "safe"}
                    rows = studio.generate(payload)
                    self.assertEqual([r["strength"] for r in rows], [0, .25])
                    self.assertTrue(all(r["output_mode"] == "safe" for r in rows))
                    defaults = studio.generate({"condition": payload["condition"]})[0]
                    self.assertEqual((defaults["strength"], defaults["output_mode"]), (1, "safe"))
                    for strength in (True, "0.5", -1, .3, float("nan"), float("inf")):
                        with self.assertRaises(ValueError):
                            studio.generate({**payload, "strength": strength})
                    with self.assertRaises(ValueError):
                        studio.generate({**payload, "output_mode": "unknown"})
            finally:
                studio.close()


class HTTPContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.studio = Studio(self.temp.name, gpu_python=Path(self.temp.name) / "missing.exe")
        self.server = make_server(self.studio, 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.studio.close()
        self.temp.cleanup()

    def test_static_and_real_status(self):
        with urlopen(self.base) as response:
            self.assertIn(b"Content-Security-Policy", str(response.headers).encode())
            self.assertIn(b"animal-picker", response.read())
        with urlopen(self.base + "/api/config") as response:
            self.assertFalse(json.load(response)["generation"]["base_ready"])

    def test_cross_origin_rejected(self):
        req = Request(self.base + "/api/example", data=b'{"id":"cat"}', headers={"Origin": "https://untrusted.example"})
        with self.assertRaises(HTTPError) as failure:
            urlopen(req)
        self.assertEqual(failure.exception.code, 403)
        self.assertEqual(self.studio.listing(), [])

    def test_no_model_does_not_fake_generation(self):
        payload = {"condition": {"animal": "cat", "context": "B"}, "seed": 101, "variant": "trained"}
        with self.assertRaises(HTTPError) as failure:
            urlopen(Request(self.base + "/api/generate", data=json.dumps(payload).encode()))
        self.assertEqual(failure.exception.code, 503)
        self.assertEqual(self.studio.listing(), [])

    def test_malformed_upload_creates_no_job(self):
        with self.assertRaises(HTTPError) as failure:
            urlopen(Request(self.base + "/api/recognize?animal=bird", data=b"invalid"))
        self.assertEqual(failure.exception.code, 400)
        self.assertFalse(list(Path(self.temp.name).glob("*/job.json")))

    def test_arbitrary_paths_unavailable(self):
        with self.assertRaises(HTTPError) as failure:
            urlopen(self.base + "/../models/base.json")
        self.assertEqual(failure.exception.code, 404)

    def test_interrupted_jobs_restore_as_interrupted(self):
        identity = "a" * 32
        folder = Path(self.temp.name) / identity
        folder.mkdir()
        save_json(folder / "job.json", {"id": identity, "status": "running", "kind": "recognize", "created_at": "2026-11-02"})
        other = Studio(self.temp.name)
        try:
            self.assertEqual(other.listing()[0]["status"], "interrupted")
        finally:
            other.close()


if __name__ == "__main__":
    unittest.main()

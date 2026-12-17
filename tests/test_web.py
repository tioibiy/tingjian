"""Contract tests use clearly isolated WAV fixtures, never production demo data."""
import json
import io
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

from animal_voice.benchmark import make_benchmark
from animal_voice.common import file_hash, write_json
from animal_voice.web import AnnotationService, JobService, ServiceUnavailable, inspect_wav, make_http_server, make_web_job, validate_events


ROOT = Path(__file__).resolve().parents[1]


def make_wav(path, duration=1):
    """A 1-second PCM test fixture; not an animal or model-generated sound."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(struct.pack("<h", 100) * round(8000 * duration))


def fixture_executor(job, output, progress, cancelled):
    progress("测试执行器正在写入隔离测试文件", .5)
    make_wav(output / "fixture.wav", job["duration_seconds"])
    return {"audio_path": "fixture.wav", "metrics": {"generation_seconds": .01}, "model": {"model_id": "unit-test-fixture"}}


def wait_finished(service, identity, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = service.get_job(identity)
        if record["status"] not in {"queued", "running"}:
            return record
        time.sleep(.01)
    raise AssertionError("Test job did not finish")


def fixture_annotation(source, output, *, progress, cancel_event):
    measured = inspect_wav(source, max_duration_seconds=300)
    output.mkdir(parents=True, exist_ok=True)
    (output / "audio.wav").write_bytes(source.read_bytes())
    progress(.7, "测试分析器只返回隔离测试标签")
    return {"schema_version": "unit-test-annotation", "status": "completed", "annotation_mode": "automatic",
            **{key: measured[key] for key in ("duration_seconds", "sample_rate", "channels")},
            "audio": {"playback_path": "audio.wav", "source_sha256": file_hash(source)},
            "events": [{"id": "fixture-animal", "start_seconds": 0., "end_seconds": .8, "label": "dog", "display_name": "测试动物声", "category": "animal", "score": .6, "source": "model"},
                       {"id": "fixture-environment", "start_seconds": .3, "end_seconds": .9, "label": "wind", "display_name": "测试环境声", "category": "environment", "score": .7, "source": "model"}],
            "method": "unit_test_fixture_only", "limitations": ["隔离测试用标签，不是实际动物声音分析"]}


def wait_annotation(service, identity, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = service.get(identity)
        if record["status"] not in {"queued", "running", "uploading"}:
            return record
        time.sleep(.01)
    raise AssertionError("Annotation test job did not finish")


def edit_events(record):
    keys = {"id", "start_seconds", "end_seconds", "label", "display_name", "category"}
    return [{key: value for key, value in event.items() if key in keys} for event in record["events"]]


class WebContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="web_contract_", dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.services = []
        self.addCleanup(lambda: [service.close() for service in self.services])

    def service(self, **kwargs):
        service = JobService(self.root / ("jobs-" + str(len(self.services))), **kwargs)
        self.services.append(service)
        return service

    def test_offline_has_empty_history_and_no_mock_success(self):
        service = self.service()
        self.assertFalse(service.configuration()["executor_ready"])
        self.assertEqual(service.list_jobs(), [])
        with self.assertRaises(ServiceUnavailable):
            service.create_job({"label": "dog"})
        self.assertEqual(list(service.data_dir.iterdir()), [])

    def test_defaults_prompt_and_generic_bird_do_not_change_benchmark(self):
        task, request = make_web_job({"label": "songbird", "description": "清晨"})
        self.assertEqual(task["seed"], 17)
        self.assertEqual(task["duration_seconds"], 5)
        self.assertIn("songbirds chirping", task["prompt"])
        self.assertIn("清晨", task["prompt"])
        self.assertEqual(request["description"], "清晨")
        self.assertEqual(len(make_benchmark()), 192)

    def test_generation_duration_comes_from_service_configuration(self):
        service = self.service(executor=fixture_executor, max_duration_seconds=30)
        self.assertEqual(service.configuration()["limits"]["max_duration_seconds"], 30)
        self.assertEqual(service.configuration()["duration_presets_seconds"], [5, 30])
        self.assertEqual(self.service(max_duration_seconds=120).configuration()["duration_presets_seconds"], [5, 30, 60, 120])
        record = service.create_job({"label": "dog", "duration_seconds": 12})
        done = wait_finished(service, record["id"])
        self.assertEqual(done["status"], "completed", done)
        self.assertEqual(done["metrics"]["duration_seconds"], 12)
        with self.assertRaises(ValueError):
            service.create_job({"label": "dog", "duration_seconds": 31})

    def test_rejects_bad_inputs_and_arbitrary_paths(self):
        for payload in [None, [], {"label": "wolf"}, {"label": "dog", "seed": True}, {"label": "dog", "seed": 2**32},
                        {"label": "dog", "duration_seconds": float("nan")}, {"label": "dog", "duration_seconds": 11},
                        {"label": "dog", "description": "x" * 401}, {"label": "dog", "output_path": "elsewhere.wav"},
                        {"label": "dog", "command": "execute"}]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                make_web_job(payload)

    def test_real_file_is_required_and_record_survives_restart(self):
        service = self.service(executor=fixture_executor)
        item = service.create_job({"label": "dog", "duration_seconds": 1})
        done = wait_finished(service, item["id"])
        self.assertEqual(done["status"], "completed", done)
        self.assertEqual(done["metrics"]["duration_seconds"], 1)
        self.assertEqual(done["metrics"]["sha256"], file_hash(service.audio_path(item["id"])))
        self.assertIn("audio_url", done)
        self.assertFalse(any(key.startswith("_") for key in done))
        service.close()
        restored = JobService(service.data_dir)
        self.services.append(restored)
        self.assertEqual(restored.get_job(item["id"])["status"], "completed")
        service.audio_path(item["id"]).write_bytes(b"changed")
        with self.assertRaises(KeyError):
            restored.audio_path(item["id"])

    def test_missing_and_escaping_outputs_fail_instead_of_succeeding(self):
        outside = self.root / "outside.wav"
        make_wav(outside)
        for result in ({}, {"audio_path": "missing.wav"}, {"audio_path": str(outside)}, {"audio_path": "../../outside.wav"}):
            service = self.service(executor=lambda *_: result)
            job = service.create_job({"label": "dog", "duration_seconds": 1})
            done = wait_finished(service, job["id"])
            self.assertEqual(done["status"], "failed", done)
            self.assertIsNone(done["audio_url"])

    def test_one_worker_cancellation_and_queue_capacity(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        def slow_executor(job, output, progress, cancel):
            calls.append(job["job_id"])
            progress("加载模型，暂无百分比")
            entered.set()
            release.wait(3)
            return fixture_executor(job, output, progress, cancel)
        service = self.service(executor=slow_executor, max_pending=2)
        first = service.create_job({"label": "dog", "duration_seconds": 1})
        self.assertTrue(entered.wait(1))
        self.assertEqual(service.get_job(first["id"])["message"], "加载模型，暂无百分比")
        second = service.create_job({"label": "cat", "duration_seconds": 1})
        with self.assertRaises(ServiceUnavailable):
            service.create_job({"label": "cow", "duration_seconds": 1})
        self.assertEqual(service.get_job(second["id"])["status"], "queued")
        service.cancel_job(second["id"])
        service.cancel_job(first["id"])
        self.assertEqual(service.get_job(first["id"])["status"], "running")
        self.assertTrue(service.get_job(first["id"])["cancel_requested"])
        release.set()
        self.assertEqual(wait_finished(service, first["id"])["status"], "cancelled")
        self.assertEqual(wait_finished(service, second["id"])["status"], "cancelled")
        self.assertEqual(calls, [first["id"]])

    def test_persisted_active_job_becomes_interrupted(self):
        task, request = make_web_job({"label": "dog"})
        root = self.root / "restored"
        write_json(root / task["job_id"] / "job.json", {"id": task["job_id"], "status": "running", "created_at": "2026-01-01", "task": task, "request": request})
        service = JobService(root)
        self.services.append(service)
        self.assertEqual(service.get_job(task["job_id"])["status"], "interrupted")

    def test_history_totals_cover_more_than_200_displayed_records(self):
        history = self.root / "history"
        audio = history / "many-records" / "fixture.wav"
        make_wav(audio)
        tasks = [make_web_job({"label": "dog", "duration_seconds": 1})[0] for _ in range(205)]
        digest = file_hash(audio)
        run = {"schema_version": "animal-voice-run-v1", "status": "complete", "plan": {"jobs": tasks, "config": {"model_id": "unit-test-fixture"}},
               "completed_jobs": [{"job_id": task["job_id"], "path": audio.name, "sha256": digest} for task in tasks]}
        write_json(audio.parent / "run.json", run)
        service = self.service(history_dir=history)
        listing = service.job_listing()
        self.assertEqual(len(listing["jobs"]), 200)
        self.assertEqual(listing["summary"], {"total_jobs": 205, "displayed_jobs": 200, "limit": 200, "completed_audio": 205, "active_jobs": 0})

    def test_only_verified_run_files_are_imported(self):
        history = self.root / "history"
        audio = history / "actual-run" / "clip.wav"
        make_wav(audio)
        task, _ = make_web_job({"label": "dog", "duration_seconds": 1})
        run = {"schema_version": "animal-voice-run-v1", "status": "complete", "plan": {"jobs": [task], "config": {"model_id": "unit-test-fixture"}}, "completed_jobs": [{"job_id": task["job_id"], "path": "clip.wav", "sha256": file_hash(audio)}]}
        write_json(audio.parent / "run.json", run)
        service = self.service(history_dir=history)
        self.assertEqual(len(service.list_jobs()), 1)
        self.assertEqual(service.list_jobs()[0]["source"], "run_record")
        run["completed_jobs"][0]["sha256"] = "0" * 64
        write_json(history / "invalid-run" / "run.json", run)
        service.refresh_history(force=True)
        self.assertEqual(len(service.list_jobs()), 1)

    def test_history_filters_all_records_before_limit_and_retains_variant_settings(self):
        history = self.root / "variant-history"
        newer_audio = history / "newer" / "fixture.wav"
        make_wav(newer_audio)
        newer_tasks = [make_web_job({"label": "dog", "duration_seconds": 1})[0] for _ in range(205)]
        write_json(newer_audio.parent / "run.json", {"schema_version": "animal-voice-run-v1", "status": "complete", "started_at_utc": "2026-10-16", "plan": {"jobs": newer_tasks, "config": {"backend": "stable-audio-3", "model_id": "small-sfx-base", "experiment_name": "base", "num_inference_steps": 50, "guidance_scale": 7}}, "completed_jobs": [{"job_id": task["job_id"], "path": newer_audio.name, "sha256": file_hash(newer_audio)} for task in newer_tasks]})
        older_audio = history / "older" / "fixture.wav"
        make_wav(older_audio)
        task, _ = make_web_job({"label": "cat", "duration_seconds": 1, "seed": 17})
        write_json(older_audio.parent / "run.json", {"schema_version": "animal-voice-run-v1", "status": "complete", "started_at_utc": "2026-10-15", "plan": {"jobs": [task], "config": {"backend": "stable-audio-3", "model_id": "small-sfx-base", "experiment_name": "cfg3_steps100", "num_inference_steps": 100, "guidance_scale": 3}}, "completed_jobs": [{"job_id": task["job_id"], "path": older_audio.name, "sha256": file_hash(older_audio)}]})
        service = self.service(history_dir=history)
        all_rows = service.job_listing()
        self.assertEqual(len(all_rows["jobs"]), 200)
        self.assertTrue(all(row["task"]["label"] == "dog" for row in all_rows["jobs"]))
        selected = service.job_listing(label_filter="cat", seed_filter=17)
        self.assertEqual(selected["summary"]["total_jobs"], 206)
        self.assertEqual(selected["filter_summary"]["matching_jobs"], 1)
        model = selected["jobs"][0]["model"]
        self.assertEqual((model["experiment_name"], model["num_inference_steps"], model["guidance_scale"]), ("cfg3_steps100", 100, 3))
        group = next(group for group in all_rows["filters"]["models"] if group["experiment_name"] == "cfg3_steps100")
        self.assertEqual(len(service.job_listing(model_filter=group["id"])["jobs"]), 1)
        self.assertEqual(service.job_listing(label_filter="cat", seed_filter=29)["jobs"], [])

    def test_float_wav_and_nonfinite_rejection(self):
        path = self.root / "float.wav"
        fmt = struct.pack("<HHIIHH", 3, 1, 8000, 32000, 4, 32)
        def write_float(value):
            data = struct.pack("<f", value) * 8000
            path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data)
        write_float(.1)
        self.assertEqual(inspect_wav(path)["duration_seconds"], 1)
        write_float(float("nan"))
        with self.assertRaisesRegex(ValueError, "NaN"):
            inspect_wav(path)


class AnnotationContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="annotation_contract_", dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.fixture = self.root / "fixture.wav"
        make_wav(self.fixture)
        self.services = []
        self.addCleanup(lambda: [service.close() for service in self.services])

    def service(self, **kwargs):
        service = AnnotationService(self.root / ("annotations-" + str(len(self.services))), processor=kwargs.pop("processor", fixture_annotation), **kwargs)
        self.services.append(service)
        return service

    def upload(self, service):
        raw = self.fixture.read_bytes()
        return service.upload(io.BytesIO(raw), len(raw), "测试录音.wav")

    def test_real_audio_overlapping_events_edit_export_and_restart(self):
        service = self.service()
        row = wait_annotation(service, self.upload(service)["id"])
        self.assertEqual(row["status"], "completed", row)
        self.assertEqual(len(row["events"]), 2)
        self.assertEqual(file_hash(service.audio_path(row["id"])), file_hash(self.fixture))
        events = edit_events(row)
        events[0].update(display_name="=SUM(1,2)", label="=SUM(1,2)", start_seconds=.1)
        saved = service.save_events(row["id"], {"revision": 0, "events": events})
        self.assertEqual(saved["revision"], 1)
        self.assertEqual(saved["events"][0]["source"], "human")
        self.assertIsNone(saved["events"][0]["score"])
        self.assertEqual(saved["events"][1]["source"], "model")
        self.assertEqual(saved["analysis"]["events"][0]["score"], .6)
        self.assertIn("'=SUM(1,2)", service.export(row["id"], "csv").decode("utf-8-sig"))
        self.assertEqual(json.loads(service.export(row["id"], "json"))["revision"], 1)
        with self.assertRaisesRegex(ValueError, "另一页面"):
            service.save_events(row["id"], {"revision": 0, "events": events})
        service.close()
        restored = AnnotationService(service.data_dir, processor=fixture_annotation)
        self.services.append(restored)
        self.assertEqual(restored.get(row["id"])["revision"], 1)
        restored.audio_path(row["id"]).write_bytes(b"changed")
        with self.assertRaises(KeyError):
            restored.audio_path(row["id"])

    def test_rejects_paths_limits_malformed_audio_and_incomplete_uploads(self):
        service = self.service(max_bytes=20000)
        for filename, length in [("../escape.wav", 100), ("x\\escape.wav", 100), ("x.exe", 100), ("x.wav", 20001), ("x.wav", 0)]:
            with self.subTest(filename=filename, length=length), self.assertRaises(ValueError):
                service.upload(io.BytesIO(b"x" * 100), length, filename)
        self.assertEqual(service.listing()["total_jobs"], 0)
        with self.assertRaisesRegex(ValueError, "不完整"):
            service.upload(io.BytesIO(b"short"), 100, "x.wav")
        self.assertEqual(list(service.data_dir.glob("*/input.wav")), [])
        invalid = service.upload(io.BytesIO(b"x" * 100), 100, "invalid.wav")
        failed = wait_annotation(service, invalid["id"])
        self.assertEqual(failed["status"], "failed")
        self.assertIsNone(failed["audio_url"])

    def test_manual_only_does_not_claim_automatic_labels(self):
        def manual(*args, **kwargs):
            result = fixture_annotation(*args, **kwargs)
            result.update(annotation_mode="manual_only", automatic_annotation_available=False, events=[])
            return result
        service = self.service(processor=manual)
        row = wait_annotation(service, self.upload(service)["id"])
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["events"], [])
        self.assertIn("自动标注当前不可用", row["message"])

    def test_processor_cannot_escape_output_or_bypass_duration_limit(self):
        for replacement in ("../input.wav", str(self.fixture)):
            def escaping(*args, **kwargs):
                result = fixture_annotation(*args, **kwargs)
                result["audio"]["playback_path"] = replacement
                return result
            service = self.service(processor=escaping)
            row = wait_annotation(service, self.upload(service)["id"])
            self.assertEqual(row["status"], "failed", row)
            self.assertIsNone(row["audio_url"])
        service = self.service(max_duration_seconds=.5)
        row = wait_annotation(service, self.upload(service)["id"])
        self.assertEqual(row["status"], "failed", row)
        self.assertIn("时长", row["error"])

    def test_bad_intervals_and_forged_metadata_are_rejected(self):
        good = {"id": "one", "start_seconds": 0, "end_seconds": 1, "label": "鸟鸣", "category": "animal"}
        for replacement in ({"start_seconds": -1}, {"end_seconds": 2}, {"start_seconds": float("nan")}, {"end_seconds": True}, {"end_seconds": 0}, {"category": "intent"}, {"score": 1}, {"label": "a\nb"}):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                validate_events([{**good, **replacement}], 1)
        with self.assertRaises(ValueError):
            validate_events([good, good], 1)
        self.assertEqual(len(validate_events([good, {**good, "id": "two", "start_seconds": .5}], 1)), 2)

    def test_serial_queue_cancel_and_no_cancelled_audio_publication(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        def slow(source, output, **kwargs):
            calls.append(source)
            entered.set()
            release.wait(3)
            return fixture_annotation(source, output, **kwargs)
        service = self.service(processor=slow, max_pending=2)
        first = self.upload(service)
        self.assertTrue(entered.wait(1))
        second = self.upload(service)
        with self.assertRaises(ServiceUnavailable):
            self.upload(service)
        service.cancel(first["id"]); service.cancel(second["id"])
        release.set()
        self.assertEqual(wait_annotation(service, first["id"])["status"], "cancelled")
        self.assertEqual(wait_annotation(service, second["id"])["status"], "cancelled")
        self.assertEqual(len(calls), 1)
        with self.assertRaises(KeyError):
            service.audio_path(first["id"])


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="web_http_", dir=ROOT / "tests")
        self.addCleanup(self.temporary.cleanup)
        self.service = JobService(Path(self.temporary.name) / "jobs", executor=fixture_executor)
        self.annotations = AnnotationService(Path(self.temporary.name) / "annotations", processor=fixture_annotation)
        self.server = make_http_server(self.service, port=0, web_root=ROOT / "web", annotation_service=self.annotations)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.service.close()
        self.annotations.close()
        self.thread.join(2)

    def request(self, path, data=None, headers=None):
        supplied = headers or {}
        if data is not None:
            supplied = {"Content-Type": "application/json", **supplied}
            data = json.dumps(data).encode()
        request = Request(self.base + path, data=data, headers=supplied)
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def test_page_config_and_post_flow_with_range_audio(self):
        status, headers, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("script-src 'self'", headers["Content-Security-Policy"])
        self.assertIn("动物声音实验室", body.decode())
        status, _, body = self.request("/api/config")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["executor_ready"])
        status, _, body = self.request("/api/jobs", {"label": "songbird", "duration_seconds": 1, "seed": 17})
        self.assertEqual(status, 202)
        done = wait_finished(self.service, json.loads(body)["id"])
        status, _, body = self.request("/api/jobs")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["summary"]["completed_audio"], 1)
        status, _, body = self.request("/api/jobs?label=songbird&seed=17")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["filter_summary"]["matching_jobs"], 1)
        status, _, _ = self.request("/api/jobs?seed=invalid")
        self.assertEqual(status, 400)
        status, headers, body = self.request(done["audio_url"], headers={"Range": "bytes=0-11"})
        self.assertEqual(status, 206)
        self.assertEqual(len(body), 12)
        self.assertEqual(body[:4], b"RIFF")
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        status, _, _ = self.request(done["audio_url"], headers={"Range": "bytes=999999999-"})
        self.assertEqual(status, 416)
        status, headers, _ = self.request(done["audio_url"] + "?download=1")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers["Content-Disposition"])

    def test_no_cross_origin_write_no_path_traversal_no_arbitrary_command(self):
        status, _, _ = self.request("/api/jobs", {"label": "dog"}, {"Origin": "https://untrusted.example"})
        self.assertEqual(status, 403)
        status, _, _ = self.request("/api/jobs", {"label": "dog"}, {"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        status, _, _ = self.request("/api/jobs", {"label": "dog", "command": "anything"})
        self.assertEqual(status, 400)
        status, _, _ = self.request("/../README.md")
        self.assertEqual(status, 404)
        status, _, _ = self.request("/api/config", headers={"Host": "untrusted.example"})
        self.assertEqual(status, 403)

    def test_offline_post_is_unavailable_and_nonloopback_bind_is_rejected(self):
        self.service.executor = None
        status, _, body = self.request("/api/jobs", {"label": "dog"})
        self.assertEqual(status, 503)
        self.assertIn("启动生成服务后可创建声音", json.loads(body)["error"])
        self.assertEqual(self.service.list_jobs(), [])
        self.assertEqual(list(self.service.data_dir.iterdir()), [])
        with self.assertRaises(ValueError):
            make_http_server(self.service, host="0.0.0.0", port=0)

    def test_binary_upload_edit_and_download_without_third_party(self):
        source = Path(self.temporary.name) / "fixture.wav"
        make_wav(source)
        request = Request(self.base + "/api/annotations?filename=fixture.wav", data=source.read_bytes(), headers={"Content-Type": "application/octet-stream"})
        with urlopen(request, timeout=3) as response:
            self.assertEqual(response.status, 202)
            identity = json.load(response)["id"]
        record = wait_annotation(self.annotations, identity)
        self.assertEqual(record["status"], "completed", record)
        status, _, body = self.request("/api/annotations")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["total_jobs"], 1)
        self.assertNotIn("events", json.loads(body)["jobs"][0])
        status, headers, body = self.request(record["audio_url"], headers={"Range": "bytes=0-11"})
        self.assertEqual(status, 206)
        self.assertEqual(body[:4], b"RIFF")
        status, _, body = self.request(f"/api/annotations/{identity}/events", {"revision": 0, "events": edit_events(record)})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["revision"], 1)
        for kind in ("json", "csv"):
            status, headers, body = self.request(f"/api/annotations/{identity}/export.{kind}")
            self.assertEqual(status, 200)
            self.assertIn("attachment", headers["Content-Disposition"])
        bad = Request(self.base + "/api/annotations?filename=bad.wav", data=source.read_bytes(), headers={"Content-Type": "application/octet-stream", "Origin": "https://untrusted.example"})
        with self.assertRaises(HTTPError) as error:
            urlopen(bad, timeout=3)
        self.assertEqual(error.exception.code, 403)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import contextlib
import hashlib
from http.client import IncompleteRead
import io
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import download_ceb_soundscape as downloader

NAME = "train_soundscape.csv"
PAYLOAD = bytes(range(128))


class Response(io.BytesIO):
    def __init__(self, body, start, end, total, *, headers=None):
        super().__init__(body)
        self.status = 206
        self.start = start
        self.end = end
        self.headers = {
            "Content-Range": f"bytes {start}-{end}/{total}",
            "Content-Length": str(end - start + 1),
            "ETag": '"parallel-fixture-v1"',
        }
        if headers:
            self.headers.update(headers)


class Endpoint:
    def __init__(self, payload=PAYLOAD, transform=None):
        self.payload = payload
        self.transform = transform
        self.requests = []
        self.lock = threading.Lock()

    def __call__(self, request, **kwargs):
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range") or "")
        if not match:
            raise AssertionError("Expected a bounded byte range")
        start, requested_end = map(int, match.groups())
        with self.lock:
            self.requests.append((start, requested_end))
            number = len(self.requests)
        if start >= len(self.payload):
            raise HTTPError(request.full_url, 416, "Range Not Satisfiable",
                            {"Content-Range": f"bytes */{len(self.payload)}"}, io.BytesIO())
        end = min(requested_end, len(self.payload) - 1)
        response = Response(self.payload[start:end + 1], start, end, len(self.payload))
        if self.transform:
            return self.transform(number, start, end, response)
        return response


class ParallelDownloadTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".test_tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.target = self.directory / NAME
        self.part = self.directory / (NAME + ".part")
        checksum_patch = patch.object(downloader, "FILES", {NAME: hashlib.md5(PAYLOAD).hexdigest()})
        checksum_patch.start()
        self.addCleanup(checksum_patch.stop)
        self.sleeps = []

    def run_download(self, opener, **options):
        kwargs = {"workers": 4, "chunk_bytes": 8, "opener": opener,
                  "max_retries": 3, "retry_delay": 0.001, "sleeper": self.sleeps.append}
        kwargs.update(options)
        with contextlib.redirect_stdout(io.StringIO()):
            return downloader.download(NAME, self.directory, **kwargs)

    def assert_valid_prefix(self, minimum=0):
        saved = self.part.read_bytes() if self.part.exists() else b""
        self.assertGreaterEqual(len(saved), minimum)
        self.assertEqual(saved, PAYLOAD[:len(saved)])
        self.assertFalse(self.target.exists())
        return len(saved)

    def test_four_ranges_overlap_and_out_of_order_completion_merges_exactly(self):
        barrier = threading.Barrier(4)
        later_completed = threading.Event()
        guard = threading.Lock()
        first_starts = []
        completion_order = []
        active = maximum_active = 0

        class ConcurrentResponse(Response):
            started = False
            def read(inner, amount=-1):
                nonlocal active, maximum_active
                if not inner.started:
                    inner.started = True
                    with guard:
                        active += 1
                        maximum_active = max(maximum_active, active)
                        first_group = len(first_starts) < 4
                        if first_group:
                            first_starts.append(inner.start)
                    if first_group:
                        barrier.wait(timeout=3)
                        if inner.start == min(first_starts):
                            if not later_completed.wait(timeout=3):
                                raise AssertionError("Other ranges never completed")
                return super().read(amount)

            def __exit__(inner, *args):
                nonlocal active
                if inner.started:
                    with guard:
                        active -= 1
                        completion_order.append(inner.start)
                        if inner.start != min(first_starts):
                            later_completed.set()
                return super().__exit__(*args)

        def concurrent_response(number, start, end, response):
            if start == end:
                return response
            body = response.getvalue()
            response.close()
            return ConcurrentResponse(body, start, end, len(PAYLOAD))

        endpoint = Endpoint(transform=concurrent_response)
        result = self.run_download(endpoint)
        self.assertTrue(result["verified"])
        self.assertEqual(len(set(first_starts)), 4)
        self.assertEqual(maximum_active, 4)
        self.assertNotEqual(completion_order[0], min(first_starts))
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())
        self.assertEqual(endpoint.requests[0], (0, 0))
        self.assertTrue(all(end - start + 1 <= 8 for start, end in endpoint.requests))

    def test_existing_prefix_is_probed_then_reused_without_redownload(self):
        self.part.write_bytes(PAYLOAD[:13])
        endpoint = Endpoint()
        result = self.run_download(endpoint)
        self.assertTrue(result["verified"])
        self.assertEqual(endpoint.requests[0], (13, 13))
        self.assertTrue(all(start >= 13 for start, end in endpoint.requests))
        self.assertIn((13, 20), endpoint.requests)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())

    def test_worker_short_read_resumes_from_in_memory_offset(self):
        guard = threading.Lock()
        shortened = False
        def truncate_one(number, start, end, response):
            nonlocal shortened
            with guard:
                truncate = start == 8 and end > start and not shortened
                if truncate:
                    shortened = True
            if truncate:
                response.close()
                return Response(PAYLOAD[start:start + 3], start, end, len(PAYLOAD))
            return response
        endpoint = Endpoint(transform=truncate_one)
        self.run_download(endpoint)
        self.assertTrue(shortened)
        self.assertIn((11, 15), endpoint.requests)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertGreaterEqual(len(self.sleeps), 1)

    def test_worker_incomplete_read_partial_resumes_remaining_bytes(self):
        class PartialResponse(Response):
            def read(inner, amount=-1):
                raise IncompleteRead(PAYLOAD[inner.start:inner.start + 3], 5)
        def interrupt_one(number, start, end, response):
            if start == 8 and end == 15:
                response.close()
                return PartialResponse(b"", start, end, len(PAYLOAD))
            return response
        endpoint = Endpoint(transform=interrupt_one)
        self.run_download(endpoint)
        self.assertIn((11, 15), endpoint.requests)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_worker_transient_http_status_retries_exact_range(self):
        for status in (429, 503):
            with self.subTest(status=status):
                if self.target.exists():
                    self.target.unlink()
                guard = threading.Lock()
                failures = []
                def transient_once(number, start, end, response):
                    with guard:
                        should_fail = start == 8 and end == 15 and not failures
                        if should_fail:
                            failures.append(status)
                    if should_fail:
                        response.close()
                        raise HTTPError("https://example.invalid/test", status, "Temporary",
                                        {}, io.BytesIO())
                    return response
                endpoint = Endpoint(transform=transient_once)
                self.run_download(endpoint)
                self.assertEqual(failures, [status])
                self.assertEqual(endpoint.requests.count((8, 15)), 2)
                self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_failed_worker_leaves_valid_disk_prefix_and_next_call_resumes(self):
        self.part.write_bytes(PAYLOAD[:5])
        def fail_after_short_read(number, start, end, response):
            if start == 21:
                response.close()
                return Response(PAYLOAD[21:24], start, end, len(PAYLOAD))
            if start == 24 and end == 28:
                response.close()
                raise TimeoutError("persistent failure after partial range")
            return response
        failing = Endpoint(transform=fail_after_short_read)
        with self.assertRaises(OSError):
            self.run_download(failing)
        saved = self.assert_valid_prefix(minimum=5)
        resumed = Endpoint()
        self.run_download(resumed)
        self.assertEqual(resumed.requests[0], (saved, saved))
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())

    def test_probe_protocol_error_preserves_existing_prefix(self):
        self.part.write_bytes(PAYLOAD[:5])
        endpoint = Endpoint(transform=lambda number, start, end, response:
                            Response(b"x", 0, 0, len(PAYLOAD)))
        with self.assertRaises(ValueError):
            self.run_download(endpoint)
        self.assertEqual(self.assert_valid_prefix(minimum=5), 5)
        self.assertEqual(len(endpoint.requests), 1)

    def test_worker_wrong_range_or_changed_identity_never_publishes(self):
        for headers in (
            {"Content-Range": f"bytes 9-16/{len(PAYLOAD)}"},
            {"Content-Range": f"bytes 8-15/{len(PAYLOAD) + 1}"},
            {"ETag": '"parallel-fixture-v2"'},
            {"Content-Encoding": "gzip"},
            {"Content-Length": "9"},
        ):
            with self.subTest(headers=headers):
                if self.part.exists():
                    self.part.unlink()
                def invalid_range(number, start, end, response):
                    if start == 8 and end == 15:
                        response.headers.update(headers)
                    return response
                endpoint = Endpoint(transform=invalid_range)
                with self.assertRaises(ValueError):
                    self.run_download(endpoint)
                self.assert_valid_prefix()

    def test_checksum_failure_preserves_all_downloaded_bytes(self):
        with patch.object(downloader, "FILES", {NAME: "0" * 32}):
            with self.assertRaises(ValueError):
                self.run_download(Endpoint())
        self.assertEqual(self.part.read_bytes(), PAYLOAD)
        self.assertFalse(self.target.exists())

    def test_complete_partial_416_is_verified_without_worker_requests(self):
        self.part.write_bytes(PAYLOAD)
        endpoint = Endpoint()
        result = self.run_download(endpoint)
        self.assertTrue(result["verified"])
        self.assertEqual(endpoint.requests, [(len(PAYLOAD), len(PAYLOAD))])
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())

    def test_complete_partial_416_publishes_even_when_disk_has_zero_free_bytes(self):
        self.part.write_bytes(PAYLOAD)
        endpoint = Endpoint()
        with patch.object(downloader.shutil, "disk_usage") as usage:
            usage.return_value.free = 0
            result = self.run_download(endpoint)
        self.assertTrue(result["verified"])
        self.assertEqual(endpoint.requests, [(len(PAYLOAD), len(PAYLOAD))])
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())

    def test_target_lock_prevents_second_writer_and_is_released_after_completion(self):
        first_entered = threading.Event()
        allow_first = threading.Event()
        first_errors = []
        endpoint = Endpoint()
        def blocked_probe(request, **kwargs):
            if not first_entered.is_set():
                first_entered.set()
                if not allow_first.wait(timeout=5):
                    raise AssertionError("Test did not release the first downloader")
            return endpoint(request, **kwargs)
        def first_writer():
            try:
                downloader.download(NAME, self.directory, workers=4, chunk_bytes=8,
                                    opener=blocked_probe, max_retries=3,
                                    sleeper=lambda delay: None)
            except BaseException as exc:
                first_errors.append(exc)
        with contextlib.redirect_stdout(io.StringIO()):
            thread = threading.Thread(target=first_writer, daemon=True)
            thread.start()
            try:
                self.assertTrue(first_entered.wait(timeout=3))
                second = Endpoint()
                with self.assertRaises((OSError, ValueError)):
                    self.run_download(second)
                self.assertEqual(second.requests, [])
            finally:
                allow_first.set()
                thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        if first_errors:
            raise first_errors[0]
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        reused = Endpoint()
        self.run_download(reused)
        self.assertEqual(reused.requests, [])

    def test_interrupt_during_probe_preserves_prefix_and_releases_lock(self):
        self.part.write_bytes(PAYLOAD[:5])
        def interrupt(request, **kwargs):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_download(interrupt)
        self.assertEqual(self.assert_valid_prefix(minimum=5), 5)
        self.run_download(Endpoint())
        self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_interrupt_inside_worker_preserves_prefix_and_releases_lock(self):
        self.part.write_bytes(PAYLOAD[:5])
        def interrupt_worker(number, start, end, response):
            if start == 13 and end == 20:
                response.close()
                raise KeyboardInterrupt()
            return response
        with self.assertRaises(KeyboardInterrupt):
            self.run_download(Endpoint(transform=interrupt_worker))
        self.assert_valid_prefix(minimum=5)
        self.run_download(Endpoint())
        self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_cli_default_audio_is_four_workers_metadata_is_serial(self):
        with patch.object(downloader, "download", return_value={"verified": True}) as downloaded, \
             contextlib.redirect_stdout(io.StringIO()):
            result = downloader.main(["--audio", "--output", str(self.directory / "metadata")])
        self.assertEqual(result, 0)
        metadata, audio = downloaded.call_args_list
        self.assertEqual(metadata.args[0], "train_soundscape.csv")
        self.assertEqual(metadata.kwargs["workers"], 1)
        self.assertEqual(audio.args[0], "train_soundscape.tar.gz")
        self.assertEqual(audio.kwargs["workers"], 4)
        self.assertEqual(audio.kwargs["chunk_bytes"], 16 * 1024**2)

    def test_cli_custom_workers_only_change_audio_parallelism(self):
        for workers in (1, 2, 8):
            with self.subTest(workers=workers):
                with patch.object(downloader, "download", return_value={"verified": True}) as downloaded, \
                     contextlib.redirect_stdout(io.StringIO()):
                    result = downloader.main([
                        "--audio", "--output", str(self.directory / "metadata"),
                        "--workers", str(workers), "--chunk-mib", "1",
                    ])
                self.assertEqual(result, 0)
                self.assertEqual(downloaded.call_args_list[0].kwargs["workers"], 1)
                self.assertEqual(downloaded.call_args_list[1].kwargs["workers"], workers)
                self.assertEqual(downloaded.call_args_list[1].kwargs["chunk_bytes"], 1024**2)

    def test_cli_rejects_worker_counts_outside_supported_range(self):
        for workers in ("0", "9", "-1", "1.5"):
            with self.subTest(workers=workers):
                with patch.object(downloader, "download") as downloaded, \
                     contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        downloader.main(["--audio", "--workers", workers])
                self.assertEqual(caught.exception.code, 2)
                downloaded.assert_not_called()


if __name__ == "__main__":
    unittest.main()


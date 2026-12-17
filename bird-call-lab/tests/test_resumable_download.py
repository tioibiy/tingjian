from __future__ import annotations

import contextlib
import hashlib
from http.client import HTTPResponse, IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import download_ceb_soundscape as downloader

NAME = "train_soundscape.csv"
PAYLOAD = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"


class Response(io.BytesIO):
    def __init__(self, body, start, end, total, *, status=206, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = {
            "Content-Range": f"bytes {start}-{end}/{total}",
            "Content-Length": str(end - start + 1),
            "ETag": '"fixture-v1"',
        }
        if headers:
            self.headers.update(headers)


class Endpoint:
    def __init__(self, payload=PAYLOAD, transform=None):
        self.payload = payload
        self.requests = []
        self.transform = transform

    def __call__(self, request, **kwargs):
        value = request.get_header("Range")
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", value or "")
        if not match:
            raise AssertionError(f"Expected a bounded Range request, got {value!r}")
        start, requested_end = map(int, match.groups())
        self.requests.append((start, requested_end))
        if start >= len(self.payload):
            raise HTTPError(
                request.full_url, 416, "Range Not Satisfiable",
                {"Content-Range": f"bytes */{len(self.payload)}"}, io.BytesIO(),
            )
        end = min(requested_end, len(self.payload) - 1)
        response = Response(self.payload[start:end + 1], start, end, len(self.payload))
        if self.transform:
            return self.transform(len(self.requests), response)
        return response


class ResumableDownloadTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".test_tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.target = self.directory / NAME
        self.part = self.directory / (NAME + ".part")
        self.checksums = patch.object(
            downloader, "FILES", {NAME: hashlib.md5(PAYLOAD).hexdigest()}
        )
        self.checksums.start()
        self.addCleanup(self.checksums.stop)
        self.sleeps = []

    def run_download(self, opener, **options):
        kwargs = {
            "opener": opener, "chunk_bytes": 8, "max_retries": 3,
            "sleeper": self.sleeps.append, "retry_delay": 0.001,
        }
        kwargs.update(options)
        with contextlib.redirect_stdout(io.StringIO()):
            return downloader.download(NAME, self.directory, **kwargs)

    def test_existing_prefix_and_bounded_requests_reproduce_exact_file(self):
        self.part.write_bytes(PAYLOAD[:5])
        endpoint = Endpoint()
        result = self.run_download(endpoint)
        self.assertTrue(result["verified"])
        self.assertEqual(endpoint.requests[0], (5, 12))
        self.assertTrue(all(end - start + 1 <= 8 for start, end in endpoint.requests))
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())
        self.assertEqual(self.sleeps, [])

    def test_truncated_eof_resumes_actual_saved_length(self):
        def truncate_first(number, response):
            if number == 1:
                response.close()
                return Response(PAYLOAD[:3], 0, 7, len(PAYLOAD))
            return response
        endpoint = Endpoint(transform=truncate_first)
        self.run_download(endpoint)
        self.assertEqual(endpoint.requests[:2], [(0, 7), (3, 10)])
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertEqual(len(self.sleeps), 1)

    def test_incomplete_read_partial_is_retained_before_retry(self):
        class IncompleteResponse(Response):
            def read(self, amount=-1):
                raise IncompleteRead(PAYLOAD[:3], 5)
        endpoint = Endpoint(
            transform=lambda number, response:
            IncompleteResponse(b"", 0, 7, len(PAYLOAD)) if number == 1 else response
        )
        self.run_download(endpoint)
        self.assertEqual(endpoint.requests[:2], [(0, 7), (3, 10)])
        self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_oversized_incomplete_read_body_stops_before_append(self):
        class OversizedResponse(Response):
            def read(self, amount=-1):
                raise IncompleteRead(b"too many bytes", 1)
        endpoint = Endpoint(
            transform=lambda number, response:
            OversizedResponse(b"", 0, 7, len(PAYLOAD))
        )
        with self.assertRaises(ValueError):
            self.run_download(endpoint)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.part.read_bytes() if self.part.exists() else b"", b"")
        self.assertEqual(len(endpoint.requests), 1)

    def test_incomplete_read_partial_completing_file_reaches_md5_publication(self):
        prefix_size = len(PAYLOAD) - 7
        self.part.write_bytes(PAYLOAD[:prefix_size])
        class LastResponse(Response):
            def read(self, amount=-1):
                raise IncompleteRead(PAYLOAD[prefix_size:], 0)
        endpoint = Endpoint(transform=lambda number, response:
                            LastResponse(b"", prefix_size, len(PAYLOAD) - 1, len(PAYLOAD)))
        result = self.run_download(endpoint)
        self.assertTrue(result["verified"])
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())
        self.assertEqual(len(endpoint.requests), 1)

    def test_invalid_response_headers_preserve_existing_prefix(self):
        variants = [
            {"Content-Range": f"bytes 0-7/{len(PAYLOAD)}"},
            {"Content-Range": f"bytes 5-13/{len(PAYLOAD)}"},
            {"Content-Range": "bytes 5-12/*"},
            {"Content-Length": "9"},
            {"Content-Encoding": "gzip"},
        ]
        for headers in variants:
            with self.subTest(headers=headers):
                self.part.write_bytes(PAYLOAD[:5])
                endpoint = Endpoint(transform=lambda number, response, h=headers:
                                    Response(PAYLOAD[5:13], 5, 12, len(PAYLOAD), headers=h))
                with self.assertRaises(ValueError):
                    self.run_download(endpoint)
                self.assertEqual(self.part.read_bytes(), PAYLOAD[:5])
                self.assertFalse(self.target.exists())
                self.assertEqual(len(endpoint.requests), 1)

    def test_resumed_http_200_preserves_prefix(self):
        self.part.write_bytes(PAYLOAD[:5])
        endpoint = Endpoint(transform=lambda number, response:
                            Response(PAYLOAD, 0, len(PAYLOAD) - 1, len(PAYLOAD), status=200))
        with self.assertRaises(ValueError):
            self.run_download(endpoint)
        self.assertEqual(self.part.read_bytes(), PAYLOAD[:5])
        self.assertEqual(self.sleeps, [])

    def test_changed_total_or_etag_stops_before_second_append(self):
        for changes in (
            {"Content-Range": f"bytes 8-15/{len(PAYLOAD) + 1}"},
            {"ETag": '"fixture-v2"'},
        ):
            with self.subTest(changes=changes):
                if self.part.exists():
                    self.part.unlink()
                def change_second(number, response):
                    if number == 2:
                        response.headers.update(changes)
                    return response
                endpoint = Endpoint(transform=change_second)
                with self.assertRaises(ValueError):
                    self.run_download(endpoint)
                self.assertEqual(self.part.read_bytes(), PAYLOAD[:8])
                self.assertFalse(self.target.exists())
                self.assertEqual(len(endpoint.requests), 2)

    def test_repeated_timeouts_and_url_errors_have_bounded_retries(self):
        for error in (TimeoutError("timed out"), URLError("connection reset")):
            with self.subTest(error=type(error).__name__):
                self.part.write_bytes(PAYLOAD[:5])
                calls = []
                def unavailable(request, **kwargs):
                    calls.append(request.get_header("Range"))
                    raise error
                with self.assertRaises(OSError):
                    self.run_download(unavailable)
                self.assertEqual(calls, ["bytes=5-12"] * 3)
                self.assertEqual(self.part.read_bytes(), PAYLOAD[:5])
                self.assertFalse(self.target.exists())

    def test_saved_progress_resets_consecutive_failure_limit(self):
        calls = []
        endpoint = Endpoint()
        def intermittent(request, **kwargs):
            calls.append(request.get_header("Range"))
            if len(calls) in (1, 2, 4, 5):
                raise TimeoutError("temporary timeout")
            if len(calls) == 3:
                return Response(PAYLOAD[:3], 0, 7, len(PAYLOAD))
            return endpoint(request, **kwargs)
        self.run_download(intermittent)
        self.assertEqual(calls[:6], ["bytes=0-7"] * 3 + ["bytes=3-10"] * 3)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertEqual(len(self.sleeps), 5)

    def test_http_503_is_retried_and_404_is_reported_once(self):
        endpoint = Endpoint()
        calls = []
        def transient(request, **kwargs):
            calls.append(request.full_url)
            if len(calls) == 1:
                raise HTTPError(request.full_url, 503, "Unavailable", {}, io.BytesIO())
            return endpoint(request, **kwargs)
        self.run_download(transient)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertEqual(len(self.sleeps), 1)
        self.target.unlink()
        calls.clear()
        def permanent(request, **kwargs):
            calls.append(request.full_url)
            raise HTTPError(request.full_url, 404, "Missing", {}, io.BytesIO())
        with self.assertRaises((OSError, ValueError)):
            self.run_download(permanent)
        self.assertEqual(len(calls), 1)
        self.assertFalse(self.target.exists())

    def test_full_partial_416_is_verified_and_published(self):
        self.part.write_bytes(PAYLOAD)
        endpoint = Endpoint()
        self.run_download(endpoint)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())
        self.assertEqual(len(endpoint.requests), 1)

    def test_416_size_mismatch_preserves_partial(self):
        self.part.write_bytes(PAYLOAD[:-1])
        def mismatch(request, **kwargs):
            raise HTTPError(request.full_url, 416, "Range Not Satisfiable",
                            {"Content-Range": f"bytes */{len(PAYLOAD)}"}, io.BytesIO())
        with self.assertRaises(ValueError):
            self.run_download(mismatch)
        self.assertEqual(self.part.read_bytes(), PAYLOAD[:-1])
        self.assertFalse(self.target.exists())

    def test_checksum_failure_preserves_full_partial(self):
        with patch.object(downloader, "FILES", {NAME: "0" * 32}):
            with self.assertRaises(ValueError):
                self.run_download(Endpoint())
        self.assertEqual(self.part.read_bytes(), PAYLOAD)
        self.assertFalse(self.target.exists())

    def test_low_disk_space_is_fatal_without_retry_or_new_partial(self):
        endpoint = Endpoint()
        with patch.object(downloader.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(OSError, "available=.*required="):
                self.run_download(endpoint)
        self.assertEqual(len(endpoint.requests), 1)
        self.assertEqual(self.sleeps, [])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.target.exists())

    def test_disk_write_failure_is_fatal_without_network_retry(self):
        original_open = Path.open
        def disk_full(path, mode="r", *args, **kwargs):
            if path == self.part and mode == "ab":
                raise OSError("disk full while appending")
            return original_open(path, mode, *args, **kwargs)
        endpoint = Endpoint()
        with patch.object(Path, "open", disk_full):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.run_download(endpoint)
        self.assertEqual(len(endpoint.requests), 1)
        self.assertEqual(self.sleeps, [])
        self.assertFalse(self.target.exists())

    def test_disk_usage_error_stops_without_retry_or_partial_creation(self):
        endpoint = Endpoint()
        with patch.object(downloader.shutil, "disk_usage", side_effect=OSError("disk unavailable")):
            with self.assertRaisesRegex(OSError, "disk unavailable"):
                self.run_download(endpoint)
        self.assertEqual(len(endpoint.requests), 1)
        self.assertEqual(self.sleeps, [])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.target.exists())

    def test_output_write_error_preserves_prefix_and_stops_without_retry(self):
        self.part.write_bytes(PAYLOAD[:5])
        original_open = Path.open
        class WriteFailure:
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.stream.close()
            def write(self, data):
                raise OSError("output write failed")
        def fail_writes(path, mode="r", *args, **kwargs):
            stream = original_open(path, mode, *args, **kwargs)
            return WriteFailure(stream) if path == self.part and mode == "ab" else stream
        endpoint = Endpoint()
        with patch.object(Path, "open", fail_writes):
            with self.assertRaisesRegex(OSError, "output write failed"):
                self.run_download(endpoint)
        self.assertEqual(len(endpoint.requests), 1)
        self.assertEqual(self.sleeps, [])
        self.assertEqual(self.part.read_bytes(), PAYLOAD[:5])
        self.assertFalse(self.target.exists())

    def test_existing_verified_target_avoids_network(self):
        self.target.write_bytes(PAYLOAD)
        def unexpected_request(*args, **kwargs):
            self.fail("A verified target should be reused")
        self.run_download(unexpected_request)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_real_http_truncation_recovers_exact_bytes(self):
        payload = PAYLOAD
        requested_ranges = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                if match is None:
                    self.send_error(400)
                    return
                start, end = map(int, match.groups())
                requested_ranges.append((start, end))
                end = min(end, len(payload) - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("ETag", '"fixture-v1"')
                self.send_header("Connection", "close")
                self.end_headers()
                body = payload[start:end + 1]
                self.wfile.write(body[:3] if len(requested_ranges) == 1 else body)
                self.wfile.flush()
                self.close_connection = True
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with patch.object(downloader, "BASE", f"http://127.0.0.1:{server.server_port}/"):
                try:
                    self.run_download(downloader.urlopen, timeout=2)
                except OSError as exc:
                    cause = exc
                    while cause is not None:
                        reason = getattr(cause, "reason", cause)
                        if isinstance(reason, PermissionError) and getattr(reason, "winerror", None) == 10013:
                            self.skipTest("Local HTTP sockets blocked by execution sandbox: WinError 10013")
                        cause = cause.__cause__
                    raise
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(requested_ranges[:2], [(0, 7), (3, 10)])
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())

    def test_http_client_response_parser_handles_premature_end_of_body(self):
        class SocketBytes:
            def __init__(self, content):
                self.content = content
            def makefile(self, *args, **kwargs):
                return io.BytesIO(self.content)
        def parsed_response(number, response):
            body = response.getvalue()
            if number == 1:
                body = body[:3]
            header = "HTTP/1.1 206 Partial Content\r\n"
            header += "".join(f"{key}: {value}\r\n" for key, value in response.headers.items())
            response.close()
            parsed = HTTPResponse(SocketBytes(header.encode("ascii") + b"\r\n" + body))
            parsed.begin()
            return parsed
        endpoint = Endpoint(transform=parsed_response)
        self.run_download(endpoint)
        self.assertEqual(endpoint.requests[:2], [(0, 7), (3, 10)])
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())

    def cli_arguments(self):
        return [
            "--audio", "--output", str(self.directory / "metadata"),
            "--audio-output", str(self.directory / "audio"),
            "--prepare-output", str(self.directory / "prepared"),
        ]

    def test_cli_prepares_only_after_both_downloads_succeed(self):
        events = []
        output = io.StringIO()
        def downloaded(name, directory, **kwargs):
            events.append(name)
            return {"file": str(Path(directory) / name), "verified": True}
        def prepared(command, **kwargs):
            events.append("prepare")
            self.assertEqual(command[0], sys.executable)
            for flag, value in (
                ("--metadata", self.directory / "metadata" / NAME),
                ("--archive", self.directory / "audio" / "train_soundscape.tar.gz"),
                ("--output", self.directory / "prepared"),
            ):
                self.assertEqual(Path(command[command.index(flag) + 1]), value.resolve())
            return SimpleNamespace(returncode=0)
        with patch.object(downloader, "download", side_effect=downloaded), \
             patch.object(downloader.subprocess, "run", side_effect=prepared), \
             contextlib.redirect_stdout(output):
            result = downloader.main(self.cli_arguments())
        self.assertEqual(result, 0)
        self.assertEqual(events, [NAME, "train_soundscape.tar.gz", "prepare"])
        statuses = [json.loads(line).get("status") for line in output.getvalue().splitlines()]
        self.assertIn("download_complete", statuses)
        self.assertIn("pipeline_complete", statuses)

    def test_cli_download_failure_keeps_prepare_pending(self):
        with patch.object(downloader, "download", side_effect=OSError("network interrupted")), \
             patch.object(downloader.subprocess, "run") as prepared, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            result = downloader.main(self.cli_arguments())
        self.assertEqual(result, 2)
        prepared.assert_not_called()
        self.assertIn("download_pending", output.getvalue())
        self.assertFalse((self.directory / "prepared").exists())

    def test_cli_child_failure_is_returned_as_preparation_pending(self):
        with patch.object(downloader, "download", return_value={"verified": True}), \
             patch.object(downloader.subprocess, "run", return_value=SimpleNamespace(returncode=3)), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            result = downloader.main(self.cli_arguments())
        self.assertEqual(result, 3)
        self.assertIn("preparation_pending", output.getvalue())
        self.assertNotIn("pipeline_complete", output.getvalue())

    def test_cli_existing_prepare_output_stops_before_download(self):
        (self.directory / "prepared").mkdir()
        with patch.object(downloader, "download") as downloaded, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            result = downloader.main(self.cli_arguments())
        self.assertEqual(result, 2)
        downloaded.assert_not_called()
        self.assertIn("preparation_pending", output.getvalue())


if __name__ == "__main__":
    unittest.main()


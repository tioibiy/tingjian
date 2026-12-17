"""Integrity tests for selected-member extraction from multi-volume ZIPs."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tools.fetch_fsd50k_audio import EOCD, RangeClient, SplitZip


class MemoryClient:
    def __init__(self, parts):
        self.parts = parts
        self.calls = []

    def get(self, url, start, length):
        part = self.parts["z01" if ".z01?" in url else "zip"]
        left = max(0, len(part) - length) if start is None else start
        result = part[left:left + length]
        self.calls.append((url, left, len(result)))
        return result, left, len(part)


def make_parts(payload, compression, cut):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=compression) as archive:
        archive.writestr("FSD50K.dev_audio/42.wav", payload)
    original = bytearray(stream.getvalue())
    if not cut:
        return {"zip": bytes(original)}
    pos = original.rfind(b"PK\x05\x06")
    eocd = list(EOCD.unpack_from(original, pos))
    eocd[1] = 1
    eocd[2] = 1
    eocd[6] -= cut
    original[pos:pos + EOCD.size] = EOCD.pack(*eocd)
    return {"z01": bytes(original[:cut]), "zip": bytes(original[cut:])}


class RangeExtractionTests(unittest.TestCase):
    def test_stored_and_deflated_members_across_volume_boundaries(self):
        payload = b"original-waveform-bytes" * 100
        workspace = Path(__file__).resolve().parents[1]
        # Use an explicit workspace directory. Validate its resolved location
        # before TemporaryDirectory performs its recursive cleanup.
        for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            for cut in (0, 14, 60):
                with self.subTest(method=method, split_at=cut):
                    with tempfile.TemporaryDirectory(dir=workspace / "reports") as temporary:
                        self.assertTrue(Path(temporary).resolve().is_relative_to(workspace))
                        client = MemoryClient(make_parts(payload, method, cut))
                        archive = SplitZip("dev", client, Path(temporary))
                        self.assertEqual(archive.extract(archive.member("42")), payload)
                        before = len(client.calls)
                        SplitZip("dev", client, Path(temporary))
                        self.assertEqual(len(client.calls), before)

    def test_corruption_is_rejected(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=workspace / "reports") as temporary:
            self.assertTrue(Path(temporary).resolve().is_relative_to(workspace))
            parts = make_parts(b"uncorrupted payload", zipfile.ZIP_STORED, 0)
            original = parts["zip"]
            parts["zip"] = original.replace(b"uncorrupted payload", b"corrupted!! payload")
            archive = SplitZip("dev", MemoryClient(parts), Path(temporary))
            with self.assertRaisesRegex(ValueError, "CRC32"):
                archive.extract(archive.member("42"))

    def test_server_ignoring_range_rejected_before_read(self):
        class Response:
            status = 200
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self, length):
                raise AssertionError("Must not read a full archive response")

        class Opener:
            def open(self, *args, **kwargs):
                return Response()

        client = RangeClient(1024, 10)
        client.opener = Opener()
        with self.assertRaisesRegex(ValueError, "Range not honored"):
            client.get("https://example.invalid/archive.zip", 0, 100)
        self.assertEqual(client.bytes_received, 0)

    def test_truncated_range_is_retried_and_counted(self):
        class Response:
            status = 206
            headers = {"Content-Range": "bytes 0-9/20"}

            def __init__(self, data):
                self.data = data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self, length):
                return self.data

        class Opener:
            def __init__(self):
                self.calls = 0

            def open(self, *args, **kwargs):
                self.calls += 1
                return Response(b"abc" if self.calls == 1 else b"0123456789")

        client = RangeClient(1024, 10)
        client.opener = Opener()
        with patch("tools.fetch_fsd50k_audio.time.sleep"):
            body, start, total = client.get("https://example.invalid/archive.zip", 0, 10)
        self.assertEqual((body, start, total), (b"0123456789", 0, 20))
        self.assertEqual(client.bytes_received, 13)
        self.assertEqual(client.pending_bytes, 0)
        self.assertEqual(client.opener.calls, 2)


if __name__ == "__main__":
    unittest.main()

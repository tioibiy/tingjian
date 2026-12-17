"""Resume checksum-pinned CEB downloads with bounded parallel HTTP ranges.

Metadata is the default. Use --audio for the 46.5 GB archive, --audio-output
for a separate drive, and --prepare-output to prepare after verification.
"""
from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPException, IncompleteRead
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://zenodo.org/records/21821133/files/"
FILES = {
    "train_soundscape.csv": "55b5e3f99566c5bb3ba4fb5b833424da",
    "train_soundscape.tar.gz": "56d088cf27def2f22b8a905bb70c925c",
}
RESERVE_BYTES = 256 * 1024**2
TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}


class TransferInterrupted(ConnectionError):
    """A network failure for which the saved prefix can be resumed."""


def emit(**values):
    print(json.dumps(values), flush=True)


def md5(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def _space_check(directory, remaining):
    free = shutil.disk_usage(directory).free
    required = remaining + RESERVE_BYTES
    if free < required:
        raise OSError(
            f"Insufficient free disk space at {directory.resolve()}: "
            f"available={free / 1024**3:.2f} GiB, required={required / 1024**3:.2f} GiB "
            "including 256 MiB reserve. Use --audio-output PATH to place the audio archive on another drive."
        )


def _response_range(response, start, requested_end, known_total):
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ValueError("Unexpected transfer encoding; partial file preserved")
    length = response.headers.get("Content-Length")
    length = int(length) if length is not None else None
    if response.status == 206:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if match is None:
            raise ValueError("Missing or invalid Content-Range; partial file preserved")
        left, right, total = map(int, match.groups())
        if left != start or not left <= right <= requested_end or right >= total:
            raise ValueError("Server returned a different byte range; partial file preserved")
        expected_length = right - left + 1
        if length is not None and length != expected_length:
            raise ValueError("Content-Length disagrees with Content-Range; partial file preserved")
    elif response.status == 200 and start == 0 and length is not None and 0 < length <= requested_end + 1:
        # Some servers ignore Range for small metadata files; accept only a full bounded body.
        expected_length = total = length
    else:
        raise ValueError(f"Server ignored the requested range or returned HTTP {response.status}; partial file preserved")
    if known_total is not None and known_total != total:
        raise ValueError("Remote file size changed during transfer; partial file preserved")
    return expected_length, total


def _network_read(response, amount):
    try:
        return response.read(amount), None
    except IncompleteRead as exc:
        return exc.partial, exc
    except (OSError, HTTPException) as exc:
        raise TransferInterrupted(str(exc)) from exc


def _copy_range(response, part, start, expected_length, progress):
    current = part.stat().st_size if part.exists() else 0
    if current != start:
        raise ValueError("Partial file changed during transfer; use one downloader per destination")
    received = 0
    with part.open("ab") as output:
        while received < expected_length:
            amount = min(1024 * 1024, expected_length - received)
            block, error = _network_read(response, amount)
            if len(block) > amount:
                raise ValueError("Response exceeds its requested range; partial file preserved")
            if block:
                written = output.write(block)
                if written != len(block):
                    raise OSError("Incomplete local write; partial file preserved")
                received += written
                progress(start + received)
            if error is not None or not block:
                raise TransferInterrupted(
                    f"Interrupted range: expected {expected_length} bytes, saved {received}"
                )
        extra, error = _network_read(response, 1)
        if extra:
            raise ValueError("Response exceeds its declared range; partial file preserved")
        if error is not None:
            raise TransferInterrupted(str(error))


def _download_serial(name, directory, *, timeout=60, opener=urlopen, chunk_bytes=4 * 1024**2,
             max_retries=10, retry_delay=1.0, sleeper=time.sleep):
    if chunk_bytes <= 0 or timeout <= 0 or max_retries < 1 or retry_delay < 0:
        raise ValueError("Download settings must use positive sizes/timeouts/retry limits")
    target = Path(directory) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = FILES[name]
    if target.exists():
        emit(stage="verifying_existing_file", file=name, bytes=target.stat().st_size)
        if md5(target) != expected:
            raise ValueError(f"Existing {target} has a different checksum; preserved")
        return {"file": str(target), "md5": expected, "bytes": target.stat().st_size, "verified": True}
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    total = None
    validator = None
    failures = network_retries = 0
    last_progress = time.monotonic()
    emit(stage="resuming" if have else "starting", file=name,
         downloaded_bytes=have, chunk_bytes=chunk_bytes)

    def progress(saved, force=False):
        nonlocal last_progress
        now = time.monotonic()
        if force or now - last_progress >= 10:
            emit(stage="downloading", file=name, downloaded_bytes=saved, total_bytes=total,
                 percent=round(100 * saved / total, 3) if total else None)
            last_progress = now

    while total is None or have < total:
        start = have
        end = start + chunk_bytes - 1
        if total is not None:
            end = min(end, total - 1)
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                   "User-Agent": "BirdCallLab/0.3"}
        if validator is not None:
            headers["If-Range"] = validator[1]
        try:
            try:
                response = opener(Request(BASE + name + "?download=1", headers=headers), timeout=timeout)
            except HTTPError as exc:
                content_range = exc.headers.get("Content-Range", "") if exc.headers else ""
                code = exc.code
                exc.close()
                if code == 416:
                    match = re.fullmatch(r"bytes \*/(\d+)", content_range)
                    remote_size = int(match.group(1)) if match else None
                    if remote_size == have and have > 0 and (total is None or total == have):
                        total = have
                        break
                    raise ValueError("Range unavailable and remote size differs from saved bytes; partial file preserved") from exc
                if code in TRANSIENT_HTTP:
                    raise TransferInterrupted(f"HTTP {code}: {exc.reason}") from exc
                raise ValueError(f"HTTP {code}: {exc.reason}; partial file preserved") from exc
            except (URLError, OSError, HTTPException) as exc:
                raise TransferInterrupted(str(exc)) from exc
            with response:
                previous_total = total
                expected_length, total = _response_range(response, start, end, total)
                if validator is not None:
                    observed = response.headers.get(validator[0])
                    if observed is not None and observed != validator[1]:
                        raise ValueError("Remote file validator changed; partial file preserved")
                else:
                    etag = response.headers.get("ETag")
                    modified = response.headers.get("Last-Modified")
                    if etag and not etag.startswith("W/"):
                        validator = ("ETag", etag)
                    elif modified:
                        validator = ("Last-Modified", modified)
                _space_check(target.parent, total - have)
                if previous_total is None:
                    progress(have, force=True)
                _copy_range(response, part, start, expected_length, progress)
            have = part.stat().st_size
            if have != start + expected_length:
                raise ValueError("Partial file changed during transfer; use one downloader per destination")
            failures = 0
        except TransferInterrupted as exc:
            have = part.stat().st_size if part.exists() else 0
            if not start <= have <= end + 1:
                raise ValueError("Partial file changed during transfer; use one downloader per destination") from exc
            network_retries += 1
            failures = 0 if have > start else failures + 1
            if failures >= max_retries:
                raise OSError(f"Download paused after {failures} consecutive attempts without progress; "
                              f"saved {have} bytes. Run the same command to resume. Last error: {exc}") from exc
            delay = min(30.0, retry_delay * 2 ** min(max(failures - 1, 0), 5))
            emit(stage="retry", file=name, downloaded_bytes=have, total_bytes=total,
                 consecutive_failures=failures, network_retries=network_retries,
                 retry_in_seconds=delay, reason=str(exc))
            sleeper(delay)
    progress(have, force=True)
    emit(stage="verifying_md5", file=name, bytes=have)
    actual = md5(part)
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {part}; partial file preserved")
    part.replace(target)
    return {"file": str(target), "md5": actual, "bytes": target.stat().st_size,
            "verified": True, "network_retries": network_retries}


def download(name, directory, *, timeout=60, opener=urlopen, chunk_bytes=4 * 1024**2,
             max_retries=10, retry_delay=1.0, sleeper=time.sleep, workers=1):
    if not 1 <= workers <= 8:
        raise ValueError("Use 1..8 download workers")
    if name not in FILES:
        raise ValueError(f"Unknown checksum-pinned file: {name}")
    from ceb_parallel_download import download_lock, download_parallel
    options = dict(timeout=timeout, opener=opener, chunk_bytes=chunk_bytes,
                   max_retries=max_retries, retry_delay=retry_delay, sleeper=sleeper)
    with download_lock(Path(directory) / name):
        if workers == 1:
            return _download_serial(name, directory, **options)
        return download_parallel(name, directory, api=sys.modules[__name__], workers=workers, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/ceb", help="Metadata directory; also the default audio directory")
    parser.add_argument("--audio-output", type=Path, help="Separate audio directory, for example archives/CEB")
    parser.add_argument("--audio", action="store_true", help="Also download the 46.5 GB audio archive")
    parser.add_argument("--prepare-output", type=Path, help="Prepare data after the complete archive passes MD5")
    parser.add_argument("--chunk-mib", type=int, default=16, help="Bytes per HTTP range in MiB, from 1 to 64; default 16")
    parser.add_argument("--workers", type=int, default=4, help="Parallel audio connections, from 1 to 8; default 4")
    parser.add_argument("--timeout", type=int, default=60, help="Socket timeout in seconds, from 1 to 600")
    parser.add_argument("--max-retries", type=int, default=10, help="Stop after this many consecutive attempts without progress")
    args = parser.parse_args(argv)
    if (args.audio_output or args.prepare_output) and not args.audio:
        parser.error("--audio-output and --prepare-output require --audio")
    if not 1 <= args.chunk_mib <= 64 or not 1 <= args.timeout <= 600 or not 1 <= args.max_retries <= 100 or not 1 <= args.workers <= 8:
        parser.error("Use chunk-mib 1..64, timeout 1..600, max-retries 1..100 and workers 1..8")
    if args.prepare_output and args.prepare_output.exists():
        emit(status="preparation_pending", error=f"Output already exists: {args.prepare_output}. Choose a fresh directory.")
        return 2
    audio_directory = args.audio_output or args.output
    current_name, current_directory = "train_soundscape.csv", args.output
    options = {"timeout": args.timeout, "chunk_bytes": args.chunk_mib * 1024**2,
               "max_retries": args.max_retries}
    try:
        evidence = [download(current_name, current_directory, workers=1, **options)]
        if args.audio:
            current_name, current_directory = "train_soundscape.tar.gz", audio_directory
            evidence.append(download(current_name, current_directory, workers=args.workers, **options))
    except (OSError, ValueError, KeyboardInterrupt) as exc:
        part = current_directory / (current_name + ".part")
        try:
            saved = part.stat().st_size if part.exists() else 0
        except OSError:
            saved = None
        emit(status="download_pending", error=str(exc) or "Interrupted by user; partial file preserved",
             file=current_name, downloaded_bytes=saved,
             metadata_directory=str(args.output.resolve()), audio_directory=str(audio_directory.resolve()),
             resume="Run the same command again after resolving the reported issue.")
        return 130 if isinstance(exc, KeyboardInterrupt) else 2
    emit(status="download_complete", files=evidence)
    if args.prepare_output:
        archive = (audio_directory / "train_soundscape.tar.gz").resolve()
        command = [sys.executable, str(ROOT / "tools/prepare_ceb_soundscape.py"),
                   "--metadata", str((args.output / "train_soundscape.csv").resolve()),
                   "--archive", str(archive), "--output", str(args.prepare_output.resolve())]
        emit(stage="preparing", archive=str(archive), output=str(args.prepare_output.resolve()))
        try:
            result = subprocess.run(command)
        except (OSError, KeyboardInterrupt) as exc:
            emit(status="preparation_pending", error=str(exc) or "Preparation interrupted",
                 archive=str(archive))
            return 130 if isinstance(exc, KeyboardInterrupt) else 2
        if result.returncode:
            emit(status="preparation_pending", returncode=result.returncode, archive=str(archive))
            return result.returncode
        emit(status="pipeline_complete", output=str(args.prepare_output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

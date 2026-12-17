"""Bounded parallel HTTP ranges with a single contiguous on-disk prefix.

The caller owns download_lock for the full verification and publication period.
Only the coordinating thread writes .part. Active range buffers are deliberately
ephemeral; a later invocation resumes the exact contiguous file length.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPException
import os
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request


@contextmanager
def download_lock(target):
    """Hold an OS file lock; keep the tiny lock file to preserve its identity."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(target.name + ".download.lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
    locked = False
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise OSError(f"Another downloader holds {lock_path}; use one process per archive") from exc
        locked = True
        yield
    finally:
        try:
            if locked:
                os.lseek(fd, 0, os.SEEK_SET)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class _CompletePrefix(Exception):
    def __init__(self, size):
        self.size = size


class _Stopped(Exception):
    pass


def _validator(headers):
    etag = headers.get("ETag")
    if etag and not etag.startswith("W/"):
        return ("ETag", etag)
    modified = headers.get("Last-Modified")
    return ("Last-Modified", modified) if modified else None


def _open_range(api, opener, url, start, end, timeout, total, validator, *, probe=False):
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
               "User-Agent": "BirdCallLab/0.4"}
    if validator is not None:
        headers["If-Range"] = validator[1]
    try:
        response = opener(Request(url, headers=headers), timeout=timeout)
    except HTTPError as exc:
        code, reason = exc.code, exc.reason
        content_range = exc.headers.get("Content-Range", "") if exc.headers else ""
        exc.close()
        if probe and code == 416:
            match = re.fullmatch(r"bytes \*/(\d+)", content_range)
            size = int(match.group(1)) if match else None
            if size == start and start > 0:
                raise _CompletePrefix(size) from exc
            raise ValueError("Range unavailable and remote size differs from saved prefix") from exc
        if code in api.TRANSIENT_HTTP:
            raise api.TransferInterrupted(f"HTTP {code}: {reason}") from exc
        raise ValueError(f"HTTP {code}: {reason}; saved prefix preserved") from exc
    except (URLError, OSError, HTTPException) as exc:
        raise api.TransferInterrupted(str(exc)) from exc
    try:
        length, observed_total = api._response_range(response, start, end, total)
        if validator is not None:
            observed = response.headers.get(validator[0])
            if observed is not None and observed != validator[1]:
                raise ValueError("Remote file validator changed; saved prefix preserved")
        return response, length, observed_total, validator or _validator(response.headers)
    except BaseException:
        response.close()
        raise


def download_parallel(name, directory, *, api, timeout=60, opener,
                      chunk_bytes=16 * 1024**2, max_retries=10,
                      retry_delay=1.0, sleeper=time.sleep, workers=4):
    if workers < 1 or chunk_bytes <= 0 or timeout <= 0 or max_retries < 1 or retry_delay < 0:
        raise ValueError("Use positive worker, chunk, timeout and retry settings")
    target = Path(directory) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = api.FILES[name]
    if target.exists():
        api.emit(stage="verifying_existing_file", file=name, bytes=target.stat().st_size)
        if api.md5(target) != expected:
            raise ValueError(f"Existing {target} has a different checksum; preserved")
        return {"file": str(target), "md5": expected, "bytes": target.stat().st_size,
                "verified": True, "workers": workers, "network_retries": 0}
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    original_have = have
    url = api.BASE + name + "?download=1"
    stop = threading.Event()
    counters_lock = threading.Lock()
    emit_lock = threading.Lock()
    buffered = {}
    received = 0
    network_retries = 0
    started = last_progress = time.monotonic()
    total = None

    def emit(**values):
        with emit_lock:
            api.emit(**values)

    def check_stop():
        if stop.is_set():
            raise _Stopped("Download stopped; contiguous prefix preserved")

    def backoff(exc, failures, start, end, saved):
        nonlocal network_retries
        with counters_lock:
            network_retries += 1
            retries = network_retries
        if failures >= max_retries:
            raise OSError(f"Range {start}-{end} paused after {failures} attempts without progress; "
                          f"rerun to resume the contiguous prefix. Last error: {exc}") from exc
        delay = min(30.0, retry_delay * 2 ** min(max(failures - 1, 0), 5))
        emit(stage="retry", file=name, workers=workers, range_start=start, range_end=end,
             range_buffered_bytes=saved, consecutive_failures=failures,
             network_retries=retries, retry_in_seconds=delay, reason=str(exc))
        if sleeper is time.sleep:
            stop.wait(delay)
        else:
            sleeper(delay)
        check_stop()

    def progress(force=False):
        nonlocal last_progress
        now = time.monotonic()
        if force or now - last_progress >= 10:
            with counters_lock:
                inflight, count = sum(buffered.values()), received
            speed = count / max(now - started, 0.001)
            remaining = max(0, total - have - inflight)
            emit(stage="downloading", file=name, workers=workers,
                 downloaded_bytes=have, inflight_bytes=inflight,
                 total_bytes=total, percent=round(100 * have / total, 3),
                 speed_mib_s=round(speed / 1024**2, 3),
                 eta_seconds=round(remaining / speed) if speed else None)
            last_progress = now

    emit(stage="resuming" if have else "starting", file=name, downloaded_bytes=have,
         chunk_bytes=chunk_bytes, workers=workers)
    failures = 0
    validator = None
    while total is None:
        try:
            response, length, candidate_total, candidate_validator = _open_range(
                api, opener, url, have, have, timeout, None, None, probe=True)
            with response:
                block, error = api._network_read(response, 1)
                if len(block) > 1:
                    raise ValueError("Probe exceeded requested byte range")
                if len(block) != length:
                    raise api.TransferInterrupted("Probe response ended before its byte arrived")
                # A partial exception containing the whole one-byte body is complete.
                extra, extra_error = api._network_read(response, 1) if error is None else (b"", None)
                if extra:
                    raise ValueError("Probe exceeded its declared length")
                if extra_error is not None:
                    raise api.TransferInterrupted(str(extra_error))
            total, validator = candidate_total, candidate_validator
        except _CompletePrefix as complete:
            total = complete.size
        except api.TransferInterrupted as exc:
            failures += 1
            backoff(exc, failures, have, have, 0)
    if (part.stat().st_size if part.exists() else 0) != have:
        raise ValueError("Partial file changed during probe; stop the older downloader before switching")
    if have < total:
        api._space_check(target.parent, total - have)
    progress(force=True)

    def fetch_range(start, end):
        nonlocal received
        data = bytearray()
        desired = end - start + 1
        failures = 0
        while len(data) < desired:
            check_stop()
            saved_before = len(data)
            request_start = start + saved_before
            try:
                response, expected_length, _, _ = _open_range(
                    api, opener, url, request_start, end, timeout, total, validator)
                with response:
                    response_received = 0
                    while response_received < expected_length:
                        check_stop()
                        amount = min(1024 * 1024, expected_length - response_received)
                        block, error = api._network_read(response, amount)
                        if len(block) > amount:
                            raise ValueError("Response exceeds the requested byte range")
                        if block:
                            data.extend(block)
                            response_received += len(block)
                            with counters_lock:
                                buffered[start] = len(data)
                                received += len(block)
                        if error is not None or not block:
                            raise api.TransferInterrupted(
                                f"Interrupted range: saved {len(data)} of {desired} bytes")
                    extra, error = api._network_read(response, 1)
                    if extra:
                        raise ValueError("Response exceeds its declared byte range")
                    if error is not None:
                        raise api.TransferInterrupted(str(error))
                failures = 0
            except api.TransferInterrupted as exc:
                failures = 0 if len(data) > saved_before else failures + 1
                # A complete in-memory range can proceed to whole-file MD5 verification.
                if len(data) == desired:
                    break
                backoff(exc, failures, request_start, end, len(data))
        return data

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ceb-range")
    futures = []
    try:
        while have < total:
            check_stop()
            api._space_check(target.parent, total - have)
            batch = [(start, min(start + chunk_bytes - 1, total - 1))
                     for start in range(have, min(total, have + workers * chunk_bytes), chunk_bytes)]
            with counters_lock:
                buffered = {start: 0 for start, _ in batch}
            futures = [pool.submit(fetch_range, start, end) for start, end in batch]
            next_index = 0
            while next_index < len(batch):
                # Observe every completed future so a later range error stops promptly.
                for future in futures:
                    if future is not None and future.done():
                        error = future.exception()
                        if error is not None:
                            raise error
                made_progress = False
                while next_index < len(batch) and futures[next_index].done():
                    future = futures[next_index]
                    data = future.result()
                    start, end = batch[next_index]
                    current = part.stat().st_size if part.exists() else 0
                    if current != have or start != have:
                        raise ValueError("Partial file changed; stop the older downloader before switching")
                    if len(data) != end - start + 1:
                        raise ValueError("Incomplete range buffer; saved prefix preserved")
                    with part.open("ab", buffering=0) as output:
                        view = memoryview(data)
                        written_total = 0
                        while written_total < len(data):
                            check_stop()
                            amount = min(1024 * 1024, len(data) - written_total)
                            written = output.write(view[written_total:written_total + amount])
                            if written != amount:
                                raise OSError("Incomplete local write; saved prefix preserved")
                            written_total += written
                        output.flush()
                        del view
                    have += len(data)
                    if part.stat().st_size != have:
                        raise ValueError("Partial file changed during append; use one downloader per archive")
                    with counters_lock:
                        buffered.pop(start)
                    futures[next_index] = None
                    del future, data
                    next_index += 1
                    made_progress = True
                    progress()
                progress()
                if not made_progress and next_index < len(batch):
                    stop.wait(0.1)
            # All buffers in this batch have been committed before any new request.
            futures = []
    finally:
        stop.set()
        for future in futures:
            if future is not None:
                future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
    progress(force=True)
    if part.stat().st_size != total:
        raise ValueError("Partial file size changed before verification; saved prefix preserved")
    emit(stage="verifying_md5", file=name, bytes=have, workers=workers)
    actual = api.md5(part)
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {part}; saved prefix preserved")
    part.replace(target)
    return {"file": str(target), "md5": actual, "bytes": target.stat().st_size,
            "verified": True, "workers": workers, "network_retries": network_retries,
            "resumed_prefix_bytes": original_have}

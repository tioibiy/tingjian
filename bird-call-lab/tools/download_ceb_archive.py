"""Bounded, resumable HTTP Range download of the published CEB training archive."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

URL = "https://zenodo.org/records/21821133/files/train_xenocanto.tar.gz?download=1"
SIZE = 2664598392
MD5 = "15bea4f2496241a08a49aa392203b6c4"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    span = (SIZE + args.workers - 1) // args.workers
    parts = [out.with_name(out.name + f".part{i}") for i in range(args.workers)]
    if out.exists() and out.stat().st_size < min(span, SIZE) and not parts[0].exists():
        out.rename(parts[0])
    if out.exists() and out.stat().st_size == SIZE:
        with out.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() == MD5:
                print("Already verified", flush=True)
                return
        raise ValueError("Existing complete archive failed checksum; preserved for inspection")
    if out.exists():
        raise ValueError("Unexpected existing output length; no overwrite attempted")

    def transfer(i):
        begin, end = i * span, min(SIZE, (i + 1) * span) - 1
        part = parts[i]
        length = end - begin + 1
        if part.exists() and part.stat().st_size > length:
            raise ValueError("Part longer than expected")
        for attempt in range(5):
            have = part.stat().st_size if part.exists() else 0
            if have == length:
                return
            request = Request(URL, headers={"Range": f"bytes={begin + have}-{end}",
                                           "User-Agent": "BirdCallLab-research/0.1"})
            try:
                with urlopen(request, timeout=60) as response:
                    expected = f"bytes {begin + have}-{end}/{SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Server did not honor requested range")
                    with part.open("ab") as target:
                        while block := response.read(min(1024 * 1024, length - have)):
                            target.write(block)
                            have += len(block)
                            if have == length:
                                return
                raise OSError("Truncated HTTP response")
            except (OSError, HTTPError) as exc:
                if attempt == 4:
                    raise
                pause = min(60, 5 * 2 ** attempt)
                if isinstance(exc, HTTPError) and exc.code == 429:
                    pause = max(pause, int(exc.headers.get("Retry-After", "60")))
                time.sleep(pause)
        raise RuntimeError("Incomplete download")

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(transfer, i) for i in range(args.workers)]
        while not all(f.done() for f in futures):
            downloaded = sum(p.stat().st_size for p in parts if p.exists())
            print(json.dumps({"bytes": downloaded, "total": SIZE,
                              "elapsed_seconds": round(time.monotonic() - start, 1)}), flush=True)
            time.sleep(20)
        for future in futures:
            future.result()
    digest = hashlib.md5()
    staging = out.with_name(out.name + ".assembling")
    with staging.open("wb") as target:
        for part in parts:
            with part.open("rb") as source:
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    target.write(block)
    if staging.stat().st_size != SIZE or digest.hexdigest() != MD5:
        raise ValueError("Assembled CEB archive does not match official size/MD5")
    staging.rename(out)
    report = {"source": URL, "record": "https://zenodo.org/records/21821133", "version": "1.1",
              "bytes": SIZE, "md5": digest.hexdigest(), "checksum_verified": True,
              "seconds": round(time.monotonic() - start, 3), "workers": args.workers}
    out.with_name("archive_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

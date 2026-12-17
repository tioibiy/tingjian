"""Exercise the real HTTP API and compare served audio hashes to saved evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

STUDIO = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8768")
    args = parser.parse_args()
    def request(path, data=None, headers=None):
        if data is not None and not isinstance(data, bytes):
            data = json.dumps(data).encode()
        with urlopen(Request(args.url + path, data=data, headers=headers or {}), timeout=40) as response:
            raw = response.read()
            return response.status, response.headers, raw
    results = []
    for name in ("cat", "husky", "shiba", "bird"):
        status, _, raw = request("/api/example", {"id": name})
        assert status == 202
        job = json.loads(raw)["jobs"][0]
        deadline = time.monotonic() + 150
        while job["status"] in ("running", "queued") and time.monotonic() < deadline:
            time.sleep(.5)
            job = json.loads(request("/api/jobs/" + job["id"])[2])
        if job["status"] != "completed":
            raise RuntimeError(job)
        audio = request(job["audio_url"])[2]
        assert hashlib.sha256(audio).hexdigest() == job["audio_info"]["sha256"]
        status, headers, first = request(job["audio_url"], headers={"Range": "bytes=0-99"})
        assert status == 206 and first == audio[:100]
        record = json.loads(request(job["record_url"])[2])
        assert record["model_output"]["summary"] == job["result"]["summary"]
        results.append({"example": name, "job_id": job["id"], "status": job["status"],
                        "audio_sha256": hashlib.sha256(audio).hexdigest(), "range_download_matches": True,
                        "predictions": job["result"]["summary"]})
        print(name, "real inference/audio/record passed", flush=True)
    rejected = {}
    for name, path, data, headers, expected in [
        ("cross_origin", "/api/example", {"id": "cat"}, {"Origin": "https://untrusted.example"}, 403),
        ("invalid_audio", "/api/recognize?animal=dog&breed=husky", b"not audio", {}, 400),
        ("unsafe_model", "/api/generate", {"condition": {"animal":"cat","context":"B"}, "model_path":"../../bad"}, {}, 400),
    ]:
        try:
            request(path, data, headers)
        except HTTPError as exc:
            assert exc.code == expected, (name, exc.code)
            rejected[name] = exc.code
            exc.close()
        else:
            raise AssertionError("Unsafe input accepted: " + name)
    report = {"schema": "animal-studio-http-verification-v1", "status": "passed", "real_inference_cases": results,
              "rejected_inputs": rejected, "generated_audio_evaluation": "reports/comparison.json (separate GPU evidence)",
              "note": "These are integration checks, not accuracy estimates."}
    (STUDIO / "reports/system_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("All real integration checks passed.", flush=True)


if __name__ == "__main__":
    main()

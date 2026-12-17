"""Verify actual UI-submitted generation jobs and both comparison audio routes."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

STUDIO = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8768")
    parser.add_argument("--job-id", action="append", required=True)
    args = parser.parse_args()
    def get(path, headers=None):
        with urlopen(Request(args.url + path, headers=headers or {}), timeout=30) as response:
            return response.status, response.read()
    checked = []
    for identity in args.job_id:
        if len(identity) != 32 or any(c not in "0123456789abcdef" for c in identity):
            raise ValueError("Invalid job ID")
        deadline = time.monotonic() + 300
        while True:
            job = json.loads(get("/api/jobs/" + identity)[1])
            if job["status"] not in ("queued", "running") or time.monotonic() > deadline:
                break
            time.sleep(2)
        assert job["status"] == "completed" and job["kind"] == "generate", job
        saved = json.loads(get(job["record_url"])[1])["model_output"]
        raw = get(job["audio_url"])[1]
        assert hashlib.sha256(raw).hexdigest() == saved["audio_sha256"]
        wave, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        assert np.isfinite(wave).all() and wave.shape == (round(job["request"]["duration_seconds"] * rate), 2)
        assert np.sqrt(np.mean(wave.astype(np.float64) ** 2)) > 1e-5
        status, part = get(job["audio_url"], {"Range": "bytes=0-99"})
        assert status == 206 and part == raw[:100]
        expected = "cat_emotion_v1.json" if "emotion" in job["request"]["condition"] else "condition_v1.json"
        if job["request"]["variant"] == "base":
            expected = "base.json"
        config = json.loads((STUDIO / "models" / expected).read_text(encoding="utf-8"))
        assert saved["raw"]["plan"]["config"] == config
        assert saved["raw"]["plan"]["jobs"][0]["condition"] == job["request"]["condition"]
        checked.append({"job_id": identity, "model_config": expected, "audio_sha256": saved["audio_sha256"],
                        "duration_seconds": len(wave)/rate, "range_download_matches": True})
        print("Real generated job verified:", identity, expected, flush=True)
    pairs = []
    for profile, count in (("comparison", 42), ("cat-emotion-comparison", 20)):
        report = json.loads(get("/api/" + profile)[1])
        assert report["status"] == "complete" and len(report["pairs"]) == count
        pair = report["pairs"][0]
        for variant in ("base", "trained"):
            raw = get(pair[variant]["audio_url"])[1]
            assert hashlib.sha256(raw).hexdigest() == pair[variant]["sha256"]
        pairs.append({"profile": profile, "pairs": count, "first_pair_audio_hashes_verified": True})
    output = {"status": "passed", "ui_submitted_jobs": checked, "comparison_routes": pairs,
              "note": "Integration and artifact identity checks, not perceptual quality scores."}
    (STUDIO / "reports/generation_verification.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Generation and comparison routes passed.", flush=True)


if __name__ == "__main__":
    main()

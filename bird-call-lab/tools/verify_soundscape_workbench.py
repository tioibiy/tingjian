"""Exercise both workbenches locally with the same real, public example."""
from pathlib import Path
import hashlib
import json
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[1]
http = build_opener(ProxyHandler({}))


def verify(preview):
    config = "reports/soundscape_v1/candidate.json" if preview else "reports/release.json"
    expected = json.loads((ROOT / config).read_text(encoding="utf-8"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "tools/serve.py"), "--model",
                             str(ROOT / expected["model_path"]), "--port", str(port)], cwd=ROOT)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f"Workbench exited {proc.returncode}")
            try:
                with http.open(url + "/api/status", timeout=2) as response:
                    status = json.load(response)
                break
            except OSError:
                time.sleep(.25)
        else:
            raise TimeoutError("Workbench startup")
        assert status["ready"] and status["release"] == expected
        assert len(status["species"]) == 34 and len(status["types"]) == 7
        subprocess.run([sys.executable, str(ROOT / "tools/launch.py"), "--no-browser", "--port", str(port)]
                       + (["--soundscape"] if preview else []), check=True, timeout=6)
        with http.open(url + "/") as r:
            page = r.read().decode("utf-8")
        assert "formatScore" in page and "第一候选" in page
        js = page.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check", "-"], input=js.encode("utf-8"), check=True)
        with http.open(url + "/report") as r:
            report = r.read()
        assert report == (ROOT / ("reports/soundscape_v1/index.html" if preview else "reports/final_report.html")).read_bytes()
        with http.open(url + "/api/example") as r:
            audio = r.read()
        req = Request(url + "/api/predict", data=audio, headers={"X-Filename":"example.flac", "Origin":url})
        with http.open(req, timeout=30) as r:
            result = json.load(r)
        assert result["model_sha256"] == expected["model_sha256"]
        assert result["audio"]["audio_sha256"] == hashlib.sha256(audio).hexdigest()
        assert result["species"]["top_candidates"]
        saved = ROOT / "runs/uploads" / result["task_id"] / "prediction.json"
        assert json.loads(saved.read_text(encoding="utf-8")) == result
        predictions = ROOT / "runs/ceb_soundscape_species_v1/historical_xc_predictions.jsonl"
        row = next(x for x in map(json.loads, predictions.read_text(encoding="utf-8").splitlines())
                   if x["id"] == "CEB-XC817770-ann14572")
        expected_pred = row["selected" if preview else "release"]
        item = result["species"]["top_candidates"][0]
        assert item["label"] == expected_pred["label"] and result["species"]["accepted"] == expected_pred["accepted"]
        assert abs(item["score"] - expected_pred["score"]) < 1e-6
        return dict(model=result["model_name"], model_sha256=result["model_sha256"],
                    audio_sha256=result["audio"]["audio_sha256"], example=item, accepted=result["species"]["accepted"],
                    report_sha256=hashlib.sha256(report).hexdigest(), json_roundtrip=True, js_syntax=True)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    evidence = {"release": verify(False), "soundscape": verify(True)}
    out = ROOT / "reports/soundscape_v1/workbench.json"
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(evidence)

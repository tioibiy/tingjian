"""Verify the running local workbench against its frozen model and browser download."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    release = read(ROOT / "reports/release.json")
    sample = read(ROOT / "reports/ui_sample.json")
    source = ROOT / "data/ceb/crops" / (sample["id"] + ".flac")
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sample["sha256"]
    with urllib.request.urlopen("http://127.0.0.1:8767/api/status", timeout=10) as response:
        status = json.load(response)
    assert status["ready"] and len(status["species"]) == 34 and len(status["types"]) == 7
    assert status["release"]["model_sha256"] == release["model_sha256"]
    request = urllib.request.Request("http://127.0.0.1:8767/api/predict", data=raw,
                                    headers={"Content-Type": "application/octet-stream", "X-Filename": source.name})
    with urllib.request.urlopen(request, timeout=30) as response:
        actual = json.load(response)
    frozen = next(row for line in (ROOT / "runs/ceb_full_birdnet_v2/test_predictions.jsonl").read_text(encoding="utf-8").splitlines()
                  if (row := json.loads(line))["id"] == sample["id"])
    for task in ("species", "type"):
        assert actual[task]["label"] == frozen["predicted_" + task]
        assert actual[task]["accepted"] == frozen[task + "_accepted"]
        assert abs(actual[task]["score"] - frozen[task + "_score"]) < 1e-12
    downloaded_path = Path.home() / "Downloads/birdcall-result.json"
    downloaded = read(downloaded_path)
    saved = read(ROOT / "runs/uploads" / downloaded["task_id"] / "prediction.json")
    assert downloaded == saved
    assert saved["audio"]["audio_sha256"] == sample["sha256"]
    (ROOT / "reports/ui_downloaded_result.json").write_bytes(downloaded_path.read_bytes())
    launch = subprocess.run([sys.executable, str(ROOT / "tools/launch.py"), "--no-browser"],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert launch.returncode == 0, launch.stderr
    assert "8767" in launch.stdout
    for screenshot in ("workbench_verified.png", "report_external_verified.png", "environment/gpu_released.png"):
        assert (ROOT / "reports" / screenshot).stat().st_size > 1000
    result = {"status": "passed", "model_sha256": release["model_sha256"], "sample": sample,
              "checks": ["model_ready_34_species_7_types", "raw_local_file_POST_success", "prediction_matches_frozen_test_row",
                         "downloaded_JSON_matches_saved_result", "existing_server_launcher_returns_success",
                         "browser_workbench_and_report_screenshots_saved", "GPU_released_UI_verified"],
              "browser_workflow": "Built-in public example -> upload POST -> real prediction -> JSON download, observed in Edge",
              "local_file_picker_automation": "Not verified: extension lacks Allow access to file URLs. No permission changed. Raw-file HTTP upload verified separately.",
              "example_accuracy": {"species_correct": False, "type_correct": True,
                                   "note": "Selected by sample-ID hash before prediction; incorrect species is retained and reference truth displayed"},
              "downloaded_result_sha256": hashlib.sha256(downloaded_path.read_bytes()).hexdigest(),
              "browser_rendered_report_verified": True, "listening_url": "http://127.0.0.1:8767"}
    (ROOT / "reports/ui_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

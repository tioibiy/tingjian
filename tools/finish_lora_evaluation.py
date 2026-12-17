"""Project-local continuation: wait for generation, run fixed evaluations and bird supplement.

No training, model download, prompt tuning, checkpoint choice, or test data access.
Run under nohup to survive an SSH interruption. Each child writes a separate log.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, write_json

STATUS = ROOT / "reports/lora_evaluation_continuation_v1.json"
STATE = {"schema_version": "animal-voice-evaluation-continuation-v1", "started_at_utc": datetime.now(timezone.utc).isoformat(), "steps": []}
OWNS_STATE = False


def save(stage, **values):
    STATE.update(stage=stage, updated_at_utc=datetime.now(timezone.utc).isoformat(), **values)
    write_json(STATUS, STATE)
    print(json.dumps({"stage": stage, **values}, ensure_ascii=False), flush=True)


def start_step(name, arguments, env):
    log_path = ROOT / "reports" / f"{name}.log"
    if log_path.exists():
        raise ValueError(f"Refusing to overwrite step log {log_path}")
    stream = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, *arguments], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    stream.close()
    step = {"name": name, "pid": process.pid, "started_at_utc": datetime.now(timezone.utc).isoformat(), "log": str(log_path), "status": "running"}
    STATE["steps"].append(step)
    save(name)
    return process, step, time.perf_counter()


def finish_step(handle):
    process, step, started = handle
    code = process.wait()
    step.update(returncode=code, status="complete" if code == 0 else "failed", wall_seconds=time.perf_counter() - started, finished_at_utc=datetime.now(timezone.utc).isoformat())
    save(step["name"])
    if code:
        raise RuntimeError(f"{step['name']} failed with exit status {code}; see its log")


def evaluation_arguments(run_name):
    return ["tools/evaluate_run.py", "metrics", "--run", f"runs/{run_name}/run.json", "--output", f"reports/{run_name}_eval_v2", "--clap-config", "configs/clap_evaluator.json"]


def main():
    global OWNS_STATE
    if STATUS.exists():
        raise ValueError("Continuation state already exists; inspect it instead of duplicating GPU work")
    with STATUS.open("x", encoding="utf-8") as stream:
        json.dump(STATE, stream)
    OWNS_STATE = True
    run_path = ROOT / "runs/sa3_lora_benchmark_v1/run.json"
    deadline = time.monotonic() + 3600
    while True:
        run = json.loads(run_path.read_text(encoding="utf-8"))
        save("waiting_for_lora_benchmark", generation_status=run["status"], generated_clips=len(run["completed_jobs"]), requested_clips=run["requested_jobs"])
        if run["status"] == "complete":
            if len(run["completed_jobs"]) != 192 or run["requested_jobs"] != 192:
                raise ValueError("LoRA benchmark is not the full fixed 192 jobs")
            break
        if run["status"] in {"failed", "interrupted"}:
            raise RuntimeError(f"LoRA benchmark stopped: {run.get('error')}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Generation did not finish within the one-hour monitoring limit")
        time.sleep(30)
    device = run["selected_cuda_device"]
    inherited = run.get("inherited_cuda_visible_devices")
    if not inherited or device not in [item.strip() for item in inherited.split(",")]:
        raise ValueError("Cannot establish the already allocated GPU from the source run")
    configured = json.loads((ROOT / "configs/stable_audio_3_lora_pilot.json").read_text(encoding="utf-8-sig"))
    if configured != run["plan"]["config"]:
        raise ValueError("LoRA config changed since the paired 192-job generation")
    STATE.update(source_run_sha256=file_hash(run_path), allocated_device=device)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONPATH=str(ROOT / "src"))
    # CLAP is CPU-only; only one GPU generator is ever running at a time.
    main_evaluation = start_step("sa3_lora_benchmark_v1_eval_v2", evaluation_arguments("sa3_lora_benchmark_v1"), env)
    try:
        for model in ("base", "lora"):
            name = f"sa3_generic_bird_{model}_v1"
            finish_step(start_step(name, ["-m", "animal_voice", "run", "--plan", f"reports/plan_sa3_generic_bird_{model}_v1.json", "--output-dir", f"runs/{name}", "--limit", "16"], env))
    finally:
        finish_step(main_evaluation)
    for model in ("base", "lora"):
        name = f"sa3_generic_bird_{model}_v1"
        finish_step(start_step(f"{name}_eval_v2", evaluation_arguments(name), env))
    save("complete", status="complete")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if OWNS_STATE:
            save("failed", status="failed", error=f"{type(exc).__name__}: {exc}")
        raise

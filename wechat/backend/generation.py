"""Local generation, listening and read-only import of the two original task stores."""
from __future__ import annotations

import atexit
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from copy import deepcopy
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / "animal-sound-studio"
STORE = ROOT / "wechat" / "runtime" / "generation"
for source in (ROOT / "src", STUDIO):
    if str(source) not in sys.path:
        sys.path.append(str(source))

from animal_voice.common import file_hash, safe_data_path, write_json
from animal_voice.planning import max_generation_duration
from animal_voice.web import (ACTIVE_STATUSES, DEMO_LABELS, JobService, LABEL_NAMES,
                              SCENARIO_NAMES, evaluate_output, make_web_job, utc_now)
from conditions import caption

_spec = importlib.util.spec_from_file_location("sound_studio_generation", STUDIO / "server.py")
studio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(studio)
read = studio.read_json
LONG = read(ROOT / "configs/stable_audio_3_long_v2.json")
MAX_SECONDS = max_generation_duration(LONG)
MODEL_KEYS = ("backend", "model_id", "experiment_name", "num_inference_steps", "guidance_scale")
EXPERIMENTS = {
    "main": STUDIO / "reports/comparison.json",
    "pilot": STUDIO / "reports/cat_emotion_comparison.json",
    "strength": ROOT / "reports/lora_strength_v3/private/identity_key.json",
}


def _gpu_worker(directory):
    """Runs in .venv-generation, not the analysis interpreter hosting the app."""
    request = read(directory / "request.json")
    output = directory / "result.json"
    if "condition" in request:
        from worker import generate
        generate(request, output)
        return
    from animal_voice.demo_executor import create_executor
    job, _ = make_web_job(request, max_duration_seconds=MAX_SECONDS)
    job["job_id"] = "web-" + directory.name
    run = create_executor(config=LONG)
    result = run(job, directory / "generated", lambda message: print(message, flush=True), threading.Event())
    audio = safe_data_path(directory / "generated", result["audio_path"])
    write_json(output, {"audio": str(audio), "audio_sha256": file_hash(audio), "metrics": result["metrics"],
                        "raw": read(directory / "generated" / "run.json")})


if __name__ == "__main__":
    _gpu_worker(Path(sys.argv[1]))
    raise SystemExit()


def _portable(value):
    """Strip machine-specific paths from exported provenance, keeping hashes and URLs."""
    if isinstance(value, dict):
        return {k: _portable(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [_portable(item) for item in value]
    if isinstance(value, str) and re.match(r"^(?:[A-Za-z]:[\\/]|\\\\)", value):
        return Path(value).name
    return value


class _Archive(JobService):
    # Do not rewrite the web client's job files, even if its server is still active.
    def _save(self, record):
        pass


class Generation(studio.Studio):
    """Use the Studio serial executor for every task so models never compete for VRAM."""
    def __init__(self, directory=STORE, *, archive=True):
        super().__init__(directory=directory)
        self.archive = None
        self.archive_error = ""
        self.indexing = archive
        self.closed = False
        self.imported = {}
        if archive:
            threading.Thread(target=self._index, daemon=True, name="sound-archive").start()

    def _index(self):
        try:
            for path in (STUDIO / "runs/tasks").glob("*/job.json"):
                try:
                    row = read(path)
                    if (row["kind"] == "generate" and studio.ID_PATTERN.fullmatch(row["id"])
                            and path.parent.name == row["id"] and row["status"] not in ACTIVE_STATUSES):
                        with self.lock:
                            self.imported[row["id"]] = row
                except (ValueError, KeyError, OSError, TypeError):
                    continue
            archive = _Archive(ROOT / "runs/web", history_dir=ROOT / "runs")
            with self.lock:
                if self.closed:
                    archive.close()
                else:
                    self.archive = archive
        except (OSError, ValueError, KeyError) as exc:
            self.archive_error = str(exc)
        finally:
            self.indexing = False

    def settings(self):
        config = self.configuration()
        model = ROOT / LONG["local_model_dir"]
        ready = ((model / "model.safetensors").is_file() and
                 (model / "t5gemma-b-b-ul2/model.safetensors").is_file() and
                 os.environ.get("CUDA_VISIBLE_DEVICES") != "")
        for section in ("generation", "cat_emotion_generation"):
            item = config[section]
            item["base_ready"] &= ready
            item["trained_ready"] &= ready and bool(item["condition_counts"])
        config.update(labels={key: LABEL_NAMES[key].replace("（泛指）", "") for key, _, _ in DEMO_LABELS},
                      scenarios=SCENARIO_NAMES, max_seconds=MAX_SECONDS)
        return config

    def submit(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("请填写声音参数")
        if self.closed:
            raise ValueError("生成服务已关闭")
        config = self.settings()
        if not config["generation"]["base_ready"]:
            raise ValueError("本机生成模型准备中，请稍后重试")
        if "condition" in payload:
            try:
                rows = self.generate(payload)
            except TypeError as exc:
                raise ValueError("请选择有效的动物和条件") from exc
        else:
            task, request = make_web_job(payload, max_duration_seconds=MAX_SECONDS)
            title = LABEL_NAMES[task["label"]] + " · " + SCENARIO_NAMES[task["scenario"]]
            rows = [self._new("generate", request, title)]
        return {"ids": [job["id"] for job in rows]}

    def cancel(self, identity):
        with self.lock:
            row = self.jobs.get(identity)
            if not row or row["status"] not in ACTIVE_STATUSES:
                raise ValueError("请选择排队或生成中的任务")
            row.update(status="cancelled", message="已取消", finished_at=utc_now())
            write_json(self.directory / identity / "job.json", row)
        return {"id": identity}

    def _run(self, identity):
        folder = self.directory / identity
        record = folder / "job.json"
        with self.lock:
            row = self.jobs[identity]
            if row["status"] == "cancelled":
                return
            row.update(status="running", message="模型正在生成声音")
            write_json(record, row)
        try:
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1")
            log = folder / "worker.log"
            with log.open("w", encoding="utf-8") as stream, subprocess.Popen(
                [str(self.gpu_python), str(Path(__file__).resolve()), str(folder)], cwd=ROOT, env=env,
                stdout=stream, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            ) as process:
                start = time.monotonic()
                while process.poll() is None:
                    if row["status"] == "cancelled" or time.monotonic() - start > 1800:
                        process.kill()
                        raise RuntimeError("生成超时，请尝试较短的声音")
                    time.sleep(.3)
            if process.returncode:
                lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                raise RuntimeError(lines[-1][:500] if lines else "生成进程异常结束")
            result = read(folder / "result.json")
            wave = Path(result["audio"]).resolve()
            if not wave.is_relative_to(folder / "generated") or wave.suffix.lower() != ".wav":
                raise ValueError("生成文件路径异常")
            measured = evaluate_output(wave, row["request"]["duration_seconds"])
            if measured["sha256"] != result["audio_sha256"]:
                raise ValueError("生成文件校验失败")
            update = dict(status="completed", message="已完成", _audio=str(wave),
                          _audio_sha256=measured["sha256"], result={"metrics": {**result["metrics"], **measured}})
        except Exception as exc:
            update = dict(status="failed", message=str(exc)[:500])
        with self.lock:
            if row["status"] != "cancelled":
                row.update(**update, finished_at=utc_now())
                write_json(record, row)

    def _normalize(self, row):
        item = deepcopy(row)
        request = item["request"]
        if "condition" in request:
            condition = request["condition"]
            model = "base" if request["variant"] == "base" else (
                "cat_emotion_v1" if "emotion" in condition else "condition_v1")
            config = read(STUDIO / f"models/{model}.json")
            item["task"] = dict(label=condition["animal"], prompt=caption(condition),
                                duration_seconds=request["duration_seconds"], seed=request["seed"])
            if "emotion" not in condition:
                item["identify"] = {"kind": condition["animal"], "breed": condition.get("breed")}
            request.pop("config", None)
            request.pop("pair_id", None)
            request.setdefault("strength", 0 if model == "base" else 1)
            request.setdefault("output_mode", "legacy")
        elif "task" not in item:
            config = LONG
            item["task"], _ = make_web_job(request, max_duration_seconds=MAX_SECONDS)
            item["task"]["job_id"] = "web-" + item["id"]
        else:
            config = item.get("model", {})
            task = item["task"]
            item["title"] = LABEL_NAMES.get(task["label"], task["label"]) + " · " + SCENARIO_NAMES.get(task["scenario"], task["scenario"])
            if request["label"] == "generic_bird":
                request["label"] = "songbird"
        item["model"] = {k: config.get(k) for k in MODEL_KEYS}
        item["model_id"] = JobService._model_filter_id(item)
        item["title"] = item["title"].replace("（试验）", "").replace("（泛指）", "")
        item["label"] = request.get("label", item["task"]["label"])
        item["metrics"] = item.get("metrics") or item.get("result", {}).get("metrics", {})
        base = "/generation/jobs/" + item["id"]
        item["can_cancel"] = item["id"] in self.jobs and item["status"] in ACTIVE_STATUSES
        item["audio_url"] = base + "/audio.wav" if item["status"] == "completed" else None
        item["record_url"] = base + "/record.json"
        return {k: v for k, v in item.items() if not k.startswith("_")}

    def listing(self, query):
        seed = query.get("seed", "")
        if seed and (not re.fullmatch(r"[0-9]{1,10}", seed) or int(seed) >= 2**32):
            raise ValueError("请输入 0 至 4294967295 的种子")
        offset = max(0, int(query.get("offset", 0)))
        with self.lock:
            rows = [self._normalize(r) for r in (*self.jobs.values(), *self.imported.values())]
        archive = self.archive
        if archive:
            rows.extend(self._normalize(row) for row in archive._jobs.values())
        rows.sort(key=lambda row: row["created_at"] or "", reverse=True)
        labels, models, matches = {}, {}, []
        for row in rows:
            model, label = row["model_id"], row["label"]
            labels[label] = LABEL_NAMES.get(label, label).replace("（泛指）", "")
            models[model] = row["model"]
            if ((query.get("model") and query["model"] != model) or
                (query.get("label") and query["label"] != label) or
                (seed and int(seed) != row["request"]["seed"])):
                continue
            matches.append(row)
        keys = ("title", "id", "created_at", "status", "model", "request", "audio_url")
        return {"jobs": [{k: row[k] for k in keys} for row in matches[offset:offset+12]],
                "total": len(rows), "matched": len(matches), "labels": labels, "models": models,
                "indexing": self.indexing, "index_error": "请核对原工作台的任务记录" if self.archive_error else "",
                "active": sum(row["status"] in ACTIVE_STATUSES for row in rows),
                "completed": sum(row["status"] == "completed" for row in rows)}

    def find(self, identity):
        with self.lock:
            row = self.jobs.get(identity) or self.imported.get(identity)
            if row:
                return self._normalize(row)
        if self.archive:
            return self._normalize(self.archive.get_job(identity))
        raise ValueError("请等待历史任务载入")

    def audio_path(self, identity):
        if identity in self.jobs:
            return self.audio(identity)
        if identity in self.imported:
            row = self.imported[identity]
            root = STUDIO / "runs/tasks" / identity
            path = safe_data_path(root, "generated/" + Path(row["_audio"]).name)
            if path.suffix.lower() != ".wav" or file_hash(path) != row["_audio_sha256"]:
                raise ValueError("历史音频校验失败")
            return path
        if self.archive:
            return self.archive.audio_path(identity)
        raise ValueError("找不到音频")

    def record(self, identity):
        job = self.find(identity)
        for root in (self.directory, STUDIO / "runs/tasks"):
            path = safe_data_path(root, identity + "/result.json")
            if path.is_file():
                return dict(job=job, model_output=_portable(read(path)))
        return job

    def close(self):
        with self.lock:
            self.closed = True
            for row in self.jobs.values():
                if row["status"] in ACTIVE_STATUSES:
                    self.cancel(row["id"])
        super().close()
        if self.archive:
            self.archive.close()


_instance = None
_init_lock = threading.Lock()


def service():
    global _instance
    with _init_lock:
        if _instance is None:
            _instance = Generation()
    return _instance


@atexit.register
def close():
    global _instance
    with _init_lock:
        if _instance is not None:
            _instance.close()
            _instance = None


def _waveform(path):
    import numpy as np
    import soundfile as sf
    samples, _ = sf.read(path, dtype="float32", always_2d=True)
    peaks = np.abs(samples).max(axis=1)
    return [int(round(min(1., float(chunk.max())) * 100)) for chunk in np.array_split(peaks, 72)]


def _sound(path, playback):
    if not playback:
        return ("audio/wav", path.read_bytes(), path.name)
    # PCM is supported by mobile WeChat players that reject IEEE FLOAT WAV.
    import soundfile as sf
    result = io.BytesIO()
    samples, rate = sf.read(path, dtype="float32")
    sf.write(result, samples, rate, format="WAV", subtype="PCM_16")
    return ("audio/wav", result.getvalue(), "sample.wav")


def _record(data, filename):
    return ("application/json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode(), filename)


@lru_cache(maxsize=3)
def _experiment(profile):
    report = read(EXPERIMENTS[profile])
    samples = {}
    groups = []
    def sample(title, item, root, key):
        path = safe_data_path(root, item[key])
        if path.suffix.lower() != ".wav":
            raise ValueError("试听音频格式异常")
        number = len(samples)
        samples[number] = (path, item["sha256"])
        return {"name": title, "url": f"/generation/compare/{profile}/{number}"}
    if profile == "strength":
        root = EXPERIMENTS[profile].parents[1] / "participant"
        lookup = {row["sample_id"]: row for row in report["entries"]}
        manifest = read(root / "manifest.json")
        for group in manifest["groups"]:
            row = {"label": group["description"].replace("（试验）", "")}
            for mode in ("strength", "clipping"):
                row[mode] = []
                for track in group[mode]:
                    item = lookup[track["sample_id"]]
                    row["seed"] = int(item["original_group"].rsplit("-s", 1)[1])
                    name = f"强度 {item['strength']:g}" if mode == "strength" else (
                        "保留波形" if item["processing"] == "safe" else "旧版截断")
                    row[mode].append(sample(name, item, root, "audio"))
            groups.append(row)
    else:
        for pair in report["pairs"]:
            tracks = [sample(name, pair[k], STUDIO, "relative_path") for k, name in
                      (("base", "训练前 · 基础模型"), ("trained", "训练后 · 条件模型"))]
            groups.append({"label": pair["label"].replace("（试验）", ""), "seed": pair["seed"], "pair": tracks})
    return ({"groups": groups, "count": len({p for p, _ in samples.values()}), "loss": report.get("validation_loss"),
             "proxy": report.get("proxy_agreement"), "ratings": report.get("human_ratings_count", 0)},
            samples)


def handle(method, path, query, body, upload):
    if not path.startswith("/generation/"):
        return None
    if method == "GET" and path == "/generation/config":
        return service().settings()
    if path == "/generation/jobs":
        if method == "GET":
            return service().listing(query)
        if method == "POST":
            return service().submit(body)
    match = re.fullmatch(r"/generation/jobs/([0-9a-f]{32}|history-[0-9a-f]{24}|web-[0-9a-f]{32})(?:/(audio\.wav|source\.wav|record\.json|cancel))?", path)
    if match:
        identity, action = match.groups()
        if method == "POST" and action == "cancel":
            return service().cancel(identity)
        if method == "GET":
            if action == "record.json":
                return _record(service().record(identity), identity + ".json")
            if action in ("audio.wav", "source.wav"):
                return _sound(service().audio_path(identity), action == "audio.wav")
            if not action:
                job = service().find(identity)
                if job["audio_url"]:
                    job["wave"] = _waveform(service().audio_path(identity))
                return job
    match = re.fullmatch(r"/generation/compare/(main|pilot|strength)(?:/(record\.json|[0-9]{1,4}/(?:audio|source)\.wav))?", path)
    if method == "GET" and match:
        profile, action = match.groups()
        if action == "record.json":
            return _record(read(EXPERIMENTS[profile]), profile + ".json")
        report, samples = _experiment(profile)
        if not action:
            return report
        source, digest = samples[int(action.split("/")[0])]
        if file_hash(source) != digest:
            raise ValueError("试听音频校验失败")
        return _sound(source, action.endswith("audio.wav"))
    return None

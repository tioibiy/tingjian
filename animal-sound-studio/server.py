"""One loopback application for the preserved recognition models and new generator."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit
import uuid
import zipfile

from conditions import AROUSAL, VALENCE, BREEDS, CAT_CONTEXTS, CAT_EMOTIONS, label, make_job, condition_id

STUDIO = Path(__file__).resolve().parent
ROOT = STUDIO.parent
MAX_UPLOAD = 30 * 1024 * 1024
ID_PATTERN = re.compile(r"[0-9a-f]{32}")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def condition_counts(path, training, release):
    # The released adapter's training record keeps an exact copy of its protocol.
    try:
        return read_json(path)["train_counts"]
    except OSError:
        if (release and release.get("adapter_sha256") and training.get("status") == "complete"
                and training.get("adapter_sha256") == release["adapter_sha256"]):
            return training.get("data_protocol", {}).get("train_counts", {})
        return {}


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_audio(raw):
    import numpy as np
    import soundfile as sf
    if not raw or len(raw) > MAX_UPLOAD:
        raise ValueError("音频不能为空且不能超过 30 MB")
    try:
        decoded = sf.SoundFile(io.BytesIO(raw))
    except sf.LibsndfileError as exc:
        raise ValueError("无法解码音频，请上传有效的 WAV、FLAC、MP3 或 OGG 文件") from exc
    with decoded as audio:
        if audio.format not in {"WAV", "WAVEX", "RF64", "FLAC", "OGG", "MP3"}:
            raise ValueError("请使用 WAV、FLAC、MP3 或 OGG 格式")
        if not 8000 <= audio.samplerate <= 192000 or audio.channels not in (1, 2) or not .05 <= audio.frames / audio.samplerate <= 30:
            raise ValueError("请上传 0.05–30 秒、8–192 kHz、单声道或双声道的片段，推荐不超过 5 秒")
        wave = audio.read(dtype="float32", always_2d=True)
        if not np.isfinite(wave).all():
            raise ValueError("音频含有无效采样值")
        rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
        if rms < 1e-5:
            raise ValueError("音频几乎静音，无法可靠分析")
        return {"duration_seconds": audio.frames / audio.samplerate, "sample_rate": audio.samplerate, "format": audio.format,
                "channels": audio.channels, "rms": rms, "sha256": hashlib.sha256(raw).hexdigest()}


class Studio:
    def __init__(self, directory=STUDIO / "runs/tasks", cpu_python=None, gpu_python=None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cpu_python = Path(cpu_python or ROOT / ".venv-analysis/Scripts/python.exe")
        self.gpu_python = Path(gpu_python or ROOT / ".venv-generation/Scripts/python.exe")
        self.lock = threading.RLock()
        self.pools = {key: ThreadPoolExecutor(max_workers=1, thread_name_prefix=key) for key in ("recognize", "generate")}
        self.jobs = {}
        for path in self.directory.glob("*/job.json"):
            try:
                row = read_json(path)
                if not ID_PATTERN.fullmatch(row["id"]) or path.parent.name != row["id"]:
                    continue
                if row["status"] in ("queued", "running"):
                    row.update(status="interrupted", message="服务停止，任务已中断。请重新提交。")
                    save_json(path, row)
                self.jobs[row["id"]] = row
            except (ValueError, KeyError, OSError):
                pass

    def configuration(self):
        trained = STUDIO / "models/condition_v1.json"
        training = STUDIO / "runs/condition_lora_v1/training.json"
        data = STUDIO / "data/condition_v1/protocol.json"
        gpu_probe = STUDIO / "reports/gpu_environment.json"
        available = self.gpu_python.exists() and gpu_probe.exists() and read_json(gpu_probe).get("cuda_available") is True
        release = read_json(trained) if trained.exists() else None
        adapter_exists = bool(release and (ROOT / release["adapter_path"]).is_file())
        state = read_json(training) if training.exists() else {}
        pilot_training = STUDIO / "runs/cat_emotion_lora_v1/training.json"
        pilot = read_json(pilot_training) if pilot_training.exists() else {}
        pilot_config = STUDIO / "models/cat_emotion_v1.json"
        pilot_release = read_json(pilot_config) if pilot_config.exists() else None
        pilot_ready = bool(pilot_release and (ROOT / pilot_release["adapter_path"]).is_file())
        pilot_data = STUDIO / "data/cat_emotion_pilot_v1/protocol.json"
        busy = any(s.get("status") in ("loading", "training") for s in (state, pilot))
        quality_run = STUDIO / "runs/quality_v1/run.json"
        if quality_run.exists() and read_json(quality_run).get("status") in ("loading", "generating"):
            busy = True
        for directory in ("comparison_v1", "cat_emotion_comparison_v1"):
            for variant in ("base", "trained"):
                run = STUDIO / "runs" / directory / variant / "run.json"
                if run.exists() and read_json(run).get("status") in ("starting", "generating"):
                    busy = True
        if busy:
            available = False
        return {"app": "animal-sound-studio-v1", "animals": ["cat", "dog", "bird"],
                "cat_contexts": {k: v[0] for k, v in CAT_CONTEXTS.items()},
                "cat_emotions": {k: v[0] for k, v in CAT_EMOTIONS.items()}, "breeds": BREEDS,
                "arousal": AROUSAL, "valence": VALENCE,
                "recognition": {"cat": "CatMeows · PANNs", "dog": "EmotionalCanines · 验证集选择模型", "bird": "BirdNET v2.4 · 34 鸟种 / 7 类型"},
                "generation": {"base_ready": available, "trained_ready": available and adapter_exists,
                    "gpu_busy_with_experiment": busy,
                    "training_status": state.get("status", "not_started"), "step": state.get("global_step", 0),
                    "total_steps": state.get("args", {}).get("steps"), "max_duration_seconds": 5,
                    "condition_counts": condition_counts(data, state, release)},
                "cat_emotion_generation": {"base_ready": available, "trained_ready": available and pilot_ready,
                    "gpu_busy_with_experiment": busy, "training_status": pilot.get("status", "not_started"),
                    "step": pilot.get("global_step", 0), "total_steps": pilot.get("args", {}).get("steps"),
                    "condition_counts": condition_counts(pilot_data, pilot, pilot_release)},
                "limits": {"max_bytes": MAX_UPLOAD, "max_duration_seconds": 30},
                "example_ids": ["cat", "husky", "shiba", "bird"]}

    def public(self, row):
        result = {k: v for k, v in row.items() if not k.startswith("_")}
        result["record_url"] = f"/api/jobs/{row['id']}/record"
        result["audio_url"] = f"/api/jobs/{row['id']}/audio" if row.get("_audio") else None
        result["audio_extension"] = "wav" if row["kind"] == "generate" else {"WAV": "wav", "WAVEX": "wav", "RF64": "wav", "FLAC": "flac", "MP3": "mp3", "OGG": "ogg"}.get(row.get("audio_info", {}).get("format"), "wav")
        return result

    def listing(self):
        with self.lock:
            return [self.public(r) for r in sorted(self.jobs.values(), key=lambda x: x["created_at"], reverse=True)[:100]]

    def _new(self, kind, request, title, raw=None, meta=None):
        with self.lock:
            if sum(j["status"] in ("queued", "running") for j in self.jobs.values()) >= 12:
                raise RuntimeError("任务队列已满，请稍后再试")
            identity = uuid.uuid4().hex
            folder = self.directory / identity
            folder.mkdir()
            row = {"id": identity, "kind": kind, "title": title, "status": "queued", "message": "等待处理",
                   "created_at": datetime.now(timezone.utc).isoformat(), "request": dict(request)}
            if raw is not None:
                source = folder / "source.audio"
                source.write_bytes(raw)
                request = {**request, "source": str(source)}
                row.update(_audio=str(source), _audio_sha256=meta["sha256"], audio_info=meta)
            self.jobs[identity] = row
            save_json(folder / "request.json", request)
            save_json(folder / "job.json", row)
            self.pools[kind].submit(self._run, identity)
            return self.public(row)

    def recognize(self, raw, animal, breed=None, filename="录音"):
        if animal not in ("cat", "dog", "bird") or (animal == "dog" and breed not in BREEDS):
            raise ValueError("请选择猫、鸟，或明确指定犬种")
        meta = check_audio(raw)
        request = {"animal": animal, "breed": breed}
        title = {"cat": "猫的情境", "dog": "犬叫情绪评分", "bird": "鸟种与鸣叫"}[animal]
        return self._new("recognize", request, title + " · " + Path(filename).name[:100], raw, meta)

    def generate(self, payload):
        if not isinstance(payload, dict) or set(payload) - {"condition", "seed", "duration_seconds", "variant", "strength", "output_mode"}:
            raise ValueError("生成请求包含未知字段")
        job = make_job(payload.get("condition"), payload.get("seed", 101), payload.get("duration_seconds", 5))
        variant = payload.get("variant", "trained")
        if variant not in ("base", "trained", "both"):
            raise ValueError("模型选择无效")
        strength = payload.get("strength", 1.0)
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or strength not in (0, .25, .5, 1):
            raise ValueError("微调强度只支持 0、0.25、0.5、1")
        output_mode = payload.get("output_mode", "safe")
        if output_mode not in ("safe", "legacy"):
            raise ValueError("波形处理方式无效")
        pilot = "emotion" in job["condition"]
        config = self.configuration()["cat_emotion_generation" if pilot else "generation"]
        if not config["base_ready"] or (variant != "base" and not config["trained_ready"]):
            raise RuntimeError("所选生成模型尚未就绪；不会用旧音频或基础模型冒充训练结果")
        if config["condition_counts"].get(condition_id(job["condition"]), 0) < 1:
            raise ValueError("该条件组合没有训练样本")
        variants = ("base", "trained") if variant == "both" else (variant,)
        # Reserve capacity for a whole paired comparison before scheduling either side.
        with self.lock:
            if sum(j["status"] in ("queued", "running") for j in self.jobs.values()) + len(variants) > 12:
                raise RuntimeError("任务队列已满，请稍后再试")
            pair = uuid.uuid4().hex if len(variants) == 2 else None
            jobs = []
            for name in variants:
                path = STUDIO / "models" / ("base.json" if name == "base" else "cat_emotion_v1.json" if pilot else "condition_v1.json")
                request = {"condition": job["condition"], "seed": job["seed"], "duration_seconds": job["duration_seconds"],
                           "variant": name, "pair_id": pair, "config": str(path), "strength": strength if name != "base" else 0,
                           "output_mode": output_mode}
                jobs.append(self._new("generate", request, label(job["condition"]) + (" · 训练前" if name == "base" else f" · 微调强度 {strength:g}")))
            return jobs

    def _run(self, identity):
        folder = self.directory / identity
        with self.lock:
            row = self.jobs[identity]
            row.update(status="running", message="正在载入模型并处理声音")
            save_json(folder / "job.json", row)
        try:
            env = os.environ.copy()
            env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            if row["kind"] == "recognize":
                env["CUDA_VISIBLE_DEVICES"] = ""
            python = self.cpu_python if row["kind"] == "recognize" else self.gpu_python
            with (folder / "worker.log").open("w", encoding="utf-8") as log:
                done = subprocess.run([str(python), str(STUDIO / "worker.py"), "--kind", row["kind"],
                                       "--request", str(folder / "request.json"), "--output", str(folder / "result.json")],
                                      cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900, check=False)
            if done.returncode:
                error = (folder / "worker.log").read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(error.strip().splitlines()[-1][:400] if error.strip() else "模型运行失败")
            result = read_json(folder / "result.json")
            with self.lock:
                if row["kind"] == "generate":
                    audio = Path(result["audio"]).resolve()
                    if not audio.is_relative_to(folder) or digest(audio) != result["audio_sha256"]:
                        raise ValueError("生成文件校验失败")
                    row.update(_audio=str(audio), _audio_sha256=result["audio_sha256"],
                               result={"metrics": result["metrics"], "note": ("保留波形形状并留出播放余量。" if row["request"].get("output_mode", "safe") == "safe" else "沿用旧截断处理，供对照试听。") + "条件符合度和自然度需要核听；原始输出已另存。"})
                else:
                    row["result"] = {"summary": result["summary"], "note": result["note"]}
                row.update(status="completed", message="处理完成")
        except Exception as exc:
            with self.lock:
                row.update(status="failed", message=str(exc)[:500])
        finally:
            with self.lock:
                row["finished_at"] = datetime.now(timezone.utc).isoformat()
                save_json(folder / "job.json", row)

    def audio(self, identity):
        with self.lock:
            row = self.jobs[identity]
            path = Path(row["_audio"]).resolve()
            if not path.is_relative_to(self.directory / identity) or digest(path) != row["_audio_sha256"]:
                raise ValueError("音频文件已改变")
            return path

    def example(self, name):
        if name == "cat":
            with zipfile.ZipFile(ROOT / "data/catmeows_research/dataset.zip") as archive:
                return archive.read("dataset/B_ANI01_MC_FN_SIM01_101.wav"), "cat", None
        if name in BREEDS:
            return (ROOT / f"data/emotionalcanines_research/{name}/test/{name}_test_00000.wav").read_bytes(), "dog", name
        if name == "bird":
            return (ROOT / "bird-call-lab/data/ceb/crops/CEB-XC817770-ann14572.flac").read_bytes(), "bird", None
        raise ValueError("未知示例")

    def close(self):
        for pool in self.pools.values():
            pool.shutdown(wait=True, cancel_futures=True)


def make_server(studio, port=8768):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def send(self, status, value, mime="application/json; charset=utf-8", headers=None):
            raw = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; media-src 'self' blob:; img-src 'self' data:; frame-ancestors 'none'; connect-src 'self'")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(raw)

        def trusted(self):
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host") not in allowed:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin in {"http://" + host for host in allowed}

        def do_GET(self):
            if not self.trusted():
                return self.send(403, {"error": "仅允许本机页面访问"})
            path = urlsplit(self.path).path
            try:
                if path in ("/", "/app.js", "/style.css"):
                    name = "index.html" if path == "/" else path[1:]
                    return self.send(200, (STUDIO / "web" / name).read_bytes(),
                                     {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8", "style.css": "text/css; charset=utf-8"}[name])
                if path == "/api/config":
                    return self.send(200, studio.configuration())
                if path == "/api/jobs":
                    return self.send(200, {"jobs": studio.listing()})
                if path == "/api/quality":
                    report = STUDIO / "reports/quality_v1/comparison.json"
                    if report.exists():
                        return self.send(200, read_json(report))
                    run = STUDIO / "runs/quality_v1/run.json"
                    current = read_json(run) if run.exists() else {}
                    return self.send(200, {"status": current.get("status", "not_started"),
                                          "completed": len(current.get("completed_jobs", [])), "total": 248})
                if match := re.fullmatch(r"/api/quality/audio/([a-zA-Z0-9_-]+)/(s000|s025|s050|s100)/(safe|legacy)", path):
                    group_id, strength, processing = match.groups()
                    report = read_json(STUDIO / "reports/quality_v1/comparison.json")
                    groups = [g for g in report["groups"] if g["id"] == group_id]
                    if len(groups) != 1:
                        raise KeyError("Unknown quality group")
                    item = groups[0]["variants"][strength + "_" + processing]
                    audio = (STUDIO / item["relative_path"]).resolve()
                    if not audio.is_relative_to((STUDIO / "runs/quality_v1/listening").resolve()) or digest(audio) != item["sha256"]:
                        raise ValueError("试听音频校验失败")
                    return self.send(200, audio.read_bytes(), "audio/wav")
                if path in ("/api/comparison", "/api/cat-emotion-comparison"):
                    report = STUDIO / "reports" / ("comparison.json" if path == "/api/comparison" else "cat_emotion_comparison.json")
                    return self.send(200, read_json(report) if report.exists() else {"status": "not_completed"})
                if match := re.fullmatch(r"/api/(comparison|cat-emotion-comparison)/audio/([a-zA-Z0-9_-]+)/(base|trained)", path):
                    profile, pair_id, variant = match.groups()
                    report = read_json(STUDIO / "reports" / ("comparison.json" if profile == "comparison" else "cat_emotion_comparison.json"))
                    pairs = [row for row in report["pairs"] if row["id"] == pair_id]
                    if len(pairs) != 1:
                        raise KeyError("Unknown comparison")
                    item = pairs[0][variant]
                    audio = (STUDIO / item["relative_path"]).resolve()
                    if not audio.is_relative_to(STUDIO / "runs") or digest(audio) != item["sha256"]:
                        raise ValueError("对照音频校验失败")
                    return self.send(200, audio.read_bytes(), "audio/wav")
                if match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})(?:/(audio|record))?", path):
                    identity, action = match.groups()
                    with studio.lock:
                        row = studio.public(studio.jobs[identity])
                    if action == "audio":
                        file = studio.audio(identity)
                        raw = file.read_bytes()
                        import soundfile as sf
                        fmt = sf.info(file).format
                        mime = {"WAV": "audio/wav", "WAVEX": "audio/wav", "RF64": "audio/wav", "FLAC": "audio/flac", "OGG": "audio/ogg", "MP3": "audio/mpeg"}.get(fmt, "application/octet-stream")
                        headers = {"Accept-Ranges": "bytes"}
                        requested = self.headers.get("Range")
                        if requested:
                            found = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
                            if not found:
                                return self.send(416, b"", mime, {"Content-Range": f"bytes */{len(raw)}"})
                            start = int(found[1]); end = int(found[2]) if found[2] else len(raw) - 1
                            if start >= len(raw) or end < start:
                                return self.send(416, b"", mime, {"Content-Range": f"bytes */{len(raw)}"})
                            end = min(end, len(raw) - 1)
                            headers["Content-Range"] = f"bytes {start}-{end}/{len(raw)}"
                            return self.send(206, raw[start:end + 1], mime, headers)
                        return self.send(200, raw, mime, headers)
                    if action == "record":
                        file = studio.directory / identity / "result.json"
                        return self.send(200, {"job": row, "model_output": read_json(file) if file.exists() else None},
                                         headers={"Content-Disposition": f'attachment; filename="{identity}.json"'})
                    return self.send(200, row)
                return self.send(404, {"error": "页面不存在"})
            except KeyError:
                return self.send(404, {"error": "任务不存在"})
            except (ValueError, OSError) as exc:
                return self.send(400, {"error": str(exc)})

        def do_POST(self):
            if not self.trusted():
                return self.send(403, {"error": "仅允许本机页面提交"})
            url = urlsplit(self.path)
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("不支持分块上传")
                length = int(self.headers.get("Content-Length", "-1"))
                limit = MAX_UPLOAD if url.path == "/api/recognize" else 8192
                if not 0 <= length <= limit:
                    return self.send(413, {"error": "请求大小无效或超出限制"})
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("上传未完成")
                if url.path == "/api/recognize":
                    params = parse_qs(url.query)
                    row = studio.recognize(body, params.get("animal", [None])[0], params.get("breed", [None])[0], params.get("filename", ["录音"])[0])
                    return self.send(202, {"jobs": [row]})
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("请求必须是对象")
                if url.path == "/api/generate":
                    return self.send(202, {"jobs": studio.generate(payload)})
                if url.path == "/api/example":
                    raw, animal, breed = studio.example(payload.get("id"))
                    return self.send(202, {"jobs": [studio.recognize(raw, animal, breed, "示例") ]})
                if url.path == "/api/analyze-generated":
                    identity = payload.get("id")
                    if not isinstance(identity, str) or not ID_PATTERN.fullmatch(identity):
                        raise ValueError("无效任务编号")
                    with studio.lock:
                        source = studio.jobs[identity]
                        if source["kind"] != "generate" or source["status"] != "completed":
                            raise ValueError("请选择已生成的音频")
                        condition = source["request"]["condition"]
                    return self.send(202, {"jobs": [studio.recognize(studio.audio(identity).read_bytes(), condition["animal"], condition.get("breed"), "生成声音复核")]})
                return self.send(404, {"error": "接口不存在"})
            except (ValueError, TypeError, OSError) as exc:
                return self.send(400, {"error": str(exc)})
            except KeyError:
                return self.send(404, {"error": "任务不存在或参数不完整"})
            except RuntimeError as exc:
                return self.send(503, {"error": str(exc)})

        def log_message(self, fmt, *args):
            print(fmt % args, flush=True)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    studio = Studio()
    server = make_server(studio, args.port)
    address = f"http://127.0.0.1:{server.server_port}"
    print("Animal Sound Studio: " + address, flush=True)
    if not args.no_browser:
        import webbrowser
        webbrowser.open(address)
    try:
        server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        studio.close()


if __name__ == "__main__":
    main()

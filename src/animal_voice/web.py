"""Local, serial generation service. No model is imported or loaded here.

Trusted executor contract::

    executor(job, artifact_dir, progress, cancel_event) -> {
        "audio_path": "output.wav",  # relative to artifact_dir
        "metrics": {...}, "model": {...}
    }

The executor owns model lifetime and creates artifact_dir when needed. It should
load its model once, lazily on the first job, and report loading through
``progress(message, fraction=None)``. The service calls it from one worker only.
No request can supply an executable, model path, output path, or shell command.
"""

from collections import OrderedDict
from copy import deepcopy
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import importlib.util
import io
import json
import math
from pathlib import Path
import queue
import re
import struct
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

from .benchmark import LABELS, SCENARIOS, validate_jobs
from .common import file_hash, object_hash, safe_data_path, write_json


DEMO_LABELS = LABELS + (("songbird", "bird", "songbirds chirping"),)
LABEL_NAMES = dict(zip((item[0] for item in LABELS), (
    "狗", "猫", "牛", "羊", "猪", "马", "乌鸦", "公鸡", "鸭", "蛙", "蟋蟀", "蝉"
)))
LABEL_NAMES["songbird"] = "鸟鸣（泛指）"
LABEL_NAMES["generic_bird"] = "鸟鸣（泛指）"
GROUP_NAMES = {"bird": "鸟类", "mammal": "哺乳动物", "amphibian": "两栖动物", "insect": "昆虫"}
SCENARIO_NAMES = {"single": "一次声段", "repeated": "快速重复", "spaced": "留有间隔", "fading": "逐渐变轻"}
ACTIVE_STATUSES = {"queued", "running"}
JOB_PATTERN = re.compile(r"(?:web|history)-[a-f0-9]{24,32}\Z")


class ServiceUnavailable(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def make_web_job(payload, *, max_duration_seconds=10):
    if not isinstance(payload, dict):
        raise ValueError("请求必须是 JSON 对象")
    allowed = {"label", "scenario", "description", "duration_seconds", "seed"}
    if set(payload) - allowed:
        raise ValueError("请求含不支持的参数；不能指定文件路径、模型路径或命令")
    labels = {label: (group, sound) for label, group, sound in DEMO_LABELS}
    label = payload.get("label")
    scenario = payload.get("scenario", "single")
    if not isinstance(label, str) or label not in labels:
        raise ValueError("请选择支持的动物声音类别")
    templates = dict(SCENARIOS)
    if not isinstance(scenario, str) or scenario not in templates:
        raise ValueError("请选择支持的发声方式")
    description = payload.get("description", "")
    if not isinstance(description, str) or len(description) > 400:
        raise ValueError("补充描述最多 400 个字符")
    if any(ord(char) < 32 and char not in "\n\t" for char in description):
        raise ValueError("补充描述含无效控制字符")
    group, sound = labels[label]
    prompt = templates[scenario].format(sound=sound)
    if description.strip():
        prompt += " Additional sound characteristics: " + description.strip()
    job = {
        "benchmark_version": "animal-voice-web-v1",
        "job_id": "web-" + uuid.uuid4().hex,
        "label": label,
        "animal_group": group,
        "scenario": scenario,
        "prompt": prompt,
        "duration_seconds": payload.get("duration_seconds", 5),
        "seed": payload.get("seed", 17),
    }
    validate_jobs([job])
    if job["duration_seconds"] > max_duration_seconds:
        raise ValueError(f"当前服务最长支持 {max_duration_seconds:g} 秒生成")
    request = {key: job[key] for key in ("label", "scenario", "duration_seconds", "seed")}
    request["description"] = description.strip()
    return job, request


def inspect_wav(path, expected_duration=None, *, max_duration_seconds=10, max_bytes=64 * 1024 * 1024):
    """Validate real PCM/FLOAT WAV without requiring a model or soundfile.

    This checks file integrity, not species identity or perceptual quality.
    The independent evaluation module adds acoustic metrics when installed.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < 44 or size > max_bytes:
        raise ValueError("音频文件为空、过小或超出短音频大小限制")
    fmt = None
    data_offset = data_size = None
    with path.open("rb") as stream:
        header = stream.read(12)
        if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError("结果不是支持的 RIFF WAV 文件")
        while stream.tell() + 8 <= size:
            chunk_id, chunk_size = struct.unpack("<4sI", stream.read(8))
            start = stream.tell()
            if start + chunk_size > size:
                raise ValueError("WAV 数据不完整")
            if chunk_id == b"fmt ":
                if chunk_size < 16 or chunk_size > 4096:
                    raise ValueError("WAV 格式头异常")
                fmt = stream.read(chunk_size)
            elif chunk_id == b"data":
                data_offset, data_size = start, chunk_size
            stream.seek(start + chunk_size + (chunk_size % 2))
        if fmt is None or data_offset is None:
            raise ValueError("WAV 缺少格式或音频数据")
        encoding, channels, sample_rate, byte_rate, align, bits = struct.unpack("<HHIIHH", fmt[:16])
        if encoding == 65534 and len(fmt) >= 40:
            encoding = struct.unpack("<H", fmt[24:26])[0]
        if encoding not in (1, 3) or not 1 <= channels <= 8 or not 8000 <= sample_rate <= 384000:
            raise ValueError("WAV 编码、声道或采样率不受支持")
        if bits not in (8, 16, 24, 32, 64) or align != channels * bits // 8 or byte_rate != align * sample_rate:
            raise ValueError("WAV 采样格式不一致")
        if data_size == 0 or data_size % align:
            raise ValueError("WAV 音频数据为空或不完整")
        frames = data_size // align
        duration = frames / sample_rate
        if not 0 < duration <= max_duration_seconds + .05:
            raise ValueError(f"结果音频时长超出 {max_duration_seconds:g} 秒范围")
        if expected_duration is not None and abs(duration - expected_duration) > .05:
            raise ValueError("结果音频时长与请求不符")
        if encoding == 3:
            if bits not in (32, 64):
                raise ValueError("FLOAT WAV 位深无效")
            stream.seek(data_offset)
            remaining = data_size
            while remaining:
                raw = stream.read(min(65536, remaining))
                if not raw or not all(math.isfinite(value[0]) for value in struct.iter_unpack("<f" if bits == 32 else "<d", raw)):
                    raise ValueError("音频含 NaN 或无穷数值，或数据不完整")
                remaining -= len(raw)
    return {"sample_rate": sample_rate, "channels": channels, "frames": frames,
            "duration_seconds": duration, "finite": True, "sha256": file_hash(path)}


def evaluate_output(path, duration):
    metrics = inspect_wav(path, duration, max_duration_seconds=duration)
    try:
        from .evaluation import analyze_audio_file
        if importlib.util.find_spec("soundfile") is None:
            raise ImportError("soundfile is unavailable")
        measured = analyze_audio_file(path, expected_duration=duration)
        if not measured.get("finite", True):
            raise ValueError("独立检查发现音频含非有限值")
        metrics.update(measured)
        metrics["evaluation_status"] = "measured"
    except ImportError:
        metrics["evaluation_status"] = "basic_only"
        metrics["evaluation_note"] = "已核验真实音频格式和时长；完整声学评测依赖未安装。"
    return metrics


class JobService:
    def __init__(self, data_dir, *, executor=None, history_dir=None, model_info=None, max_pending=8, max_duration_seconds=10):
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.history_dir = Path(history_dir).resolve() if history_dir else None
        self.executor = executor
        self.model_info = model_info or {}
        self.max_pending = max_pending
        if isinstance(max_duration_seconds, bool) or not isinstance(max_duration_seconds, (int, float)) or not math.isfinite(max_duration_seconds) or not 1 <= max_duration_seconds <= 120:
            raise ValueError("服务生成时长上限必须在 1 到 120 秒之间")
        self.max_duration_seconds = max_duration_seconds
        self._lock = threading.RLock()
        self._jobs = OrderedDict()
        self._audio_paths = {}
        self._cancel_events = {}
        self._queue = queue.Queue()
        self._closed = False
        self._last_history_refresh = 0.
        self._history_signatures = {}
        self._load_saved_jobs()
        self.refresh_history(force=True)
        self._worker = threading.Thread(target=self._work, name="animal-voice-serial-worker", daemon=True)
        self._worker.start()

    def _save(self, record):
        write_json(self.data_dir / record["id"] / "job.json", record)

    def _load_saved_jobs(self):
        for path in self.data_dir.glob("web-*/job.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                identity = record["id"]
                if not JOB_PATTERN.fullmatch(identity) or path.parent.name != identity:
                    continue
                if record.get("status") in ACTIVE_STATUSES:
                    record.update(status="interrupted", message="服务曾停止；请重试创建新任务。", finished_at=utc_now(), progress=None)
                    self._save(record)
                if record.get("status") == "completed":
                    audio = safe_data_path(path.parent / "output", record["_audio_relative"])
                    metrics = inspect_wav(audio, record["task"]["duration_seconds"], max_duration_seconds=max(10, record["task"]["duration_seconds"]))
                    if metrics["sha256"] != record.get("metrics", {}).get("sha256"):
                        raise ValueError("历史音频摘要不符")
                    self._audio_paths[identity] = audio
                self._jobs[identity] = record
            except (ValueError, OSError, KeyError, TypeError):
                # Corrupt history is never advertised as a successful result.
                continue

    def refresh_history(self, *, force=False):
        if self.history_dir is None or not self.history_dir.exists():
            return
        with self._lock:
            if not force and time.monotonic() - self._last_history_refresh < 5:
                return
            self._last_history_refresh = time.monotonic()
            for path in sorted(self.history_dir.rglob("run.json")):
                try:
                    if not path.resolve().is_relative_to(self.history_dir) or path.resolve().is_relative_to(self.data_dir):
                        continue
                    signature = (path.stat().st_mtime_ns, path.stat().st_size)
                    if self._history_signatures.get(str(path)) == signature:
                        continue
                    source = json.loads(path.read_text(encoding="utf-8"))
                    if source.get("schema_version") != "animal-voice-run-v1":
                        continue
                    if source.get("plan_sha256") and source["plan_sha256"] != object_hash(source.get("plan")):
                        continue
                    tasks = {item["job_id"]: item for item in source.get("plan", {}).get("jobs", [])}
                    for done in source.get("completed_jobs", []):
                        task = tasks.get(done.get("job_id"))
                        if not task:
                            continue
                        audio = safe_data_path(path.parent, done["path"])
                        measured = inspect_wav(audio, task["duration_seconds"], max_duration_seconds=max(10, task["duration_seconds"]))
                        if done.get("sha256") != measured["sha256"]:
                            continue
                        import hashlib
                        identity = "history-" + hashlib.sha256((str(path.relative_to(self.history_dir)) + ":" + task["job_id"]).encode()).hexdigest()[:24]
                        config = source.get("plan", {}).get("config", {})
                        record = {
                            "id": identity, "status": "completed", "source": "run_record",
                            "created_at": source.get("started_at_utc"), "started_at": source.get("started_at_utc"),
                            "finished_at": source.get("finished_at_utc"), "progress": 1.,
                            "message": "从真实模型运行记录载入。", "task": task,
                            "request": {**{key: task[key] for key in ("label", "scenario", "duration_seconds", "seed")}, "description": ""},
                            "metrics": {**done, **measured, "evaluation_status": "run_record", "evaluation_note": "文件指标来自真实运行记录；听感及类别正确性尚需独立评估。"},
                            "model": {key: config.get(key) for key in ("backend", "model_id", "revision", "experiment_name", "num_inference_steps", "guidance_scale")},
                            "cancel_requested": False,
                        }
                        self._jobs[identity] = record
                        self._audio_paths[identity] = audio
                    self._history_signatures[str(path)] = signature
                except (OSError, ValueError, KeyError, TypeError):
                    continue

    def configuration(self):
        return {
            "schema_version": "animal-voice-web-v1", "executor_ready": self.executor is not None and not self._closed,
            "model": self.model_info, "max_pending": self.max_pending,
            "limits": {"min_duration_seconds": 1, "max_duration_seconds": self.max_duration_seconds, "max_description_length": 400, "max_seed": 2**32 - 1},
            "duration_presets_seconds": [value for value in (5, 30, 60, 120) if value <= self.max_duration_seconds],
            "labels": [{"id": label, "name": LABEL_NAMES[label], "group": group, "group_name": GROUP_NAMES[group], "sound": sound} for label, group, sound in DEMO_LABELS],
            "scenarios": [{"id": key, "name": SCENARIO_NAMES[key], "template": template} for key, template in SCENARIOS],
        }

    def _public(self, record):
        result = deepcopy({key: value for key, value in record.items() if not key.startswith("_")})
        identity = record["id"]
        result["audio_url"] = f"/api/jobs/{identity}/audio" if identity in self._audio_paths and record["status"] == "completed" else None
        result["record_url"] = f"/api/jobs/{identity}/record"
        result["can_cancel"] = record["status"] in ACTIVE_STATUSES and not record.get("cancel_requested", False)
        result["model_filter_id"] = self._model_filter_id(record)
        return result

    @staticmethod
    def _model_filter_id(record):
        model = record.get("model", {})
        return object_hash({key: model.get(key) for key in ("backend", "model_id", "experiment_name", "num_inference_steps", "guidance_scale")})[:16]

    def list_jobs(self):
        return self.job_listing()["jobs"]

    def job_listing(self, *, model_filter=None, label_filter=None, seed_filter=None):
        if model_filter is not None and not re.fullmatch(r"[a-f0-9]{16}", model_filter):
            raise ValueError("模型筛选值无效")
        if label_filter is not None and (not isinstance(label_filter, str) or len(label_filter) > 80):
            raise ValueError("动物筛选值无效")
        if seed_filter is not None and (isinstance(seed_filter, bool) or not isinstance(seed_filter, int) or not 0 <= seed_filter < 2**32):
            raise ValueError("种子筛选值无效")
        self.refresh_history()
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda row: row.get("created_at") or "", reverse=True)
            groups, labels = OrderedDict(), OrderedDict()
            matching = []
            for row in ordered:
                group_id, model = self._model_filter_id(row), row.get("model", {})
                if group_id not in groups:
                    groups[group_id] = {"id": group_id, **{key: model.get(key) for key in ("backend", "model_id", "experiment_name", "num_inference_steps", "guidance_scale")}, "count": 0}
                groups[group_id]["count"] += 1
                label = row["task"]["label"]
                labels.setdefault(label, {"id": label, "name": LABEL_NAMES.get(label, label), "count": 0})["count"] += 1
                if model_filter is not None and group_id != model_filter or label_filter is not None and label != label_filter or seed_filter is not None and row["task"]["seed"] != seed_filter:
                    continue
                matching.append(row)
            jobs = [self._public(row) for row in matching[:200]]
            return {"jobs": jobs, "summary": {
                "total_jobs": len(ordered), "displayed_jobs": len(jobs), "limit": 200,
                "completed_audio": sum(row["status"] == "completed" and row["id"] in self._audio_paths for row in ordered),
                "active_jobs": sum(row["status"] in ACTIVE_STATUSES for row in ordered),
            }, "filter_summary": {"matching_jobs": len(matching)}, "filters": {"models": list(groups.values()), "labels": list(labels.values())}}

    def get_job(self, identity):
        with self._lock:
            if identity not in self._jobs:
                raise KeyError("任务不存在")
            return self._public(self._jobs[identity])

    def create_job(self, payload):
        task, request = make_web_job(payload, max_duration_seconds=self.max_duration_seconds)
        with self._lock:
            if self.executor is None or self._closed:
                raise ServiceUnavailable("当前可浏览并试听已生成的结果，启动生成服务后可创建声音。")
            if sum(row["status"] in ACTIVE_STATUSES for row in self._jobs.values()) >= self.max_pending:
                raise ServiceUnavailable("等待队列已满，请在当前任务完成后重试。")
            identity = task["job_id"]
            record = {
                "id": identity, "source": "web", "status": "queued", "created_at": utc_now(),
                "started_at": None, "finished_at": None, "progress": None,
                "message": "已加入队列；任务按顺序执行。", "task": task, "request": request,
                "metrics": {}, "model": deepcopy(self.model_info), "cancel_requested": False,
            }
            self._jobs[identity] = record
            self._cancel_events[identity] = threading.Event()
            self._save(record)
            self._queue.put(identity)
            return self._public(record)

    def cancel_job(self, identity):
        with self._lock:
            if identity not in self._jobs:
                raise KeyError("任务不存在")
            record = self._jobs[identity]
            if record["status"] not in ACTIVE_STATUSES:
                raise ValueError("该任务已经结束")
            self._cancel_events[identity].set()
            record["cancel_requested"] = True
            if record["status"] == "queued":
                record.update(status="cancelled", finished_at=utc_now(), message="已取消排队任务。", progress=None)
            else:
                record["message"] = "已请求取消；等待当前推理安全结束。"
            self._save(record)
            return self._public(record)

    def audio_path(self, identity):
        with self._lock:
            record = self._jobs.get(identity)
            if not record or record["status"] != "completed" or identity not in self._audio_paths:
                raise KeyError("任务没有可播放的真实音频")
            path = self._audio_paths[identity]
            allowed = [self.data_dir] + ([self.history_dir] if self.history_dir else [])
            if not any(path.resolve().is_relative_to(root) for root in allowed) or not path.is_file():
                raise KeyError("音频文件已不存在或超出允许目录")
            if file_hash(path) != record.get("metrics", {}).get("sha256"):
                raise KeyError("音频文件已改变，不能作为原记录播放")
            return path

    def _work(self):
        while True:
            identity = self._queue.get()
            if identity is None:
                self._queue.task_done()
                return
            try:
                with self._lock:
                    record = self._jobs[identity]
                    event = self._cancel_events[identity]
                    if record["status"] != "queued" or event.is_set():
                        continue
                    record.update(status="running", started_at=utc_now(), message="正在准备生成；首次任务可能需要加载模型。")
                    self._save(record)
                    task = deepcopy(record["task"])
                def progress(message, fraction=None):
                    if not isinstance(message, str):
                        raise ValueError("进度说明必须是字符串")
                    if fraction is not None and (isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 <= fraction <= 1):
                        raise ValueError("进度比例必须在 0 与 1 之间，未知时传 None")
                    with self._lock:
                        if not event.is_set():
                            record.update(message=message[:500], progress=fraction)
                            self._save(record)
                started = time.perf_counter()
                artifact_dir = self.data_dir / identity / "output"
                result = self.executor(task, artifact_dir, progress, event)
                if event.is_set():
                    with self._lock:
                        record.update(status="cancelled", message="任务已取消。", progress=None)
                    continue
                if not isinstance(result, dict) or not isinstance(result.get("audio_path"), str):
                    raise ValueError("执行器未返回真实音频路径")
                audio = safe_data_path(artifact_dir, result["audio_path"])
                if audio.suffix.lower() != ".wav" or not audio.is_file():
                    raise ValueError("执行器没有生成可用的 WAV 文件")
                progress("生成结束，正在核验音频文件与客观指标。")
                measured = evaluate_output(audio, task["duration_seconds"])
                supplied = result.get("metrics", {})
                model = result.get("model", self.model_info)
                if not isinstance(supplied, dict) or not isinstance(model, dict):
                    raise ValueError("执行器的 metrics 和 model 必须是 JSON 对象")
                model = {**self.model_info, **model}
                metrics = {**supplied, **measured, "service_elapsed_seconds": time.perf_counter() - started}
                json.dumps({"metrics": metrics, "model": model}, allow_nan=False)
                with self._lock:
                    if event.is_set():
                        record.update(status="cancelled", message="任务已取消。", progress=None)
                    else:
                        record.update(status="completed", message="生成完成。客观文件检查不等于听感质量通过。", progress=1., metrics=metrics, model=model, _audio_relative=result["audio_path"])
                        self._audio_paths[identity] = audio
            except Exception as exc:
                with self._lock:
                    record.update(status="cancelled" if event.is_set() else "failed", message="任务已取消。" if event.is_set() else "生成失败；没有可用结果。", error=f"{type(exc).__name__}: {exc}"[:2000], progress=None)
            finally:
                with self._lock:
                    if record["status"] not in ACTIVE_STATUSES:
                        record["finished_at"] = record.get("finished_at") or utc_now()
                    self._save(record)
                self._queue.task_done()

    def close(self, timeout=5):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for identity, event in self._cancel_events.items():
                if self._jobs[identity]["status"] in ACTIVE_STATUSES:
                    self.cancel_job(identity)
            self._queue.put(None)
        self._worker.join(timeout=timeout)


ANNOTATION_PATTERN = re.compile(r"annotation-[a-f0-9]{32}\Z")
EVENT_CATEGORIES = {"animal", "environment", "human", "music", "unknown", "silence"}


def validate_events(events, duration):
    """Validate editable intervals; overlap is intentional and never collapsed."""
    if not isinstance(events, list) or len(events) > 2000:
        raise ValueError("标签必须为列表，每条音频最多 2000 个声段")
    normalized, identities = [], set()
    for event in events:
        if not isinstance(event, dict) or set(event) - {"id", "start_seconds", "end_seconds", "label", "display_name", "category"}:
            raise ValueError("标签字段不受支持")
        identity = event.get("id")
        if not isinstance(identity, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", identity) or identity in identities:
            raise ValueError("标签 ID 无效或重复")
        identities.add(identity)
        start, end = event.get("start_seconds"), event.get("end_seconds")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in (start, end)) or not 0 <= start < end <= duration:
            raise ValueError("声段需满足 0 ≤ 开始时间 < 结束时间 ≤ 音频时长")
        text = {}
        for field in ("label", "display_name"):
            value = event.get(field, event.get("label", ""))
            if not isinstance(value, str) or not value.strip() or len(value) > 100 or any(ord(char) < 32 for char in value):
                raise ValueError("标签名称须为 1–100 个不含控制字符的文字")
            text[field] = value.strip()
        category = event.get("category")
        if category not in EVENT_CATEGORIES:
            raise ValueError("标签类别不受支持")
        normalized.append({"id": identity, "start_seconds": start, "end_seconds": end, **text, "category": category})
    return sorted(normalized, key=lambda item: (item["start_seconds"], item["end_seconds"], item["id"]))


class AnnotationService:
    """Bounded local uploads and one CPU annotation worker, independent of generation."""

    def __init__(self, data_dir, *, processor=None, capabilities=None, max_bytes=100 * 1024 * 1024, max_duration_seconds=300, max_pending=4):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 44 <= max_bytes <= 100 * 1024 * 1024:
            raise ValueError("上传大小上限需为 44 字节至 100 MB 的整数")
        if isinstance(max_duration_seconds, bool) or not isinstance(max_duration_seconds, (int, float)) or not math.isfinite(max_duration_seconds) or not 0 < max_duration_seconds <= 300:
            raise ValueError("上传音频时长上限须大于 0 且不超过 300 秒")
        if isinstance(max_pending, bool) or not isinstance(max_pending, int) or not 1 <= max_pending <= 8:
            raise ValueError("标注等待队列大小须为 1–8")
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.processor, self.max_bytes, self.max_duration_seconds = processor, max_bytes, max_duration_seconds
        self.max_pending = max_pending
        self.capabilities = capabilities or {"formats": ["wav"]}
        if not isinstance(self.capabilities.get("formats"), list) or not self.capabilities["formats"] or any(value not in {"wav", "flac", "ogg", "mp3"} for value in self.capabilities["formats"]):
            raise ValueError("标注支持格式配置无效")
        decoded_samples = self.capabilities.get("max_decoded_samples", 60_000_000)
        if isinstance(decoded_samples, bool) or not isinstance(decoded_samples, int) or not 1 <= decoded_samples <= 60_000_000:
            raise ValueError("解码采样点数量上限无效")
        self.max_playback_bytes = max(self.max_bytes, min(256 * 1024 * 1024, decoded_samples * 4 + 8192))
        self._records, self._events = OrderedDict(), {}
        self._lock, self._queue, self._closed = threading.RLock(), queue.Queue(), False
        for path in self.data_dir.glob("annotation-*/job.json"):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                if not ANNOTATION_PATTERN.fullmatch(row["id"]) or path.parent.name != row["id"] or not path.resolve().is_relative_to(self.data_dir):
                    continue
                if row["status"] in ACTIVE_STATUSES | {"uploading"}:
                    row.update(status="interrupted", message="服务曾停止，请重新上传音频。", finished_at=utc_now())
                    self._save(row)
                if row["status"] == "completed":
                    audio = safe_data_path(path.parent / "output", row["_audio_relative"])
                    if file_hash(audio) != row["playback_sha256"]:
                        continue
                self._records[row["id"]] = row
            except (OSError, ValueError, KeyError, TypeError):
                continue
        self._worker = threading.Thread(target=self._work, name="animal-voice-annotation-worker", daemon=True)
        self._worker.start()

    def configuration(self):
        return {**self.capabilities, "enabled": self.processor is not None and not self._closed,
                "max_bytes": self.max_bytes, "max_duration_seconds": self.max_duration_seconds,
                "max_playback_bytes": self.max_playback_bytes,
                "max_pending": self.max_pending, "max_events": 2000,
                "processing_location": "当前工作台所在的本机或学校服务器；不会向第三方服务发送音频"}

    def _save(self, row):
        write_json(self.data_dir / row["id"] / "job.json", row)

    def _public(self, row):
        result = deepcopy({key: value for key, value in row.items() if not key.startswith("_")})
        identity = row["id"]
        result["audio_url"] = f"/api/annotations/{identity}/audio" if row["status"] == "completed" else None
        result["can_cancel"] = row["status"] in ACTIVE_STATUSES and not row.get("cancel_requested")
        result["json_url"] = f"/api/annotations/{identity}/export.json"
        result["csv_url"] = f"/api/annotations/{identity}/export.csv"
        return result

    def listing(self):
        with self._lock:
            ordered = sorted(self._records.values(), key=lambda row: row["created_at"], reverse=True)
            # Event arrays are fetched only for the selected record.
            jobs = [{key: value for key, value in self._public(row).items() if key not in {"analysis", "events"}} for row in ordered[:100]]
            return {"jobs": jobs, "total_jobs": len(ordered), "limit": 100}

    def get(self, identity):
        with self._lock:
            if identity not in self._records:
                raise KeyError("标注任务不存在")
            return self._public(self._records[identity])

    def upload(self, stream, length, filename):
        if not isinstance(filename, str) or not 1 <= len(filename) <= 180 or any(char in filename for char in '/\\:\x00') or any(ord(char) < 32 for char in filename) or filename in {".", ".."}:
            raise ValueError("音频文件名无效")
        suffix = Path(filename).suffix.lower()
        formats = self.capabilities.get("formats", ["wav"])
        if suffix.lstrip(".") not in formats:
            raise ValueError("当前支持格式：" + "、".join(str(item).upper() for item in formats))
        if isinstance(length, bool) or not isinstance(length, int) or not 12 <= length <= self.max_bytes:
            raise ValueError(f"文件大小须在 12 字节至 {self.max_bytes // (1024 * 1024)} MB 之间")
        with self._lock:
            if not self.processor or self._closed:
                raise ServiceUnavailable("音频标注服务当前未启用")
            if sum(row["status"] in ACTIVE_STATUSES | {"uploading"} for row in self._records.values()) >= self.max_pending:
                raise ServiceUnavailable("音频分析队列已满，请稍后上传")
            identity = "annotation-" + uuid.uuid4().hex
            row = {"id": identity, "status": "uploading", "filename": filename, "uploaded_bytes": length,
                   "created_at": utc_now(), "message": "正在接收音频", "progress": None, "revision": 0,
                   "events": [], "cancel_requested": False, "_source_relative": "input" + suffix}
            self._records[identity], self._events[identity] = row, threading.Event()
            self._save(row)
        source = safe_data_path(self.data_dir / identity, row["_source_relative"])
        try:
            remaining = length
            with source.open("xb") as output:
                while remaining:
                    chunk = stream.read(min(65536, remaining))
                    if not chunk:
                        raise ValueError("上传中断，文件内容不完整")
                    output.write(chunk)
                    remaining -= len(chunk)
            with self._lock:
                row.update(status="queued", message="已接收音频；等待本地解码与分析。")
                self._save(row)
                self._queue.put(identity)
                return self._public(row)
        except Exception as exc:
            # This exact file was allocated by this request; no user path is deleted.
            source.unlink(missing_ok=True)
            with self._lock:
                row.update(status="failed", message="上传失败", error=str(exc)[:2000], finished_at=utc_now())
                self._save(row)
            raise

    def cancel(self, identity):
        with self._lock:
            row = self._records[identity]
            if row["status"] not in ACTIVE_STATUSES:
                raise ValueError("该标注任务已结束")
            self._events[identity].set()
            row.update(cancel_requested=True, message="已请求停止分析；等待当前步骤安全结束。")
            if row["status"] == "queued":
                row.update(status="cancelled", finished_at=utc_now(), message="已取消排队任务。")
            self._save(row)
            return self._public(row)

    def save_events(self, identity, payload):
        if not isinstance(payload, dict) or set(payload) != {"revision", "events"}:
            raise ValueError("保存需要 revision 和 events 字段")
        with self._lock:
            row = self._records[identity]
            if row["status"] != "completed":
                raise ValueError("音频准备完成后才能编辑标签")
            if isinstance(payload["revision"], bool) or not isinstance(payload["revision"], int) or payload["revision"] != row["revision"]:
                raise ValueError("标签已在另一页面更新，请重新载入后再编辑")
            events = validate_events(payload["events"], row["duration_seconds"])
            previous = {event["id"]: event for event in row["events"]}
            for event in events:
                prior = previous.get(event["id"], {})
                if all(event[key] == prior.get(key) for key in event):
                    event.update({key: value for key, value in prior.items() if key not in event})
                else:
                    event.update(source="human", score=None, confidence=None, score_type="human_annotation")
            row.update(events=events, revision=row["revision"] + 1, edited_at=utc_now(), human_reviewed=True)
            self._save(row)
            return self._public(row)

    def audio_path(self, identity):
        with self._lock:
            row = self._records[identity]
            if row["status"] != "completed":
                raise KeyError("音频尚未准备完成")
            path = safe_data_path(self.data_dir / identity / "output", row["_audio_relative"])
            if not path.is_file() or file_hash(path) != row["playback_sha256"]:
                raise KeyError("音频已改变或不存在")
            return path

    def export(self, identity, kind):
        row = self.get(identity)
        if row["status"] != "completed":
            raise ValueError("完成音频准备后才能导出")
        if kind == "json":
            return (json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        output = io.StringIO(newline="")
        fields = ["id", "start_seconds", "end_seconds", "label", "display_name", "category", "source", "score", "score_type"]
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for event in row["events"]:
            writer.writerow({key: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@")) else value for key, value in event.items()})
        return output.getvalue().encode("utf-8-sig")

    def _work(self):
        while True:
            identity = self._queue.get()
            if identity is None:
                self._queue.task_done()
                return
            row, event = self._records[identity], self._events[identity]
            try:
                with self._lock:
                    if event.is_set() or row["status"] != "queued":
                        continue
                    row.update(status="running", started_at=utc_now(), message="正在校验与解码音频。")
                    self._save(row)
                def progress(fraction, message):
                    if fraction is not None and (isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 <= fraction <= 1):
                        raise ValueError("标注进度值无效")
                    with self._lock:
                        if not event.is_set():
                            row.update(progress=fraction, message=str(message)[:500])
                            self._save(row)
                output_dir = self.data_dir / identity / "output"
                result = self.processor(safe_data_path(self.data_dir / identity, row["_source_relative"]), output_dir, progress=progress, cancel_event=event)
                if event.is_set():
                    continue
                json.dumps(result, allow_nan=False)
                if not isinstance(result, dict) or result.get("status") != "completed":
                    raise ValueError("分析器未返回完成记录")
                duration = result.get("duration_seconds")
                if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 < duration <= self.max_duration_seconds:
                    raise ValueError("音频时长无效或超过上传范围")
                relative = result["audio"]["playback_path"]
                audio = safe_data_path(output_dir, relative)
                measured = inspect_wav(audio, duration, max_duration_seconds=self.max_duration_seconds, max_bytes=self.max_playback_bytes)
                raw_events = result.get("events", [])
                editable = [{key: item[key] for key in ("id", "start_seconds", "end_seconds", "label", "category")} | {"display_name": item.get("display_name", item["label"])} for item in raw_events]
                validated = validate_events(editable, duration)
                by_id = {item["id"]: item for item in raw_events}
                events = [{**by_id[item["id"]], **item} for item in validated]
                with self._lock:
                    if not event.is_set():
                        manual = result.get("annotation_mode") == "manual_only"
                        row.update(status="completed", message="音频已就绪，可手动添加标签。自动标注当前不可用。" if manual else "初步标签已生成，请逐段试听并校正。", progress=1.,
                                   duration_seconds=duration, sample_rate=measured["sample_rate"], channels=measured["channels"],
                                   annotation_mode=result.get("annotation_mode", "automatic"), analysis=result, events=events,
                                   _audio_relative=relative, playback_sha256=measured["sha256"], human_reviewed=False)
            except Exception as exc:
                with self._lock:
                    row.update(status="cancelled" if event.is_set() else "failed", message="分析已取消。" if event.is_set() else "音频分析失败；没有生成标签。", error=f"{type(exc).__name__}: {exc}"[:2000], progress=None)
            finally:
                with self._lock:
                    if event.is_set():
                        row.update(status="cancelled", message="分析已取消。", progress=None)
                    row["finished_at"] = utc_now()
                    self._save(row)
                self._queue.task_done()

    def close(self, timeout=5):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for identity, event in self._events.items():
                if self._records[identity]["status"] in ACTIVE_STATUSES:
                    self.cancel(identity)
            self._queue.put(None)
        self._worker.join(timeout=timeout)


def make_http_server(service, *, host="127.0.0.1", port=8765, web_root=None, annotation_service=None):
    if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError("演示服务只允许监听回环地址；远程使用 SSH 端口转发。")
    if ":" in host:
        raise ValueError("当前演示服务请使用 127.0.0.1 或 localhost。")
    assets = Path(web_root or Path(__file__).resolve().parents[2] / "web").resolve()

    class Handler(BaseHTTPRequestHandler):
        server_version = "AnimalVoiceLocal/1"

        def log_message(self, *_):
            pass

        def _headers(self, code, content_type, length=None, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            if length is not None:
                self.send_header("Content-Length", str(length))
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()

        def _json(self, code, value):
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._headers(code, "application/json; charset=utf-8", len(raw))
            if self.command != "HEAD":
                self.wfile.write(raw)

        def _valid_host(self):
            try:
                host_header = self.headers.get("Host", "")
                parsed = urlsplit("http://" + host_header)
                return parsed.hostname in {"127.0.0.1", "localhost", "::1"} and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment and parsed.path == "" and (parsed.port is None or 0 < parsed.port <= 65535)
            except ValueError:
                return False

        def _audio(self, identity, download=False, path=None):
            path = path or service.audio_path(identity)
            size = path.stat().st_size
            start, end, code = 0, size - 1, 200
            byte_range = self.headers.get("Range")
            if byte_range:
                match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", byte_range.strip())
                if not match or not any(match.groups()):
                    self._headers(416, "audio/wav", 0, {"Content-Range": f"bytes */{size}"})
                    return
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), end) if last else end
                else:
                    count = int(last)
                    start = max(0, size - count)
                if start > end or start >= size or (not first and int(last) == 0):
                    self._headers(416, "audio/wav", 0, {"Content-Range": f"bytes */{size}"})
                    return
                code = 206
            extra = {"Accept-Ranges": "bytes", "Content-Disposition": f'{"attachment" if download else "inline"}; filename="{identity}.wav"'}
            if code == 206:
                extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            self._headers(code, "audio/wav", end - start + 1, extra)
            if self.command != "HEAD":
                with path.open("rb") as stream:
                    stream.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = stream.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not self._valid_host():
                self._json(403, {"error": "只接受本地回环访问"})
                return
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            try:
                if path == "/api/config":
                    self._json(200, {**service.configuration(), "annotations": annotation_service.configuration() if annotation_service else {"enabled": False}})
                elif path == "/api/jobs":
                    query = parse_qs(parsed.query)
                    seed = query.get("seed", [None])[0]
                    self._json(200, service.job_listing(model_filter=query.get("model", [None])[0], label_filter=query.get("label", [None])[0], seed_filter=int(seed) if seed is not None else None))
                elif path == "/api/annotations" and annotation_service:
                    self._json(200, annotation_service.listing())
                elif annotation_service and (match := re.fullmatch(r"/api/annotations/(annotation-[a-f0-9]{32})(?:/(audio|export\.json|export\.csv))?", path)):
                    identity, operation = match.groups()
                    if operation == "audio":
                        self._audio(identity, path=annotation_service.audio_path(identity))
                    elif operation and operation.startswith("export."):
                        kind = operation.split(".")[-1]
                        raw = annotation_service.export(identity, kind)
                        self._headers(200, "application/json; charset=utf-8" if kind == "json" else "text/csv; charset=utf-8", len(raw), {"Content-Disposition": f'attachment; filename="{identity}.{kind}"'})
                        if self.command != "HEAD":
                            self.wfile.write(raw)
                    else:
                        self._json(200, annotation_service.get(identity))
                elif match := re.fullmatch(r"/api/jobs/((?:web|history)-[a-f0-9]{24,32})(?:/(audio|record))?", path):
                    identity, operation = match.groups()
                    if operation == "audio":
                        self._audio(identity, parse_qs(parsed.query).get("download") == ["1"])
                    else:
                        self._json(200, service.get_job(identity))
                elif path in {"/", "/index.html", "/app.js", "/style.css"}:
                    name = "index.html" if path in {"/", "/index.html"} else path[1:]
                    raw = (assets / name).read_bytes()
                    mime = {"index.html": "text/html", "app.js": "text/javascript", "style.css": "text/css"}[name]
                    self._headers(200, mime + "; charset=utf-8", len(raw))
                    if self.command != "HEAD":
                        self.wfile.write(raw)
                else:
                    self._json(404, {"error": "页面或任务不存在"})
            except (KeyError, FileNotFoundError):
                self._json(404, {"error": "页面、任务或音频不存在"})
            except (ValueError, TypeError) as exc:
                self._json(400, {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self):
            if not self._valid_host():
                self._json(403, {"error": "只接受本地回环访问"})
                return
            origin = self.headers.get("Origin")
            if self.headers.get("Sec-Fetch-Site") == "cross-site" or (origin and origin not in {"http://" + self.headers["Host"], "https://" + self.headers["Host"]}):
                self._json(403, {"error": "拒绝跨站提交"})
                return
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            is_upload = path == "/api/annotations" and annotation_service
            if not is_upload and content_type != "application/json":
                self._json(415, {"error": "仅接受 application/json"})
                return
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("不支持分块请求体")
                length = int(self.headers.get("Content-Length", "-1"))
                if is_upload:
                    if content_type not in {"application/octet-stream", "audio/wav", "audio/x-wav", "audio/wave", "audio/flac", "audio/ogg", "audio/mpeg"}:
                        self._json(415, {"error": "请直接上传音频文件内容"})
                        return
                    names = parse_qs(parsed.query).get("filename", [])
                    if len(names) != 1:
                        raise ValueError("需提供一个音频文件名")
                    self.connection.settimeout(30)
                    self._json(202, annotation_service.upload(self.rfile, length, names[0]))
                    return
                body_limit = 1024 * 1024 if path.startswith("/api/annotations/") else 8192
                if not 0 <= length <= body_limit:
                    raise ValueError(f"请求体大小无效或超过 {body_limit // 1024} KB")
                self.connection.settimeout(10)
                payload = json.loads(self.rfile.read(length))
                if path == "/api/jobs":
                    self._json(202, service.create_job(payload))
                elif annotation_service and (match := re.fullmatch(r"/api/annotations/(annotation-[a-f0-9]{32})/(events|cancel)", path)):
                    identity, operation = match.groups()
                    if operation == "cancel" and payload != {}:
                        raise ValueError("取消请求体应为空对象")
                    self._json(200, annotation_service.save_events(identity, payload) if operation == "events" else annotation_service.cancel(identity))
                elif match := re.fullmatch(r"/api/jobs/((?:web|history)-[a-f0-9]{24,32})/(cancel|retry)", path):
                    if payload != {}:
                        raise ValueError("此操作请求体应为空对象")
                    identity, operation = match.groups()
                    record = service.cancel_job(identity) if operation == "cancel" else service.create_job(service.get_job(identity)["request"])
                    self._json(200 if operation == "cancel" else 202, record)
                else:
                    self._json(404, {"error": "操作不存在"})
            except ServiceUnavailable as exc:
                self._json(503, {"error": str(exc)})
            except KeyError:
                self._json(404, {"error": "任务不存在"})
            except (ValueError, TypeError, UnicodeDecodeError) as exc:
                self._json(400, {"error": str(exc)})
            except TimeoutError:
                self._json(408, {"error": "上传超时，请重新选择文件后重试"})
            except (BrokenPipeError, ConnectionResetError):
                return

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server

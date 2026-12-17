"""Private CPU recognition queue, plus read-only Studio and Bird Call Lab archives."""
from __future__ import annotations

import atexit
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / "animal-sound-studio"
BIRD = ROOT / "bird-call-lab"
JOBS = ROOT / "wechat/runtime/identify"
ARCHIVE = STUDIO / "runs/tasks"
UPLOADS = BIRD / "runs/uploads"
for source in (STUDIO, ROOT / "src"):
    if str(source) not in sys.path:
        sys.path.append(str(source))
_spec = importlib.util.spec_from_file_location("sound_studio_identify", STUDIO / "server.py")
studio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(studio)
read = studio.read_json

MODELS = {"original": "release.json", "soundscape": "soundscape_v1/candidate.json"}
TYPES = {"song": "歌声", "call": "一般鸣叫", "contact call": "联系鸣叫", "flight call": "飞行鸣叫",
         "alarm call": "警戒鸣叫", "drumming": "啄击鼓声", "excitement call": "兴奋相关鸣叫",
         "interaction call": "互动鸣叫 · 仅训练", "unknown": "暂不判断"}
NAMES = read(BIRD / "web/species_names.json")
COVERAGE = [{"name": NAMES.get(k, k), "latin": k, "types": "、".join(
    f"{TYPES.get(t, t)} {n}段" for t, n in rows.items())}
    for k, rows in sorted(read(BIRD / "web/training_coverage.json").items())]
MIMES = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg", "ogg": "audio/ogg"}
_route = re.compile(r"/identify/([a-f0-9]{32})(?:/(audio|record\.json))?")
_lock = threading.Lock()
_service = None

SOURCES = {
    "bird": {"credit": "Dominique Guillerme · XC817770 · CC BY-NC-SA 4.0",
             "recording": "https://xeno-canto.org/817770", "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
             "clip": "6.19 至 6.62 秒，截取后转为 PCM16 WAV",
             "annotation": "CEB v1.1 · CC BY 4.0 · https://zenodo.org/records/21821133"},
    "cat": {"credit": "CatMeows · Ludovico 等 · MMM 2021 · 非商业科研用途",
            "recording": "https://zenodo.org/records/4008297", "clip": "B_ANI01_MC_FN_SIM01_101.wav"},
    "dog": {"credit": "EmotionalCanines · Dang 等 · ACM MM 2025 · CC BY-NC-SA 4.0",
            "recording": "https://github.com/tmdang1101/EmotionalCanines",
            "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/"}
}


def _waveform(raw):
    """Forty-eight peak bars, normalized for display only."""
    import numpy as np
    import soundfile as sf
    samples, _ = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    levels = [float(np.max(np.abs(part), initial=0)) for part in np.array_split(samples, 48)]
    peak = max(levels) or 1
    return [round(5 + 95 * (v / peak) ** .62) for v in levels]


def _bird_result(raw):
    names = {**NAMES, **TYPES}
    rows = []
    for key, title in (("species", "鸟种"), ("type", "鸣叫类型")):
        field = raw[key]
        rows.append({"title": title, "label": names.get(field["label"], field["label"]),
                     "low_confidence": not field["accepted"], "threshold": field["threshold"],
                     "scores": [{"label": names.get(r["label"], r["label"]), "score": r["score"],
                                 "code": r["label"]} for r in field["top_candidates"]]})
    note = "候选分数用于排序，覆盖34个鸟种和7类鸣叫。"
    if raw["type"]["accepted"]:
        note += raw["type"]["explanation"]
    return {"summary": rows, "note": note}


def _bird_worker(folder):
    sys.path.insert(0, str(BIRD / "src"))
    from birdcall.inference import predict_audio
    request = read(folder / "request.json")
    release = read(BIRD / "reports" / MODELS[request["model"]])
    model = (BIRD / release["model_path"]).resolve()
    if not model.is_relative_to((BIRD / "runs").resolve()) or studio.digest(model) != release["model_sha256"]:
        raise ValueError("鸟鸣模型文件校验失败")
    raw = predict_audio(model, folder / "source.audio", device="cpu")
    raw.update(model_name=model.parent.name, model_sha256=release["model_sha256"])
    studio.save_json(folder / "result.json", {**_bird_result(raw), "raw": raw})


def _safe_file(root, identity, name):
    folder = (root / identity).resolve()
    path = (folder / name).resolve()
    if folder.parent != root.resolve() or path.parent != folder or not path.is_file():
        raise KeyError("录音或记录不可用")
    return path


def _public_data(data):
    """Keep model metadata and checksums but strip absolute local paths from exports."""
    if isinstance(data, dict):
        return {key: _public_data(v) for key, v in data.items() if not key.startswith("_")}
    if isinstance(data, list):
        return [_public_data(v) for v in data]
    if isinstance(data, str) and re.search(r"(?<![A-Za-z])[a-zA-Z]:[\\/]|^[/\\]", data):
        return Path(data).name
    return data


class Identify(studio.Studio):
    def example(self, name):
        if name not in ("bird", "cat", "husky", "shiba"):
            raise ValueError("未知示例")
        try:
            return super().example(name)
        except (FileNotFoundError, PermissionError):
            # The mini program already ships the same four recordings as PCM.
            raw = (ROOT / "wechat/miniprogram/demo" / (name + ".wav")).read_bytes()
            if name == "bird":
                import soundfile as sf
                samples, rate = sf.read(io.BytesIO(raw), dtype="int16")
                converted = io.BytesIO()
                sf.write(converted, samples, rate, format="FLAC", subtype="PCM_16")
                return converted.getvalue(), "bird", None
            return (raw, "cat", None) if name == "cat" else (raw, "dog", name)

    def __init__(self):
        super().__init__(directory=JOBS)
        self.archive = {}
        for root, filename in ((ARCHIVE, "job.json"), (UPLOADS, "prediction.json")):
            for path in root.glob("*/" + filename):
                identity = path.parent.name
                if not studio.ID_PATTERN.fullmatch(identity) or identity in self.jobs:
                    continue
                try:
                    obj = read(_safe_file(root, identity, filename))
                    if root == ARCHIVE:
                        if obj["kind"] != "recognize" or obj["id"] != identity:
                            continue
                        if obj["status"] in {"running", "queued"}:
                            continue
                        obj["request"].setdefault("model", "original")
                    else:
                        if obj.get("task_id") != identity:
                            continue
                        audio = next(f for f in path.parent.glob("input.*") if f.suffix[1:].lower() in MIMES)
                        stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
                        variant = next((k for k, v in MODELS.items() if read(BIRD / "reports" / v)["model_sha256"]
                                        == obj.get("model_sha256")), "custom")
                        obj = {"kind": "recognize", "id": identity, "title": "鸟鸣工作台 · " + audio.name,
                               "request": {"animal": "bird", "breed": None, "model": variant},
                               "status": "completed", "message": "处理完成", "created_at": stamp,
                               "audio_info": {"duration_seconds": obj["audio"]["duration_seconds"],
                                              "sample_rate": obj["audio"]["native_rate"],
                                              "format": audio.suffix[1:].upper(), "sha256": obj["audio"]["audio_sha256"]},
                               "_audio": audio.name, "_audio_sha256": obj["audio"]["audio_sha256"],
                               "result": _bird_result(obj)}
                    self.archive[identity] = root
                    self.jobs[identity] = obj
                except (ValueError, KeyError, TypeError, OSError, StopIteration):
                    continue

    def public(self, row):
        result = _public_data(super().public(row))
        url = "/identify/" + row["id"]
        result.update(audio_url=url + "/audio", record_url=url + "/record.json")
        for item in result.get("result", {}).get("summary", []):
            item.setdefault("low_confidence", False)
        animal = row["request"]["animal"]
        if "result" in result and animal in ("cat", "dog"):
            result["result"]["note"] = ("猫叫模型在三种采集情境间进行判断。" if animal == "cat"
                                         else "唤醒度和效价反映标注者对指定犬种声音的感受。")
        if row["status"] == "failed":
            result["message"] = "识别失败，请检查音频和模型文件。详细原因见电脑端任务日志。"
        return result

    def submit(self, body, upload):
        animal, breed = body.get("animal"), body.get("breed")
        if body.get("reuse"):
            previous = body["reuse"]
            if upload or body.get("example") or not isinstance(previous, str) or not studio.ID_PATTERN.fullmatch(previous):
                raise ValueError("请选择有效的历史录音")
            _, raw, filename = self.fetch(previous, "audio")
            upload = (filename, raw)
        if upload and body.get("example"):
            raise ValueError("请在示例和上传录音中选择一项")
        if upload:
            filename, raw = upload
            filename = Path(str(body.get("filename") or filename)).name[:100]
        else:
            name = body.get("example")
            if name not in ("cat", "bird", "shiba", "husky"):
                raise ValueError("请选择录音或内置示例")
            raw, animal, breed = self.example(name)
            filename = "示例"
        if animal not in ("cat", "bird", "dog") or (animal == "dog" and breed not in ("husky", "shiba")):
            raise ValueError("请选择动物和适用的犬种")
        model = body.get("model", "soundscape") if animal == "bird" else "original"
        if model not in ("original", "soundscape"):
            raise ValueError("请选择鸟鸣原版或声景版")
        request = {"animal": animal, "breed": breed if animal == "dog" else None, "model": model}
        title = {"cat": "猫叫情境", "dog": studio.BREEDS.get(request["breed"], "") + "评分",
                 "bird": "鸟鸣声景版" if model == "soundscape" else "鸟鸣原版"}[animal]
        info = studio.check_audio(raw)
        info["waveform"] = _waveform(raw)
        if body.get("example"):
            info["source"] = SOURCES[animal]
        return self._new("recognize", request, title + " · " + filename, raw, info)

    def _run(self, identity):
        with self.lock:
            row = self.jobs[identity]
        if row["request"]["animal"] != "bird":
            return super()._run(identity)
        folder = self.directory / identity
        with self.lock:
            row.update(status="running", message="正在辨认鸟种与鸣叫类型")
            studio.save_json(folder / "job.json", row)
        try:
            with (folder / "worker.log").open("w", encoding="utf-8") as log:
                subprocess.run([str(self.cpu_python), str(Path(__file__).resolve()), str(folder)], cwd=ROOT,
                               env={**os.environ, "PYTHONUTF8": "1", "CUDA_VISIBLE_DEVICES": "",
                                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
            result = read(folder / "result.json")
            change = dict(status="completed", message="处理完成",
                          result={"summary": result["summary"], "note": result["note"]})
        except Exception as error:
            change = dict(status="failed", message=str(error)[:500])
        with self.lock:
            row.update(**change, finished_at=datetime.now(timezone.utc).isoformat())
            studio.save_json(folder / "job.json", row)

    def fetch(self, identity, action):
        with self.lock:
            row = self.jobs[identity]
            public = self.public(row)
            root = self.archive.get(identity, self.directory)
        if not action:
            return public
        if action == "audio":
            filename = row["_audio"] if root == UPLOADS else "source.audio"
            raw = _safe_file(root, identity, filename).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["_audio_sha256"]:
                raise ValueError("录音文件校验失败")
            ext = public["audio_extension"]
            return MIMES[ext], raw, identity + "." + ext
        output = None
        if public["status"] == "completed":
            name = "prediction.json" if root == UPLOADS else "result.json"
            output = _public_data(read(_safe_file(root, identity, name)))
        data = json.dumps({"job": public, "model_output": output}, ensure_ascii=False, indent=2, allow_nan=False)
        return "application/json; charset=utf-8", data.encode("utf-8"), identity + ".json"


@atexit.register
def close():
    global _service
    with _lock:
        if _service is not None:
            _service.close()
            _service = None


def handle(method, path, query, body, upload):
    global _service
    if path != "/identify" and not path.startswith("/identify/"):
        return None
    with _lock:
        if _service is None:
            _service = Identify()
        service = _service
    if path == "/identify":
        if method == "POST":
            return service.submit(body, upload)
        if method == "GET":
            return {"jobs": service.listing(), "coverage": COVERAGE}
    if method == "GET":
        if match := re.fullmatch(r"/identify/example/(bird|cat|shiba|husky)", path):
            name = match[1]
            ext = "flac" if name == "bird" else "wav"
            return MIMES[ext], service.example(name)[0], name + "." + ext
        if match := _route.fullmatch(path):
            return service.fetch(*match.groups())
    return None


if __name__ == "__main__":
    _bird_worker(Path(sys.argv[1]))

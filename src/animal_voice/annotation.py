"""Local CPU multi-label sound-event proposals with explicit temporal limits.

The evaluation-only network follows Qiuqiang Kong's PANNs Cnn14_DecisionLevelMax
and torchlibrosa frozen convolutional frontend. Frozen STFT and mel matrices are
loaded from the official checkpoint, never regenerated with another library.
https://github.com/qiuqiangkong/audioset_tagging_cnn
https://github.com/qiuqiangkong/panns_inference
No network request, GPU access, training, or hidden audio normalization occurs.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import struct
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "annotation_panns_calibrated_v1.json"
MODEL_CACHE = {}
MODEL_LOCK = threading.Lock()
LIMITATIONS = [
    "模型由整段 AudioSet 弱标签训练；时间边界和类别均需人工复核，不能视为人工真值。",
    "导出时间网格为 10 毫秒，但模型原生步长约 320 毫秒且感受野更宽；不代表 10 毫秒定位精度。",
    "分数是模型 sigmoid 输出的组内最大值，未经概率校准；不能解释为正确率。",
    "不同标签允许重叠；上位与下位标签同时出现不证明存在两个声源。",
    "未识别声仅指有能量但未达到已知类阈值，不构成可靠的开放集识别。",
    "AudioSet 无独立蝉类；昆虫声不能自动解释为蝉。短促、安静或重叠声音可能漏检。",
]


class AnnotationCancelled(RuntimeError):
    pass


class ModelUnavailable(RuntimeError):
    pass


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_config(config_path=None):
    path = Path(config_path or DEFAULT_CONFIG).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("backend") != "panns_cnn14_decision_level_max":
        raise ValueError("不支持的标注模型配置")
    if config.get("sample_rate") != 32000 or config.get("frame_hop_seconds") != .01:
        raise ValueError("PANNs 权重要求 32 kHz / 320 sample 的特征步长")
    thresholds = config["thresholds"]
    for row in [thresholds, *thresholds.get("per_label", {}).values()]:
        on, off = row.get("on", thresholds["on"]), row.get("off", thresholds["off"])
        if not 0 <= off <= on <= 1:
            raise ValueError("阈值必须满足 0 ≤ off ≤ on ≤ 1")
    if not 0 < config["chunk_seconds"] <= 30 or not 0 <= config["context_seconds"] <= 10:
        raise ValueError("分块时长配置无效")
    if any(abs(config[key] / .32 - round(config[key] / .32)) > 1e-7 for key in ("chunk_seconds", "context_seconds")):
        raise ValueError("分块与上下文需对齐原生 320 毫秒网格")
    labels = [row["label"] for row in config["taxonomy"]]
    if len(labels) != len(set(labels)):
        raise ValueError("类别标签重复")
    directory = Path(config["model_dir"])
    config["_model_dir"] = directory if directory.is_absolute() else ROOT / directory
    config["_config_sha256"] = sha256(path)
    config["_config_path"] = str(path)
    return config


def get_capabilities(config_path=None):
    config = load_config(config_path)
    missing = [name for name in ("numpy", "torch", "scipy", "soundfile") if importlib.util.find_spec(name) is None]
    missing_files = [name for name in (config["checkpoint"], config["labels_file"]) if not (config["_model_dir"] / name).is_file()]
    available = not missing and not missing_files
    reason = ("缺少运行依赖：" + ", ".join(missing)) if missing else ("缺少本地模型文件：" + ", ".join(missing_files)) if missing_files else "文件与依赖已找到；首次分析会验证哈希并加载 CPU 模型"
    return {"formats": ["wav", "flac", "ogg", "mp3"] if importlib.util.find_spec("soundfile") else ["wav"],
            "automatic_available": available, "automatic_annotation_available": available,
            "manual_wav_available": True, "model_status": "preflight_ready" if available else "unavailable",
            "reason": reason, "readiness_level": "preflight", "max_bytes": config["max_bytes"],
            "max_duration_seconds": config["max_duration_seconds"], "max_decoded_samples": config["max_decoded_samples"],
            "max_playback_bytes": config["max_decoded_samples"] * 4 + 4096, "taxonomy": config["taxonomy"],
            "native_stride_seconds": .32, "limitations": LIMITATIONS}


def inspect_wav(path, config):
    """Strict RIFF inspection, including float/extensible, without optional deps."""
    path = Path(path)
    length = path.stat().st_size
    if length > config["max_bytes"]:
        raise ValueError("音频超过大小限制")
    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("WAV 文件头无效或格式不受支持")
        declared_end = struct.unpack_from("<I", header, 4)[0] + 8
        if declared_end != length:
            raise ValueError("WAV 声明长度与实际文件长度不一致")
        fmt = data = None
        while handle.tell() < length:
            entry = handle.read(8)
            if len(entry) != 8:
                raise ValueError("WAV 块头截断")
            name, size = struct.unpack("<4sI", entry)
            start = handle.tell()
            if start + size > length:
                raise ValueError("WAV 数据块截断")
            if name == b"fmt ":
                if fmt is not None or size < 16 or size > 1024:
                    raise ValueError("WAV 格式块无效")
                fmt = handle.read(size)
            elif name == b"data":
                if data is not None:
                    raise ValueError("不支持多数据块 WAV")
                data = (start, size)
            handle.seek(start + size + (size & 1))
        if fmt is None or data is None:
            raise ValueError("WAV 缺少格式或音频数据")
        kind, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", fmt)
        if kind == 0xFFFE:
            if len(fmt) < 40 or fmt[26:40] != bytes.fromhex("000000001000800000aa00389b71"):
                raise ValueError("不支持的 WAVE_FORMAT_EXTENSIBLE 子格式")
            kind = struct.unpack_from("<H", fmt, 24)[0]
        if kind not in (1, 3) or bits not in ((8, 16, 24, 32) if kind == 1 else (32, 64)):
            raise ValueError("仅支持整数 PCM 或 IEEE 浮点 WAV")
        if not 1 <= channels <= config["max_channels"] or not 8000 <= rate <= 192000 or align != channels * bits // 8 or byte_rate != rate * align or data[1] % align:
            raise ValueError("WAV 采样率、声道或帧长度无效")
        frames = data[1] // align
        if frames <= 0 or frames / rate > config["max_duration_seconds"] or frames * channels > config["max_decoded_samples"]:
            raise ValueError("音频时长或解码大小超过限制")
        if kind == 3:
            handle.seek(data[0])
            remaining = data[1]
            while remaining:
                block = handle.read(min(65536, remaining))
                if not all(math.isfinite(value[0]) for value in struct.iter_unpack("<f" if bits == 32 else "<d", block)):
                    raise ValueError("音频包含 NaN 或无穷值")
                remaining -= len(block)
    return {"sample_rate": rate, "channels": channels, "frames": frames, "duration_seconds": frames / rate,
            "format": "WAV", "bits_per_sample": bits, "sample_encoding": "PCM" if kind == 1 else "FLOAT"}


def prepare_audio(source_path, output_dir, config):
    source, output = Path(source_path).resolve(), Path(output_dir).resolve()
    if not source.is_file() or source.stat().st_size > config["max_bytes"]:
        raise ValueError("音频不存在或超过大小限制")
    suffix = source.suffix.lower()
    if suffix not in (".wav", ".flac", ".ogg", ".mp3"):
        raise ValueError("不支持的音频格式")
    decoded = None
    if suffix == ".wav":
        info = inspect_wav(source, config)
    else:
        try:
            import numpy as np
            import soundfile as sf
        except ImportError as error:
            raise ValueError("当前环境只能读取 WAV；请先转为 WAV") from error
        try:
            metadata = sf.info(source)
            if metadata.format not in {"FLAC", "OGG", "MPEG"} or not 1 <= metadata.channels <= config["max_channels"] or not 8000 <= metadata.samplerate <= 192000 or not 0 < metadata.duration <= config["max_duration_seconds"] or metadata.frames * metadata.channels > config["max_decoded_samples"]:
                raise ValueError("压缩音频格式、时长或解码大小无效")
            decoded, rate = sf.read(source, dtype="float32", always_2d=True)
            if decoded.shape != (metadata.frames, metadata.channels) or not np.isfinite(decoded).all():
                raise ValueError("音频数据损坏或包含非有限值")
            info = {"sample_rate": rate, "channels": metadata.channels, "frames": len(decoded), "duration_seconds": len(decoded) / rate, "format": metadata.format}
        except RuntimeError as error:
            raise ValueError("音频无法解码") from error
    output.mkdir(parents=True, exist_ok=True)
    playback = output / "audio.wav"
    if source == playback:
        raise ValueError("输出不能覆盖原始音频")
    if decoded is None:
        shutil.copyfile(source, playback)
        conversion = "original_wav_bytes_preserved"
    else:
        # Float WAV preserves decoded amplitude, avoiding integer clipping.
        sf.write(playback, decoded, info["sample_rate"], subtype="FLOAT")
        conversion = "decoded_to_float32_wav_without_normalization"
    return info, {"source_sha256": sha256(source), "source_name": source.name, "source_bytes": source.stat().st_size,
                  "playback_path": "audio.wav", "playback_sha256": sha256(playback), "conversion": conversion}


def _build_panns_model():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class FrozenSTFT(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_real = nn.Conv1d(1, 513, 1024, stride=320, bias=False)
            self.conv_imag = nn.Conv1d(1, 513, 1024, stride=320, bias=False)

        def forward(self, waveform):
            padded = F.pad(waveform[:, None, :], (512, 512), mode="reflect")
            power = self.conv_real(padded).square() + self.conv_imag(padded).square()
            return power[:, None, :, :].transpose(2, 3)

    class Spectrogram(nn.Module):
        def __init__(self):
            super().__init__()
            self.stft = FrozenSTFT()

        def forward(self, waveform):
            return self.stft(waveform)

    class Logmel(nn.Module):
        def __init__(self):
            super().__init__()
            self.melW = nn.Parameter(torch.empty(513, 64), requires_grad=False)

        def forward(self, power):
            return 10 * torch.log10(torch.clamp(torch.matmul(power, self.melW), min=1e-10))

    class Block(nn.Module):
        def __init__(self, incoming, outgoing):
            super().__init__()
            self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False)
            self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
            self.bn1, self.bn2 = nn.BatchNorm2d(outgoing), nn.BatchNorm2d(outgoing)

        def forward(self, value, pool):
            value = F.relu_(self.bn1(self.conv1(value)))
            value = F.relu_(self.bn2(self.conv2(value)))
            return F.avg_pool2d(value, pool)

    class DecisionLevelMax(nn.Module):
        def __init__(self):
            super().__init__()
            self.spectrogram_extractor, self.logmel_extractor = Spectrogram(), Logmel()
            self.bn0 = nn.BatchNorm2d(64)
            channels = (1, 64, 128, 256, 512, 1024, 2048)
            for index in range(6):
                setattr(self, f"conv_block{index + 1}", Block(channels[index], channels[index + 1]))
            self.fc1, self.fc_audioset = nn.Linear(2048, 2048), nn.Linear(2048, 527)

        def forward(self, waveform):
            value = self.logmel_extractor(self.spectrogram_extractor(waveform))
            frame_count = value.shape[2]
            value = self.bn0(value.transpose(1, 3)).transpose(1, 3)
            for index in range(1, 7):
                value = getattr(self, f"conv_block{index}")(value, (2, 2) if index < 6 else (1, 1))
            value = value.mean(dim=3)
            value = F.max_pool1d(value, 3, 1, 1) + F.avg_pool1d(value, 3, 1, 1)
            value = torch.sigmoid(self.fc_audioset(F.relu_(self.fc1(value.transpose(1, 2)))))
            frames = value.repeat_interleave(32, dim=1)
            if frames.shape[1] < frame_count:
                frames = torch.cat((frames, frames[:, -1:, :].expand(-1, frame_count - frames.shape[1], -1)), dim=1)
            return {"framewise_output": frames, "clipwise_output": value.amax(dim=1)}

    return DecisionLevelMax()


def load_model(config):
    try:
        import torch
        import numpy
        import scipy
        import soundfile
    except ImportError as error:
        raise ModelUnavailable("自动分析依赖不可用：" + str(error)) from error
    checkpoint, labels = (config["_model_dir"] / config[key] for key in ("checkpoint", "labels_file"))
    if not checkpoint.is_file() or not labels.is_file():
        raise ModelUnavailable("本地 PANNs 权重或标签表尚未安装")
    stat = checkpoint.stat()
    key = (str(checkpoint.resolve()), stat.st_size, stat.st_mtime_ns, sha256(labels), config["_config_sha256"])
    with MODEL_LOCK:
        if key in MODEL_CACHE:
            return MODEL_CACHE[key]
        checkpoint_sha = sha256(checkpoint)
        md5 = hashlib.md5(checkpoint.read_bytes()).hexdigest()
        if md5 != config["checkpoint_md5"] or (config.get("checkpoint_sha256") and checkpoint_sha != config["checkpoint_sha256"]) or sha256(labels) != config["labels_sha256"]:
            raise ModelUnavailable("模型或标签表哈希不匹配，自动分析已停用")
        with labels.open(encoding="utf-8", newline="") as handle:
            entries = list(csv.DictReader(handle))
        mapping = {row["display_name"]: int(row["index"]) for row in entries}
        if len(mapping) != 527 or sorted(mapping.values()) != list(range(527)):
            raise ModelUnavailable("AudioSet 标签表无效")
        try:
            indices = [[mapping[label] for label in group["audioset_labels"]] for group in config["taxonomy"]]
        except KeyError as error:
            raise ValueError("类别配置不在官方 AudioSet 标签表中：" + str(error)) from error
        torch.set_num_threads(config.get("cpu_threads", 4))
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = _build_panns_model()
            model.load_state_dict(state["model"], strict=True)
            model.eval().requires_grad_(False)
        except (RuntimeError, KeyError, ValueError) as error:
            raise ModelUnavailable("官方模型无法安全加载：" + str(error)) from error
        provenance = {"name": "PANNs Cnn14_DecisionLevelMax", "device": "cpu", "checkpoint_sha256": checkpoint_sha,
                      "checkpoint_md5": md5, "published_md5_verified": True, "labels_sha256": sha256(labels),
                      "source_url": config["source_url"], "checkpoint_url": config["checkpoint_url"],
                      "native_stride_seconds": .32, "export_grid_seconds": .01, "weak_clip_label_training": True,
                      "safe_weights_only_load": True, "versions": {"torch": torch.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__, "soundfile": soundfile.__version__}}
        MODEL_CACHE[key] = model, indices, provenance
        return MODEL_CACHE[key]


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise AnnotationCancelled("标注任务已取消")


def decode_mono(playback, config):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    waveform, rate = sf.read(playback, dtype="float32", always_2d=True)
    if not np.isfinite(waveform).all():
        raise ValueError("音频包含 NaN 或无穷值")
    mono = waveform.mean(axis=1)
    channel_energy = np.mean(waveform.astype("float64") ** 2, axis=0)
    downmix = "channel_mean"
    if len(channel_energy) > 1 and float(np.mean(mono.astype("float64") ** 2)) < .01 * float(channel_energy.max()):
        mono = waveform[:, int(channel_energy.argmax())]
        downmix = "highest_energy_channel_due_to_phase_cancellation"
    divisor = math.gcd(rate, config["sample_rate"])
    if rate != config["sample_rate"]:
        mono = resample_poly(mono, config["sample_rate"] // divisor, rate // divisor).astype("float32")
    return np.ascontiguousarray(mono, dtype="float32"), {"downmix": downmix, "resampled_from": rate, "resampled_to": config["sample_rate"], "amplitude_normalization": False}


def infer_frames(waveform, config, model, indices, *, progress=None, cancel_event=None):
    import numpy as np
    import torch
    rate, hop = 32000, 320
    count = math.ceil(len(waveform) / hop)
    output = np.zeros((count, len(indices)), dtype="float32")
    core = round(config["chunk_seconds"] * rate)
    context = round(config["context_seconds"] * rate)
    with torch.inference_mode():
        for start in range(0, len(waveform), core):
            _check_cancel(cancel_event)
            end = min(len(waveform), start + core)
            left, right = max(0, start - context), min(len(waveform), end + context)
            part = waveform[left:right]
            if len(part) < 40960:
                part = np.pad(part, (0, 40960 - len(part)))
            frames = model(torch.from_numpy(part[None, :]))["framewise_output"][0].cpu().numpy()
            first, last = start // hop, min(count, math.ceil(end / hop))
            local = (start - left) // hop
            selection = frames[local:local + last - first]
            for group, columns in enumerate(indices):
                output[first:last, group] = selection[:, columns].max(axis=1)
            if progress:
                progress(.15 + .75 * end / len(waveform), "正在按时间段分析动物声与环境声")
    if not np.isfinite(output).all():
        raise RuntimeError("模型返回了非有限分数")
    return output


def _intervals(mask):
    result, start = [], None
    for index, value in enumerate([*mask, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            result.append((start, index))
            start = None
    return result


def segment_scores(scores, duration, config, waveform=None):
    """Independent per-label hysteresis; preserve simultaneous events."""
    import numpy as np
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] != len(config["taxonomy"]) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("帧分数格式无效")
    hop, thresholds = config["frame_hop_seconds"], config["thresholds"]
    if scores.shape[0] != math.ceil(duration / hop - 1e-8):
        raise ValueError("帧分数长度与音频时长不一致")
    events, coverage = [], np.zeros(len(scores), dtype=bool)
    for column, category in enumerate(config["taxonomy"]):
        setting = {**thresholds, **thresholds.get("per_label", {}).get(category["label"], {})}
        values = scores[:, column]
        accepted = [(a, b) for a, b in _intervals(values >= setting["off"]) if (values[a:b] >= setting["on"]).any()]
        merged = []
        for start, end in accepted:
            if merged and (start - merged[-1][1]) * hop <= thresholds["merge_gap_seconds"] + 1e-9:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        for start, end in merged:
            a, b = start * hop, min(duration, end * hop)
            if b - a + 1e-9 < thresholds["minimum_event_seconds"]:
                continue
            coverage[start:end] = True
            score = float(values[start:end].mean())
            events.append({"start_seconds": round(a, 6), "end_seconds": min(duration, round(b, 6)), **{key: category[key] for key in ("label", "display_name", "category")},
                           "score": score, "confidence": score, "peak_score": float(values[start:end].max()), "score_type": "uncalibrated_model_activation", "source": "model"})
    if waveform is not None:
        waveform = np.asarray(waveform)
        # Fixed 100 ms RMS blocks, expanded onto the export grid.
        active = np.zeros(len(scores), dtype=bool)
        for start in range(0, len(waveform), 3200):
            block = waveform[start:start + 3200]
            db = 20 * math.log10(max(1e-12, float(np.sqrt(np.mean(block.astype("float64") ** 2)))))
            active[start // 320:min(len(scores), math.ceil((start + len(block)) / 320))] = db >= thresholds["silence_dbfs"]
        for label, title, mask in (("unknown", "未识别声", active & ~coverage), ("silence", "低能量或静音", ~active & ~coverage)):
            for start, end in _intervals(mask):
                a, b = start * hop, min(duration, end * hop)
                if b - a + 1e-9 >= thresholds["minimum_event_seconds"]:
                    events.append({"start_seconds": round(a, 6), "end_seconds": min(duration, round(b, 6)), "label": label, "display_name": title, "category": label,
                                   "score": None, "confidence": None, "score_type": "energy_heuristic_not_class_probability", "source": "activity_heuristic"})
    events.sort(key=lambda row: (row["start_seconds"], row["end_seconds"], row["label"]))
    for index, event in enumerate(events):
        event["id"] = f"event_{index + 1:05d}"
    return events


def analyze_audio(source_path, output_dir, *, config_path=None, progress=None, cancel_event=None, allow_manual_only=True):
    started = time.monotonic()
    _check_cancel(cancel_event)
    config, output = load_config(config_path), Path(output_dir)
    if (output / "annotation.json").exists():
        raise ValueError("输出目录已有标注结果，请使用新目录")
    if progress:
        progress(.02, "正在检查音频格式与时长")
    info, audio = prepare_audio(source_path, output, config)
    _check_cancel(cancel_event)
    result = {"schema_version": "animal-voice-annotation-v1", "status": "completed", "created_at": datetime.now(timezone.utc).isoformat(),
              **info, "audio": audio, "config_sha256": config["_config_sha256"], "taxonomy": config["taxonomy"],
              "thresholds": config["thresholds"], "calibration": config["calibration"], "limitations": LIMITATIONS,
              "method": {"multilabel": True, "independent_hysteresis": True, "export_grid_seconds": .01, "native_stride_seconds": .32,
                         "chunk_seconds": config["chunk_seconds"], "context_seconds": config["context_seconds"], "human_review_completed": False}}
    try:
        if progress:
            progress(.08, "正在校验并加载本地 CPU 标注模型")
        model, indices, provenance = load_model(config)
    except ModelUnavailable as error:
        if not allow_manual_only:
            raise
        result.update(annotation_mode="manual_only", automatic_annotation_available=False, events=[], model={"status": "unavailable", "reason": str(error)})
    else:
        _check_cancel(cancel_event)
        waveform, processing = decode_mono(output / "audio.wav", config)
        scores = infer_frames(waveform, config, model, indices, progress=progress, cancel_event=cancel_event)
        # Resampling may add one sample; the annotation grid follows original duration.
        expected = math.ceil(info["duration_seconds"] / .01 - 1e-8)
        scores = scores[:expected]
        import numpy as np
        np.save(output / "frame_scores.npy", scores, allow_pickle=False)
        _write_json(output / "frame_scores.json", {"labels": [row["label"] for row in config["taxonomy"]], "frame_hop_seconds": .01,
                    "native_stride_seconds": .32, "sha256": sha256(output / "frame_scores.npy"), "config_sha256": config["_config_sha256"], "source_sha256": audio["source_sha256"]})
        result.update(annotation_mode="automatic", automatic_annotation_available=True, model={"status": "ready", **provenance}, preprocessing=processing,
                      events=segment_scores(scores, info["duration_seconds"], config, waveform))
    _check_cancel(cancel_event)
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    _write_json(output / "annotation.json", result)
    fields = ["id", "start_seconds", "end_seconds", "label", "display_name", "category", "score", "score_type", "source"]
    with (output / "events.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["events"])
    if progress:
        progress(1.0, "标注完成，请复核声段" if result["annotation_mode"] == "automatic" else "自动模型不可用，已保留音频供手工标注")
    return result

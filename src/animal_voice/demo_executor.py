"""A lazy, persistent model executor for the loopback demo's serial queue."""
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time

from .benchmark import validate_jobs
from .common import file_hash, object_hash, write_json
from .audio_output import save_generated_audio
from .planning import make_plan, validate_config
from .runner import _load_backend, package_versions, select_gpu


def create_executor(*, config):
    config = deepcopy(config)
    validate_config(config)
    if not config.get("local_model_dir"):
        raise ValueError("演示服务使用已下载并校验的本地模型，请先准备模型文件")
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected = select_gpu()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cache, lock = {}, threading.Lock()

    def execute(job, artifact_dir, progress, cancel_event):
        validate_jobs([job])
        with lock:
            if cancel_event.is_set():
                raise RuntimeError("任务已取消")
            output = Path(artifact_dir)
            if output.exists():
                raise ValueError("输出目录已存在，不能覆盖已有结果")
            output.mkdir(parents=True)
            start = time.perf_counter()
            plan = make_plan([job], config)
            record = {"schema_version": "animal-voice-run-v1", "status": "loading",
                      "plan": plan, "plan_sha256": object_hash(plan), "requested_jobs": 1, "completed_jobs": [],
                      "selected_cuda_device": selected, "inherited_cuda_visible_devices": inherited,
                      "download_allowed": False, "packages": package_versions(),
                      "source_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                      "started_at_utc": datetime.now(timezone.utc).isoformat()}
            write_json(output / "run.json", record)
            try:
                import torch
                import soundfile as sf
                torch.set_num_threads(4)
                if not torch.cuda.is_available():
                    raise RuntimeError("当前没有可用GPU；请启动已配置的GPU环境后重试")
                torch.cuda.set_device(0)
                if not cache:
                    progress("首次生成：正在校验并加载模型，后续任务会复用已加载的模型。")
                    load_start = time.perf_counter()
                    generate, rate, provenance = _load_backend(config, torch, False)
                    torch.cuda.synchronize()
                    cache.update(generate=generate, sample_rate=rate, provenance=provenance,
                                 model_load_seconds=time.perf_counter()-load_start)
                    record["model_load_seconds"] = cache["model_load_seconds"]
                else:
                    record["model_load_seconds"] = 0.0
                if cancel_event.is_set():
                    raise RuntimeError("任务已取消")
                record.update(status="generating", model=cache["provenance"], sample_rate=cache["sample_rate"])
                write_json(output / "run.json", record)
                progress("正在根据描述生成声音。")
                torch.cuda.reset_peak_memory_stats()
                generated_at = time.perf_counter()
                with torch.inference_mode():
                    audio = cache["generate"](job)
                torch.cuda.synchronize()
                seconds = time.perf_counter()-generated_at
                if cancel_event.is_set():
                    raise RuntimeError("任务已取消")
                tensor = torch.as_tensor(audio)
                rate = cache["sample_rate"]
                if tensor.ndim not in (1, 2) or not bool(torch.isfinite(tensor).all()) or abs(len(audio)/rate-job["duration_seconds"]) > .02:
                    raise RuntimeError("模型输出异常，未发布音频")
                path = output / "audio.wav"
                saved = save_generated_audio(path, audio, rate, backend=config["backend"])
                metrics = {"job_id": job["job_id"], **saved, "seed": job["seed"],
                    "generation_seconds": seconds, "real_time_factor": seconds/saved["duration_seconds"]}
                if getattr(cache["generate"], "last_generation_metadata", None):
                    metrics["generation_metadata"] = deepcopy(cache["generate"].last_generation_metadata)
                record.update(status="complete", completed_jobs=[metrics],
                              peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved_vram_bytes=torch.cuda.max_memory_reserved())
                return {"audio_path": path.name, "metrics": metrics, "model": cache["provenance"]}
            except BaseException as exc:
                record.update(status="cancelled" if cancel_event.is_set() else "failed", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                record.update(elapsed_seconds=time.perf_counter()-start, finished_at_utc=datetime.now(timezone.utc).isoformat())
                write_json(output / "run.json", record)
    return execute

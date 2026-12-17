import math

from .benchmark import validate_jobs
from .common import object_hash


def max_generation_duration(config):
    """A service limit is explicit; legacy configurations retain their 10 s cap."""
    native_limit = {"stable-audio-3": 120, "tangoflux": 30}.get(config.get("backend"), 10)
    value = config.get("max_duration_seconds", 10)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 1 <= value <= native_limit:
        raise ValueError(f"max_duration_seconds 必须在 1 到 {native_limit} 秒之间")
    return float(value)


def validate_config(config):
    if not isinstance(config, dict) or config.get("backend") not in {"audioldm2", "stable-audio-3", "tangoflux"}:
        raise ValueError("backend 必须是 audioldm2、stable-audio-3 或 tangoflux")
    for field in ("model_id", "revision"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise ValueError(f"模型配置缺少 {field}")
    if config["backend"] == "stable-audio-3":
        if config["model_id"] not in {"small-sfx", "small-sfx-base", "medium-base"}:
            raise ValueError("当前 Stable Audio 3 适配器仅开放 small-sfx/small-sfx-base/medium-base")
        if config["model_id"] == "medium-base" and not config.get("local_model_dir"):
            raise ValueError("medium-base 只允许已校验的本地权重")
        if config.get("local_model_dir"):
            import re
            if not isinstance(config["local_model_dir"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
                raise ValueError("本地模型目录需要非空路径与固定的40位revision")
        elif config["revision"] != "resolved-by-upstream":
            raise ValueError("Stable Audio 3 官方加载API无 revision 参数；配置必须显式记录 resolved-by-upstream")
    if config["backend"] == "tangoflux":
        import re
        if config["model_id"] != "declare-lab/TangoFlux" or config.get("model_repo") != config["model_id"]:
            raise ValueError("TangoFlux 模型标识必须对应官方仓库 declare-lab/TangoFlux")
        for field in ("local_model_dir", "text_encoder_dir", "source_file"):
            if not isinstance(config.get(field), str) or not config[field].strip():
                raise ValueError(f"TangoFlux 缺少本地路径 {field}")
        for field in ("revision", "text_encoder_revision", "source_commit"):
            if not re.fullmatch(r"[0-9a-f]{40}", str(config.get(field, ""))):
                raise ValueError(f"TangoFlux 需要固定版本 {field}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(config.get("source_sha256", ""))):
            raise ValueError("TangoFlux 源码需要固定 SHA256")
        if config.get("negative_prompt") != "":
            raise ValueError("TangoFlux 不支持 negative_prompt；必须为空字符串")
    steps = config.get("num_inference_steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1000:
        raise ValueError("num_inference_steps 必须是 1 到 1000 的整数")
    scale = config.get("guidance_scale")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or not 0 <= scale <= 30:
        raise ValueError("guidance_scale 必须在 0 到 30 之间")
    if not isinstance(config.get("negative_prompt"), str):
        raise ValueError("negative_prompt 必须是字符串")
    max_generation_duration(config)
    if config.get("adapter_path") is not None:
        import re
        if config["backend"] != "stable-audio-3" or config["model_id"] != "small-sfx-base" or not config.get("local_model_dir"):
            raise ValueError("LoRA 只允许叠加在已校验的本地 base 模型上")
        if not isinstance(config["adapter_path"], str) or not config["adapter_path"].strip() or not re.fullmatch(r"[0-9a-f]{64}", str(config.get("adapter_sha256", ""))):
            raise ValueError("LoRA 需要路径和固定 SHA256")
        strength = config.get("adapter_strength", 1.0)
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or not 0 <= strength <= 2:
            raise ValueError("LoRA strength 必须在0到2之间")


def make_plan(jobs, config):
    validate_jobs(jobs)
    validate_config(config)
    limit = max_generation_duration(config)
    if any(job["duration_seconds"] > limit for job in jobs):
        raise ValueError(f"任务时长超过当前模型服务上限 {limit:g} 秒")
    return {
        "schema_version": "animal-voice-plan-v1",
        "status": "planned_not_generated",
        "benchmark_sha256": object_hash(jobs),
        "config_sha256": object_hash(config),
        "config": config,
        "job_count": len(jobs),
        "total_requested_audio_seconds": sum(job["duration_seconds"] for job in jobs),
        "jobs": jobs,
    }


def validate_plan(plan):
    if not isinstance(plan, dict) or plan.get("schema_version") != "animal-voice-plan-v1":
        raise ValueError("不支持的任务计划格式")
    expected = make_plan(plan.get("jobs", []), plan.get("config", {}))
    for field in expected:
        if plan.get(field) != expected[field]:
            raise ValueError(f"任务计划的 {field} 不一致，请重新生成 plan")

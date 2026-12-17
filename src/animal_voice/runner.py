"""Real generation only. Heavy packages are imported after GPU selection."""
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time
from datetime import datetime, timezone

from . import __version__
from .common import file_hash, object_hash, write_json
from .audio_output import save_generated_audio
from .planning import validate_plan


def select_gpu(requested=None):
    if "torch" in sys.modules:
        raise RuntimeError("请在独立进程运行：必须在导入 torch 之前选择 GPU")
    existing = os.environ.get("CUDA_VISIBLE_DEVICES")
    pattern = r"(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)"
    if existing is not None:
        allocated = [item.strip() for item in existing.split(",")]
        if not allocated or any(not re.fullmatch(pattern, item) for item in allocated):
            raise ValueError("现有 CUDA_VISIBLE_DEVICES 已禁用 GPU 或格式无效；不能通过 --gpu 解除")
        selected = allocated[0] if requested is None else requested
        if selected not in allocated:
            raise ValueError("--gpu 必须与现有 CUDA_VISIBLE_DEVICES 中的一个设备完全一致；不能覆盖调度分配。建议省略 --gpu")
    else:
        selected = "0" if requested is None else requested
    if not re.fullmatch(pattern, selected):
        raise ValueError("GPU 必须为一个设备索引/UUID")
    os.environ["CUDA_VISIBLE_DEVICES"] = selected
    return selected


def package_versions():
    versions = {}
    for name in ("torch", "torchaudio", "stable-audio-3", "diffusers", "transformers", "accelerate", "soundfile", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def resolve_local_sa3(config):
    """Use publisher files copied with their download manifest, entirely offline."""
    root = Path(config["local_model_dir"]).resolve()
    manifest = json.loads((root / "download_manifest.json").read_text(encoding="utf-8"))
    model_id = config["model_id"]
    if model_id not in {"small-sfx-base", "medium-base"}:
        raise ValueError("本地base权重不能标记为后训练模型")
    if manifest.get("revision") != config["revision"] or manifest.get("repo") != "stabilityai/stable-audio-3-" + model_id:
        raise ValueError("本地权重清单与指定模型版本不一致")
    hashes = {}
    for item in manifest["files"]:
        path = (root / item["file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("模型清单包含越界文件")
        actual = file_hash(path)
        if actual != item["sha256"]:
            raise ValueError(f"模型文件摘要不匹配: {item['file']}")
        hashes[item["file"]] = actual
    for required in ["model.safetensors", "model_config.json", "t5gemma-b-b-ul2/model.safetensors", "t5gemma-b-b-ul2/config.json", "t5gemma-b-b-ul2/tokenizer.json"]:
        if required not in hashes:
            raise ValueError(f"模型清单缺少 {required}")
    model_config = json.loads((root / "model_config.json").read_text(encoding="utf-8"))
    changes = []
    for condition in model_config["model"]["conditioning"]["configs"]:
        if condition["type"] == "t5gemma":
            cfg = condition["config"]
            changes.append({"field": "t5gemma.repo_id", "original": cfg["repo_id"], "effective": str(root), "subfolder": cfg.get("subfolder")})
            cfg["repo_id"] = str(root)
    if len(changes) != 1:
        raise ValueError("模型文本编码器配置不符合已验证结构")
    return model_config, root / "model.safetensors", {
        "source_repo": manifest["repo"], "resolved_revision": manifest["revision"], "files_sha256": hashes,
        "config_overrides": changes, "effective_config_sha256": object_hash(model_config),
        "source_note": "Public base repository includes the text encoder. Only the text encoder path is redirected to its local publisher-provided copy; no gated model is used.",
    }


def load_verified_lora(model, config, torch):
    """Load one local adapter and reject upstream strict=False omissions."""
    from stable_audio_3.models.lora import get_lora_layers, get_lora_state_dict
    from stable_audio_3.models.lora.utils import load_lora_checkpoint, remap_lora_state_dict
    import stable_audio_3.models.lora.loader as loader_module
    import stable_audio_3.models.lora.utils as utils_module

    adapter = Path(config["adapter_path"]).resolve()
    if adapter.suffix.lower() != ".safetensors":
        raise ValueError("LoRA 推理只接受本项目导出的 safetensors 适配器")
    if file_hash(adapter) != config["adapter_sha256"]:
        raise ValueError("LoRA 文件 SHA256 与配置不一致")
    file_state, _ = load_lora_checkpoint(adapter)
    expected = remap_lora_state_dict(file_state, 0)
    if not expected or len(expected) != len(file_state):
        raise ValueError("LoRA 文件为空或键名映射发生冲突")
    for name, tensor in expected.items():
        if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"LoRA 文件张量不是有限浮点数: {name}")

    model.load_lora([str(adapter)])
    strength = config.get("adapter_strength", 1.0)
    model.set_lora_strength(strength)
    loaded, layers = {}, []
    for component in (model.model.model, model.model.conditioner):
        state = get_lora_state_dict(component)
        if set(loaded) & set(state):
            raise ValueError("LoRA 模型与条件编码器存在歧义键名")
        loaded.update(state)
        layers.extend(get_lora_layers(component))
    if not layers or not loaded:
        raise ValueError("LoRA 未应用到任何模型层；检查 include/exclude")
    missing, unexpected = set(expected) - set(loaded), set(loaded) - set(expected)
    if missing or unexpected:
        raise ValueError(f"LoRA 张量键不完整: 文件未载入={sorted(missing)[:8]}, 模型未获权重={sorted(unexpected)[:8]}")
    descriptions, file_dtypes, loaded_dtypes, elements = [], set(), set(), 0
    for name in sorted(expected):
        original = expected[name].detach().cpu()
        actual = loaded[name].detach().cpu()
        if actual.shape != original.shape:
            raise ValueError(f"LoRA 张量形状不符: {name}")
        converted = original.to(dtype=actual.dtype)
        if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(converted).all()):
            raise ValueError(f"LoRA 载入张量包含非有限值: {name}")
        if not torch.equal(actual, converted):
            raise ValueError(f"LoRA 载入权重与文件不一致: {name}")
        descriptions.append({"key": name, "shape": list(actual.shape)})
        file_dtypes.add(str(original.dtype))
        loaded_dtypes.add(str(actual.dtype))
        elements += actual.numel()
    for name, layer in layers:
        if not bool((layer.lora_strength == strength).all()):
            raise ValueError(f"LoRA 强度未应用到层: {name}")
    if file_hash(adapter) != config["adapter_sha256"]:
        raise ValueError("LoRA 文件在加载期间发生改变")
    return {"path": str(adapter), "sha256": config["adapter_sha256"], "strength": strength,
            "verification": {"status": "complete", "file_tensor_count": len(expected),
                "loaded_tensor_count": len(loaded), "verified_elements": elements,
                "applied_layer_count": len(layers), "all_finite": True,
                "exact_after_runtime_dtype_conversion": True,
                "key_shape_sha256": object_hash(descriptions), "file_dtypes": sorted(file_dtypes),
                "runtime_dtypes": sorted(loaded_dtypes),
                "upstream_loader_sha256": file_hash(loader_module.__file__),
                "upstream_utils_sha256": file_hash(utils_module.__file__)}}


def _load_backend(config, torch, allow_download):
    if config["backend"] == "tangoflux":
        from .tangoflux_backend import load_backend
        return load_backend(config, torch, allow_download)
    elif config["backend"] == "audioldm2":
        from diffusers import AudioLDM2Pipeline
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(config["model_id"], revision=config["revision"], local_files_only=not allow_download, ignore_patterns=["*.bin", "*.msgpack", "*.h5", "*.onnx", "*.ot"])
        pipe = AudioLDM2Pipeline.from_pretrained(snapshot, torch_dtype=torch.float16, local_files_only=True, use_safetensors=True).to("cuda")
        sample_rate = int(pipe.vocoder.config.sampling_rate)
        provenance = {"snapshot": str(snapshot), "resolved_revision": Path(snapshot).name, "pipeline": type(pipe).__name__}

        def generate(job):
            generator = torch.Generator(device="cuda").manual_seed(job["seed"])
            return pipe(prompt=job["prompt"], negative_prompt=config["negative_prompt"], audio_length_in_s=job["duration_seconds"], num_inference_steps=config["num_inference_steps"], guidance_scale=config["guidance_scale"], num_waveforms_per_prompt=1, generator=generator, output_type="np").audios[0]

    else:
        from stable_audio_3 import StableAudioModel
        from stable_audio_3.loading_utils import load_diffusion_cond
        from stable_audio_3.model_configs import all_models
        import stable_audio_3.model as model_module
        # Resolve exactly the same files as the official from_pretrained API.
        # This API lacks a revision argument; retain hashes rather than claim pinning.
        if config.get("local_model_dir"):
            model_config, checkpoint_path, provenance = resolve_local_sa3(config)
        else:
            config_path, checkpoint_path = all_models[config["model_id"]].resolve()
            model_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
            provenance = {
                "config_path": str(config_path), "config_sha256": file_hash(config_path),
                "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": file_hash(checkpoint_path),
                "revision_limit": "Official API resolves its configured files; exact file hashes are recorded, no revision override is supported.",
            }
        provenance["upstream_model_module_sha256"] = file_hash(model_module.__file__)
        # Same construction as the inspected upstream from_pretrained implementation,
        # using the already resolved files so provenance cannot race a second resolve.
        network = load_diffusion_cond(model_config, checkpoint_path, device="cuda", model_half=True)
        network.use_lora = False
        network.lora_names = []
        model = StableAudioModel(network, model_config, "cuda", True)
        if config.get("adapter_path"):
            provenance["adapter"] = load_verified_lora(model, config, torch)
        sample_rate = int(model.model.sample_rate)

        def generate(job):
            audio = model.generate(prompt=job["prompt"], negative_prompt=config["negative_prompt"] or None, duration=job["duration_seconds"], steps=config["num_inference_steps"], cfg_scale=config["guidance_scale"], seed=job["seed"], batch_size=1)
            return audio[0].detach().float().cpu().transpose(0, 1).numpy()

    return generate, sample_rate, provenance


def run_plan(plan, output_dir, limit=1, gpu=None, allow_download=False):
    validate_plan(plan)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= len(plan["jobs"]):
        raise ValueError("limit 必须在 1 与计划任务数之间")
    inherited_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected = select_gpu(gpu)
    if not allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output = Path(output_dir)
    if output.exists():
        raise ValueError("输出目录已存在；请选择新目录，避免覆盖实验")
    output.mkdir(parents=True)
    record = {
        "schema_version": "animal-voice-run-v1", "status": "starting", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_version": __version__, "source_sha256": {path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        "plan_sha256": object_hash(plan), "plan": plan, "selected_cuda_device": selected,
        "inherited_cuda_visible_devices": inherited_mask,
        "download_allowed": allow_download, "packages": package_versions(), "requested_jobs": limit, "completed_jobs": [],
    }
    write_json(output / "run.json", record)
    started = time.perf_counter()
    try:
        try:
            import torch
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("生成依赖缺失：请先在独立模型环境安装相应依赖并运行 doctor；未生成任何模拟音频") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("当前 PyTorch 无可用 CUDA；驱动信息不能代替模型运行环境检查")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        props = torch.cuda.get_device_properties(0)
        record["gpu"] = {"name": props.name, "total_memory_bytes": props.total_memory, "compiled_cuda": torch.version.cuda}
        load_start = time.perf_counter()
        generate, sample_rate, provenance = _load_backend(plan["config"], torch, allow_download)
        torch.cuda.synchronize()
        record.update(model=provenance, sample_rate=sample_rate, model_load_seconds=time.perf_counter() - load_start, status="generating")
        write_json(output / "run.json", record)
        for job in plan["jobs"][:limit]:
            job_started = time.perf_counter()
            with torch.inference_mode():
                audio = generate(job)
            torch.cuda.synchronize()
            generation_seconds = time.perf_counter() - job_started
            tensor = torch.as_tensor(audio)
            if tensor.ndim not in (1, 2) or tensor.shape[0] < 1 or not bool(torch.isfinite(tensor).all()):
                raise RuntimeError(f"{job['job_id']}: 模型输出形状异常或含非有限值")
            actual_duration = tensor.shape[0] / sample_rate
            if abs(actual_duration - job["duration_seconds"]) > 0.02:
                raise RuntimeError(f"{job['job_id']}: 实际时长 {actual_duration} 与请求不符")
            path = output / (job["job_id"] + ".wav")
            saved = save_generated_audio(path, audio, sample_rate, backend=plan["config"]["backend"])
            record["completed_jobs"].append({
                "job_id": job["job_id"], **saved, "seed": job["seed"],
                "generation_seconds": generation_seconds, "real_time_factor": generation_seconds / actual_duration,
            })
            if getattr(generate, "last_generation_metadata", None):
                from copy import deepcopy
                record["completed_jobs"][-1]["generation_metadata"] = deepcopy(generate.last_generation_metadata)
            write_json(output / "run.json", record)
        record["status"] = "complete"
        record["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated(0)
        record["peak_reserved_vram_bytes"] = torch.cuda.max_memory_reserved(0)
    except BaseException as exc:
        record["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "run.json", record)
    return record

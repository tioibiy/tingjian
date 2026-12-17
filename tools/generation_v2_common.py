"""Shared evidence and offline loading for isolated generation diagnostics."""
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, object_hash, write_json
from animal_voice.runner import package_versions, select_gpu

SA3_MODULE_SHA = "7815ea738ed31928a5c85333e52f7e4c231ed056e451742d45e4597fff79e490"


def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def prepare_device(device, gpu=None):
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if device == "cuda":
        # An isolated diagnostic never assigns itself an unallocated GPU.
        if not inherited:
            raise RuntimeError("Set the allocated CUDA_VISIBLE_DEVICES before running this diagnostic")
        selected = select_gpu(gpu)
    else:
        if gpu is not None:
            raise ValueError("--gpu requires --device cuda")
        selected = None
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(4)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Allocated CUDA device is not available")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
    return torch, {"device": device, "selected_cuda_device": selected,
                   "inherited_cuda_visible_devices": inherited, "packages": package_versions()}


def verified_sa3_files(config):
    root = project_path(config["local_model_dir"])
    manifest = read_json(root / "download_manifest.json")
    expected_repo = "stabilityai/stable-audio-3-" + config["model_id"]
    if config["model_id"] not in ("small-sfx-base", "medium-base"):
        raise ValueError("Diagnostic supports the two publicly downloaded base models only")
    if manifest.get("repo") != expected_repo or manifest.get("revision") != config["revision"]:
        raise ValueError("Model manifest/revision does not match the requested base model")
    hashes = {}
    for entry in manifest["files"]:
        path = (root / entry["file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Out-of-root model file")
        actual = file_hash(path)
        if actual != entry["sha256"]:
            raise ValueError(f"Model file hash mismatch: {entry['file']}")
        hashes[entry["file"]] = actual
    for name in ("model.safetensors", "model_config.json"):
        if name not in hashes:
            raise ValueError(f"Missing verified model file: {name}")
    model_config = read_json(root / "model_config.json")
    changes = []
    for condition in model_config["model"]["conditioning"]["configs"]:
        if condition["type"] == "t5gemma":
            value = condition["config"]
            changes.append({"field": "t5gemma.repo_id", "original": value["repo_id"], "effective": str(root)})
            value["repo_id"] = str(root)
    if len(changes) != 1:
        raise ValueError("Unexpected text encoder configuration")
    return root, model_config, {"source_repo": expected_repo, "resolved_revision": config["revision"],
                              "files_sha256": hashes, "config_overrides": changes,
                              "effective_config_sha256": object_hash(model_config)}


def load_sa3(config, device, torch):
    from stable_audio_3 import StableAudioModel
    from stable_audio_3.loading_utils import load_diffusion_cond
    import stable_audio_3.model as module
    root, model_config, provenance = verified_sa3_files(config)
    actual_sha = file_hash(module.__file__)
    if actual_sha != SA3_MODULE_SHA:
        raise ValueError("Upstream generation source changed; inspect clamp/capture boundary first")
    network = load_diffusion_cond(model_config, root / "model.safetensors", device=device, model_half=device == "cuda")
    provenance["checkpoint_verification"] = verify_sa3_network(network, root / "model.safetensors", torch)
    network.use_lora, network.lora_names = False, []
    model = StableAudioModel(network, model_config, device, device == "cuda")
    if config.get("adapter_path"):
        from animal_voice.runner import load_verified_lora
        adapter_config = {**config, "adapter_path": str(project_path(config["adapter_path"]))}
        provenance["adapter"] = load_verified_lora(model, adapter_config, torch)
    provenance["upstream_model_module_sha256"] = actual_sha
    return model, module, provenance


def verify_sa3_network(network, checkpoint_path, torch):
    """Audit the official permissive loader without changing its implementation."""
    from safetensors import safe_open
    from stable_audio_3.loading_utils import remap_state_dict_keys
    import stable_audio_3.loading_utils as loader_module
    model_state = network.state_dict()
    shapes, dtypes, runtime_dtypes, elements = [], set(), set(), 0
    with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
        original_keys = list(checkpoint.keys())
        # The publisher remaps one component from historical state names. Use the
        # exact same remapping, then require a bijection and complete coverage.
        mapping = remap_state_dict_keys({key: key for key in original_keys}, model_state)
        if len(mapping) != len(original_keys):
            raise ValueError("Official checkpoint key remapping is not one-to-one")
        missing, unexpected = set(model_state) - set(mapping), set(mapping) - set(model_state)
        if missing or unexpected:
            raise ValueError(f"Incomplete SA3 checkpoint: missing={sorted(missing)[:12]}, unexpected={sorted(unexpected)[:12]}")
        for key, source_key in mapping.items():
            actual = model_state[key].detach().cpu()
            expected = checkpoint.get_tensor(source_key)
            if actual.shape != expected.shape:
                raise ValueError(f"SA3 checkpoint shape mismatch: {source_key} -> {key}")
            converted = expected.to(dtype=actual.dtype)
            if not torch.equal(actual, converted):
                raise ValueError(f"Loaded SA3 tensor differs from checkpoint: {key}")
            if actual.is_floating_point() and (not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all())):
                raise ValueError(f"Nonfinite SA3 weight: {key}")
            shapes.append({"key": key, "source_key": source_key, "shape": list(actual.shape)})
            dtypes.add(str(expected.dtype))
            runtime_dtypes.add(str(actual.dtype))
            elements += actual.numel()
    return {"status": "complete", "checkpoint_tensor_count": len(original_keys), "loaded_tensor_count": len(model_state),
            "missing_keys": [], "unexpected_keys": [], "key_remapping_bijective": True,
            "all_finite": True, "exact_after_runtime_dtype_conversion": True, "verified_elements": elements,
            "key_shapes_sha256": object_hash(shapes), "checkpoint_dtypes": sorted(dtypes),
            "runtime_dtypes": sorted(runtime_dtypes), "upstream_loader_source_sha256": file_hash(loader_module.__file__)}


def audio_statistics(audio):
    import numpy as np
    values = np.asarray(audio, dtype=np.float64)
    if values.ndim != 2 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Audio must be nonempty finite [frames,channels]")
    absolute = np.abs(values)
    return {"frames": int(values.shape[0]), "channels": int(values.shape[1]),
            "peak_amplitude": float(absolute.max()), "rms_amplitude": float(np.sqrt(np.mean(values ** 2))),
            "overrange_sample_count": int(np.count_nonzero(absolute > 1.0)),
            "overrange_sample_fraction": float(np.mean(absolute > 1.0)),
            "near_full_scale_sample_fraction": float(np.mean(absolute >= 0.999))}


def save_audio(path, audio, sample_rate):
    import soundfile as sf
    stats = audio_statistics(audio)
    sf.write(path, audio, sample_rate, subtype="FLOAT")
    return {"file": Path(path).name, "sha256": file_hash(path), "sample_rate": sample_rate,
            "duration_seconds": stats["frames"] / sample_rate, "subtype": "FLOAT", **stats}


def save_clamp_comparison(directory, raw, clamped, sample_rate, clamped_name="upstream_clamped"):
    import numpy as np
    directory.mkdir(parents=True, exist_ok=False)
    if raw.shape != clamped.shape or not np.array_equal(np.clip(raw, -1, 1), clamped):
        raise ValueError("Captured raw output does not reproduce upstream clamp exactly")
    raw_stats = audio_statistics(raw)
    gain = min(1.0, 0.95 / max(raw_stats["peak_amplitude"], 1e-12))
    artifacts = {
        "raw_decoder": save_audio(directory / "raw_decoder.wav", raw, sample_rate),
        clamped_name: save_audio(directory / (clamped_name + ".wav"), clamped, sample_rate),
        "raw_common_gain": save_audio(directory / "raw_common_gain.wav", raw * gain, sample_rate),
        "clamped_common_gain": save_audio(directory / "clamped_common_gain.wav", clamped * gain, sample_rate),
    }
    return {"artifacts": artifacts, "clamp_reproduction_exact": True, "common_preview_gain": gain,
            "common_preview_gain_db": 20 * math.log10(gain),
            "clamp_changed_sample_count": int(np.count_nonzero(raw != clamped)),
            "preview_processing": "one constant gain applied to both versions; no filtering, limiting, compression, or normalization by window",
            "interpretation": "Overrange and clamp are measurable. Whether they explain perceived metallic sound requires matched listening."}

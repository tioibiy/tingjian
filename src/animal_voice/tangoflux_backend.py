"""Verified offline TangoFlux backend; use the isolated TangoFlux environment."""
import importlib.util
import ast
import hashlib
import json
import math
from pathlib import Path

from .common import file_hash

ROOT = Path(__file__).resolve().parents[2]


def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verify_files(root, repo, revision, required):
    manifest = read_json(root / "download_manifest.json")
    if manifest.get("repo") != repo or manifest.get("revision") != revision:
        raise ValueError("Publisher repository/revision does not match configuration")
    hashes = {}
    for entry in manifest["files"]:
        target = (root / entry["file"]).resolve()
        if not target.is_relative_to(root) or file_hash(target) != entry["sha256"]:
            raise ValueError(f"Publisher file verification failed: {entry['file']}")
        hashes[entry["file"]] = entry["sha256"]
    if set(required) - set(hashes):
        raise ValueError(f"Missing verified files: {sorted(set(required) - set(hashes))}")
    return hashes


def load_tangoflux(config, device, torch):
    from diffusers import AutoencoderOobleck
    from safetensors.torch import load_file
    from transformers import T5Config, T5EncoderModel
    root, t5_root = project_path(config["local_model_dir"]), project_path(config["text_encoder_dir"])
    weights_hashes = verify_files(root, config["model_repo"], config["revision"],
                                  ["tangoflux.safetensors", "vae.safetensors", "config.json"])
    t5_hashes = verify_files(t5_root, "google/flan-t5-large", config["text_encoder_revision"],
                            ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model"])
    source = project_path(config["source_file"])
    if file_hash(source) != config["source_sha256"]:
        raise ValueError("Pinned official TangoFlux source file changed")
    spec = importlib.util.spec_from_file_location("animal_voice_pinned_tangoflux_model", source)
    module = importlib.util.module_from_spec(spec)
    # The publisher imports a training-data stack that is never referenced in
    # this module. Preserve its source bytes/hash, and omit exactly that unused
    # import from the inference-only execution tree. No model code is rewritten.
    source_text = source.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=str(source))
    omitted = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "datasets"]
    if len(omitted) != 1 or [(x.name, x.asname) for x in omitted[0].names] != [("load_dataset", None), ("Audio", None)]:
        raise ValueError("The pinned unused training-data import changed")
    if any(isinstance(node, ast.Name) and node.id in {"load_dataset", "Audio"} for node in ast.walk(tree)):
        raise ValueError("Training-data names are now used; do not omit their import")
    source_lines = source_text.splitlines(keepends=True)
    if omitted[0].end_lineno != omitted[0].lineno:
        raise ValueError("Unexpected multiline training-data import")
    source_lines[omitted[0].lineno - 1] = "# Inference adapter: omit verified unused training-data import.\n"
    executed_source = "".join(source_lines)
    executed_source_sha256 = hashlib.sha256(executed_source.encode("utf-8")).hexdigest()
    exec(compile(executed_source, str(source), "exec"), module.__dict__)

    class ArchitectureOnlyT5:
        @classmethod
        def from_pretrained(cls, name):
            if Path(name).resolve() != t5_root:
                raise ValueError("Unexpected text encoder path")
            return T5EncoderModel(T5Config.from_pretrained(t5_root, local_files_only=True))

    # Only change the constructor's weight source. Full text-encoder parameters are
    # subsequently loaded from TangoFlux's pinned safetensors and checked strictly.
    original_class = module.T5EncoderModel
    module.T5EncoderModel = ArchitectureOnlyT5
    try:
        network = module.TangoFlux(read_json(root / "config.json"), text_encoder_dir=str(t5_root))
    finally:
        module.T5EncoderModel = original_class
    weights = load_file(root / "tangoflux.safetensors", device="cpu")
    expected_missing = "text_encoder.encoder.embed_tokens.weight"
    shared = network.text_encoder.shared.weight
    tied = network.text_encoder.encoder.embed_tokens.weight
    if shared.data_ptr() != tied.data_ptr():
        raise ValueError("Expected T5 encoder embedding alias is not shared")
    status = network.load_state_dict(weights, strict=False)
    if set(status.missing_keys) != {expected_missing} or status.unexpected_keys:
        raise ValueError(f"Incomplete TangoFlux checkpoint: {status}")
    if "text_encoder.shared.weight" not in weights or not torch.equal(shared.detach(), weights["text_encoder.shared.weight"]):
        raise ValueError("Bundled text embedding did not load exactly")
    for key, value in network.state_dict().items():
        checkpoint_key = "text_encoder.shared.weight" if key == expected_missing else key
        if checkpoint_key not in weights or value.shape != weights[checkpoint_key].shape or not torch.equal(value, weights[checkpoint_key]):
            raise ValueError(f"TangoFlux loaded tensor does not match verified checkpoint: {key}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite TangoFlux tensor: {key}")
    weight_count = len(weights)
    del weights
    vae = AutoencoderOobleck()
    vae_state = load_file(root / "vae.safetensors", device="cpu")
    vae.load_state_dict(vae_state, strict=True)
    loaded_vae_state = vae.state_dict()
    for key, value in vae_state.items():
        if not torch.equal(loaded_vae_state[key], value):
            raise ValueError(f"VAE loaded tensor does not exactly match checkpoint: {key}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite VAE tensor: {key}")
    vae_count = len(vae_state)
    del vae_state
    # Float32 matches the publisher's reference wrapper; no silent half conversion.
    network = network.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    vae = vae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    provenance = {"source_repo": config["model_repo"], "resolved_revision": config["revision"],
                  "files_sha256": weights_hashes, "text_config_and_tokenizer_sha256": t5_hashes,
                  "source_file_sha256": config["source_sha256"], "source_commit": config["source_commit"],
                  "adapter_source_sha256": file_hash(__file__),
                  "executed_source_sha256": executed_source_sha256,
                  "source_execution_override": "Omit the AST import 'from datasets import load_dataset, Audio' only after confirming neither name is referenced anywhere in the pinned module; all model classes/functions are unchanged",
                  "text_encoder_weight_source": "TangoFlux checkpoint, no separate T5 weight download",
                  "loaded_tensor_count": weight_count, "vae_tensor_count": vae_count,
                  "only_missing_key": expected_missing, "missing_key_verified_shared_storage": True,
                  "all_loaded_tensors_exact_and_finite": True, "runtime_dtype": "torch.float32",
                  "clap_limitation": "TangoFlux uses CLAP in preference optimization; CLAP is not an independent quality judge for this model",
                  "duration_boundary_policy": {
                      "version": "tangoflux-real-extra-latent-v1", "publisher_latent_length": int(network.audio_seq_len),
                      "decoder_frames_per_latent": math.prod(vae.config.downsampling_ratios),
                      "publisher_native_decoded_frames": int(network.audio_seq_len) * math.prod(vae.config.downsampling_ratios),
                      "description": "Keep 645 latents unless requested frames exceed native capacity; near 30 seconds use ceil(requested_frames/2048)=646. All latents are randomly initialized and undergo every diffusion step, then the VAE decodes them. Crop only excess final frames; no padding, tail copying, or resampling.",
                      "deviation_from_publisher": "The publisher fixes audio_seq_len=645 and yields 29.9537414966 seconds at its advertised 30-second boundary. One extra generated latent is an explicit boundary extension."}}
    return network, vae, provenance


def duration_generation_parameters(network, vae, job):
    duration = job["duration_seconds"]
    if not math.isfinite(duration) or not 1 <= duration <= min(30, network.max_duration):
        raise ValueError("Requested duration exceeds TangoFlux native range")
    sample_rate = int(vae.config.sampling_rate)
    hop = math.prod(vae.config.downsampling_ratios)
    original_length = int(network.audio_seq_len)
    if (original_length, hop, sample_rate) != (645, 2048, 44100):
        raise ValueError("TangoFlux duration boundary requires the verified 645-latent/2048-hop/44100-Hz configuration")
    frames = int(duration * sample_rate)
    effective_length = max(original_length, math.ceil(frames / hop))
    if effective_length > original_length + 1:
        raise ValueError("Only the verified one-latent duration boundary extension is allowed")
    return {"version": "tangoflux-real-extra-latent-v1", "requested_duration_seconds": duration,
            "requested_frames": frames, "sample_rate": sample_rate,
            "publisher_latent_length": original_length, "effective_latent_length": effective_length,
            "extra_generated_latents": effective_length - original_length, "decoder_frames_per_latent": hop,
            "padding_frames": 0, "copied_tail_frames": 0,
            "extra_latent_processing": "All latents share the publisher's random initialization, full diffusion loop, and VAE decode"}


def generate_tangoflux(network, vae, job, config, torch, *, return_metadata=False):
    metadata = duration_generation_parameters(network, vae, job)
    original_length = network.audio_seq_len
    try:
        network.audio_seq_len = metadata["effective_latent_length"]
        with torch.inference_mode():
            latents = network.inference_flow(job["prompt"], duration=job["duration_seconds"],
                num_inference_steps=config["num_inference_steps"], guidance_scale=config["guidance_scale"],
                seed=job["seed"], disable_progress=True)
            wave = vae.decode(latents.transpose(2, 1)).sample[0]
    finally:
        network.audio_seq_len = original_length
    frames = metadata["requested_frames"]
    if wave.shape[-1] < frames:
        raise ValueError(f"Generated audio has {wave.shape[-1]} frames, below the requested {frames}; padding is prohibited")
    if not bool(torch.isfinite(wave).all()):
        raise ValueError("TangoFlux decoded audio contains nonfinite values")
    metadata.update(decoded_frames=int(wave.shape[-1]), cropped_final_frames=int(wave.shape[-1]) - frames,
                    latent_shape=list(latents.shape), all_decoded_samples_finite=True)
    audio = wave[:, :frames].detach().float().cpu().transpose(0, 1).numpy()
    return (audio, metadata) if return_metadata else audio


def load_backend(config, torch, allow_download=False):
    """Return the runner's (generate, sample_rate, provenance) contract.

    Generation is offline even if a generic caller allows downloads. Parent job
    scheduling selects the allocated device before importing torch or this loader.
    """
    network, vae, provenance = load_tangoflux(config, "cuda", torch)
    provenance["output_processing"] = "raw decoder float32; no clamp, limiter, filter, or amplitude normalization"
    provenance["supported_requested_duration_seconds"] = [1, 30]
    provenance["publisher_advertised_duration_seconds"] = [1, 30]
    provenance["publisher_native_output_max_duration_seconds"] = 645 * 2048 / 44100
    provenance["inference_mode"] = "eval and torch.inference_mode"

    def generate(job):
        audio, metadata = generate_tangoflux(network, vae, job, config, torch, return_metadata=True)
        generate.last_generation_metadata = metadata
        return audio

    generate.last_generation_metadata = None
    return generate, int(vae.config.sampling_rate), provenance

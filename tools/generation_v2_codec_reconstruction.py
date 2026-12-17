"""Reconstruct explicitly supplied real audio using only the verified SA3 codec."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

from generation_v2_common import (file_hash, prepare_device, project_path, read_json,
                                  save_audio, save_clamp_comparison, verified_sa3_files, write_json)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu")
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--chunked", choices=("on", "off"), default="on")
    args = parser.parse_args()
    config = read_json(project_path(args.config))
    references = [project_path(value) for value in args.reference]
    if len(references) != len(set(references)) or any(not p.is_file() for p in references):
        raise ValueError("Reference files must be existing unique explicit audio paths")
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    record = {"schema_version": "animal-voice-codec-reconstruction-v2", "status": "starting",
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "config": config,
              "seed": args.seed, "chunked": args.chunked == "on", "completed_references": [],
              "scope": "Real source audio through codec encode/decode only; no diffusion or text conditioning"}
    started = time.perf_counter()
    write_json(output / "reconstruction.json", record)
    try:
        torch, runtime = prepare_device(args.device, args.gpu)
        import numpy as np
        import soundfile as sf
        import torchaudio
        from safetensors import safe_open
        from stable_audio_3.factory import create_autoencoder_from_config
        from stable_audio_3.loading_utils import remap_state_dict_keys
        import stable_audio_3.factory as factory_module
        root, model_config, provenance = verified_sa3_files(config)
        record.update(runtime=runtime, model=provenance)
        record["factory_source_sha256"] = file_hash(factory_module.__file__)
        torch.manual_seed(args.seed)
        codec = create_autoencoder_from_config(model_config["model"], model_config["sample_rate"])
        prefix = "pretransform.model."
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as checkpoint:
            state = {key[len(prefix):]: checkpoint.get_tensor(key) for key in checkpoint.keys() if key.startswith(prefix)}
        if not state:
            raise ValueError("No codec weights in verified combined checkpoint")
        state = remap_state_dict_keys(state, codec.state_dict())
        # Unlike the upstream convenience loader, reject all skipped/missing tensors.
        codec.load_state_dict(state, strict=True)
        record["verified_codec_tensor_count"] = len(state)
        del state
        codec = codec.to(device=args.device, dtype=torch.float16 if args.device == "cuda" else torch.float32).eval().requires_grad_(False)
        sample_rate = int(codec.sample_rate)
        for index, reference in enumerate(references, 1):
            data, input_sr = sf.read(reference, dtype="float32", always_2d=True)
            if data.shape[1] not in (1, 2) or not 0 < len(data) / input_sr <= 30 or not np.isfinite(data).all():
                raise ValueError("References must be finite mono/stereo clips of at most 30 seconds")
            ref_output = output / f"reference_{index:02d}"
            ref_output.mkdir()
            shutil.copyfile(reference, ref_output / ("original" + reference.suffix))
            audio = torch.from_numpy(data.T.copy())
            if input_sr != sample_rate:
                audio = torchaudio.functional.resample(audio, input_sr, sample_rate)
            channels = int(codec.in_channels)
            if audio.shape[0] == 1 and channels == 2:
                audio = audio.repeat(2, 1)
            elif audio.shape[0] == 2 and channels == 1:
                audio = audio.mean(dim=0, keepdim=True)
            elif audio.shape[0] != channels:
                raise ValueError("Unsupported codec channel conversion")
            frame_count = audio.shape[-1]
            padding = (-frame_count) % int(codec.min_length)
            prepared = torch.nn.functional.pad(audio, (0, padding)).unsqueeze(0).to(args.device, dtype=next(codec.parameters()).dtype)
            actual_input = prepared[0, :, :frame_count].float().cpu().transpose(0, 1).numpy()
            input_artifact = save_audio(ref_output / "codec_input.wav", actual_input, sample_rate)
            torch.manual_seed(args.seed)
            with torch.inference_mode():
                latents = codec.encode_audio(prepared, chunked=args.chunked == "on")
                reconstructed = codec.decode_audio(latents, chunked=args.chunked == "on")
            if reconstructed.shape[-1] < frame_count:
                raise ValueError("Codec output is shorter than its actual input")
            decoded = reconstructed[0, :, :frame_count].float().cpu().transpose(0, 1).numpy()
            result = save_clamp_comparison(ref_output / "decoded", decoded, np.clip(decoded, -1, 1), sample_rate,
                                           clamped_name="explicit_clamp_comparison")
            mse = float(np.mean((decoded.astype(np.float64) - actual_input) ** 2))
            result.update({"reference_file": str(reference), "reference_sha256": file_hash(reference),
                           "input_sample_rate": input_sr, "input_frames": len(data), "input_channels": data.shape[1],
                           "resampled_frames": frame_count, "padding_frames": padding, "codec_input": input_artifact,
                           "latent_shape": list(latents.shape), "reconstruction_mse": mse,
                           "preprocessing": "resample only when necessary; mono duplicated for stereo codec; pad end with zeros; cast to runtime dtype; no gain or filtering except declared resampler",
                           "interpretation": "Reconstruction difference does not by itself identify metallic sound; listen to original, codec input, and reconstruction."})
            record["completed_references"].append(result)
            record["status"] = "running"
            write_json(output / "reconstruction.json", record)
        record["status"] = "complete"
        if args.device == "cuda":
            record["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated()
    except Exception as exc:
        record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / "reconstruction.json", record)


if __name__ == "__main__":
    main()

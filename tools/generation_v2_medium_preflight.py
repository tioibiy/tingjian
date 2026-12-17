"""Exercise the pinned publisher's SDPA fallback without model weights."""
import argparse
import json
from pathlib import Path
import time

from generation_v2_common import file_hash, prepare_device, project_path, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = project_path(args.output)
    if output.exists():
        raise ValueError("Do not overwrite prior compatibility evidence")
    torch, runtime = prepare_device(args.device)
    import stable_audio_3.models.transformer as transformer
    torch.manual_seed(29)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    cases = []
    for length, window in ((129, 17), (257, 17), (129, 1)):
        q, k, v = [torch.randn(1, 2, length, 64, device=args.device, dtype=dtype) for _ in range(3)]
        mask = transformer._sliding_window_additive_mask(length, length, window, window, args.device, dtype)
        with torch.inference_mode():
            reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
            result = transformer._sliding_window_chunked_halo_sdpa(q, k, v, window, window, chunk_size=64)
        error = float((result.float() - reference.float()).abs().max())
        threshold = 2e-6 if dtype == torch.float32 else 0.002
        if not bool(torch.isfinite(result).all()) or error > threshold:
            raise ValueError(f"Official chunked-halo SDPA disagrees with masked reference: {error}")
        cases.append({"sequence_length": length, "window_left_right": [window, window],
                      "chunk_size": 64, "max_absolute_difference": error, "tolerance": threshold})
    record = {"schema_version": "animal-voice-medium-sdpa-preflight-v2", "status": "complete",
              "runtime": runtime, "transformer_source_sha256": file_hash(transformer.__file__),
              "flash_attn_available": transformer.flash_attn_func is not None,
              "native_fallback_present": True, "cases": cases,
              "limit": "Validates the publisher's attention fallback only. It does not verify medium model loading, complete inference, GPU compatibility on CPU runs, audio quality, or peak VRAM."}
    write_json(output, record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

"""Preserve SA3 decoder output before its final clamp, with an exact control.

Only the process-local call to sample_diffusion is observed; vendor sources,
weights, sampling and the returned upstream audio are unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import threading

_capture_lock = threading.Lock()


@contextmanager
def capture_decoder(module):
    with _capture_lock:
        original = module.sample_diffusion
        outputs = []

        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            if not kwargs.get("decode", True):
                raise ValueError("Expected decoded waveform, not latents")
            outputs.append(result.detach().float().cpu().clone())
            return result

        module.sample_diffusion = capture
        try:
            yield outputs
        finally:
            module.sample_diffusion = original


def generate_raw(model, job, config):
    import numpy as np
    import torch
    import stable_audio_3.model as module

    with torch.inference_mode(), capture_decoder(module) as outputs:
        audio = model.generate(prompt=job["prompt"], negative_prompt=config.get("negative_prompt") or None,
                               duration=job["duration_seconds"], steps=config["num_inference_steps"],
                               cfg_scale=config["guidance_scale"], seed=job["seed"], batch_size=1,
                               disable_tqdm=True)
    if len(outputs) != 1:
        raise RuntimeError("Expected exactly one decoded output")
    frames = int(job["duration_seconds"] * model.model.sample_rate)
    raw = outputs[0][0, :, :frames].transpose(0, 1).numpy()
    legacy = audio[0].detach().float().cpu().transpose(0, 1).numpy()
    if raw.shape != (frames, 2) or not np.isfinite(raw).all():
        raise RuntimeError("Unexpected decoder output shape or non-finite samples")
    if not np.array_equal(np.clip(raw, -1, 1), legacy):
        raise RuntimeError("Captured raw output does not reproduce the exact upstream clamp")
    return raw, legacy


def wave_stats(values, rate):
    import numpy as np
    from scipy.signal import resample_poly
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite nonempty frames/channels")
    peak = float(np.max(np.abs(values)))
    # A 4x FIR estimate is recorded as an estimate, not a hardware true-peak guarantee.
    peak4 = max(peak, float(np.max(np.abs(resample_poly(values, 4, 1, axis=0)))))
    return {"frames": len(values), "sample_rate": rate, "channels": values.shape[1],
            "duration_seconds": len(values) / rate, "peak": peak, "peak_4x_estimate": peak4,
            "rms": float(np.sqrt(np.mean(values.astype(np.float64) ** 2))),
            "samples_over_one": int(np.count_nonzero(np.abs(values) > 1)),
            "samples_at_one": int(np.count_nonzero(np.abs(values) == 1)),
            "boundary_fraction": float(np.mean(np.abs(values) == 1))}


def safe_playback(raw, rate):
    import numpy as np
    stats = wave_stats(raw, rate)
    ceiling = 10 ** (-1.0 / 20)
    gain = min(1.0, ceiling / max(stats["peak_4x_estimate"], 1e-12))
    playback = (raw.astype(np.float64) * gain).astype(np.float32)
    measured = wave_stats(playback, rate)
    if measured["peak_4x_estimate"] > ceiling + 1e-6:
        raise RuntimeError("Playback headroom verification failed")
    return playback, gain


def save_wave(path, values, rate):
    import numpy as np
    import soundfile as sf
    from animal_voice.common import file_hash
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, values, rate, subtype="FLOAT")
    actual, actual_rate = sf.read(path, always_2d=True, dtype="float32")
    if actual_rate != rate or not np.array_equal(actual, values):
        raise RuntimeError("FLOAT WAV samples changed when saved")
    return {"path": str(path), "sha256": file_hash(path), **wave_stats(actual, rate)}

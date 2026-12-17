"""Save actual generated audio and an explicitly attenuated Tango playback copy."""
from pathlib import Path

from .common import file_hash


def save_generated_audio(path, audio, sample_rate, *, backend):
    """Return metadata for the saved playback WAV; preserve Tango's raw FLOAT WAV."""
    import numpy as np
    import soundfile as sf

    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError("Generated audio output must be a WAV file")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("Audio sample rate must be a positive integer")
    raw = np.asarray(audio, dtype=np.float32)
    if raw.ndim == 1:
        raw = raw[:, None]
    if raw.ndim != 2 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("Generated audio must be nonempty finite [frames, channels]")
    raw_path = path.with_name(path.stem + ".raw.wav") if backend == "tangoflux" else None
    if path.exists() or (raw_path is not None and raw_path.exists()):
        raise FileExistsError("Refusing to overwrite generated audio")

    def save_verified(target, values):
        sf.write(target, values, sample_rate, subtype="FLOAT")
        saved, rate = sf.read(target, dtype="float32", always_2d=True)
        info = sf.info(target)
        if rate != sample_rate or info.subtype != "FLOAT" or not np.array_equal(saved, values):
            raise RuntimeError("Saved FLOAT WAV does not exactly preserve the intended samples")
        return {"path": target.name, "sha256": file_hash(target), "sample_rate": rate,
                "frames": info.frames, "channels": info.channels, "duration_seconds": info.frames / rate,
                "peak_amplitude": float(np.abs(saved).max()),
                "rms_amplitude": float(np.sqrt(np.mean(saved.astype(np.float64) ** 2)))}

    if raw_path is None:
        return save_verified(path, raw)

    raw_peak = float(np.abs(raw).max())
    # Leave quiet signals untouched. A one-ULP margin prevents FLOAT rounding
    # from putting a scaled sample just above the advertised 0.95 ceiling.
    target_peak = float(np.nextafter(np.float32(0.95), np.float32(0)))
    gain = target_peak / raw_peak if raw_peak > 0.95 else 1.0
    playback = (raw.astype(np.float64) * gain).astype(np.float32) if gain < 1.0 else raw
    if float(np.abs(playback).max()) > 0.95:
        raise RuntimeError("Constant-gain playback exceeds the verified peak ceiling")
    raw_metadata = save_verified(raw_path, raw)
    metadata = save_verified(path, playback)
    metadata.update(raw_path=raw_metadata["path"], raw_sha256=raw_metadata["sha256"],
                    raw_peak_amplitude=raw_metadata["peak_amplitude"], raw_rms_amplitude=raw_metadata["rms_amplitude"],
                    playback_constant_gain=gain, playback_peak_ceiling=0.95,
                    processing="Tango raw decoder samples retained as FLOAT WAV. Playback/download uses one constant gain only when raw peak exceeds 0.95; no amplification, filtering, hard clamp, limiting, padding, or tail copying.")
    return metadata

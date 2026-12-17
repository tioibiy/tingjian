"""Prespecified V3 waveform augmentation and frozen boundary comparisons.

Artificial silence is valid input. Internal minimum-length padding is not.
Coverage is a nominal token-grid experiment, not a physical receptive field.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np

from .affect_features_v2 import AffectFeatureExtractor, _mono, sequence_statistics

TRAIN_CONDITIONS = ("gain", "noise", "silence")
STRESS_CONDITIONS = ("gain_low", "gain_high", "noise20", "noise30", "silence", "composite")
FEATURES = {"egemaps88": "egemaps", "panns_mean": "panns_mean", "beats_mean": "beats_mean"}
PROCESSORS = ("right_uniform", "center_uniform", "right_coverage", "center_coverage")


def wave_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def seed_for(dataset, sample_id, condition, phase):
    key = f"affect-v3-{phase}-20261016|{dataset}|{sample_id}|{condition}"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")


def perturb(waveform, rate, dataset, sample_id, condition, *, phase="train"):
    x = _mono(waveform, rate).copy()
    original = x.copy()
    if phase not in ("train", "stress") or condition not in (TRAIN_CONDITIONS if phase == "train" else STRESS_CONDITIONS):
        raise ValueError("Unknown phase or perturbation")
    seed = seed_for(dataset, sample_id, condition, phase)
    rng = np.random.default_rng(seed)
    gain_db, snr_db, before_seconds, after_seconds = None, None, 0., 0.
    if condition in ("gain", "gain_low", "gain_high", "composite"):
        gain_db = float(rng.uniform(-9., 6.)) if phase == "train" else 20. * math.log10(1.6 if condition == "gain_high" else .35)
        x = (x * np.float32(10. ** (gain_db / 20.))).astype(np.float32)
    noise_rms, reference_rms = 0., float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    measured_snr_db, requested_snr_db = None, None
    if condition in ("noise", "noise20", "noise30", "composite"):
        snr_db = float(rng.uniform(20., 35.)) if phase == "train" else (30. if condition == "noise30" else 20.)
        requested_snr_db = snr_db
        before_noise = x.astype(np.float64)
        noise = rng.normal(size=len(x))
        noise_rms = reference_rms * 10. ** (-snr_db / 20.)
        noise *= noise_rms / np.sqrt(np.mean(noise ** 2))
        x = (x.astype(np.float64) + noise).astype(np.float32)
        if reference_rms > 0:
            measured_snr_db = float(20*np.log10(reference_rms / np.sqrt(np.mean((x.astype(np.float64)-before_noise)**2))))
        else:
            snr_db = None
    if condition == "silence" or condition == "composite":
        before_seconds, after_seconds = (float(rng.uniform(.05, .25)), float(rng.uniform(.05, .25))) if phase == "train" else (.15, .30)
    before, after = round(before_seconds * rate), round(after_seconds * rate)
    x = np.pad(x, (before, after))
    return x, {"phase": phase, "condition": condition, "seed": seed, "original_samples": len(original),
        "transformed_samples": len(x), "sample_rate": int(rate), "gain_db": gain_db, "snr_db": snr_db,
        "requested_snr_db": requested_snr_db, "measured_snr_db": measured_snr_db,
        "zero_signal_snr_undefined": reference_rms == 0 and requested_snr_db is not None,
        "noise_reference_rms": reference_rms, "noise_added_rms": noise_rms,
        "silence_before_samples": before, "silence_after_samples": after,
        "clipping_applied": False, "peak": float(np.abs(x).max()),
        "original_sha256": wave_hash(original), "transformed_sha256": wave_hash(x),
        "order": "gain then noise over active segment then silence; artificial silence remains valid input"}


def shifted_support(count, step, support, duration, left_seconds):
    starts = np.arange(count, dtype=np.float64) * step
    ends = starts + support
    overlap = np.maximum(0., np.minimum(ends, left_seconds + duration) - np.maximum(starts, left_seconds))
    coverage = np.clip(overlap / support, 0., 1.).astype(np.float32)
    return coverage, coverage > 0


def coverage_mean(sequence, coverage):
    seq, cov = np.asarray(sequence, dtype=np.float32), np.asarray(coverage, dtype=np.float64)
    if seq.ndim != 2 or cov.shape != (len(seq),) or not np.isfinite(seq).all() or not np.isfinite(cov).all() or (cov < 0).any() or (cov > 1).any() or cov.sum() <= 0:
        raise ValueError("Invalid coverage pooling inputs")
    chosen = cov > 0
    if chosen.sum() == 1:
        return seq[chosen][0].copy()  # Exact one-token negative control.
    return (np.sum(seq.astype(np.float64) * cov[:, None], axis=0) / cov.sum()).astype(np.float32)


class BoundaryExtractor(AffectFeatureExtractor):
    def center_panns(self, x, rate):
        x = _mono(x, rate)
        padding = max(0, math.ceil(.32 * rate) - len(x))
        left = padding // 2
        result, audit = super()._panns(np.pad(x, (left, padding-left)), rate)
        coverage, valid = shifted_support(len(result["panns_sequence"]), .32, .32, len(x)/rate, left/rate)
        result["panns_coverage"], result["panns_valid"] = coverage, valid
        audit.update(center_left_samples=left, center_right_samples=padding-left,
                     real_original_samples=len(x), support_shift_seconds=left/rate,
                     native_samples=len(x), native_padding_samples=padding,
                     valid_frames=int(valid.sum()), partial_frames=int(((coverage > 0) & (coverage < 1)).sum()),
                     fully_padded_frames=int((~valid).sum()))
        return result, audit

    def center_beats(self, x, rate):
        import torch
        from scipy.signal import resample_poly
        x = _mono(x, rate)
        if len(x)/rate >= .175:
            return super()._beats(x, rate)
        divisor = math.gcd(rate, 16000)
        samples = resample_poly(x, 16000//divisor, rate//divisor).astype(np.float32) if rate != 16000 else x
        patches = max(1, math.ceil(len(samples)/2560))
        required = (patches*16-1)*160+400
        padding = required-len(samples)
        left = padding//2
        padded = np.pad(samples, (left, padding-left))
        coverage, valid = shifted_support(patches, .16, .175, len(samples)/16000, left/16000)
        with torch.inference_mode():
            fbank = self.beats_model.preprocess(torch.from_numpy(padded[None]).to(self.device))
            if fbank.shape[1] != patches*16:
                raise ValueError("Changed minimum-input patch geometry")
            grid = self.beats_model.patch_embedding(fbank.unsqueeze(1))
            if grid.shape[2:] != (patches, 8):
                raise ValueError("Unexpected BEATs patch grid")
            features = self.beats_model.layer_norm(grid.reshape(1, grid.shape[1], -1).transpose(1, 2))
            if self.beats_model.post_extract_proj is not None:
                features = self.beats_model.post_extract_proj(features)
            features = self.beats_model.dropout_input(features)
            encoded, _ = self.beats_model.encoder(features, padding_mask=torch.from_numpy(np.repeat(~valid, 8)[None]).to(self.device))
            sequence = encoded[0].reshape(patches, 8, 768).mean(dim=1).cpu().numpy().astype(np.float32)
        return {"beats_sequence": sequence, "beats_coverage": coverage, "beats_valid": valid,
                "beats_mean": sequence_statistics(sequence, valid)[0]}, {
            "original_samples_16k": len(samples), "center_left_samples_16k": left,
            "center_right_samples_16k": padding-left, "time_patches": patches,
            "required_samples_same_as_v2": required, "real_audio_preserved": True}

    def boundary(self, wave, rate, baseline, evidence=None):
        x = _mono(wave, rate)
        out, audits = {}, {}
        for family, threshold in (("panns", .32), ("beats", .175)):
            right_weighted = coverage_mean(baseline[family+"_sequence"], baseline[family+"_coverage"])
            if len(x)/rate < threshold:
                centered, audit = getattr(self, "center_"+family)(x, rate)
                if evidence is not None:
                    evidence[family+"_sequence"] = centered[family+"_sequence"]
                    evidence[family+"_coverage"] = centered[family+"_coverage"]
                center_uniform = centered[family+"_mean"]
                center_weighted = coverage_mean(centered[family+"_sequence"], centered[family+"_coverage"])
            else:
                center_uniform, center_weighted = baseline[family+"_mean"].copy(), right_weighted.copy()
                audit = {"center_applied": False, "reason": "whole original input is not shorter than minimum support"}
            out[family+"_mean"] = {"right_uniform": baseline[family+"_mean"], "right_coverage": right_weighted,
                "center_uniform": center_uniform, "center_coverage": center_weighted}
            audits[family] = audit
        return out, audits

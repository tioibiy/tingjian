"""Frozen, waveform-only affect feature extraction; no fitting or label access.

V1 modules are reused without edits. Public arrays carry real time support and
explicit padding coverage. All caches are immutable provenance-bound artifacts.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/affect_features_v2.json"
FAMILY_OUTPUTS = {"egemaps": ("egemaps88",), "panns": ("panns_stats", "panns_sequence", "panns_mean"),
                  "beats": ("beats_mean", "beats_stats", "beats_sequence")}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_config(value=DEFAULT_CONFIG):
    if isinstance(value, dict):
        return json.loads(json.dumps(value))
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _mono(waveform, sample_rate):
    if isinstance(sample_rate, bool) or int(sample_rate) != sample_rate or sample_rate < 1000:
        raise ValueError("Invalid native sample rate")
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty waveform")
    return np.ascontiguousarray(x)


def time_support(count, step, support, duration, start=0.0):
    """Real intersection and coverage; never claim padded support as real audio."""
    begin = np.arange(count, dtype=np.float64) * step
    end = begin + support
    real = np.maximum(0.0, np.minimum(end, duration) - begin)
    coverage = np.clip(real / support, 0.0, 1.0).astype(np.float32)
    valid = coverage > 0
    times = np.stack([np.minimum(begin, duration), np.minimum(end, duration)], axis=1) + start
    return times, coverage, valid


def sequence_statistics(values, valid):
    values, valid = np.asarray(values, dtype=np.float32), np.asarray(valid, dtype=bool)
    if values.ndim != 2 or valid.shape != (len(values),) or not valid.any() or not np.isfinite(values).all():
        raise ValueError("Invalid sequence or all-padding mask")
    x = values[valid]
    return x.mean(axis=0), x.std(axis=0, ddof=0), x.max(axis=0)


def _package_files(directory, extensions=None):
    result = {}
    for p in sorted(Path(directory).rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and (extensions is None or p.suffix in extensions):
            result[str(p.relative_to(directory)).replace("\\", "/")] = digest(p)
    return result


class AffectFeatureExtractor:
    """Select families to avoid loading unused models. CPU is the default."""

    def __init__(self, config=DEFAULT_CONFIG, *, families=("egemaps", "beats", "panns"), device="cpu"):
        self.config = load_config(config)
        self.config_sha256 = digest(config) if not isinstance(config, dict) else object_digest(self.config)
        self.families = tuple(dict.fromkeys(families))
        if not self.families or set(self.families) - set(FAMILY_OUTPUTS):
            raise ValueError("Unknown or empty feature families")
        if device not in ("cpu", "cuda", "cuda:0"):
            raise ValueError("Only explicit CPU or one externally allocated CUDA device is supported")
        self.device, self.provenance, self._temporary_config = device, {}, None
        import torch
        torch.set_num_threads(self.config["cpu_threads"])
        if device.startswith("cuda") and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
            raise ValueError("CUDA requires exactly one externally selected visible GPU")
        self.versions = {n: importlib.metadata.version(n) for n in
                         ("torch", "torchaudio", "numpy", "scipy", "soundfile", "scikit-learn")}
        if device == "cpu" and any(self.versions[k] != v for k, v in self.config["protected_dependencies"].items()):
            raise ValueError("Protected dependency versions changed")
        if "egemaps" in self.families:
            self._load_egemaps()
        if "panns" in self.families:
            from .context_training import load_panns_embedding_model
            self.panns_model, p = load_panns_embedding_model(ROOT / self.config["panns"]["annotation_config"],
                                                          cpu_threads=self.config["cpu_threads"])
            if p["checkpoint_sha256"] != self.config["panns"]["checkpoint_sha256"]:
                raise ValueError("Unexpected PANNs checkpoint")
            self.panns_model = self.panns_model.to(device).eval()
            self.provenance["panns"] = {**p, "actual_device": device,
                "model_sha256": p["checkpoint_sha256"],
                "annotation_config_sha256": digest(ROOT / self.config["panns"]["annotation_config"])}
        if "beats" in self.families:
            self._load_beats()

    def _load_egemaps(self):
        import opensmile
        from opensmile.core import smile as smile_module
        if importlib.metadata.version("opensmile") != self.config["egemaps"]["package_version"]:
            raise ValueError("Wrong openSMILE package version")
        source_root = Path(smile_module.__file__).parent / "config"
        # openSMILE's official Windows wrapper encodes option paths as ASCII.
        # Pass an ASCII relative spelling of the same installed configuration;
        # never modify package code, acoustic settings, or process cwd.
        portable_root = source_root if str(source_root).isascii() else Path(os.path.relpath(source_root, Path.cwd()))
        if not str(portable_root).isascii() or portable_root.resolve() != source_root.resolve():
            raise ValueError("Run from the project directory so openSMILE can use ASCII relative config paths")
        source_hashes = _package_files(source_root)
        if source_hashes != _package_files(portable_root):
            raise ValueError("Portable openSMILE config differs from package")
        class PortableSmile(opensmile.Smile):
            @property
            def default_config_root(self):
                return str(portable_root)
        self.smile = PortableSmile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                  feature_level=opensmile.FeatureLevel.Functionals, num_workers=1)
        self.egemaps_names = list(self.smile.feature_names)
        if len(self.egemaps_names) != 88:
            raise ValueError("Expected exactly 88 eGeMAPSv02 functionals")
        package_root = Path(opensmile.__file__).parent
        hashes = _package_files(package_root, {".py", ".conf", ".inc", ".dll", ".so", ".dylib"})
        self.provenance["egemaps"] = {"package": "opensmile", "version": "2.6.0",
            "feature_names": self.egemaps_names, "package_content_sha256": object_digest(hashes),
            "package_files": hashes, "ascii_relative_config_references_same_files": True,
            "model_sha256": object_digest(hashes), "learned_model": False,
            "missing_policy": self.config["egemaps"]["missing_policy"]}

    def _load_beats(self):
        import torch
        cfg = self.config["beats"]
        source = ROOT / cfg["source_directory"]
        manifest = json.loads((ROOT / cfg["source_manifest"]).read_text(encoding="utf-8"))
        if manifest["revision"] != cfg["source_revision"]:
            raise ValueError("Unexpected BEATs source revision")
        for record in manifest["files"]:
            if digest(ROOT / record["path"]) != record["sha256"]:
                raise ValueError("BEATs vendored source hash mismatch")
        path = ROOT / cfg["checkpoint"]
        if digest(path) != cfg["checkpoint_sha256"]:
            raise ValueError("BEATs weight checksum mismatch")
        download = json.loads((ROOT / cfg["download_manifest"]).read_text(encoding="utf-8"))
        if download["sha256"] != cfg["checkpoint_sha256"] or not download["mirror_hash_verified"]:
            raise ValueError("Missing verified mirror checkpoint provenance")
        # The three reviewed upstream files use absolute sibling imports.
        for name in ("modules", "backbone", "BEATs"):
            filename = source / (name + ".py")
            if name in sys.modules:
                if Path(sys.modules[name].__file__).resolve() != filename.resolve():
                    raise ValueError("Unrelated module shadows official BEATs source")
            else:
                spec = importlib.util.spec_from_file_location(name, filename)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
        module = sys.modules["BEATs"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model_config = module.BEATsConfig(checkpoint["cfg"])
        if model_config.finetuned_model or model_config.input_patch_size != 16 or model_config.encoder_embed_dim != 768:
            raise ValueError("Expected pretrained 16-patch BEATs with 768-dimensional output")
        self.beats_model = module.BEATs(model_config)
        self.beats_model.load_state_dict(checkpoint["model"], strict=True)
        self.beats_model.requires_grad_(False).to(self.device).eval()
        self.provenance["beats"] = {"model_sha256": cfg["checkpoint_sha256"], "device": self.device,
            "source_manifest_sha256": digest(ROOT / cfg["source_manifest"]), "source_revision": manifest["revision"],
            "download_manifest_sha256": digest(ROOT / cfg["download_manifest"]), "download": download,
            "model_config": model_config.__dict__, "weights_only_load": True, "strict_state_dict_load": True,
            "pretraining_overlap": "Unknown; not independently excluded"}

    def _egemaps(self, x, rate):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            frame = self.smile.process_signal(x, rate)
        if frame.shape != (1, 88):
            raise ValueError("Unexpected eGeMAPS shape")
        raw = frame.to_numpy(dtype=np.float32)[0]
        missing = ~np.isfinite(raw)
        values = raw.copy()
        values[missing] = np.nan
        voiced_idx = next((i for i, name in enumerate(self.egemaps_names) if name == "VoicedSegmentsPerSec"), None)
        voiced_value = float(raw[voiced_idx]) if voiced_idx is not None and np.isfinite(raw[voiced_idx]) else None
        return {"egemaps": values, "egemaps_missing": missing}, {"input_samples": len(x), "input_rate": rate,
            "padding_samples": 0, "missing_indices": np.flatnonzero(missing).tolist(),
            "warnings": [str(w.message) for w in caught], "voiced_segments_per_second": voiced_value,
            "no_voicing_detected": voiced_value == 0.0 if voiced_value is not None else None,
            "finite_zero_policy": "Engine-defined zeros retained, including unvoiced functionals; no fabricated measured F0"}

    def _panns(self, x, rate):
        import torch
        from scipy.signal import resample_poly
        native_padding = max(0, math.ceil(.32 * rate) - len(x))
        padded = np.pad(x, (0, native_padding)) if native_padding else x
        divisor = math.gcd(rate, 32000)
        resampled = resample_poly(padded, 32000 // divisor, rate // divisor).astype(np.float32) if rate != 32000 else padded
        captured = []
        hook = self.panns_model.fc_audioset.register_forward_pre_hook(lambda _module, inputs: captured.append(inputs[0].detach().clone()))
        try:
            with torch.inference_mode():
                self.panns_model(torch.from_numpy(np.ascontiguousarray(resampled[None])).to(self.device))
        finally:
            hook.remove()
        if len(captured) != 1 or captured[0].shape[2] != 2048:
            raise ValueError("Unexpected PANNs hook output")
        legacy = captured[0].mean(dim=1)[0].cpu().numpy().astype(np.float32)
        sequence = captured[0][0].cpu().numpy().astype(np.float32)
        times, coverage, valid = time_support(len(sequence), .32, .32, len(x) / rate)
        mean, std, maximum = sequence_statistics(sequence, valid)
        if valid.all():
            mean = legacy.copy()  # Preserve the V1 Torch reduction exactly.
        return {"panns_sequence": sequence, "panns_valid": valid, "panns_times": times,
                "panns_coverage": coverage, "panns_mean": legacy, "legacy_panns_mean": legacy,
                "panns_valid_mean": mean, "panns_std": std,
                "panns_stats": np.concatenate([mean, std, maximum]).astype(np.float32)}, {
            "native_samples": len(x), "native_rate": rate, "native_padding_samples": native_padding,
            "resampled_samples_including_padding": len(resampled), "output_frames": len(sequence),
            "valid_frames": int(valid.sum()), "partial_frames": int(((coverage > 0) & (coverage < 1)).sum()),
            "time_grid": "nominal 0.32-second output grid; not exact CNN receptive fields",
            "legacy_mean_includes_all_hook_frames": True, "fully_padded_frames": int((~valid).sum()),
            "nominal_grid_unrepresented_tail_seconds": max(0.0, len(x)/rate-len(sequence)*.32)}

    def _beats(self, x, rate):
        import torch
        from scipy.signal import resample_poly
        divisor = math.gcd(rate, 16000)
        samples = resample_poly(x, 16000 // divisor, rate // divisor).astype(np.float32) if rate != 16000 else x
        chunk_size = round(self.config["beats"]["chunk_seconds"] * 16000)
        pieces, all_times, all_coverage, all_valid, audits = [], [], [], [], []
        for start in range(0, len(samples), chunk_size):
            chunk = samples[start:start + chunk_size]
            patch_count = max(1, math.ceil(len(chunk) / 2560))
            required_samples = (patch_count * 16 - 1) * 160 + 400
            padded = np.pad(chunk, (0, required_samples - len(chunk)))
            times, coverage, valid = time_support(patch_count, .16, .175, len(chunk) / 16000, start / 16000)
            with torch.inference_mode():
                waveform = torch.from_numpy(padded[None]).to(self.device)
                fbank = self.beats_model.preprocess(waveform)
                if fbank.shape[1] != patch_count * 16:
                    raise ValueError("Unexpected Kaldi filterbank time length")
                grid = self.beats_model.patch_embedding(fbank.unsqueeze(1))
                if grid.shape[2:] != (patch_count, 8):
                    raise ValueError("Unexpected BEATs time/frequency patch geometry")
                features = grid.reshape(1, grid.shape[1], -1).transpose(1, 2)
                features = self.beats_model.layer_norm(features)
                if self.beats_model.post_extract_proj is not None:
                    features = self.beats_model.post_extract_proj(features)
                features = self.beats_model.dropout_input(features)
                mask = torch.from_numpy(np.repeat(~valid, 8)[None]).to(self.device)
                encoded, _ = self.beats_model.encoder(features, padding_mask=mask)
                sequence = encoded[0].reshape(patch_count, 8, 768).mean(dim=1).cpu().numpy().astype(np.float32)
            pieces.append(sequence); all_times.append(times); all_coverage.append(coverage); all_valid.append(valid)
            audits.append({"start_sample_16k": start, "original_samples_16k": len(chunk),
                "padding_samples_16k": len(padded)-len(chunk), "fbank_frames": int(fbank.shape[1]),
                "time_patches": patch_count, "frequency_patches": 8, "partial_patches": int((coverage < 1).sum()),
                "fully_padded_patches": int((~valid).sum()), "dropped_tail_samples": 0})
        seq = np.concatenate(pieces)
        valid = np.concatenate(all_valid)
        mean, std, _ = sequence_statistics(seq, valid)
        return {"beats_sequence": seq, "beats_valid": valid, "beats_times": np.concatenate(all_times),
                "beats_coverage": np.concatenate(all_coverage), "beats_mean": mean, "beats_std": std,
                "beats_stats": np.concatenate([mean, std]).astype(np.float32)}, {
            "resampled_original_samples": len(samples), "chunks": audits, "output_frames": len(seq),
            "valid_frames": int(valid.sum()), "original_audio_preserved": True,
            "time_step_seconds": .16, "fbank_support_seconds": .175,
            "no_batch_padding": True, "pooling": "uniform over valid time steps after frequency-patch averaging"}

    def extract(self, waveform, sample_rate):
        x, rate = _mono(waveform, sample_rate), int(sample_rate)
        result = {"audit": {"native_samples": len(x), "native_rate": rate, "duration_seconds": len(x)/rate,
            "resampling_restores_missing_bandwidth": False, "families": {}}}
        for family in self.families:
            started = time.perf_counter()
            values, audit = getattr(self, "_" + family)(x, rate)
            result.update(values)
            result["audit"]["families"][family] = {**audit, "seconds": time.perf_counter()-started}
        return result

    def close(self):
        if self._temporary_config is not None:
            self._temporary_config.cleanup()
            self._temporary_config = None


def dataset_rows(dataset, config):
    """Exact frozen V1 set; source metadata never enters a feature extractor."""
    cfg = config["datasets"][dataset]
    manifest = ROOT / cfg["manifest"]
    if digest(manifest) != cfg["manifest_sha256"]:
        raise ValueError("Source manifest hash mismatch")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    provenance = {"source_manifest_sha256": digest(manifest), "source_protocol_sha256": None}
    if dataset == "cat":
        protocol_path = ROOT / cfg["protocol"]
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        included = protocol["included_filenames"]
        if len(included) != len(set(included)):
            raise ValueError("Duplicate protocol sample IDs")
        index = {r["filename"]: r for r in rows}
        rows = [{**index[name], "sample_id": name} for name in included]
        if digest(ROOT / cfg["archive"]) != cfg["archive_sha256"]:
            raise ValueError("Cat audio archive hash mismatch")
        provenance.update(source_protocol_sha256=digest(protocol_path), source_archive_sha256=cfg["archive_sha256"])
    else:
        rows = [{**r, "sample_id": r["audio_id"]} for r in rows]
    if len(rows) != cfg["expected_samples"] or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected frozen sample count")
    rows.sort(key=lambda r: r["sample_id"])
    return rows, provenance


def read_source(row, dataset, config, archive=None):
    import soundfile as sf
    if dataset == "cat":
        if archive is None:
            with zipfile.ZipFile(ROOT / config["datasets"][dataset]["archive"]) as z:
                raw = z.read(row["archive_member"])
        else:
            raw = archive.read(row["archive_member"])
    else:
        path = Path(row["local_path"])
        if not path.is_absolute():
            path = ROOT / path
        if not path.resolve().is_relative_to(ROOT):
            # Relocation support uses the recorded repository-relative member.
            path = ROOT / "data/emotionalcanines_research" / row["member"]
        raw = path.read_bytes()
    expected = row["file_sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Audio bytes differ from source manifest")
    wave, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    if wave.shape != (row["frames"], row["channels"]) or rate != row["sample_rate"]:
        raise ValueError("Audio header differs from source manifest")
    return wave, rate


def validate_cache(directory, contract):
    """Reject stale or tampered existing artifacts instead of silently reusing."""
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if any(metadata.get(k) != v for k, v in contract.items()):
        raise ValueError("Immutable feature cache provenance mismatch; use a new directory")
    if digest(directory / "artifact.npz") != metadata["artifact_sha256"]:
        raise ValueError("Feature artifact hash mismatch")
    if "audit_sha256" in metadata and digest(directory / "source_audit.json") != metadata["audit_sha256"]:
        raise ValueError("Per-source feature audit hash mismatch")
    return metadata

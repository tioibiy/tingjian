"""Deterministic audio-only recording features with content-bound caches."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import importlib.metadata
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly, stft
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_BEATS_SHA256 = "8d1b234032a9ccff353612dc6c20982346dc2968b205b79d97303eb5e77bfb34"
EXPECTED_BIRDNET_SHA256 = "55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c"
FEATURE_VERSION = "birdcall-recording-features-v1"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_audio(path):
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate < 1000 or data.size == 0 or not np.isfinite(data).all():
        raise ValueError(f"Invalid or empty audio: {path}")
    mono = np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)
    if len(mono) < max(2, int(0.05 * rate)):
        raise ValueError(f"Audio shorter than 0.05 seconds: {path}")
    return mono, int(rate)


def pcm_sha256(waveform, sample_rate):
    """Exact decoded mono float PCM identity; not an acoustic near-duplicate test."""
    h = hashlib.sha256(str(int(sample_rate)).encode() + b"\0")
    h.update(np.asarray(waveform, dtype="<f4").tobytes())
    return h.hexdigest()


@dataclass
class FeatureConfig:
    kind: str = "logmel"
    sample_rate: int = 32000
    n_mels: int = 96
    n_mfcc: int = 20
    chunk_seconds: float = 4.8
    max_chunks: int = 24
    beats_checkpoint: str = str(PROJECT_ROOT.parent / "models/beats/BEATs_iter3.pt")
    beats_source: str = str(PROJECT_ROOT.parent / "vendor/beats_v2")
    beats_sha256: str = EXPECTED_BEATS_SHA256
    birdnet_checkpoint: str = str(PROJECT_ROOT / "models/birdnet_v24/audio-model.tflite")
    birdnet_sha256: str = EXPECTED_BIRDNET_SHA256
    cpu_threads: int = 4

    def validate(self):
        if self.kind not in {"logmel", "beats", "hybrid", "birdnet"}:
            raise ValueError("Feature kind must be logmel, beats, hybrid or birdnet")
        if self.kind == "birdnet":
            self.chunk_seconds = 3.0  # Fixed input contract of the official V2.4 model.
        if self.sample_rate < 16000 or self.chunk_seconds < 0.2 or self.max_chunks < 1:
            raise ValueError("Invalid sample rate/chunk configuration")
        if not 8 <= self.n_mels <= 256 or not 1 <= self.n_mfcc <= self.n_mels:
            raise ValueError("Invalid mel/MFCC dimensions")
        if self.cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")


def _resample(x, original_rate, target_rate):
    if original_rate == target_rate:
        return x
    divisor = math.gcd(original_rate, target_rate)
    return resample_poly(x, target_rate // divisor, original_rate // divisor).astype(np.float32)


def _chunks(x, rate, seconds, maximum):
    length = max(1, round(seconds * rate))
    starts = list(range(0, len(x), length))
    # Avoid a few leftover samples dominating one recording's statistics.
    if len(starts) > 1 and len(x) - starts[-1] < 0.2 * rate:
        starts[-1] = max(0, len(x) - length)
    if len(starts) > maximum:
        starts = [starts[i] for i in np.unique(np.linspace(0, len(starts) - 1, maximum).round().astype(int))]
    return [(start, x[start:start + length]) for start in starts]


def _mel_bank(sample_rate, n_fft, n_mels):
    low, high = 50.0, min(15000.0, sample_rate / 2)
    to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel = np.linspace(to_mel(low), to_mel(high), n_mels + 2)
    hz = 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    bank = np.zeros((n_mels, len(frequencies)), dtype=np.float32)
    for i in range(n_mels):
        bank[i] = np.maximum(0, np.minimum((frequencies - hz[i]) / (hz[i+1] - hz[i]),
                                         (hz[i+2] - frequencies) / (hz[i+2] - hz[i+1])))
        bank[i] *= 2.0 / (hz[i+2] - hz[i])
    return bank


def _logmel_features(x, rate, n_mels, n_mfcc):
    n_fft, hop = 1024, 320
    padded = np.pad(x, (0, max(0, n_fft - len(x))))
    _, _, z = stft(padded, fs=rate, nperseg=n_fft, noverlap=n_fft-hop,
                   boundary=None, padded=False)
    power = np.abs(z) ** 2
    logmel = np.log(np.maximum(_mel_bank(rate, n_fft, n_mels) @ power, 1e-12))
    # Center log-energy per recording window: microphone gain is a nuisance.
    logmel -= np.max(logmel)
    mfcc = dct(logmel, type=2, axis=0, norm="ortho")[:n_mfcc]
    delta = np.diff(mfcc, axis=1) if mfcc.shape[1] > 1 else np.zeros_like(mfcc)
    stats = [logmel.mean(axis=1), logmel.std(axis=1), np.quantile(logmel, .9, axis=1),
             mfcc.mean(axis=1), mfcc.std(axis=1), np.abs(delta).mean(axis=1)]
    return np.concatenate(stats).astype(np.float32)


class FeatureExtractor:
    def __init__(self, config=None, *, device="cpu"):
        self.config = config if isinstance(config, FeatureConfig) else FeatureConfig(**(config or {}))
        self.config.validate()
        self.device = device
        self.beats = None
        self.provenance = {"feature_version": FEATURE_VERSION, "implementation_sha256": file_sha256(__file__), "config": asdict(self.config),
            "label_access": False, "pooling": "mean and std over deterministic uniformly selected audio windows",
            "pretraining_overlap": "Not applicable"}
        if self.config.kind in {"beats", "hybrid"}:
            self._load_beats()
        if self.config.kind == "birdnet":
            self._load_birdnet()
        # Resource paths and CPU thread count are execution details, not feature
        # identity: a frozen model remains usable after transfer to a GPU host.
        identity = dict(self.provenance)
        identity["config"] = {k: v for k, v in asdict(self.config).items()
                              if k not in {"beats_checkpoint", "beats_source", "birdnet_checkpoint", "cpu_threads"}}
        if self.config.kind not in {"beats", "hybrid"}:
            identity["config"].pop("beats_sha256", None)
        if self.config.kind != "birdnet":
            identity["config"].pop("birdnet_sha256", None)
        self.signature = object_sha256(identity)

    def _load_birdnet(self):
        if self.device != "cpu":
            raise ValueError("BirdNET V2.4 LiteRT extraction uses CPU; select --device cpu")
        checkpoint = Path(self.config.birdnet_checkpoint)
        actual_hash = file_sha256(checkpoint)
        if actual_hash != self.config.birdnet_sha256:
            raise ValueError("BirdNET checksum differs from the explicitly configured checkpoint")
        # Optional dependency remains isolated from the preserved Python env.
        runtime = PROJECT_ROOT / ".runtime/birdnet"
        if importlib.util.find_spec("ai_edge_litert") is None and runtime.is_dir():
            sys.path.insert(0, str(runtime))
        try:
            from ai_edge_litert.interpreter import Interpreter, OpResolverType
        except ImportError as exc:
            raise RuntimeError("BirdNET requires optional ai-edge-litert==2.3.0; install in this project's environment or .runtime/birdnet") from exc
        # LiteRT's native file loader does not reliably accept Windows Unicode
        # paths; bytes preserve the exact verified artifact without moving it.
        self.birdnet = Interpreter(model_content=checkpoint.read_bytes(), num_threads=self.config.cpu_threads,
                                  experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.birdnet.allocate_tensors()
        inputs = self.birdnet.get_input_details()
        tensor = next((t for t in self.birdnet.get_tensor_details() if t["index"] == 545), None)
        if len(inputs) != 1 or inputs[0]["shape"].tolist() != [1, 144000] or tensor is None or tensor["shape"].tolist() != [1, 1024]:
            raise ValueError("Unexpected BirdNET V2.4 input or embedding tensor layout")
        if tensor["name"] != "model/GLOBAL_AVG_POOL/Mean":
            raise ValueError("BirdNET tensor 545 is not the official global-average-pool embedding")
        self.birdnet_input_index = inputs[0]["index"]
        self.provenance.update(birdnet_checkpoint_sha256=actual_hash,
            birdnet_source="https://zenodo.org/records/15050749", birdnet_license="CC BY-NC-SA 4.0",
            birdnet_runtime=importlib.metadata.version("ai-edge-litert"),
            birdnet_embedding={"index": 545, "dimension": 1024, "name": tensor["name"], "sample_rate": 48000},
            birdnet_short_audio_policy="Center pad to 3 seconds with zeros; never repeat or stretch an event",
            pretraining_overlap="Unknown; Xeno-canto overlap with evaluation recordings has not been independently excluded")

    def _birdnet_features(self, x):
        if len(x) > 144000:
            raise ValueError("BirdNET input exceeds the fixed 3-second window")
        padding = 144000 - len(x)
        batch = np.pad(x, (padding // 2, padding - padding // 2))[None].astype(np.float32)
        self.birdnet.set_tensor(self.birdnet_input_index, batch)
        self.birdnet.invoke()
        return self.birdnet.get_tensor(545)[0].copy()

    def _load_beats(self):
        import torch
        checkpoint_path, source = Path(self.config.beats_checkpoint), Path(self.config.beats_source)
        actual_hash = file_sha256(checkpoint_path)
        if actual_hash != self.config.beats_sha256:
            raise ValueError("BEATs checkpoint SHA256 does not match explicitly configured checksum")
        torch.set_num_threads(self.config.cpu_threads)
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        hashes = {}
        for name in ("modules", "backbone", "BEATs"):
            filename = (source / (name + ".py")).resolve()
            hashes[filename.name] = file_sha256(filename)
            if name in sys.modules:
                if Path(sys.modules[name].__file__).resolve() != filename:
                    raise RuntimeError(f"Unrelated module shadows BEATs dependency: {name}")
            else:
                spec = importlib.util.spec_from_file_location(name, filename)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                old_bytecode_setting = sys.dont_write_bytecode
                try:
                    sys.dont_write_bytecode = True  # Read-only reuse of the preserved project's vendor files.
                    spec.loader.exec_module(module)
                finally:
                    sys.dont_write_bytecode = old_bytecode_setting
        module = sys.modules["BEATs"]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        cfg = module.BEATsConfig(checkpoint["cfg"])
        if cfg.finetuned_model or cfg.input_patch_size != 16 or cfg.encoder_embed_dim != 768:
            raise ValueError("Expected pretrained 768-dimensional, patch16 BEATs encoder")
        self.beats = module.BEATs(cfg)
        self.beats.load_state_dict(checkpoint["model"], strict=True)
        self.beats.requires_grad_(False).to(self.device).eval()
        self.provenance.update(beats_checkpoint_sha256=actual_hash, beats_source_hashes=hashes,
                               pretraining_overlap="Unknown; not independently excluded",
                               beats_bandwidth="16 kHz resampling limits audible frequencies to <8 kHz")

    def _beats_features(self, x):
        import torch
        # Mirror official patch ordering while retaining the final real samples.
        patches = max(1, math.ceil(len(x) / 2560))
        required = (patches * 16 - 1) * 160 + 400
        padded = np.pad(x, (0, max(0, required - len(x))))
        with torch.inference_mode():
            fb = self.beats.preprocess(torch.from_numpy(padded[None]).to(self.device))
            grid = self.beats.patch_embedding(fb.unsqueeze(1))
            if grid.shape[2:] != (patches, 8):
                raise RuntimeError("Unexpected BEATs time-frequency patch geometry")
            z = self.beats.layer_norm(grid.reshape(1, grid.shape[1], -1).transpose(1, 2))
            if self.beats.post_extract_proj is not None:
                z = self.beats.post_extract_proj(z)
            z, _ = self.beats.encoder(self.beats.dropout_input(z), padding_mask=None)
            sequence = z[0].reshape(patches, 8, 768).mean(dim=1).cpu().numpy()
        return np.concatenate([sequence.mean(axis=0), sequence.std(axis=0)]).astype(np.float32)

    def extract_array(self, waveform, sample_rate):
        x = np.asarray(waveform, dtype=np.float32)
        if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
            raise ValueError("Expected finite, nonempty mono waveform")
        config, vectors, times = self.config, [], []
        # Slice native audio once, then resample windows for each encoder.
        selected = _chunks(x, sample_rate, config.chunk_seconds, config.max_chunks)
        for start, chunk in selected:
            parts = []
            if config.kind in {"logmel", "hybrid"}:
                parts.append(_logmel_features(_resample(chunk, sample_rate, config.sample_rate),
                                             config.sample_rate, config.n_mels, config.n_mfcc))
            if config.kind in {"beats", "hybrid"}:
                parts.append(self._beats_features(_resample(chunk, sample_rate, 16000)))
            if config.kind == "birdnet":
                parts.append(self._birdnet_features(_resample(chunk, sample_rate, 48000)))
            vectors.append(np.concatenate(parts))
            times.append([start / sample_rate, (start + len(chunk)) / sample_rate])
        vectors = np.stack(vectors)
        feature = np.concatenate([vectors.mean(axis=0), vectors.std(axis=0)]).astype(np.float32)
        if not np.isfinite(feature).all():
            raise ValueError("Non-finite extracted feature")
        return feature, {"native_rate": int(sample_rate), "duration_seconds": len(x) / sample_rate,
                         "rms": float(np.sqrt(np.mean(x.astype(np.float64) ** 2))),
                         "windows": times, "window_count": len(times), "dimension": len(feature),
                         "max_windows": config.max_chunks, "zero_padding_only_for_short_final_windows": True}

    def extract_file(self, path, *, cache_directory=None):
        sha = file_sha256(path)
        key = object_sha256({"audio_sha256": sha, "extractor": self.signature})
        cache = Path(cache_directory) / (key + ".npz") if cache_directory else None
        if cache and cache.is_file():
            with np.load(cache, allow_pickle=False) as stored:
                vector, audit = stored["feature"].copy(), json.loads(str(stored["audit"]))
            if vector.ndim != 1 or not np.isfinite(vector).all() or audit.get("audio_sha256") != sha:
                raise ValueError("Invalid cached feature")
            return vector, audit
        waveform, rate = load_audio(path)
        vector, audit = self.extract_array(waveform, rate)
        audit.update(audio_sha256=sha, pcm_sha256=pcm_sha256(waveform, rate), extractor_signature=self.signature)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".tmp")
            with temporary.open("wb") as f:
                np.savez_compressed(f, feature=vector, audit=json.dumps(audit, ensure_ascii=False))
            temporary.replace(cache)
        return vector, audit

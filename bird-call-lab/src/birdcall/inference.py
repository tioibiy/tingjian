"""Prediction with explicit scope, unsupported classes and abstention."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import threading

import joblib
import numpy as np

from .features import FeatureConfig, FeatureExtractor
from .model import inference_source_hashes

TYPE_EXPLANATIONS = {
    "song": "歌声类标注，常用于繁殖或领地情境；单凭声音不能确认此刻动机。",
    "call": "一般鸣叫类标注，具体功能需结合该鸟种与行为情境。",
    "contact call": "联系鸣叫类标注，可能用于个体间保持联系。",
    "alarm call": "警戒鸣叫类标注，不能仅据此断定存在何种危险。",
    "begging call": "乞食鸣叫类标注，常见于幼鸟索食情境。",
    "flight call": "飞行鸣叫类标注，与 fight（争斗）是不同类别。",
    "nocturnal flight call": "夜间飞行鸣叫类标注。",
    "fight": "争斗相关声音类标注，需要行为观察才能验证实际争斗。",
    "aggressive call": "攻击或对抗相关鸣叫类标注，不等于已证实正在攻击。",
    "distress call": "困境或应激相关鸣叫类标注，需要现场情境验证。",
    "social call": "社交鸣叫类标注，具体功能随鸟种与情境而变。",
}


class Predictor:
    """Reusable inference engine; load encoder/heads once for a UI session."""
    def __init__(self, model_path, device="cpu", beats_checkpoint=None, beats_source=None, birdnet_checkpoint=None):
        self.model_path = Path(model_path)
        self.artifact = joblib.load(self.model_path)
        if self.artifact.get("schema") != "birdcall-model-v1":
            raise ValueError("Unsupported model artifact schema")
        if self.artifact.get("inference_source_hashes") != inference_source_hashes():
            raise ValueError("Inference implementation differs from the frozen model; use the saved source version or retrain")
        self._lock = threading.RLock()
        config = dict(self.artifact["feature_config"])
        defaults = asdict(FeatureConfig())
        for key, override in (("beats_checkpoint", beats_checkpoint), ("beats_source", beats_source),
                              ("birdnet_checkpoint", birdnet_checkpoint)):
            if override is not None:
                config[key] = str(override)
            elif not Path(config[key]).exists() and Path(defaults[key]).exists():
                config[key] = defaults[key]
        self.extractor = FeatureExtractor(config, device=device)
        if self.extractor.signature != self.artifact["feature_signature"]:
            raise ValueError("Feature/encoder identity differs from training; prediction refused")

    def predict(self, audio_path, top_k=5, *, cache_directory=None, silence_rms=1e-5):
        with self._lock:
            return predict_audio(self.model_path, audio_path, top_k=top_k, cache_directory=cache_directory,
                                 silence_rms=silence_rms, _engine=self)


def predict_audio(model_path, audio_path, *, device="cpu", top_k=5, beats_checkpoint=None, beats_source=None, birdnet_checkpoint=None,
                  cache_directory=None, silence_rms=1e-5, _engine=None):
    # Only load an artifact produced by this project or another trusted source:
    # joblib/pickle artifacts may execute Python when deserialized.
    engine = _engine or Predictor(model_path, device=device, beats_checkpoint=beats_checkpoint, beats_source=beats_source,
                                 birdnet_checkpoint=birdnet_checkpoint)
    artifact, extractor = engine.artifact, engine.extractor
    vector, audio_audit = extractor.extract_file(audio_path, cache_directory=cache_directory)
    model, result = artifact["model"], {}
    scores = model.scores(vector[None])
    for task in ("species", "type"):
        classes = getattr(model, task + "_classes")
        values = scores[task][0]
        order = np.argsort(-values)[:max(1, top_k)]
        top = [{"label": classes[int(i)], "score": float(values[int(i)])} for i in order]
        score, threshold = (top[0]["score"] if top else 0), model.thresholds[task]
        reasons = []
        if len(classes) < 2:
            reasons.append("fewer_than_two_supported_training_classes")
        if score < threshold:
            reasons.append("below_validation_selected_score_threshold")
        if audio_audit["rms"] < silence_rms:
            reasons.append("near_silent_audio")
        label = top[0]["label"] if top and not reasons else "unknown"
        result[task] = {"label": label, "accepted": not reasons, "score": score, "threshold": threshold,
                        "abstention_reasons": reasons, "top_candidates": top,
                        "supported_classes": classes,
                        "unsupported_observed_classes": [key for key, value in model.support[task].items() if not value["supported"]]}
        if task == "type":
            result[task]["explanation"] = (TYPE_EXPLANATIONS.get(label, f"匹配标注类别 {label}；需要现场行为证据解释具体功能。")
                                           if label != "unknown" else "当前证据不足，未给出鸣叫类型判断。")
    result.update(schema="birdcall-prediction-v1", audio=audio_audit,
                  type_conditioning="predicted species" if model.config.condition_on_species else "global type head",
                  interpretation="分数是分类器归一化输出，不是校准概率；结果匹配已支持的鸟种/鸣叫类型标注，并非鸟语翻译。",
                  limitations=["未见鸟种、噪声及分布外声音的拒识能力尚未独立验证。",
                               "单标签分类不排除同一段中还存在其他鸣叫类型。",
                               "长录音按固定窗口采样；多个事件可混在一个录音级结果中。"])
    return result

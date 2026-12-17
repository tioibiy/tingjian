"""Offline CPU inference for the trained CatMeows collection-context research heads."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONTEXTS = {"B": {"name": "brushing_by_owner_at_home", "label_zh": "主人在家梳毛"},
            "F": {"name": "waiting_for_food", "label_zh": "等待食物"},
            "I": {"name": "isolation_in_unfamiliar_environment", "label_zh": "在陌生环境中独处"}}


def predict_audio(audio_path, *, feature="panns", model_directory=None, annotation_config=None, cpu_threads=4):
    # CPU mask must be applied before importing audio feature dependencies.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if feature not in {"acoustic", "panns"} or not isinstance(cpu_threads, int) or cpu_threads < 1:
        raise ValueError("Expected acoustic/panns and positive CPU thread count")
    import numpy as np
    import soundfile as sf
    from animal_voice import context_training
    from animal_voice.common import file_hash
    audio_path = Path(audio_path).resolve()
    directory = Path(model_directory or ROOT / "runs/catmeows_context_v1/models").resolve()
    model_path = directory / f"{feature}_final.npz"
    metadata_path = model_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    protocol_path = directory.parent / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if file_hash(protocol_path) != metadata["protocol_sha256"]:
        raise ValueError("Training protocol hash mismatch")
    if file_hash(context_training.__file__) != protocol["training_source_sha256"]:
        raise ValueError("Feature/training source changed since model creation; verify compatibility before use")
    if metadata["feature_family"] != feature or metadata["class_order"] != ["B", "F", "I"]:
        raise ValueError("Unexpected model family or class order")
    if metadata.get("independent_performance_estimate") is not False or metadata.get("test_filenames"):
        raise ValueError("Expected the explicitly all-data-refitted final model")
    samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Audio must contain finite samples")
    started = time.perf_counter()
    if feature == "panns":
        model, provenance = context_training.load_panns_embedding_model(annotation_config or ROOT / "configs/annotation_panns_calibrated_v1.json", cpu_threads=cpu_threads)
        expected = metadata["panns_provenance"]
        # Compare all immutable source checkpoint/config values exposed by the loader.
        for key in ("checkpoint_sha256", "model_sha256", "weights_sha256", "annotation_source_sha256"):
            if key in expected and provenance.get(key) != expected[key]:
                raise ValueError(f"PANNs provenance differs from training: {key}")
        features = context_training.panns_embedding(samples, sample_rate, model)
    else:
        if metadata.get("acoustic_schema") != context_training.ACOUSTIC_SCHEMA:
            raise ValueError("Acoustic feature schema differs from training")
        features = context_training.acoustic_features(samples, sample_rate)
        provenance = {"schema": context_training.ACOUSTIC_SCHEMA["version"]}
    scores = context_training.predict_saved_head(model_path, features)[0]
    prediction = context_training.CLASS_ORDER[int(scores.argmax())]
    return {"schema_version": "animal-context-inference-v1", "device": "cpu", "feature_family": feature,
            "input": {"path": str(audio_path), "sha256": file_hash(audio_path), "sample_rate": int(sample_rate),
                      "channels": int(samples.shape[1]), "frames": len(samples), "duration_seconds": len(samples) / sample_rate},
            "predicted_context_code": prediction, "predicted_context": CONTEXTS[prediction],
            "class_order": list(context_training.CLASS_ORDER), "probabilities": scores.tolist(),
            "scores": [{"context_code": code, **CONTEXTS[code], "score": float(scores[index])}
                       for index, code in enumerate(context_training.CLASS_ORDER)],
            "model": {"path": str(model_path), "sha256": file_hash(model_path), "metadata_sha256": file_hash(metadata_path),
                      "protocol_sha256": file_hash(protocol_path), "all_data_refit": True,
                      "independent_evaluation_of_this_exact_fit": False, "temperature": metadata["temperature"]},
            "feature_provenance": provenance, "feature_dimension": int(len(features)),
            "elapsed_seconds_including_model_load": time.perf_counter() - started,
            "species_detection_performed": False, "emotion_ground_truth": False, "intent_ground_truth": False,
            "limitations": ["分数是三个 CatMeows 采集情境之间的模型分配，不能当作猫的真实情绪、意图或医学判断。",
                "最终模型使用全部 439 条去重录音重新拟合；该最终拟合没有独立测试成绩。",
                "嵌套留组评估只支持训练流程的有限研究证据；仅有 11 个独立主人关联组。",
                "本工具未执行猫声检测，未验证其他动物、背景噪声或不同录音设备上的可靠性。",
                "训练原声为 8 kHz；PANNs 的 32 kHz 重采样不恢复原声缺失的高频信息。",
                "数据仅限科学研究和非商业使用，需遵守原始数据来源的致谢与引用要求。"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Local WAV/audio file readable by SoundFile")
    parser.add_argument("--feature", choices=["acoustic", "panns"], default="panns")
    parser.add_argument("--model-directory", type=Path, default=ROOT / "runs/catmeows_context_v1/models")
    parser.add_argument("--annotation-config", type=Path, default=ROOT / "configs/annotation_panns_calibrated_v1.json")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError("Existing inference evidence will not be overwritten")
    result = predict_audio(args.audio, feature=args.feature, model_directory=args.model_directory,
                           annotation_config=args.annotation_config, cpu_threads=args.cpu_threads)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()

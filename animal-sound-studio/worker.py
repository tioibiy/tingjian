"""Isolated model worker: CPU recognition and CUDA generation never share state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

STUDIO = Path(__file__).resolve().parent
ROOT = STUDIO.parent
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, write_json


def recognize(request, output):
    animal, source = request["animal"], Path(request["source"])
    if animal == "cat":
        sys.path.insert(0, str(ROOT / "tools"))
        from predict_cat_context import predict_audio
        result = predict_audio(source)
        summary = [{"title": "采集情境", "label": result["predicted_context"]["label_zh"],
                    "scores": [{"label": r["label_zh"], "score": r["score"]} for r in result["scores"]]}]
        note = "猫模型识别三个采集情境；分数不代表猫的真实情绪或意图。"
    elif animal == "dog":
        from animal_voice.affect_inference import predict_dog_audio
        from conditions import AROUSAL, VALENCE
        result = predict_dog_audio(source, ROOT / "runs/dog_emotion_v1", request["breed"])
        summary = []
        for key, title, names in (("arousal", "唤醒度", AROUSAL), ("valence", "效价", VALENCE)):
            row = result["predictions"][key]
            summary.append({"title": title, "label": names[row["label"]], "low_confidence": row["low_confidence"],
                            "scores": [{"label": names[k], "score": v} for k, v in row["class_scores"].items()]})
        note = "预测人工感知的情绪评分，仅适用于指定的哈士奇或柴犬；低分时请保留判断。"
    elif animal == "bird":
        sys.path.insert(0, str(ROOT / "bird-call-lab/src"))
        from birdcall.inference import predict_audio
        bird_root = ROOT / "bird-call-lab"
        release = json.loads((bird_root / "reports/release.json").read_text(encoding="utf-8"))
        model = bird_root / release["model_path"]
        if file_hash(model) != release["model_sha256"]:
            raise ValueError("Bird model hash mismatch")
        result = predict_audio(model, source, device="cpu")
        names = json.loads((bird_root / "web/species_names.json").read_text(encoding="utf-8"))
        names.update({"song": "歌声", "call": "一般鸣叫", "contact call": "联系鸣叫", "flight call": "飞行鸣叫",
                      "alarm call": "警戒鸣叫", "drumming": "啄击鼓声", "excitement call": "兴奋相关鸣叫", "unknown": "暂不判断"})
        predictions = result
        summary = [{"title": title, "label": names.get(predictions[key]["label"], predictions[key]["label"]),
                    "low_confidence": not predictions[key]["accepted"],
                    "scores": [{"label": names.get(r["label"], r["label"]), "score": r["score"]}
                               for r in predictions[key]["top_candidates"]]}
                   for key, title in (("species", "鸟种"), ("type", "鸣叫类型"))]
        note = "支持 34 个鸟种、7 类声音。候选分数用于排序，不能翻译具体想法。"
    else:
        raise ValueError("Unsupported animal")
    write_json(output, {"summary": summary, "note": note, "raw": result})


def generate(request, output):
    from quality_generation import run_one
    from conditions import make_job
    config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
    if config.get("adapter_path"):
        config["adapter_strength"] = request.get("strength", 1.0)
    job = make_job(request["condition"], request["seed"], request["duration_seconds"])
    record = run_one(job, config, output.parent / "generated", request.get("output_mode", "safe"))
    if record["status"] != "complete" or len(record["completed_jobs"]) != 1:
        raise RuntimeError("Generation did not complete")
    row = record["completed_jobs"][0]
    write_json(output, {"audio": str(output.parent / "generated" / row["path"]),
                        "audio_sha256": row["sha256"], "metrics": row, "raw": record})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("recognize", "generate"), required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    (recognize if args.kind == "recognize" else generate)(request, args.output)

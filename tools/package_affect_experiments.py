"""Package trained heads and audit evidence without raw audio/base-model weights."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.dog_training import digest, write_json


def main():
    cat_path = ROOT / "runs/catmeows_context_v1/report.json"
    dog_path = ROOT / "runs/dog_emotion_v1/report.json"
    review_path = ROOT / "reports/context_training_review_v1/review_summary.json"
    cat, dog, review = [json.loads(path.read_text(encoding="utf-8")) for path in (cat_path, dog_path, review_path)]
    if cat["status"] != "complete" or dog["status"] != "complete" or review["status"] != "passed_with_scientific_limitations":
        raise ValueError("Training and independent review must be complete")
    dog_inference = json.loads((ROOT / "reports/dog_inference_verification_v1.json").read_text(encoding="utf-8"))
    cat_inference = json.loads((ROOT / "reports/context_inference_smoke/verification.json").read_text(encoding="utf-8"))
    if dog_inference["status"] != "passed":
        raise ValueError("Dog inference parity has not passed")
    summary = {"schema_version": "animal-voice-affect-delivery-v1", "status": "complete_research_baselines_with_limits",
               "created_at_utc": datetime.now(timezone.utc).isoformat(), "device": "local_cpu", "gpu_requested_this_iteration": False,
               "cat": {"source_clips": 440, "training_evaluation_clips": cat["included_clips"], "independent_components": 11,
                       "target": "recording_context_B_F_I", "trained_outer_heads": 15, "final_refitted_heads": 3,
                       "owner_equal_macro_f1": {name: row["owner_equal_weighted"]["macro_f1"] for name, row in cat["evaluation"]["models"].items()},
                       "panns_minus_acoustic_interval": cat["evaluation"]["paired_model_differences"]["panns_minus_acoustic"]["owner_equal_weighted"]["macro_f1"]["bootstrap_95_percentile"],
                       "final_refit_has_independent_test_score": False, "inference_verification": cat_inference},
               "dog": {"source_clips": 1400, "included_clips": sum(dog["split_counts"].values()), "split_counts": dog["split_counts"],
                       "target": "human_perceived_arousal_and_valence", "identity_isolation_independently_verified": False,
                       "trained_heads": dog["model_artifact_count"], "test_primary": {
                           task: {"family": result["primary_family_selected_without_test"],
                                  "accuracy": result["models"][result["primary_family_selected_without_test"]]["accuracy"],
                                  "macro_f1": result["models"][result["primary_family_selected_without_test"]]["macro_f1"]}
                           for task, result in dog["results"].items()}, "inference_verification": dog_inference},
               "intention_model": {"trained": False, "reason": "No independently validated communication-intent labels in either dataset; context and affect scores are not intent truth."},
               "tests": review["latest_full_suite"],
               "scientific_limits": review["scientific_limits"] + dog["limitations"],
               "artifact_report": "reports/情境与情绪实验报告.html"}
    key_files = [cat_path, dog_path, review_path, ROOT / "README.md", ROOT / "reports/情境与情绪实验报告.html",
                 ROOT / "reports/dog_inference_verification_v1.json", ROOT / "reports/context_inference_smoke/verification.json",
                 ROOT / "reports/canine_emotion_source_research.json", ROOT / "reports/emotionalcanines_official_split_audit.json",
                 ROOT / "reports/emotionalcanines_near_duplicate_audit_v1.json"]
    summary["evidence_sha256"] = {str(path.relative_to(ROOT)).replace("\\", "/"): digest(path) for path in key_files}
    summary_path = ROOT / "reports/affect_training_delivery_v1.json"
    write_json(summary_path, summary)
    files = set(key_files + [summary_path])
    for relative in ("runs/catmeows_context_v1", "runs/dog_emotion_v1", "reports/context_training_review_v1"):
        files.update(path for path in (ROOT / relative).rglob("*") if path.is_file())
    for relative in ("configs/context_training_v1.json", "configs/dog_emotion_training_v1.json", "configs/annotation_panns_calibrated_v1.json",
                     "data/emotionalcanines_research/clean_manifest.jsonl", "data/emotionalcanines_research/exclusions.json",
                     "data/emotionalcanines_research/LICENSE", "data/catmeows_research/manifest.jsonl",
                     "reports/requirements_context_emotion_v1.txt", "reports/cat_context_results_v1.png", "reports/dog_affect_results_v1.png",
                     "reports/unit_tests_affect_independent_review_with_src.log"):
        files.add(ROOT / relative)
    for pattern in ("tools/*context*.py", "tools/*emotion*.py", "tools/*affect*.py", "tools/verify_dog_inference.py",
                    "src/animal_voice/*.py", "tests/test_context*.py", "tests/test_dog_training.py"):
        files.update(ROOT.glob(pattern))
    if any(not path.is_file() for path in files):
        raise FileNotFoundError("A required package artifact is missing")
    manifest = {str(path.relative_to(ROOT)).replace("\\", "/"): {"bytes": path.stat().st_size, "sha256": digest(path)} for path in sorted(files)}
    package = ROOT / "reports/情境与情绪模型及评估记录.zip"
    readme = """Animal Voice Lab V3 — 训练头与评估证据包

打开 reports/情境与情绪实验报告.html 查看中文图表与结果；README.md 含复现命令。
猫：采集情境三分类，439条、11个猫/主人关联组；犬：人类评分的唤醒程度/情感效价，1390条、作者固定划分。
保存了模型系数、校准参数、验证选择、逐条预测和独立复核。结果仍是研究基线，无可验证的动物交流意图模型。

本包不含原始音频、基础PANNs权重或Python环境。它们已保存在原项目工作区；换机器复现需按报告来源获取数据和基础权重，并准备记录的依赖版本。
部分原始清单含本机绝对路径，迁移时应重新运行来源审计生成本机清单，不要把修改路径后的清单冒充相同哈希版本。
CatMeows限科学研究/非商业使用并要求致谢引用；EmotionalCanines为CC-BY-NC-SA-4.0。完整来源和原始标签解释见报告。

PACKAGE_MANIFEST.json列出包内文件SHA256。模型使用JSON/NPZ；载入NPZ须allow_pickle=False。
"""
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("请先阅读.txt", readme)
        archive.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for path in sorted(files):
            archive.write(path, str(path.relative_to(ROOT)).replace("\\", "/"))
    with zipfile.ZipFile(package) as archive:
        if archive.testzip() is not None:
            raise ValueError("Package CRC verification failed")
        for name, info in manifest.items():
            import hashlib
            data = archive.read(name)
            if len(data) != info["bytes"] or hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise ValueError(f"Package artifact mismatch: {name}")
    write_json(ROOT / "reports/affect_training_package_v1.json", {"status": "verified", "file": str(package), "file_count": len(manifest)+2,
               "bytes": package.stat().st_size, "sha256": digest(package), "all_member_hashes_and_crc_verified": True,
               "raw_audio_and_base_weights_included": False})
    print(json.dumps({"summary": str(summary_path), "package": str(package), "bytes": package.stat().st_size, "files": len(manifest)+2}, ensure_ascii=False))


if __name__ == "__main__":
    main()

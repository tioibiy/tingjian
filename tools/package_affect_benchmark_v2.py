"""Package frozen V2 comparison heads and complete evidence with member hashes."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    main_report = read_json(ROOT / "runs/affect_benchmark_v2/report.json")
    stress = read_json(ROOT / "reports/affect_stability_v2/report.json")
    review = read_json(ROOT / "reports/context_training_review_v2/review_summary.json")
    decision = read_json(ROOT / "reports/affect_benchmark_v2_conclusion.json")
    if main_report["status"] != "complete" or stress["status"] != "complete" or not review["status"].startswith("passed") or decision["status"] != "reviewed":
        raise ValueError("Completed model evaluation, sensitivity analysis and independent review are required")
    files = set()
    for folder in ("runs/affect_benchmark_v2", "runs/catmeows_context_v1", "runs/dog_emotion_v1",
                   "reports/affect_stability_v2", "reports/context_training_review_v2", "vendor/beats_v2"):
        files.update(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "features.npz")
    for pattern in ("src/animal_voice/*.py", "tests/test_affect*.py", "tests/test_context*.py", "tests/test_dog*.py",
                    "tools/*affect*.py", "tools/*context*.py", "tools/*emotion*.py", "tools/verify_dog_inference.py",
                    "reports/affect_benchmark_v2*.json", "reports/affect_benchmark_v2*.csv", "reports/affect_benchmark_v2*.png",
                    "reports/affect_benchmark_v2*.log", "reports/affect_features_v2*.json", "reports/affect_stability_v2*.log"):
        files.update(ROOT.glob(pattern))
    for relative in ("README.md", "pyproject.toml", "reports/模型对照与稳定性实验报告.html", "reports/affect_training_delivery_v2.json",
                     "reports/requirements_affect_benchmark_v2.txt", "reports/unit_tests_affect_benchmark_v2_loopback.log",
                     "configs/affect_features_v2.json", "configs/affect_stability_v2.json", "configs/context_training_v1.json",
                     "configs/dog_emotion_training_v1.json", "configs/annotation_panns_calibrated_v1.json", "configs/annotation_panns.json",
                     "models/beats/download_manifest.json", "data/emotionalcanines_research/clean_manifest.jsonl",
                     "data/emotionalcanines_research/exclusions.json", "data/emotionalcanines_research/LICENSE",
                     "data/catmeows_research/manifest.jsonl", "reports/canine_emotion_source_research.json",
                     "reports/emotionalcanines_official_split_audit.json", "reports/affect_features_v2_setup/installed_versions.json",
                     "configs/emotionalcanines_near_duplicate_audit_v1.json", "data/emotionalcanines_research/features_v1/features.json",
                     "reports/emotionalcanines_near_duplicate_audit_v1.json", "reports/emotionalcanines_near_duplicate_audit_v1.checked_pairs.jsonl"):
        files.add(ROOT / relative)
    # Preserve feature provenance and source IDs without duplicating large caches.
    for feature_root in (ROOT / "data/affect_features_v2", ROOT / "data/affect_stability_v2"):
        files.update(p for p in feature_root.rglob("*.json") if p.is_file())
    if any(not p.is_file() for p in files):
        missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file()]
        raise FileNotFoundError(f"Missing package evidence: {missing}")
    manifest = {p.relative_to(ROOT).as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(files)}
    readme = """动物声音模型 V2 对照实验与稳定性证据包

打开 reports/模型对照与稳定性实验报告.html 查看结果、限制和是否微调的判断。
保存了14组模型、5项任务的选择依据、模型系数、全部训练种子、校准参数、逐条预测、配对重采样结果和独立复核。
这是已看过V1测试结果后的开发对照，不是新的独立测试集；猫标签为采集情境，犬标签为人类感知评分，不是交流意图真值。

本包不含原始音频、PANNs/BEATs基础权重、特征NPZ缓存或Python环境；它们保存在原项目。
本包包含全部已训练分类头的JSON/NPZ。NPZ需以allow_pickle=False读取。
换机器需依据来源和锁定版本重新获取依赖，数据清单中的本地绝对路径需要重新审计生成；不要修改哈希后冒充原运行。
原始模型与特征源文件受指纹保护。修改后必须建立新实验，不能覆盖现有冻结运行。
数据和工具应遵循各自许可，CatMeows仅限科研/非商业，EmotionalCanines为CC-BY-NC-SA-4.0。

PACKAGE_MANIFEST.json列出项目文件成员的大小和SHA256；另对本说明和清单本身与生成内容逐字节核验。最终打包后已逐项重读验证。
"""
    output = ROOT / "reports/模型对照与稳定性实验记录.zip"
    generated = {"请先阅读.txt": readme.encode("utf-8"),
                 "PACKAGE_MANIFEST.json": json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")}
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in generated.items():
            archive.writestr(name, data)
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC verification failed")
        for name, expected in manifest.items():
            data = archive.read(name)
            if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError(f"Archive member hash mismatch: {name}")
        for name, expected in generated.items():
            data = archive.read(name)
            if data != expected or hashlib.sha256(data).digest() != hashlib.sha256(expected).digest():
                raise ValueError(f"Generated archive member mismatch: {name}")
    summary = {"status": "verified", "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "path": output.relative_to(ROOT).as_posix(), "bytes": output.stat().st_size, "sha256": digest(output),
               "file_count": len(manifest) + 2, "all_member_hashes_and_crc_verified": True,
               "raw_audio_base_weights_feature_npz_included": False}
    (ROOT / "reports/affect_training_package_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

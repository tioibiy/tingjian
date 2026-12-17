"""Verify preserved results and build the V3 delivery with checksummed records."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT/"reports"
def read(path):return json.loads(Path(path).read_text(encoding="utf8"))
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def finalize():
    run=ROOT/"runs/affect_augmentation_v3"
    summary=read(REPORTS/"affect_augmentation_v3/summary.json")
    review=read(REPORTS/"context_training_review_v3/review_summary.json")
    check=read(REPORTS/"affect_augmentation_v3_data_check.json")
    if read(run/"report.json")["status"]!="complete" or read(run/"stress/report.json")["status"]!="complete" or summary["status"]!="complete":raise ValueError("Experiment not complete")
    if not str(review["status"]).startswith("passed") or not str(check["status"]).startswith("passed"):raise ValueError("Independent final reviews are pending")
    prior=read(REPORTS/"affect_v3_prior_artifacts_preservation.json")
    for item in prior["files"]:
        path=ROOT/item["path"]
        if path.stat().st_size!=item["bytes"] or sha(path)!=item["sha256"]:raise ValueError("Prior artifact changed: "+item["path"])
    log_path=REPORTS/"unit_tests_affect_augmentation_v3_final.log"
    log=log_path.read_text(encoding="utf-8-sig")
    total=int(re.search(r"Ran (\d+) tests",log).group(1))
    skipped=int(re.search(r"OK \(skipped=(\d+)\)",log).group(1))
    if total<294 or skipped!=7 or "\nFAILED" in log:raise ValueError("Complete final regression suite has not passed")
    models=list((run/"tasks").rglob("model.json"))
    selections=list((run/"tasks").rglob("trained_selection.json"))
    if len(models)!=189 or len(selections)!=189:raise ValueError("Incomplete 21-group comparison")
    primary={task:{"clean_selected":row["clean_selected"],"selected_primary":row["selected_primary"],
        "paired_difference":row["comparison"]["conditions"]["clean"]["classification"]} for task,row in summary["primary"].items()}
    evidence=[run/"protocol.json",run/"selection_freeze.json",run/"report.json",run/"stress/report.json",
        REPORTS/"affect_augmentation_v3/summary.json",REPORTS/"affect_augmentation_v3/conclusion.json",
        REPORTS/"context_training_review_v3/review_summary.json",REPORTS/"affect_augmentation_v3_data_check.json",
        REPORTS/"affect_external_v3/candidate_survey.json",REPORTS/"输入增强与短音频边界实验报告.html",log_path]
    report={"schema_version":"animal-affect-augmentation-delivery-v3","status":"complete_development_comparison_with_explicit_external_data_gap",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"encoder_fine_tuning":False,"gpu_used":False,
        "comparison_groups":21,"tasks":5,"final_models":189,"supervised_fit_calls":2583,
        "original_audio_sources_for_evaluation":635,"source_task_observations":831,
        "training_waveform_transformations":4305,"stress_waveform_transformations":3810,
        "raw_clean_prediction_records":17451,"raw_stress_prediction_records":104706,
        "derived_pipelines":2,"external_candidates_audited":12,"compatible_external_accuracy_sets_obtained":0,
        "preserved_prior_files":len(prior["files"]),"tests":{"total":total,"passed":total-skipped,"skipped":skipped,"failed":0,
            "skips":"Seven unchanged optional SA3 dependency tests.","initial_run_note":"First full invocation omitted PYTHONPATH=src; two existing subprocess import tests failed. Original log preserved; complete suite rerun with the project source layout."},
        "primary":primary,"clean_prediction_replay":summary["clean_prediction_replay"],
        "evidence_sha256":{p.relative_to(ROOT).as_posix():sha(p) for p in evidence}}
    write(REPORTS/"affect_training_delivery_v3.json",report)
    return report


def package():
    delivery=finalize()
    files=set()
    for folder in ("runs/affect_augmentation_v3","reports/affect_augmentation_v3","reports/context_training_review_v3","reports/affect_external_v3","src/animal_voice","data/affect_external_v3/source_evidence"):
        for path in (ROOT/folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix!=".pyc":files.add(path)
    for folder in ("tools","tests","configs","reports"):
        for path in (ROOT/folder).glob("*v3*"):
            if path.is_file():files.add(path)
    # Dependencies and authoritative metadata are explicit; raw audio and frozen
    # encoder weights remain outside the portable experiment record package.
    protocol=read(ROOT/"runs/affect_augmentation_v3/protocol.json")
    for name in protocol["source_fingerprints"]:files.add(ROOT/name)
    for name in ("README.md","pyproject.toml","configs/affect_features_v2.json","configs/annotation_panns_calibrated_v1.json",
                 "tools/extract_affect_features_v2.py","tools/train_affect_benchmark_v2.py","reports/输入增强与短音频边界实验报告.html"):
        files.add(ROOT/name)
    cache=ROOT/"data/affect_features_v3"
    for path in cache.rglob("*.json"):
        if path.is_file():files.add(path)
    for path in (cache/"boundary_audit").rglob("*.npz"):files.add(path)
    for path in (cache/"records").glob("*.boundary.npz"):files.add(path)
    files={p for p in files if p.is_file() and p.suffix not in (".zip",".wav",".mp3",".pth",".safetensors")}
    inventory=[]
    for path in sorted(files):
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError("Package path escapes workspace")
        inventory.append({"path":path.relative_to(ROOT).as_posix(),"bytes":path.stat().st_size,"sha256":sha(path)})
    manifest={"schema_version":"animal-affect-v3-package","files":inventory,"exclusions":["Raw audio including the new external sessions", "Pretrained PANNs/BEATs weights", "Independent full feature matrices and Python environments"],
        "reproduction":"The frozen protocols, source provenance, waveform audits, numeric LR models, all predictions, selected validation records, bootstrap arrays, source code and reports are included. Re-extraction needs the separately retained original audio and verified base weights.",
        "external_data_limit":"Downloaded Dog Play Pant is label-incompatible with the original affect/context tasks; no external accuracy was fabricated."}
    readme="输入增强与短音频边界实验记录 V3\n\n先打开 reports/输入增强与短音频边界实验报告.html。该报告图片已内嵌。\n全部805行指标在 reports/affect_augmentation_v3/metrics.csv；模型、选择记录和原始预测在 runs/affect_augmentation_v3。\nMANIFEST.json 记录每个文件的SHA256与大小。\n\n本包不包含原始录音、基础编码器权重、完整特征矩阵或Python环境；这些仍保留在原工作目录。复现提取应使用协议固定的原始来源与权重。\n本轮无编码器微调、无GPU训练。现有test已被查看，仅属开发对照。新外部数据尚不支持原任务的身份隔离准确率。\n"
    archive=REPORTS/"输入增强与边界实验记录.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for item in inventory:z.write(ROOT/item["path"],item["path"])
        z.writestr("MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
        z.writestr("请先阅读.txt",readme)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError("Archive CRC verification failed")
        for item in inventory:
            data=z.read(item["path"])
            if len(data)!=item["bytes"] or hashlib.sha256(data).hexdigest()!=item["sha256"]:raise ValueError("Archive content verification failed")
    report={"status":"passed","path":archive.relative_to(ROOT).as_posix(),"bytes":archive.stat().st_size,"sha256":sha(archive),"files":len(inventory)+2,"crc_and_all_member_sha256_verified":True,"excluded":manifest["exclusions"]}
    write(REPORTS/"affect_training_package_v3.json",report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--package",action="store_true");args=parser.parse_args()
    print(json.dumps(package() if args.package else finalize(),ensure_ascii=False))

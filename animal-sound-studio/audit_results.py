"""Verify released adapters and every paired audio file, then write the final report."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from compare_models import STUDIO, ROOT, file_hash, read, write_json, jobs as main_jobs
from compare_cat_emotions import jobs as pilot_jobs


def audit():
    entries = []
    profiles = [("condition", "condition_v1", "condition_lora_v1", "comparison_v1", "comparison.json", 600, main_jobs()),
                ("cat_emotion", "cat_emotion_pilot_v1", "cat_emotion_lora_v1", "cat_emotion_comparison_v1", "cat_emotion_comparison.json", 100, pilot_jobs())]
    output = {"verified_at_utc": datetime.now(timezone.utc).isoformat(), "models": {}, "audio_files": []}
    for name, data, train, run, report_name, steps, expected in profiles:
        training = read(STUDIO / "runs" / train / "training.json")
        protocol = read(STUDIO / "data" / data / "protocol.json")
        assert training["status"] == "complete" and training["global_step"] == steps
        assert file_hash(STUDIO / "data" / data / "manifest.jsonl") == training["manifest_sha256"] == protocol["manifest_sha256"]
        release = read(STUDIO / "models" / ("condition_v1.json" if name == "condition" else "cat_emotion_v1.json"))
        assert file_hash(ROOT / release["adapter_path"]) == release["adapter_sha256"] == training["adapter_sha256"]
        report = read(STUDIO / "reports" / report_name)
        assert report["status"] == "complete" and report["pair_count"] == len(expected)
        assert [p["id"] for p in report["pairs"]] == [j["job_id"] for j in expected]
        for variant in ("base", "trained"):
            generated = read(STUDIO / "runs" / run / variant / "run.json")
            assert generated["status"] == "complete" and generated["plan"]["jobs"] == expected
            assert generated["plan"]["config"] == (read(STUDIO / "models/base.json") if variant == "base" else release)
            lookup = {r["job_id"]: r for r in generated["completed_jobs"]}
            assert len(lookup) == len(expected)
            for pair, job in zip(report["pairs"], expected):
                entry = pair[variant]
                source = STUDIO / entry["relative_path"]
                digest = file_hash(source)
                assert digest == entry["sha256"] == lookup[job["job_id"]]["sha256"]
                wave, rate = sf.read(source, dtype="float32", always_2d=True)
                assert np.isfinite(wave).all() and wave.shape == (round(job["duration_seconds"] * rate), 2)
                rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
                assert rms > 1e-5
                output["audio_files"].append({"profile": name, "variant": variant, "pair_id": pair["id"],
                    "path": entry["relative_path"], "sha256": digest, "frames": len(wave), "sample_rate": rate,
                    "peak": float(np.abs(wave).max()), "rms": rms, "fraction_abs_at_least_0_999": float(np.mean(np.abs(wave) >= .999))})
        blind = STUDIO / "reports" / ("blind_listening" if name == "condition" else "cat_emotion_blind_listening")
        blind_key = read(blind / "organizer_key.json")
        assert len(blind_key) == 2 * len(expected)
        for row in blind_key:
            assert file_hash(blind / "audio" / (row["sample_id"] + ".wav")) == row["sha256"]
        output["models"][name] = {"training_steps": steps, "elapsed_seconds": training["elapsed_seconds"],
            "peak_allocated_vram_gib": training["peak_allocated_vram_bytes"] / 2**30,
            "adapter_sha256": training["adapter_sha256"], "adapter_tensors": training["adapter_tensors"],
            "manifest_sha256": training["manifest_sha256"], "validation_loss": report["validation_loss"],
            "pairs": report["pair_count"], "report_sha256": file_hash(STUDIO / "reports" / report_name)}
        entries.append((name, report))
    output.update(status="passed", total_audio_files=len(output["audio_files"]),
                  finite_non_silent_audio_verified=True, anonymous_listening_files_verified=True,
                  human_ratings_completed=False, naturalness_or_real_emotion_control_validated=False)
    assert output["total_audio_files"] == 124
    write_json(STUDIO / "reports/final_audit.json", output)
    main, pilot = entries[0][1], entries[1][1]
    lines = ["# 训练与对照结果", "", "两份条件 LoRA 均已实际训练并独立保存，统一工作台已接入。底座为固定版本 Stable Audio 3 Small-SFX Base，并非从零训练基础模型。", "",
             "| 模型 | 数据 | 训练步数 | 用时 | 峰值分配显存 | 对照音频 |", "|---|---|---:|---:|---:|---:|"]
    for name, title, data in [("condition", "猫情境 / 犬感知情绪", "1,145 训练；固定 42 段验证面板"), ("cat_emotion", "猫情绪与行为标签试验", "40 训练；10 验证；无测试集")]:
        model = output["models"][name]
        lines.append(f"| {title} | {data} | {model['training_steps']} | {model['elapsed_seconds']/60:.2f} 分钟 | {model['peak_allocated_vram_gib']:.2f} GiB | {2*model['pairs']} 段 |")
    lines += ["", "实际训练设备：NVIDIA GeForce RTX 5050 Laptop GPU（8 GB）。显存数字为 PyTorch 峰值分配量，不包括全部驱动与桌面占用。", "", "## 固定验证面板", "",
              "同一批音频和噪声种子 20261102，记录训练前后扩散损失。这是训练目标的诊断值，不能换算为准确率、自然度或真实情绪控制水平。", ""]
    for name, title in [("condition", "猫情境 / 犬感知情绪"), ("cat_emotion", "猫标签试验")]:
        value = output["models"][name]["validation_loss"]
        lines.append(f"- {title}：{value['before']:.6f} → {value['after']:.6f}（{value['fixed_panel_size']} 段）。")
    lines += ["", "## 原识别器的辅助对照", "", "对主实验生成声音，统计识别器输出与请求标签是否一致。每个条件两个固定种子；全部样本纳入，未筛选好听的结果。这是同域模型的一致性，不能充当独立情绪准确率。", "",
              "| 代理指标 | 训练前 | 训练后 |", "|---|---:|---:|"]
    for key, title in [("cat_context", "猫采集情境"), ("dog_arousal", "犬唤醒度"), ("dog_valence", "犬效价")]:
        before, after = main["proxy_agreement"]["base"][key], main["proxy_agreement"]["trained"][key]
        lines.append(f"| {title} | {before['matched']}/{before['total']} ({before['fraction']:.1%}) | {after['matched']}/{after['total']} ({after['fraction']:.1%}) |")
    lines += ["", "猫标签试验没有对应的自动情绪识别器，未借用猫情境分类结果冒充情绪准确率。", "", "## 试听与证据范围", "",
              "工作台的‘训练前后对照’可切换两项实验，试听全部 62 对、124 段 5 秒音频。条件、种子、时长和采样参数相同，只改变适配器。", "",
              "两份匿名盲听包包含全部音频及空白评分表，目前没有人工评分。因此可以确认训练与配对生成已完成，不能确认自然度或标签控制获得改善。损失下降与辅助一致性变化须分别解读。", "",
              "猫标签来源为作者公开的 50 段样例，每类 5 段，类别混合情绪与行为。未提供可用于分组的个体或源视频身份；完整数据链接本轮返回 404。因此只用于探索，不作独立泛化结论。原 CatMeows 三情境和犬人工感知标签的含义保持不变。", "",
              "数据来源：[Cat Sound Classification Dataset V2](https://zenodo.org/records/4724180)。作者说明限定学术研究；署名与许可原文保存在 cat_emotion_sources/4724180.json。", "",
              "完整机器记录：comparison.json、cat_emotion_comparison.json、final_audit.json；训练记录在 runs/condition_lora_v1 与 runs/cat_emotion_lora_v1。两个适配器各 360 个张量，模型、清单和每段音频的 SHA256 都已核对。"]
    (STUDIO / "reports/RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "audio_files": len(output["audio_files"]), "models": output["models"]}, indent=2))


if __name__ == "__main__":
    audit()

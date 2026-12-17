"""Audit all frozen outputs and build level-matched listening sets (no subjective scores)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

STUDIO = Path(__file__).resolve().parent
ROOT = STUDIO.parent
sys.path[:0] = [str(ROOT / "src"), str(STUDIO / "vendor/quality_dependencies")]
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from animal_voice.common import file_hash, object_hash, write_json
from quality_audio import safe_playback, save_wave, wave_stats
from quality_experiment import strength_id


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def match_loudness(waves, rate):
    """One constant gain per signal; common LUFS target with estimated peak headroom."""
    meter = pyln.Meter(rate)
    levels = [float(meter.integrated_loudness(w.astype(np.float64))) for w in waves]
    if not all(np.isfinite(levels)):
        raise ValueError("Loudness could not be measured; do not silently exclude this group")
    stats = [wave_stats(w, rate) for w in waves]
    # Leave a small numerical margin below -1 dB on the oversampled peak estimate.
    ceiling = 10 ** (-1.01 / 20)
    target = min([-23.0] + [level + 20 * np.log10(ceiling / max(s["peak_4x_estimate"], 1e-12))
                            for level, s in zip(levels, stats)])
    outputs, info = [], []
    for wave, level in zip(waves, levels):
        gain = 10 ** ((target - level) / 20)
        result = (wave.astype(np.float64) * gain).astype(np.float32)
        measured = float(meter.integrated_loudness(result.astype(np.float64)))
        if abs(measured - target) > 0.05 or wave_stats(result, rate)["peak_4x_estimate"] > 10 ** (-1 / 20) + 1e-6:
            raise RuntimeError("Level matching or peak headroom verification failed")
        outputs.append(result)
        info.append({"input_lufs": level, "matched_lufs": measured, "constant_gain": gain})
    return outputs, info, target


def validate_audio(record):
    waves = {}
    for kind, item in record["audio"].items():
        path = (STUDIO / item["relative_path"]).resolve()
        if not path.is_relative_to((STUDIO / "runs").resolve()) or file_hash(path) != item["sha256"]:
            raise ValueError("Generated audio hash/path mismatch")
        wave, rate = sf.read(path, dtype="float32", always_2d=True)
        if wave.shape != (round(rate * record["job"]["duration_seconds"]), 2) or not np.isfinite(wave).all():
            raise ValueError("Invalid samples or duration")
        if wave_stats(wave, rate)["rms"] < 1e-5:
            raise ValueError("Near-silent result must be reported, not hidden")
        waves[kind] = wave
    if not np.array_equal(np.clip(waves["raw"], -1, 1), waves["legacy"]):
        raise ValueError("Legacy control does not match clamp of decoder output")
    expected, gain = safe_playback(waves["raw"], rate)
    if not np.array_equal(waves["safe"], expected) or gain != record["gain"]:
        raise ValueError("Safe playback differs from specified constant gain")
    return waves, rate


def evaluate(directory, report_dir):
    run = read(directory / "run.json")
    protocol = read(directory / "protocol.json")
    if run["status"] != "complete" or run["smoke_limit"] is not None or len(run["completed_jobs"]) != 248:
        raise ValueError("Full fixed panel must complete before reporting results")
    if object_hash(protocol) != run["protocol_sha256"]:
        raise ValueError("Protocol changed")
    source_checks = {}
    for name, expected_hash in run["source_sha256"].items():
        candidates = [STUDIO / name, report_dir / "source_initial" / name]
        found = next((p for p in candidates if p.exists() and file_hash(p) == expected_hash), None)
        if found is None:
            raise ValueError(f"Generation source snapshot missing: {name}")
        source_checks[name] = found.relative_to(STUDIO).as_posix()
    expected = {f"{job['job_id']}-{strength_id(s)}"
                for profile in protocol["profiles"] for job in profile["jobs"] for s in protocol["strengths"]}
    records = {row["id"]: row for row in run["completed_jobs"]}
    if len(records) != 248 or records.keys() != expected:
        raise ValueError("Missing or duplicate condition/seed/strength")
    for profile in protocol["profiles"]:
        config = profile["config"]
        if file_hash(ROOT / config["adapter_path"]) != config["adapter_sha256"]:
            raise ValueError("Trained weights changed")
    listening = directory / "listening"
    if listening.exists():
        raise FileExistsError("Listening set already exists; do not overwrite it")
    listening.mkdir()
    report_dir.mkdir(parents=True, exist_ok=True)
    groups, flat = [], []
    max_loudness_spread = 0.0
    for profile in protocol["profiles"]:
        for job in profile["jobs"]:
            variants, source_waves, entries = {}, [], []
            for strength in protocol["strengths"]:
                identity = f"{job['job_id']}-{strength_id(strength)}"
                row = records[identity]
                if row["profile"] != profile["id"] or row["job"] != job or row["strength"] != strength:
                    raise ValueError("Condition/config metadata mismatch")
                waves, rate = validate_audio(row)
                flat.append(row)
                for kind in ("legacy", "safe"):
                    entries.append((strength, kind, row))
                    source_waves.append(waves[kind])
            matched, levels, target = match_loudness(source_waves, rate)
            spread = max(v["matched_lufs"] for v in levels) - min(v["matched_lufs"] for v in levels)
            max_loudness_spread = max(max_loudness_spread, spread)
            for values, level, (strength, kind, row) in zip(matched, levels, entries):
                sid = strength_id(strength)
                saved = save_wave(listening / (row["id"] + "-" + kind + ".wav"), values, rate)
                saved["relative_path"] = Path(saved.pop("path")).relative_to(STUDIO).as_posix()
                variants[sid + "_" + kind] = {**saved, **level, "strength": strength, "processing": kind,
                    "label": f"微调强度 {strength:g} · " + ("保留波形" if kind == "safe" else "旧截断处理"),
                    "audio_url": f"/api/quality/audio/{job['job_id']}/{sid}/{kind}"}
            seed = int(object_hash(job["job_id"])[:8], 16)
            order = [strength_id(s) + "_safe" for s in protocol["strengths"]]
            clipping_order = ["s100_legacy", "s100_safe"]
            random.Random(seed).shuffle(order)
            random.Random(seed + 1).shuffle(clipping_order)
            groups.append({"id": job["job_id"], "label": row["label"], "condition": job["condition"], "seed": job["seed"],
                           "target_lufs": target, "max_lufs_difference": spread, "variants": variants,
                           "strength_order": order, "clipping_order": clipping_order})
            print(f"Level matched {len(groups)}/62: {job['job_id']} {target:.2f} LUFS", flush=True)

    summaries = {}
    for strength in protocol["strengths"]:
        rows = [r for r in flat if r["strength"] == strength]
        summaries[strength_id(strength)] = {"strength": strength, "count": len(rows),
            "raw_overrange_files": sum(r["audio"]["raw"]["samples_over_one"] > 0 for r in rows),
            "legacy_boundary_files": sum(r["audio"]["legacy"]["samples_at_one"] > 0 for r in rows),
            "max_raw_peak": max(r["audio"]["raw"]["peak"] for r in rows),
            "max_legacy_clipped_fraction": max(r["audio"]["raw"]["samples_over_one"] / (r["audio"]["raw"]["frames"] * 2) for r in rows),
            "safe_boundary_files": sum(r["audio"]["safe"]["samples_at_one"] > 0 for r in rows),
            "median_playback_gain": float(np.median([r["gain"] for r in rows]))}
    # Verify the old frozen comparison audio against its original report, without rewriting anything.
    old_checked = 0
    for filename in ("comparison.json", "cat_emotion_comparison.json"):
        old = read(STUDIO / "reports" / filename)
        for pair in old["pairs"]:
            for variant in ("base", "trained"):
                item = pair[variant]
                if file_hash(STUDIO / item["relative_path"]) != item["sha256"]:
                    raise ValueError("An original comparison artifact changed")
                old_checked += 1
    original_checks = [r["previous_output_check"] for r in flat if "previous_output_check" in r]
    report = {"schema": "animal-audio-quality-comparison-v1", "status": "complete", "generation_count": 248,
              "group_count": len(groups), "listening_audio_count": 496, "human_ratings_count": 0,
              "human_naturalness_improvement_established": False, "protocol_sha256": run["protocol_sha256"],
              "gpu": run["gpu"], "peak_cuda_allocated_bytes": run["peak_cuda_allocated_bytes"],
              "elapsed_generation_seconds": run["elapsed_seconds"], "summaries": summaries,
              "all_raw_clamp_controls_exact": all(r["exact_upstream_clamp_verified"] for r in flat),
              "verified_generation_source": source_checks,
              "old_audio_hashes_preserved": old_checked,
              "previous_runs_reproduced_exactly": sum(c["exact_equal"] for c in original_checks),
              "previous_runs_compared": len(original_checks),
              "max_previous_waveform_difference": max(c["max_abs_difference"] for c in original_checks),
              "max_matched_loudness_spread_lu": max_loudness_spread,
              "posttrained_model_access": read(report_dir / "posttrained_access.json") if (report_dir / "posttrained_access.json").exists() else {"status": "not_checked"},
              "conclusion": "已移除输出阶段的硬截断，并完成四档微调强度对照。播放文件保留原波形形状，统一响度供试听；尚无人工评分，不能宣称某档的整体自然度更好。",
              "limitations": protocol["limitations"] + ["4x oversampling estimates peak headroom, not a certified hardware true-peak measurement.",
                                                          "UI hides names for informal listening; downloadable records reveal identities, so this is not a controlled human study."],
              "groups": groups}
    write_json(report_dir / "comparison.json", report)
    write_json(report_dir / "audit.json", {"status": "passed", "generated_outputs_checked": 248,
               "raw_legacy_safe_files_checked": 744, "matched_files_checked": 496, "original_files_unchanged": old_checked,
               "max_loudness_spread_lu": max_loudness_spread, "report_sha256": file_hash(report_dir / "comparison.json")})
    table = "\n".join(f"| {s['strength']:g} | {s['raw_overrange_files']} / 62 | {s['max_raw_peak']:.4f} | {s['safe_boundary_files']} / 62 |" for s in summaries.values())
    access_note = ("官方 small-sfx 后训练版的配置访问返回 HTTP 401 GatedRepo；本机没有 Hugging Face 登录令牌。未下载、未测试其听感，未接受新账户条款。" if report["posttrained_model_access"].get("http_status") == 401 and not report["posttrained_model_access"].get("token_available") else "本次生成仅使用现有 base 权重与独立条件适配器，没有后训练推理版的听感结果；访问状态详见 JSON。")
    (report_dir / "RESULTS.md").write_text(
        "# 听感改进实验\n\n" + report["conclusion"] + "\n\n"
        f"31 条件 × 2 种子 × 4 强度 = 248 次真实 GPU 生成。每次保存原始波形、原截断版本和保留波形的播放版本；另有 496 个响度匹配试听文件。旧 124 段音频的 SHA256 全部保留。\n\n"
        f"设备：{run['gpu']['name']}；生成用时 {run['elapsed_seconds']/60:.1f} 分钟，峰值 PyTorch 分配显存 {run['peak_cuda_allocated_bytes']/2**30:.2f} GiB。没有重新训练。\n\n"
        "| 微调强度 | 实际出现超范围采样的文件 | 最大原始峰值 | 新播放版本触边文件 |\n|---|---:|---:|---:|\n" + table + "\n\n"
        f"248 次捕获均验证：原始波形截断后与同次官方输出逐采样相同。与旧运行直接对照的 {len(original_checks)} 段中，{report['previous_runs_reproduced_exactly']} 段逐采样相同，最大差值 {report['max_previous_waveform_difference']:.6g}。\n\n"
        f"试听按同一条件/种子组匹配 BS.1770 综合响度，目标不高于 -23 LUFS；8 个版本的最大组内差为 {max_loudness_spread:.6f} LU。只施加整体增益，4 倍过采样估计峰值低于 -1 dBFS。没有降噪、滤波、限幅或补造尾音；原始输出完整保留。\n\n"
        "原先统计的 47/124 是触达 ±1 边界的文件数；本报告用截断前采样实际超过 ±1 的数量确认削波，不把恰好等于边界的量化样本一概算作失真。\n\n"
        "网页：听感实验 → 选择条件 → 比较波形处理或四档强度。默认隐藏名称，听后可显示。不同条件组的绝对响度不保证相同。人工评分为 0，暂不自动选择所谓最佳强度。\n\n"
        + access_note + "资料：[官方模型](https://huggingface.co/stabilityai/stable-audio-3-small-sfx)、[推理说明](https://github.com/Stability-AI/stable-audio-3/blob/main/docs/workflows/inference.md)。\n\n"
        "数据边界：猫情境不是情绪；猫标签样例每类仅 4 段训练，混合情绪与行为；犬情绪为人类感知标签。消除硬截断不等于情绪控制或自然度已经验证。\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "summary": summaries, "max_loudness_spread": max_loudness_spread}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=STUDIO / "runs/quality_v1")
    parser.add_argument("--report-dir", type=Path, default=STUDIO / "reports/quality_v1")
    args = parser.parse_args()
    evaluate(args.run.resolve(), args.report_dir.resolve())

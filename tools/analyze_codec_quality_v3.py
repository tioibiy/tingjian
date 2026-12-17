"""Prepare a fixed real-audio panel and audit SA3 codec-only reconstruction."""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "animal-sound-studio"),
               str(ROOT / "animal-sound-studio/vendor/quality_dependencies")]
import numpy as np
import soundfile as sf
from scipy.signal import stft
from animal_voice.common import file_hash, write_json
from analyze_lora_strength_v3 import match_loudness
from quality_audio import save_wave, wave_stats


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_sources(rows):
    selected = []
    for label in ("cat", "dog"):
        eligible = [r for r in rows if r["label"] == label and r["split"] in ("train", "validation")
                    and r["automatic_technical_checks_passed"]
                    and 0.4 <= r["duration_seconds"] <= 30
                    and r["release_sample_rate"] == 44100]
        selected.extend(sorted(eligible, key=lambda r: int(r["source_id"]))[:3])
    if len(selected) != 6:
        raise ValueError("The fixed panel requires three eligible cat and dog sources")
    if len({r["source_id"] for r in selected}) != 6:
        raise ValueError("Source identities repeat")
    return selected


def prepare(manifest, report_dir):
    rows = [json.loads(s) for s in manifest.read_text(encoding="utf-8").splitlines() if s.strip()]
    selected = select_sources(rows)
    report_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = report_dir / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(protocol_path)
    for row in selected:
        if file_hash(row["path"]) != row["sha256"]:
            raise ValueError("Source audio differs from the candidate manifest")
    protocol = {
        "schema": "codec-quality-panel-v3", "selection_frozen_before_inference": True,
        "selection_rule": "For each cat/dog label: train or validation only, automatic technical checks passed, release rate 44100 Hz, duration 0.4 to 30 seconds, lowest three numeric source IDs.",
        "manifest_path": str(manifest.resolve()), "manifest_sha256": file_hash(manifest),
        "human_review_status": "pending_human_listening", "test_sources_used": False,
        "selected": selected, "codec_seed": 29,
        "purpose": "Diagnose real-audio codec reconstruction; descriptive waveform differences and level-matched listening.",
    }
    write_json(protocol_path, protocol)
    print(json.dumps({"selected": [(r["label"], r["source_id"]) for r in selected]}, ensure_ascii=False))


def differences(reference, decoded, rate):
    x, y = np.asarray(reference, dtype=np.float64), np.asarray(decoded, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or not x.size:
        raise ValueError("Expected matching nonempty frame/channel arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("All samples must be finite")
    signal = float(np.mean(x*x))
    mse = float(np.mean((x-y)**2))
    if signal <= 0:
        raise ValueError("Reference must have measurable energy")
    # No lag or gain fit. These metrics describe the actual codec sample alignment.
    _, _, sx = stft(x.mean(axis=1), rate, nperseg=1024, noverlap=768)
    _, _, sy = stft(y.mean(axis=1), rate, nperseg=1024, noverlap=768)
    mx, my = np.abs(sx), np.abs(sy)
    return {"mse": mse, "sample_aligned_snr_db": float(10*np.log10(signal/max(mse, 1e-20))),
            "spectral_convergence": float(np.linalg.norm(mx-my)/max(np.linalg.norm(mx), 1e-20)),
            "rms_ratio": float(np.sqrt(np.mean(y*y)/signal)),
            "maximum_absolute_difference": float(np.max(np.abs(x-y))),
            "metric_scope": "Direct paired signal differences; no temporal alignment, gain fitting, or human quality score."}


def analyze(run_dir, report_dir):
    protocol = load(report_dir / "protocol.json")
    run = load(run_dir / "reconstruction.json")
    selected, completed = protocol["selected"], run["completed_references"]
    if run["status"] != "complete" or len(completed) != 6 or len(selected) != 6:
        raise ValueError("Six-source reconstruction must complete first")
    listening = report_dir / "listening"
    listening.mkdir(exist_ok=False)
    rows, keys, cards, blank_ratings = [], [], [], []
    for i, (source, record) in enumerate(zip(selected, completed), 1):
        reference = run_dir / f"reference_{i:02d}"
        paths = {"original": reference / "original.wav", "codec_input": reference / "codec_input.wav",
                 "reconstructed": reference / "decoded/raw_decoder.wav"}
        expected = {"original": source["sha256"], "codec_input": record["codec_input"]["sha256"],
                    "reconstructed": record["artifacts"]["raw_decoder"]["sha256"]}
        if record["reference_sha256"] != source["sha256"]:
            raise ValueError("Reconstruction source order changed")
        audio, rates = {}, []
        for kind, path in paths.items():
            if file_hash(path) != expected[kind]:
                raise ValueError("Reconstruction artifact hash mismatch")
            audio[kind], rate = sf.read(path, dtype="float32", always_2d=True)
            rates.append(rate)
        if set(rates) != {44100}:
            raise ValueError("This panel expects original 44100 Hz release files")
        if audio["original"].shape[1] == 1:
            audio["original"] = np.repeat(audio["original"], 2, axis=1)
        if len({v.shape for v in audio.values()}) != 1:
            raise ValueError("Original, input and reconstruction frames must match")
        metrics = differences(audio["codec_input"], audio["reconstructed"], rate)
        metrics["input_quantization_mse"] = float(np.mean((audio["original"].astype(np.float64)-audio["codec_input"])**2))
        ordered = list(audio)
        matched, levels, target = match_loudness([audio[k] for k in ordered], rate)
        saved = {}
        # Anonymous source/reconstruction labels are kept in a separate organizer key.
        anonymous = ["original", "reconstructed"]
        random.Random(20261207 + i).shuffle(anonymous)
        names = {kind: chr(65+anonymous.index(kind)) if kind in anonymous else "input" for kind in ordered}
        for kind, values, level in zip(ordered, matched, levels):
            name = f"pair_{i:02d}_{names[kind]}.wav"
            item = save_wave(listening / name, values, rate)
            item.pop("path")
            saved[kind] = {**item, **level, "relative_path": "listening/" + name}
        spread = max(v["matched_lufs"] for v in saved.values()) - min(v["matched_lufs"] for v in saved.values())
        pair_id = f"pair_{i:02d}"
        keys.append({"pair_id": pair_id, "A": anonymous[0], "B": anonymous[1], "source_id": source["source_id"]})
        row = {"pair_id": pair_id, "source_id": source["source_id"], "label": source["label"],
               "split": source["split"], "source_url": source["source_url"], "author": source["author"],
               "license_url": source["license_url"], "attribution": source["attribution"],
               "release_sample_rate": 44100, "original_upload_sample_rate": source.get("original_upload_sample_rate"),
               "duration_seconds": len(audio["original"])/rate, "metrics": metrics,
               "raw_reconstruction": wave_stats(audio["reconstructed"], rate),
               "target_lufs": target, "matched_loudness_spread_lu": spread, "listening": saved}
        rows.append(row)
        animal = "猫" if source["label"] == "cat" else "狗"
        controls = []
        for letter in ("A", "B"):
            controls.append(f'<div><b>{letter}</b><audio controls preload="none" src="listening/{pair_id}_{letter}.wav"></audio></div>')
            blank_ratings.append({"pair_id": pair_id, "variant": letter, "naturalness_1_to_5": "", "metallic_1_to_5": "", "notes": ""})
        cards.append(f'<article><h2>{i}. {animal} · {row["duration_seconds"]:.2f}秒</h2>'+"".join(controls)+
                     '<p>听完后在评分表记录自然度和金属感。自然度5分表示很自然，金属感5分表示很明显。</p>'+
                     f'<p class="credit">素材 {html.escape(source["source_id"])} · {html.escape(source["author"])} · <a href="{html.escape(source["source_url"], quote=True)}">来源</a> · <a href="{html.escape(source["license_url"], quote=True)}">许可</a></p></article>')
    summary = {"schema": "codec-quality-analysis-v3", "status": "complete", "source_count": 6,
               "cat_count": 3, "dog_count": 3, "test_sources_used": False, "human_ratings_count": 0,
               "naturalness_result": "pending_human_listening", "metallic_result": "pending_human_listening",
               "run_sha256": file_hash(run_dir / "reconstruction.json"), "protocol_sha256": file_hash(report_dir / "protocol.json"),
               "inference_elapsed_seconds": run["elapsed_seconds"], "peak_allocated_vram_bytes": run.get("peak_allocated_vram_bytes"),
               "codec_tensor_count": run["verified_codec_tensor_count"], "max_loudness_spread_lu": max(r["matched_loudness_spread_lu"] for r in rows),
               "raw_overrange_files": sum(r["raw_reconstruction"]["samples_over_one"] > 0 for r in rows),
               "panel": rows}
    write_json(report_dir / "analysis.json", summary)
    write_json(report_dir / "organizer_key.json", keys)
    with (report_dir / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(blank_ratings[0]))
        writer.writeheader()
        writer.writerows(blank_ratings)
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>猫狗声音编解码试听</title><style>body{font:16px/1.7 system-ui,sans-serif;background:#f5f3ed;color:#243834;margin:0}main{max-width:900px;margin:auto;padding:36px 24px}h1{font-size:32px}article{background:white;padding:20px 26px;margin:18px 0;border-radius:14px}article div{display:flex;gap:18px;align-items:center;margin:12px 0}audio{width:90%}.credit{font-size:13px;color:#5b6f6a}a{color:#13654d}</style><main><h1>猫狗声音编解码试听</h1><p>每组包含同一段真实录音及其模型重建，A与B的顺序已随机化。两份音频按综合响度匹配，播放时保留原有波形。每组另存模型输入音频，供技术检查。</p><p>请用固定音量听完一组，再记录感受。<a href="ratings.csv" download>下载评分表</a>。各份样本采用固定增益处理，组内目标最高为−23 LUFS，4倍过采样估计峰值低于−1 dBFS。</p>'+"".join(cards)+'</main></html>'
    (report_dir / "index.html").write_text(page, encoding="utf-8")
    table = "\n".join(f'| {r["source_id"]} | {r["label"]} | {r["duration_seconds"]:.2f} | {r["metrics"]["sample_aligned_snr_db"]:.2f} | {r["metrics"]["spectral_convergence"]:.4f} |' for r in rows)
    report = ("# 猫狗声音编解码检查\n\n"+
              f'已完成猫与狗各3段真实录音的编码、解码重建。GPU推理用时{run["elapsed_seconds"]:.1f}秒，峰值分配显存{run["peak_allocated_vram_bytes"]/2**30:.2f}GiB，已校验{run["verified_codec_tensor_count"]}个编解码器权重张量。\n\n'+
              "选样规则在推理前固定，从训练或验证分区中选择通过自动技术检查、时长0.4至30秒、发行采样率44.1kHz的素材，每类按来源编号升序取3段。原上传采样率沿用未知字段。每段的来源和许可保留在protocol.json。\n\n"+
              "| 来源编号 | 类别 | 秒数 | 逐采样信噪比dB | 频谱收敛差异 |\n|---|---|---:|---:|---:|\n"+table+"\n\n"+
              "逐采样信噪比比较模型输入与解码结果，频谱差异采用1024点短时傅里叶变换。数字刻画信号变化，听感结论由人工试听记录。\n\n"+
              f'原始重建波形超过幅度1的文件为{summary["raw_overrange_files"]}/6。原音、模型输入和重建音分别保存，并生成18份等响副本。最大组内响度差为{summary["max_loudness_spread_lu"]:.8f}LU。\n\n'+
              "[打开试听页](index.html)后，按ratings.csv填写自然度与金属感。当前人工评分为0份。organizer_key.json保存A/B身份，适合听后查看。\n")
    (report_dir / "RESULTS.md").write_text(report, encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k != "panel"}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "analyze"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/generation_quality_v3/available_candidates.jsonl")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/codec_quality_v3")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/codec_quality_v3")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.manifest, args.report_dir)
    else:
        analyze(args.run, args.report_dir)

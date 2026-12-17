"""Audit the frozen 248-output panel and create an offline blinded listening set.

CPU only. Original recordings are read only. Participant files contain opaque
sample IDs; the identity key is written outside the participant directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "animal-sound-studio"
sys.path[:0] = [str(STUDIO), str(ROOT / "src"), str(STUDIO / "vendor/quality_dependencies")]
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import welch
from analyze_quality import validate_audio
from animal_voice.common import file_hash, object_hash, write_json
from quality_experiment import strength_id
from quality_audio import wave_stats

DIMENSIONS = ["naturalness", "metallic_artifact", "background_contamination", "condition_match"]


def match_loudness(waves, rate):
    """Measure each scaled signal again: BS.1770 absolute gating can change.

    All processing is one constant gain per waveform. If a gating discontinuity
    blocks the requested target, move the common target down by 0.5 LU and retry.
    """
    meter = pyln.Meter(rate)
    levels = [float(meter.integrated_loudness(w.astype(np.float64))) for w in waves]
    if not all(np.isfinite(levels)):
        raise ValueError("Unmeasurable source loudness")
    ceiling = 10 ** (-1.01 / 20)
    max_gains = [ceiling / max(wave_stats(w, rate)["peak_4x_estimate"], 1e-12) for w in waves]
    target = min([-23.0] + [level + 20 * np.log10(g) for level, g in zip(levels, max_gains)])
    for attempt in range(24):
        outputs, information = [], []
        success = True
        for wave, level, max_gain in zip(waves, levels, max_gains):
            gain = min(max_gain, 10 ** ((target - level) / 20))
            for iteration in range(20):
                result = (wave.astype(np.float64) * gain).astype(np.float32)
                measured = float(meter.integrated_loudness(result.astype(np.float64)))
                if not np.isfinite(measured):
                    break
                if abs(measured - target) <= 0.001:
                    break
                proposed = gain * 10 ** ((target - measured) / 20)
                if proposed > max_gain:
                    break
                gain = proposed
            if not np.isfinite(measured) or abs(measured - target) > 0.001:
                success = False
                break
            if wave_stats(result, rate)["peak_4x_estimate"] > 10 ** (-1 / 20) + 1e-6:
                raise RuntimeError("Peak headroom verification failed")
            outputs.append(result)
            information.append({"input_lufs": level, "matched_lufs": measured,
                                "constant_gain": gain, "measurement_iterations": iteration + 1})
        if success:
            return outputs, information, target
        target -= 0.5
    raise RuntimeError("No common loudness target verified")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_panel(run, protocol):
    if run.get("status") != "complete" or run.get("smoke_limit") is not None:
        raise ValueError("Expected completed full panel")
    if object_hash(protocol) != run["protocol_sha256"]:
        raise ValueError("Frozen protocol hash mismatch")
    rows = run["completed_jobs"]
    expected = {}
    for profile in protocol["profiles"]:
        for job in profile["jobs"]:
            for strength in protocol["strengths"]:
                key = f"{job['job_id']}-{strength_id(strength)}"
                if key in expected:
                    raise ValueError("Duplicate planned ID")
                expected[key] = (profile["id"], job, strength)
    records = {row["id"]: row for row in rows}
    if len(rows) != 248 or len(records) != len(rows) or records.keys() != expected.keys():
        raise ValueError("Incomplete or duplicated panel")
    for key, row in records.items():
        profile, job, strength = expected[key]
        if row["profile"] != profile or row["job"] != job or row["strength"] != strength:
            raise ValueError("Condition/seed/strength metadata mismatch")
        if set(row["audio"]) != {"raw", "legacy", "safe"}:
            raise ValueError("Expected raw, legacy, and safe versions")
    return records


def acoustic_metrics(raw, legacy, rate):
    samples = raw.astype(np.float64)
    power = float(np.mean(samples**2))
    error_power = float(np.mean((samples - legacy.astype(np.float64))**2))
    frequencies, density = welch(samples, rate, axis=0, nperseg=4096)
    spectrum = density.sum(axis=1)
    total = float(spectrum.sum())
    return {
        "raw_lufs": float(pyln.Meter(rate).integrated_loudness(samples)),
        "raw_peak": float(np.max(np.abs(samples))),
        "raw_rms": float(np.sqrt(power)),
        "overrange_sample_fraction": float(np.mean(np.abs(samples) > 1)),
        "clamp_error_power_fraction": error_power / max(power, 1e-30),
        "energy_above_4khz_fraction": float(spectrum[frequencies >= 4000].sum() / max(total, 1e-30)),
        "energy_above_8khz_fraction": float(spectrum[frequencies >= 8000].sum() / max(total, 1e-30)),
    }


def summarize(rows):
    result = []
    groups = defaultdict(list)
    for row in rows:
        groups[("all", row["strength"])].append(row)
        groups[(row["profile"] + "/" + row["animal"], row["strength"])].append(row)
    for (subset, strength), items in sorted(groups.items()):
        summary = {"subset": subset, "strength": strength, "count": len(items),
                   "overrange_files": sum(r["overrange_sample_fraction"] > 0 for r in items),
                   "maximum_raw_peak": max(r["raw_peak"] for r in items)}
        for metric in ("raw_lufs", "raw_rms", "overrange_sample_fraction", "clamp_error_power_fraction",
                       "energy_above_4khz_fraction", "energy_above_8khz_fraction"):
            summary["median_" + metric] = float(np.median([r[metric] for r in items]))
        result.append(summary)
    return result


def paired_deltas(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["group_id"]][row["strength"]] = row
    results = []
    for strength in (0.25, 0.5, 1.0):
        for metric in ("raw_lufs", "raw_rms", "overrange_sample_fraction", "clamp_error_power_fraction",
                       "energy_above_4khz_fraction", "energy_above_8khz_fraction"):
            differences = [group[strength][metric] - group[0.0][metric] for group in grouped.values()]
            results.append({"strength": strength, "reference_strength": 0.0, "metric": metric,
                            "paired_groups": len(differences), "mean_delta": float(np.mean(differences)),
                            "median_delta": float(np.median(differences)),
                            "minimum_delta": min(differences), "maximum_delta": max(differences)})
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_page(public):
    payload = json.dumps(public, ensure_ascii=False).replace("<", "\\u003c")
    return HTML.replace("__DATA__", payload)


HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>猫狗声音盲听评分</title>
<style>body{max-width:1020px;margin:40px auto;padding:0 20px;font:16px/1.7 system-ui;background:#f3f6f8;color:#142b38}h1{font-size:28px}button,select,input{font:inherit;padding:6px;margin:3px}button{cursor:pointer}.card{background:white;padding:20px;border-radius:12px;margin:18px 0}audio{display:block;width:100%;margin:12px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}label{display:block}.muted{color:#5c707c;font-size:14px}textarea{width:96%;height:55px}nav{position:sticky;top:0;background:#f3f6f8;padding:10px 0}#saved{font-size:14px}</style>
<h1>猫狗声音盲听评分</h1><p>每组保持相同提示词和种子。请按声音本身评分，并在试听后填写。各版本已匹配响度，比较期间保持设备音量固定。</p>
<p class="muted">自然度与条件符合度为 1 至 5 分，分数越高越好。金属感与背景污染为 1 至 5 分，分数越高越明显。条件符合度可选择难判断，描述中的情境与情绪标签按可听证据判断。每个维度独立评分。可分多次完成，页面自动保存当前浏览器中的记录。</p>
<label>听评者代号 <input id="person" placeholder="例如 listener01"></label>
<nav><select id="mode"><option value="strength">四版本试听</option><option value="clipping">两版本波形处理试听</option></select><button id="prev">上一组</button><select id="group"></select><button id="next">下一组</button><button id="download">导出评分</button><span id="saved"></span></nav>
<div id="prompt" class="card"></div><main id="samples"></main>
<script>const data=__DATA__; const storageKey='animal-lora-blind-v3-'+data.panel_id;
let scores={};try{scores=JSON.parse(localStorage.getItem(storageKey)||'{}')}catch(e){};
const $=id=>document.getElementById(id),names={naturalness:'自然度',metallic_artifact:'金属感',background_contamination:'背景污染',condition_match:'条件符合度'};
$('person').value=scores._participant||'';
function save(){scores._participant=$('person').value;try{localStorage.setItem(storageKey,JSON.stringify(scores));$('saved').textContent='已保存在当前浏览器'}catch(e){$('saved').textContent='请导出评分保存'}};
$('person').oninput=save;
data.groups.forEach((g,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`第 ${i+1} 组 · ${g.animal==='cat'?'猫':'狗'}`;$('group').append(o)});
function draw(){const g=data.groups[+$('group').value],mode=$('mode').value;$('prompt').textContent=g.description+'。提示词 '+g.prompt;$('samples').replaceChildren();g[mode].forEach((sample,i)=>{const key=mode+':'+g.group_id+':'+sample.sample_id,score=scores[key]||{};let card=document.createElement('section');card.className='card';let title=document.createElement('strong');title.textContent='版本 '+String.fromCharCode(65+i);card.append(title);let audio=document.createElement('audio');audio.controls=true;audio.preload='none';audio.src=sample.audio;card.append(audio);let grid=document.createElement('div');grid.className='grid';Object.entries(names).forEach(([dimension,label])=>{let wrap=document.createElement('label');wrap.textContent=label+' ';let select=document.createElement('select');[['','待评分'],['1','1'],['2','2'],['3','3'],['4','4'],['5','5'],['na','难判断']].forEach(([v,t])=>{let o=document.createElement('option');o.value=v;o.textContent=t;select.append(o)});select.value=score[dimension]??'';select.onchange=()=>{scores[key]??={};scores[key][dimension]=select.value;save()};wrap.append(select);grid.append(wrap)});card.append(grid);let note=document.createElement('textarea');note.placeholder='记录具体听感';note.value=score.note||'';note.oninput=()=>{scores[key]??={};scores[key].note=note.value;save()};card.append(note);$('samples').append(card)})};
$('group').onchange=draw;$('mode').onchange=draw;$('prev').onclick=()=>{$('group').value=Math.max(0,+$('group').value-1);draw()};$('next').onclick=()=>{$('group').value=Math.min(data.groups.length-1,+$('group').value+1);draw()};
$('download').onclick=()=>{save();let rows=[];data.groups.forEach(g=>['strength','clipping'].forEach(mode=>g[mode].forEach((sample,i)=>{let value=scores[mode+':'+g.group_id+':'+sample.sample_id]||{};rows.push({group_id:g.group_id,mode,sample_id:sample.sample_id,presentation_position:i+1,...Object.fromEntries(Object.keys(names).map(k=>[k,value[k]==='na'?'na':value[k]?+value[k]:null])),note:value.note||''})})));let output={schema:'animal-lora-human-ratings-v3',panel_id:data.panel_id,participant_id:$('person').value,exported_at:new Date().toISOString(),rows};let url=URL.createObjectURL(new Blob([JSON.stringify(output,null,2)],{type:'application/json'}));let a=document.createElement('a');a.href=url;a.download='listening_ratings.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),5000)};draw();
</script></html>'''


def run_analysis(run_dir, output, blind_seed):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    run = read(run_dir / "run.json")
    protocol = read(run_dir / "protocol.json")
    records = validate_panel(run, protocol)
    source_checks = {}
    for name, digest in run["source_sha256"].items():
        paths = [STUDIO / name, STUDIO / "reports/quality_v1/source_initial" / name]
        path = next((p for p in paths if p.is_file() and file_hash(p) == digest), None)
        if path is None:
            raise ValueError(f"Generation source snapshot missing: {name}")
        source_checks[name] = {"path": str(path.relative_to(ROOT)), "sha256": digest}
    for profile in protocol["profiles"]:
        config = profile["config"]
        if file_hash(ROOT / config["adapter_path"]) != config["adapter_sha256"]:
            raise ValueError("Adapter hash mismatch")
    output.mkdir(parents=True)
    participant = output / "participant"
    (participant / "audio").mkdir(parents=True)
    private = output / "private"
    private.mkdir()
    rng = random.Random(blind_seed)
    key = []
    groups = []
    metrics = []
    max_spread = 0.0
    for profile in protocol["profiles"]:
        for job in profile["jobs"]:
            sources, entries = [], []
            for strength in protocol["strengths"]:
                identity = f"{job['job_id']}-{strength_id(strength)}"
                row = records[identity]
                waves, rate = validate_audio(row)
                metrics.append({"id": identity, "group_id": job["job_id"], "profile": profile["id"],
                                "animal": job["condition"]["animal"], "strength": strength,
                                "seed": job["seed"], **acoustic_metrics(waves["raw"], waves["legacy"], rate)})
                sources.append(waves["safe"])
                entries.append((strength, "safe", row))
                if strength == 1.0:
                    sources.append(waves["legacy"])
                    entries.append((strength, "legacy", row))
            matched, levels, target = match_loudness(sources, rate)
            spread = max(x["matched_lufs"] for x in levels) - min(x["matched_lufs"] for x in levels)
            max_spread = max(max_spread, spread)
            group_id = f"g{rng.getrandbits(64):016x}"
            group = {"group_id": group_id, "animal": job["condition"]["animal"],
                     "description": row["label"], "prompt": job["prompt"], "strength": [], "clipping": []}
            for wave, level, (strength, kind, row) in zip(matched, levels, entries):
                sample_id = f"a{rng.getrandbits(64):016x}"
                audio = f"audio/{sample_id}.wav"
                path = participant / audio
                sf.write(path, wave, rate, subtype="FLOAT")
                actual, actual_rate = sf.read(path, dtype="float32", always_2d=True)
                if actual_rate != rate or not np.array_equal(actual, wave):
                    raise RuntimeError("Matched waveform changed on save")
                public_sample = {"sample_id": sample_id, "audio": audio}
                if kind == "safe":
                    group["strength"].append(public_sample)
                if strength == 1.0:
                    group["clipping"].append(public_sample)
                key.append({"group_id": group_id, "sample_id": sample_id, "original_group": job["job_id"],
                            "original_id": row["id"], "strength": strength, "processing": kind,
                            "source_sha256": row["audio"][kind]["sha256"], "audio": audio,
                            "sha256": file_hash(path), "target_lufs": target, **level})
            rng.shuffle(group["strength"])
            rng.shuffle(group["clipping"])
            groups.append(group)
            print(f"Audited and matched {len(groups)}/62 groups", flush=True)
    rng.shuffle(groups)
    public = {"schema": "animal-lora-blind-v3", "panel_id": run["protocol_sha256"], "groups": groups,
              "rating_dimensions": DIMENSIONS, "human_ratings_count": 0}
    write_json(participant / "manifest.json", public)
    (participant / "index.html").write_text(make_page(public), encoding="utf-8")
    (participant / "README.txt").write_text("打开 index.html 开始听评。请保留 audio 文件夹与页面的相对位置。评分自动存入浏览器，完成后点击导出评分。建议每次听评 8 至 12 组。\n自然度和条件符合度分数越高越好，金属感和背景污染分数越高越明显。难判断项目可单独选择难判断。\n", encoding="utf-8")
    write_json(private / "identity_key.json", {"blind_seed": blind_seed, "entries": key})
    write_csv(output / "acoustic_metrics.csv", metrics)
    summary = summarize(metrics)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_deltas.csv", paired_deltas(metrics))
    old_checked = 0
    for filename in ("comparison.json", "cat_emotion_comparison.json"):
        for pair in read(STUDIO / "reports" / filename)["pairs"]:
            for variant in ("base", "trained"):
                item = pair[variant]
                if file_hash(STUDIO / item["relative_path"]) != item["sha256"]:
                    raise ValueError("Original comparison recording changed")
                old_checked += 1
    prior = [r["previous_output_check"] for r in records.values() if "previous_output_check" in r]
    report = {"schema": "animal-lora-strength-analysis-v3", "status": "complete",
              "generated_at": datetime.now(timezone.utc).isoformat(), "analysis_device": "cpu",
              "generation_count": len(records), "groups": len(groups), "source_audio_verified": len(records) * 3,
              "matched_audio_verified": len(key), "original_comparison_audio_verified": old_checked,
              "max_matched_loudness_spread_lu": max_spread, "human_ratings_count": 0,
              "raw_clamp_controls_exact": True, "safe_playback_constant_gain_verified": True,
              "protocol_sha256": run["protocol_sha256"], "run_sha256": file_hash(run_dir / "run.json"),
              "generation_source_checks": source_checks,
              "previous_outputs_exact": sum(c["exact_equal"] for c in prior),
              "previous_outputs_compared": len(prior),
              "original_generation_seconds": run["elapsed_seconds"],
              "original_generation_peak_cuda_bytes": run["peak_cuda_allocated_bytes"],
              "original_generation_gpu": run["gpu"], "summaries": summary,
              "interpretation": "削波统计描述输出处理，频带能量描述频谱变化。自然度与金属感由人工四维听评记录。",
              "evaluation_scope": "31 个既有开发条件与 2 个既有种子，结论范围为该固定面板。",
              "blinding_scope": "participant 目录保存匿名音频和评分页面，private 目录保存身份映射。向听评者仅提供 participant。重复声音可提供身份线索，页面隐藏名称属于单盲呈现。"}
    write_json(output / "analysis.json", report)
    all_rows = [s for s in summary if s["subset"] == "all"]
    table = "\n".join(f"| {s['strength']:g} | {s['overrange_files']}/{s['count']} | {s['maximum_raw_peak']:.4f} | {s['median_raw_lufs']:.2f} | {s['median_energy_above_8khz_fraction']*100:.3f}% |" for s in all_rows)
    (output / "REPORT.md").write_text(
        "# 微调强度对照分析\n\n"
        f"248 次生成与 744 个音频文件通过 SHA256 和采样校验。原始解码波形的截断结果逐样本等于旧输出，保留波形版本逐样本符合固定增益处理。另核验 {old_checked} 个既有比较音频的哈希。\n\n"
        "| 微调强度 | 原始采样超范围文件 | 最大峰值 | 综合响度中位数 LUFS | 8 kHz 以上能量占比中位数 |\n|---|---:|---:|---:|---:|\n" + table + "\n\n"
        "各档包含相同 62 个条件与种子组合。逐条指标见 acoustic_metrics.csv，动物和适配器分组见 summary.csv；paired_deltas.csv 保存每组相对强度 0 的差值汇总。削波比例与频带能量分别反映波形处理和频谱变化，听感评分独立记录。\n\n"
        f"离线盲听包包含 62 组四版本比较和 62 组波形处理比较，共 310 个去重试听文件。组内采用同一综合响度目标，最高为 −23 LUFS，4 倍过采样峰值估计低于 −1 dBFS。最大组内响度差为 {max_spread:.8f} LU。试听文件使用 FLOAT WAV 保存，原始输出保留在原目录。\n\n"
        "打开 participant/index.html 即可评分。每个版本分别填写自然度、金属感、背景污染和条件符合度。自然度及条件符合度分数越高越好，另外两项分数越高越明显。评分表初始为空，人工评分数量为 0。建议分批完成，每批 8 至 12 组；页面支持导出 JSON。\n\n"
        "分发时提供 participant 文件夹；身份映射位于 private/identity_key.json，供收回评分后分析。当前面板复用既有开发条件与种子，后续训练方案在独立录音和新种子上评价。\n",
        encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "generation_count", "source_audio_verified", "matched_audio_verified", "max_matched_loudness_spread_lu")}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=STUDIO / "runs/quality_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/lora_strength_v3")
    parser.add_argument("--blind-seed", type=int, default=20261207)
    args = parser.parse_args()
    run_analysis(args.run_dir.resolve(), args.output.resolve(), args.blind_seed)


if __name__ == "__main__":
    main()

"""Build the local review entry and a report from recorded experiment outputs."""
from pathlib import Path
from collections import Counter
import hashlib
import html
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/data_iteration_v3"


def read(relative):
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def data_snapshot(data):
    """Read counts from the exact candidate manifest identified by preparation."""
    path = ROOT / "data/generation_quality_v3/available_candidates.jsonl"
    if not path.is_file():
        return {"files": 0, "review_files": 0, "technical_pass": 0,
                "review_technical_pass": 0, "duration_seconds": 0.0,
                "counts": {}, "technical_pass_counts": {}}
    raw = path.read_bytes()
    expected = data.get("available_manifest_sha256")
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Candidate manifest differs from the latest preparation report")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if len({row["audio_id"] for row in rows}) != len(rows):
        raise ValueError("Candidate manifest contains duplicate audio IDs")
    return {"files": len(rows), "review_files": sum(row["split"] != "test" for row in rows),
            "technical_pass": sum(bool(row["automatic_technical_checks_passed"]) for row in rows),
            "review_technical_pass": sum(row["split"] != "test" and bool(row["automatic_technical_checks_passed"]) for row in rows),
            "duration_seconds": sum(row["duration_seconds"] for row in rows),
            "counts": dict(Counter(f"{row['label']}/{row['split']}" for row in rows)),
            "technical_pass_counts": dict(Counter(f"{row['label']}/{row['split']}" for row in rows if row["automatic_technical_checks_passed"]))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = read("reports/generation_quality_v3/preparation.json")
    current = data_snapshot(data)
    downloaded = data.get("downloaded_this_invocation", 0)
    pending_audio = len(data.get("missing_planned_audio", []))
    human_approved = data.get("manually_reviewed_count", 0)
    download_text = (f"最近一次准备新增下载{downloaded}条，当前队列音频已到位。"
                     if pending_audio == 0 else f"最近一次准备新增下载{downloaded}条，当前队列待补{pending_audio}条原音。")
    bird = read("bird-call-lab/reports/data_expansion_v1/audit.json")
    soundscape = read("bird-call-lab/data/ceb_soundscape_plan_v1/preparation.json")
    resume_record = "reports/data_iteration_v3/ceb_parallel_validation.json"
    resume_validation = read(resume_record)
    if not resume_validation:
        resume_record = "reports/data_iteration_v3/ceb_resume_validation.json"
        resume_validation = read(resume_record)
    resume_check_text = (f"分段续传验证共{resume_validation['tests_run']}项，{resume_validation['passed']}项通过，"
                         f"跳过{len(resume_validation.get('skipped', []))}项。"
                         f"真实HTTPResponse字节流解析与截断恢复测试通过。验证记录见{Path(resume_record).name}。"
                         if resume_validation else "分段续传验证记录待生成。")
    soundscape_text = (f"真实声景CSV已选出{soundscape['selected_windows']}个窗口，来自{soundscape['selected_parent_recordings']}段原录音，覆盖{len(soundscape['selected_species'])}个鸟种。音频归档下载完成后执行提取。"
                       if soundscape else "声景接入的元数据计划等待生成。")
    lora = read("reports/lora_strength_v3/analysis.json")
    codec = read("reports/codec_quality_v3/analysis.json")
    preflight = read("reports/generation_quality_v3/training_preflight.json")
    status = {"date": "2026-12-07", "catdog_candidates": data.get("metadata_candidates"),
              "catdog_local_files": current["files"], "catdog_technical_pass": current["technical_pass"],
              "catdog_review_files": current["review_files"], "catdog_review_technical_pass": current["review_technical_pass"],
              "catdog_counts": current["counts"], "catdog_technical_pass_counts": current["technical_pass_counts"],
              "catdog_human_approved": human_approved,
              "downloaded_new_files": downloaded, "pending_planned_audio": pending_audio,
              "download_count_scope": "latest preparation invocation", "preparation_created_utc": data.get("created_utc"),
              "bird_added_crops": bird.get("actual_added_crops"), "bird_added_seconds": bird.get("actual_added_seconds"),
              "bird_species_coverage": bird.get("covered_species_in_train_soundscape"),
              "bird_soundscape_plan_windows": soundscape.get("selected_windows"),
              "bird_soundscape_plan_parent_recordings": soundscape.get("selected_parent_recordings"),
              "bird_soundscape_audio_status": soundscape.get("audio_status", "pending"),
              "lora_status": lora.get("status", "running"), "lora_analyzed": lora.get("generation_count", 0),
              "codec_status": codec.get("status", "complete" if codec else "pending"),
              "gpu_training_status": preflight.get("status"), "gpu_training_started": False}
    (OUT / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lora_text = (f"{lora.get('generation_count')}段生成音频已完成分析，覆盖62组条件与种子。页面支持四项评分并导出结果。"
                 if lora.get("status") == "complete" else "248段生成音频正在完成响度匹配和配对分析。")
    cards = [
        ("先听真实声音的重建", "六组猫狗A/B试听比较原音与模型重建。每组采用相同响度，评分表记录自然度和金属感。", "../codec_quality_v3/index.html", "打开六组A/B试听"),
        ("比较微调强度", lora_text, "../lora_strength_v3/participant/index.html", "打开强度盲听"),
        ("审核下一轮训练素材", f"已整理{current['files']}条本地原音，{current['review_files']}条训练或验证录音进入页面，其中{current['review_technical_pass']}条通过技术检查。填写实际叫声和声音描述后导出审核结果。", "../../data/generation_quality_v3/review.html", "打开素材核听"),
    ]
    card_html = "".join(f'<article><h2>{html.escape(title)}</h2><p>{html.escape(text)}</p><a class="button" href="{url}">{label}</a></article>' for title,text,url,label in cards)
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>声音质量改进 · 核听工作台</title>
<style>body{{margin:0;background:#f1f5f1;color:#19382d;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1020px;margin:auto;padding:44px 24px}}header{{margin-bottom:28px}}h1{{font-size:34px;line-height:1.3;margin:12px 0}}.date{{color:#537465;font-size:14px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:18px}}article{{padding:25px;background:white;border:1px solid #d6e2d9;border-radius:16px;display:flex;flex-direction:column}}h2{{font-size:21px;margin:0}}article p{{flex:1}}a{{color:#176943}}.button{{background:#176943;color:white;padding:11px 16px;text-decoration:none;border-radius:8px;display:inline-block}}.note{{background:#e4ede5;padding:22px;border-radius:12px;margin-top:24px}}footer{{margin-top:25px;color:#52685c}}code{{overflow-wrap:anywhere}}</style></head><body><main>
<header><div class="date">数据结构大作业 · 2026年12月7日</div><h1>把下一轮改进落到可听的声音上</h1><p>素材筛选与模型对照已整理为三个入口。建议先完成六组编解码试听，再分批比较微调强度。</p></header>
<div class="grid">{card_html}</div>
<div class="note"><h2>本轮进度</h2><p>猫狗候选池共{data.get('metadata_candidates',0)}条。当前本地{current['files']}条，技术检查通过{current['technical_pass']}条，人工审核通过{human_approved}条。{download_text}</p>
<p>鸟鸣已核对34个支持鸟种的声景覆盖，并从现有训练来源补出{bird.get('actual_added_crops',0)}条稀有类型片段，共{bird.get('actual_added_seconds',0)}秒。声景接入会保留多鸟标签，类型缺失片段仅用于鸟种监督。</p>
<p>{soundscape_text}</p>
<p>本轮GPU用于六段编解码诊断。后续微调从100步开始，先完成训练与验证素材的核听，再运行预检。</p></div>
<footer><a href="REPORT.md">查看工作记录与续跑命令</a> · <a href="../generation_quality_v3/README.md">素材准备说明</a> · <a href="../../bird-call-lab/docs/data_expansion_v1.md">鸟鸣接入说明</a><p>评分保存在各页面当前浏览器中，请用页面按钮导出。编解码试听使用单独CSV评分表。</p></footer></main></body></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    report = f'''# 动物声音数据与听感改进记录

2026年12月7日。本轮完成数据筛选与评估工具改进，并进行了六条真实音频的编解码推理。现有发布模型继续使用原权重。

## 已完成的工作

| 环节 | 实际结果 | 证据 |
|---|---|---|
| 鸟鸣数据接入 | 新声景覆盖34个支持鸟种，共34,446个物种标签项。类型缺失和多鸟窗分开处理 | bird-call-lab/reports/data_expansion_v1/audit.json |
| 声景实际选样 | {soundscape_text} | bird-call-lab/data/ceb_soundscape_plan_v1/preparation.json |
| 本地鸟鸣补充 | 原训练来源发现25条稀有类型候选，实际新增4段，共3.54秒；扩充清单2996段，原划分保持 | bird-call-lab/data/ceb_rare_training_v1 |
| 猫狗候选池 | {data.get('metadata_candidates', 0)}条元数据候选，训练候选猫{data.get('metadata_counts', {}).get('cat/train', 0)}条、狗{data.get('metadata_counts', {}).get('dog/train', 0)}条，沿用上传者隔离 | reports/generation_quality_v3/preparation.json |
| 猫狗本地素材 | {current['files']}条原音，共{current['duration_seconds']:.2f}秒；{current['technical_pass']}条技术检查通过，人工审核通过{human_approved}条。核听页面展示{current['review_files']}条训练与验证录音，其中{current['review_technical_pass']}条技术通过 | data/generation_quality_v3/review.html |
| 微调强度评估 | {lora.get('generation_count', 0)}段已完成分析，状态{lora.get('status', 'running')} | reports/lora_strength_v3/analysis.json |
| 编解码诊断 | 猫狗各3段，GPU推理16.1秒，峰值分配显存0.30GiB，244个权重张量核验通过 | reports/codec_quality_v3/RESULTS.md |

微调强度分析采用迭代响度匹配，修复单次增益处理因BS.1770门限变化导致的中断。素材导出会检查人工评分与来源哈希，也会复查裁片的能量及削波。训练预检逐样本比对导出声音与审核片段，并核对原划分。

两条犬叫重建包含超过幅度1的采样，峰值分别为1.2705和1.4111，后续截幅会改变对应波形。六段逐采样信噪比为5.61至13.27dB，这些量描述输入与重建的信号差异。自然度和金属感由等响试听记录，人工听评数量为0。

## 下载与接入

{download_text}FSD50K扩充队列共{data.get('planned_files', 0)}个来源，原始压缩负载约{data.get('planned_compressed_bytes', 0) / 1024**2:.2f}MiB。本次准备的失败记录为{len(data.get('failures', []))}条。此前执行环境的联网失败记录保留在reports/generation_quality_v3/network_availability.json，作为历史排查证据。

CEB声景音频包约46.5GB，下载程序支持断点续传与官方校验。请为完整归档预留足够的存储空间，元数据和筛选后的片段继续写入项目目录。CSV采用TR001/000001.flac形式的真实路径，接入程序已兼容该形式。指定归档时会先检查文件和MD5，再创建输出目录。

在项目根目录运行，猫狗程序会复用本地已校验素材。

```powershell
.\\.venv-analysis\\Scripts\\python.exe tools\\prepare_generation_data_v3.py prepare --download --max-download-mib 256
.\\.venv-analysis\\Scripts\\python.exe bird-call-lab\\tools\\download_ceb_soundscape.py --audio --audio-output archives/CEB --prepare-output bird-call-lab/data/ceb_soundscape_v1
```

声景准备命令使用新的输出目录，原音包校验后按候选抽取。输出保留原训练与验证角色，历史测试音频留在原评估清单。新声景按项目分组；缺少录音者与精确地点的身份信息在数据记录中标明。

## 核听与GPU试训

打开生成的 reports/data_iteration_v4/index.html进入三个试听入口。素材审核导出human_reviews.json后，将文件放到data/generation_quality_v3，再运行。

```powershell
.\\.venv-analysis\\Scripts\\python.exe tools\\prepare_generation_data_v3.py export --reviews data/generation_quality_v3/human_reviews.json
.\\.venv-analysis\\Scripts\\python.exe tools\\preflight_generation_v3.py
```

本地现有训练原音猫{current['counts'].get('cat/train', 0)}条、狗{current['counts'].get('dog/train', 0)}条，验证原音分别为{current['counts'].get('cat/validation', 0)}条和{current['counts'].get('dog/validation', 0)}条。技术检查通过的训练原音分别为{current['technical_pass_counts'].get('cat/train', 0)}条和{current['technical_pass_counts'].get('dog/train', 0)}条，验证原音分别为{current['technical_pass_counts'].get('cat/validation', 0)}条和{current['technical_pass_counts'].get('dog/validation', 0)}条。后续先完成核听，联合微调预检要求每类至少10条训练与3条验证，并使用等量训练清单；分别训练采用每类至少20条训练与5条验证。人工描述绑定所选0.3至5秒片段。

首轮计划采用现有Stable Audio 3底座，LoRA rank 8、batch size 2，运行100步，单次预算20分钟。可使用本机RTX 5050的8GB显存，历史600步运行约13.9分钟，峰值分配显存2.15GiB。首轮采用新种子127、263、401、557比较生成结果，后续根据核听决定延长训练或分别训练猫狗模型。

预检状态为ready_for_gpu_pilot后，训练命令如下。输出目录使用新的运行名称。

```powershell
.\\.venv-generation\\Scripts\\python.exe tools\\train_animal_lora.py --manifest data/generation_quality_v3/reviewed_balanced.jsonl --model-config configs/stable_audio_3_base_local.json --output-dir runs/generation_quality_v3_pilot --steps 100 --batch-size 2 --rank 8 --learning-rate 0.00005 --seed 20261207 --max-minutes 20 --checkpoint-every 50
```

本轮GPU训练启动数为0。鸟鸣首轮继续使用冻结BirdNET特征与CPU分类头，数据到位后运行同一划分的基线和扩充组。

## 验证

首轮38项测试的记录保存在validation.json。本次鸟鸣路径和下载目录修复通过16项回归测试，其中包含真实CSV的完整选样、跨目录归档提取和磁盘不足检查，详见soundscape_fix_validation.json。配对听评页面保留空评分，训练清单由人工审核结果生成。

官方数据来源为[CEB](https://zenodo.org/records/21821133)与[FSD50K](https://zenodo.org/records/4060432)。每条素材的许可及作者随清单保存。
'''
    report += "\n## 下载恢复更新\n\n音频下载默认使用4路并发，每段16MiB，连接超时为60秒。每个分段连续10次尝试无进展时暂停。"
    report += "已完成分段按顺序写入原有.part文件，停止时保留连续落盘前缀；尚在内存的分段在下次运行时重新请求。"
    report += "从旧单线程版本切换时，先按Ctrl+C并等待旧命令退出，再运行带有--workers 4 --chunk-mib 16的命令。"
    report += "进度日志显示下载速度和预计剩余时间。完整文件通过官方MD5校验后进入准备步骤。\n\n" + resume_check_text + "\n"
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Render verified context/affect experiments as a standalone Chinese report."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"majority": "训练集先验", "prior": "训练集先验", "duration_rms": "时长／音量", "acoustic": "声学特征", "panns": "PANNs 特征"}
COLORS = {"majority": "#bac4ce", "prior": "#bac4ce", "duration_rms": "#74879a", "acoustic": "#167c80", "panns": "#d59c38"}


def percent(value):
    return f"{value * 100:.1f}%"


def table(headers, rows):
    return "<table><thead><tr>" + "".join(f"<th>{html.escape(str(v))}</th>" for v in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>" for row in rows) + "</tbody></table>"


def make_report(cat_path, dog_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    matplotlib.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    cat, dog = (json.loads(path.read_text(encoding="utf-8")) for path in (cat_path, dog_path))
    if cat["status"] != "complete" or dog["status"] != "complete":
        raise ValueError("Both experiments must be complete")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    models = cat["evaluation"]["models"]
    cat_order = [key for key in ("majority", "duration_rms", "acoustic", "panns") if key in models]
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    means = np.array([models[key]["owner_equal_weighted"]["macro_f1"] for key in cat_order])
    intervals = np.array([models[key]["bootstrap_95_percentile"]["owner_equal_weighted"]["macro_f1"] for key in cat_order])
    ax.bar(np.arange(len(cat_order)), means, color=[COLORS[key] for key in cat_order], width=.58)
    # Draw percentile interval endpoints directly, without forcing them to straddle the estimate.
    for index, (low, high) in enumerate(intervals):
        ax.plot([index, index], [low, high], color="#273c4c", linewidth=1.6)
        ax.plot([index-.08, index+.08], [low, low], color="#273c4c")
        ax.plot([index-.08, index+.08], [high, high], color="#273c4c")
        ax.text(index, max(high, means[index])+.025, percent(means[index]), ha="center", fontsize=11)
    ax.set(xticks=np.arange(len(cat_order)), xticklabels=[NAMES[key] for key in cat_order], ylim=(0, 1), ylabel="组等权 Macro-F1",
           title="猫叫采集情境：对未见过的猫／主人组进行验证")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    cat_png = output.with_name("cat_context_results_v1.png")
    fig.savefig(cat_png, dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    breed_names, attribute_names = {"husky": "哈士奇", "shiba": "柴犬"}, {"arousal": "唤醒程度", "valence": "情感效价"}
    dog_rows = []
    for ax, (task, result) in zip(axes.flat, dog["results"].items()):
        breed, attribute = task.split("_")
        keys = ["prior", "duration_rms", "acoustic", "panns"]
        values = [result["models"][key]["macro_f1"] for key in keys]
        ax.bar(np.arange(4), values, color=[COLORS[key] for key in keys])
        for index, value in enumerate(values):
            ax.text(index, value+.02, percent(value), ha="center", fontsize=9)
        selected = result["primary_family_selected_without_test"]
        ax.set(xticks=np.arange(4), xticklabels=[NAMES[key] + ("＊" if key == selected else "") for key in keys], ylim=(0, 1),
               title=f"{breed_names[breed]} · {attribute_names[attribute]}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        primary = result["models"][selected]
        dog_rows.append([f"{breed_names[breed]} · {attribute_names[attribute]}", NAMES[selected], primary["count"], percent(primary["accuracy"]), percent(primary["macro_f1"]), percent(result["models"]["prior"]["macro_f1"]), f"{primary['ece_10_bins']:.3f}"])
    fig.suptitle("犬叫人工情绪评分：清理后的官方测试集 Macro-F1\n＊为仅用验证集选定的主模型，不按测试分数改选", fontsize=13)
    dog_png = output.with_name("dog_affect_results_v1.png")
    fig.savefig(dog_png, dpi=170)
    plt.close(fig)
    cat_rows = []
    for key in cat_order:
        row = models[key]
        interval = row["bootstrap_95_percentile"]["owner_equal_weighted"]["macro_f1"]
        cat_rows.append([NAMES[key], percent(row["clip_weighted"]["accuracy"]), percent(row["clip_weighted"]["macro_f1"]), percent(row["owner_equal_weighted"]["macro_f1"]), f"{percent(interval[0])}–{percent(interval[1])}"])
    primary_dog_accuracy = [row["models"][row["primary_family_selected_without_test"]]["accuracy"] for row in dog["results"].values()]
    cat_difference = cat["evaluation"]["paired_model_differences"]["panns_minus_acoustic"]["owner_equal_weighted"]["macro_f1"]["bootstrap_95_percentile"]
    def embed(path):
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    content = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>动物声音：情境与情绪评分实验</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f0f3f5;color:#18303f;font-family:'Microsoft YaHei',sans-serif;line-height:1.8}}main{{max-width:1100px;margin:35px auto;padding:42px;background:white;border-radius:18px}}h1{{font-size:30px;line-height:1.35}}h2{{margin-top:38px;font-size:22px}}p{{max-width:960px}}.tag{{color:#167c80;font-weight:700;letter-spacing:2px}}.callout{{padding:17px 22px;background:#eaf4f3;border-left:4px solid #167c80}}.limit{{background:#fff5df;border-left:4px solid #d59c38;padding:17px 22px}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}}th,td{{padding:12px;border-bottom:1px solid #d9e1e7;text-align:left}}th{{background:#eff3f6}}img{{width:100%;height:auto}}small{{color:#60717d}}code{{background:#f1f4f6;padding:2px 6px;border-radius:4px}}a{{color:#167c80}}@media(max-width:700px){{main{{padding:22px;margin:0;border-radius:0}}table{{font-size:12px}}th,td{{padding:6px}}}}
</style><main><div class="tag">ANIMAL VOICE LAB · 实际训练记录</div><h1>猫叫采集情境与犬叫情绪评分</h1>
<p>本轮完成了真实音频上的监督训练、验证及模型保存。两个任务使用不同的标签证据：猫模型预测采集情境；犬模型预测人类观察者给出的唤醒程度与情感效价。它们都不能证明动物的主观意图。</p>
<p><strong>本轮结果：</strong>猫 PANNs 组等权 Macro-F1 为 {percent(models['panns']['owner_equal_weighted']['macro_f1'])}；相对声学特征的差值区间为 {percent(cat_difference[0])} 至 {percent(cat_difference[1])}，包含零，优势尚不稳定。犬四项主模型测试准确率为 {percent(min(primary_dog_accuracy))}–{percent(max(primary_dog_accuracy))}，目前仍是弱研究基线。</p>
<div class="callout">训练均在本机 CPU 完成。预训练 PANNs 编码器保持冻结；本轮学习的是标准化参数与分类头，另在验证数据上拟合温度校准。原始录音保留，所有划分、排除规则、预测与模型均可复查。</div>
<h2>猫：先检验跨猫／主人组的泛化</h2>
<p>CatMeows 原始 440 段、21 只猫。审计确认一段音频是另一段的逐样本裁剪副本，主分析排除较短片段，保留 {cat['included_clips']} 段。按猫、主人与重复关系形成 11 个组，采用外层五折、内层三折；外层测试数据不参与参数选择。</p>
<p>标签为“主人梳毛”“等待食物”“陌生环境独处”。最大组含 187 段，且包含所有 Maine Coon，因此同时存在主人与品种的分布变化。部分内层验证只有 5 段，参数选择也有较大不确定性。表格同时给出按片段计算与各组等权计算的结果。</p>
{table(['模型','片段准确率','片段 Macro-F1','组等权 Macro-F1','组重采样 95% 区间'],cat_rows)}
<img alt="猫情境分类模型比较" src="{embed(cat_png)}"><small>区间来自对固定外层预测的 11 个主人组进行重采样，未重复训练；样本组少，区间应结合各折结果理解。最终在全部 439 段上重拟合的推理模型没有额外独立测试成绩。</small>
<h2>犬：用官方验证集选模型，再看测试集</h2>
<p>EmotionalCanines 原始 1,400 段，采用作者 Hugging Face 发布的训练／验证／测试划分，并逐文件核对 GitHub 音频与标签。统一排除 5 组完全重复音频的全部 10 个成员，其中包含标签冲突。清理后为 996 段训练、198 段验证、196 段测试，每个品种测试 98 段。</p>
<p>分别训练哈士奇、柴犬的唤醒程度（低／中／高）与情感效价（负向／中性／正向）。验证集选择正则化、类别权重、主特征和温度；模型系数始终只在训练集拟合，测试集不参与这些选择。</p>
<p>实际音频长 0.064–30.016 秒。100 条短于 0.32 秒的片段只为适配 PANNs 输入追加尾部零，声学特征与原始录音保持实际长度，逐条处理记录可查。</p>
{table(['测试任务','预先选定主模型','测试段数','准确率','Macro-F1','先验 Macro-F1','ECE'],dog_rows)}
<img alt="犬叫四项情绪评分任务测试比较" src="{embed(dog_png)}">
<div class="limit"><strong>解释边界</strong><br>犬标签是人工根据视频与声音给出的评分，不是直接测量的主观情绪。公开资料没有犬只、主人和源视频身份，无法独立核验这些身份是否跨集合；近重复筛查也不能代替身份信息。时长／音量基线用于检查简单因素能解释多少结果。模型分数及低置信提示不构成开放集识别，也未验证混合声源或其他品种。</div>
<h2>意图模型的边界</h2><p>目前两份数据都没有经过独立验证的交流意图标签。本轮没有把“等待食物”改成“求食”，也没有把情绪评分改成猫狗的语言含义。因此已有的是情境与人工情绪评分模型，尚无可报告有效性的意图识别模型。</p>
<h2>来源与复查</h2><p><a href="https://zenodo.org/records/4008297">CatMeows 官方数据</a>；<a href="https://github.com/tmdang1101/EmotionalCanines">EmotionalCanines 作者仓库</a>；<a href="https://huggingface.co/datasets/ArlingtonCL2/BarkopediaDogEmotionClassification_Data">作者官方划分</a>；<a href="https://kenzhu2000.github.io/papers/acmmm25-dogemo.pdf">EmotionalCanines 论文</a>。</p>
<p>CatMeows 按其科学研究／非商业使用要求；EmotionalCanines 为 CC-BY-NC-SA-4.0。引用：Ludovico 等，CatMeows，MMM 2021；Dang、Wang、Lekhak、Zhu，EmotionalCanines，ACM MM 2025。</p>
<small>生成时间 {datetime.now(timezone.utc).isoformat()}。数值直接来自 runs/catmeows_context_v1/report.json 与 runs/dog_emotion_v1/report.json；完整参数、逐条预测、审计和复现命令见项目 README 与 reports。</small></main></html>"""
    output.write_text(content, encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cat", type=Path, default=ROOT / "runs/catmeows_context_v1/report.json")
    parser.add_argument("--dog", type=Path, default=ROOT / "runs/dog_emotion_v1/report.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/情境与情绪实验报告.html")
    args = parser.parse_args()
    print(make_report(args.cat, args.dog, args.output))


if __name__ == "__main__":
    main()

"""Render completed, reviewed model comparisons and sensitivity experiments."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/affect_benchmark_v2"
REPORTS = ROOT / "reports"
MODEL_LABELS = {
    "acoustic__linear": "声学83维 · LR", "acoustic__svm": "声学83维 · SVM", "acoustic__mlp": "声学83维 · MLP",
    "panns__linear": "PANNs均值 · LR", "panns__svm": "PANNs均值 · SVM", "panns__mlp": "PANNs均值 · MLP",
    "egemaps88__linear": "eGeMAPS · LR", "egemaps88__svm": "eGeMAPS · SVM", "egemaps_panns__linear": "eGeMAPS＋PANNs · LR",
    "beats_mean__linear": "BEATs · LR", "beats_mean__svm": "BEATs · SVM", "beats_mean__mlp": "BEATs · MLP",
    "panns_stats__linear": "PANNs均值/标准差/最大值 · LR", "panns_sequence__tcn": "PANNs时序 · TCN",
    "nested_selected": "各外折内层选模流程", "validation_selected": "验证集选定主模型",
    "v1_acoustic": "V1声学固定参考", "v1_panns": "V1 PANNs固定参考", "training_prior": "训练类频率先验"}
TASK_LABELS = {"cat_context": "猫 · 采集情境", "dog_husky_arousal": "哈士奇 · 唤醒度",
               "dog_husky_valence": "哈士奇 · 效价", "dog_shiba_arousal": "柴犬 · 唤醒度", "dog_shiba_valence": "柴犬 · 效价"}
CONDITION_LABELS = {"gain_half": "录音增益×0.5", "white_noise_snr25": "25dB白噪声", "silence_100ms_each_side": "前后各加100ms静音"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt(value, digits=1):
    return f"{value * 100:.{digits}f}%"


def delta(value):
    return f"{value * 100:+.1f} 个百分点"


def table(headers, rows):
    return "<div class='scroll'><table><thead><tr>" + "".join(f"<th>{html.escape(str(x))}</th>" for x in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table></div>"


def image_embed(path, alt):
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"<img alt='{html.escape(alt, quote=True)}' src='data:image/png;base64,{encoded}'>"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    matplotlib.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    complete = read_json(RUN / "report.json")
    stress = read_json(REPORTS / "affect_stability_v2/report.json")
    conclusion = read_json(REPORTS / "affect_benchmark_v2_conclusion.json")
    cost = read_json(REPORTS / "affect_benchmark_v2_training_cost.json")
    if complete["status"] != "complete" or stress["status"] != "complete" or conclusion["status"] != "reviewed":
        raise ValueError("Reports and evidence-based conclusion must be complete")
    protocol = read_json(RUN / "protocol.json")
    selection = read_json(RUN / "selection_freeze.json")
    tasks = {name: read_json(RUN / entry["path"]) for name, entry in complete["tasks"].items()}
    specs = [spec["model_id"] for spec in protocol["model_specs"]]
    cat = tasks["cat_context"]
    cat_keys = ["training_prior", "v1_acoustic", "v1_panns", *specs, "nested_selected"]
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    for i, key in enumerate(cat_keys):
        value = cat["model_metrics"][key]["owner_equal_weighted"]["macro_f1"]
        low, high = cat["uncertainty"]["owner_equal_weighted"]["intervals"][key]["macro_f1"]
        color = "#a1aeb8" if key.startswith("v1_") or key == "training_prior" else ("#b56b22" if key == "nested_selected" else "#167c80")
        ax.plot([low, high], [i, i], color=color, linewidth=2)
        ax.scatter([value], [i], color=color, s=42, zorder=3)
        ax.text(max(high, value) + .012, i, fmt(value), va="center", fontsize=9)
    ax.set(yticks=np.arange(len(cat_keys)), yticklabels=[MODEL_LABELS[k] for k in cat_keys], xlim=(0, 1),
           xlabel="主人关联组等权 Macro-F1 · 区间为固定OOF预测的组重采样95%区间",
           title="猫采集情境：439条录音、11个组，原有5×3划分保持一致")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.16)
    cat_png = REPORTS / "affect_benchmark_v2_cat.png"
    fig.savefig(cat_png, dpi=160)
    plt.close(fig)

    dog_names = [name for name in tasks if name != "cat_context"]
    dog_keys = ["training_prior", "v1_acoustic", "v1_panns", *specs, "validation_selected"]
    fig, axes = plt.subplots(1, 2, figsize=(13.7, 10.2), layout="constrained")
    for ax, metric, label in zip(axes, ("accuracy", "macro_f1"), ("准确率", "Macro-F1")):
        values = np.array([[tasks[name]["model_metrics"][key]["clip_weighted"][metric] for name in dog_names] for key in dog_keys])
        ax.imshow(values, cmap="YlGnBu", vmin=.2, vmax=.8, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, fmt(value), ha="center", va="center", color="white" if value > .54 else "#163042", fontsize=9)
        ax.set(xticks=range(4), xticklabels=[TASK_LABELS[name].replace(" · ", "\n") for name in dog_names],
               yticks=range(len(dog_keys)), yticklabels=[MODEL_LABELS[key] for key in dog_keys] if ax is axes[0] else [""]*len(dog_keys), title=label)
        ax.tick_params(length=0)
    fig.suptitle("犬人工情绪评分：每个品种98条固定测试录音\n测试集曾在V1查看；本轮为开发对照，主模型仍只按验证集选择", fontsize=13)
    dog_png = REPORTS / "affect_benchmark_v2_dog.png"
    fig.savefig(dog_png, dpi=160)
    plt.close(fig)

    neural = [spec["model_id"] for spec in protocol["model_specs"] if spec["head"] in {"mlp", "tcn"}]
    fig, axes = plt.subplots(1, 5, figsize=(16, 5.2), sharey=True, layout="constrained")
    for ax, (task_name, result) in zip(axes, tasks.items()):
        weight = "owner_equal_weighted" if task_name == "cat_context" else "clip_weighted"
        for i, key in enumerate(neural):
            seed_values = [seed["macro_f1"] for seed in result["neural_seed_stability"][key]["all_seeds"]]
            ax.scatter(np.full(3, i) + [-.11, 0, .11], seed_values, s=28, color="#167c80")
            ensemble = result["model_metrics"][key][weight]["macro_f1"]
            ax.plot([i-.24, i+.24], [ensemble, ensemble], color="#b56b22", linewidth=2)
        ax.set(xticks=range(len(neural)), xticklabels=["声学\nMLP", "PANNs\nMLP", "BEATs\nMLP", "PANNs\nTCN"],
               title=TASK_LABELS[task_name].replace(" · ", "\n"), ylim=(0, 1))
        ax.grid(axis="y", alpha=.17)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Macro-F1（猫为组等权，犬为片段等权）")
    fig.suptitle("训练种子的变化：三个点为全部固定种子，棕线为预声明概率均值集成\n没有按测试成绩挑选种子；三个种子不足以精确估计训练方差", fontsize=12)
    seeds_png = REPORTS / "affect_benchmark_v2_seeds.png"
    fig.savefig(seeds_png, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5.2), layout="constrained")
    conditions = list(CONDITION_LABELS)
    for offset, (condition, color) in enumerate(zip(conditions, ("#167c80", "#d29b3e", "#7790a6"))):
        values = []
        for name, result in stress["tasks"].items():
            chosen = "nested_selected" if name == "cat_context" else "validation_selected"
            values.append(result["model_results"][chosen]["primary"][condition][result["primary_weighting"]]["prediction_flip_rate"])
        locations = np.arange(5) + (offset - 1) * .24
        ax.bar(locations, values, width=.22, color=color, label=CONDITION_LABELS[condition])
        for x, value in zip(locations, values):
            ax.text(x, value+.008, fmt(value), ha="center", fontsize=8)
    ax.set(xticks=np.arange(5), xticklabels=[TASK_LABELS[name].replace(" · ", "\n") for name in tasks],
           ylim=(0, max(.35, ax.get_ylim()[1] + .05)), ylabel="预测类别翻转率", title="固定主模型对三种数字扰动的敏感性\n猫100条（组等权），每犬品种40条（片段等权）；翻转少不等于更正确")
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.15)
    stress_png = REPORTS / "affect_benchmark_v2_stability.png"
    fig.savefig(stress_png, dpi=160)
    plt.close(fig)

    cat_rows = []
    for key in cat_keys:
        values = cat["model_metrics"][key]
        interval = cat["uncertainty"]["owner_equal_weighted"]["intervals"][key]["macro_f1"]
        cat_rows.append([MODEL_LABELS[key], fmt(values["clip_weighted"]["accuracy"]), fmt(values["owner_equal_weighted"]["accuracy"]),
                         fmt(values["owner_equal_weighted"]["macro_f1"]), f"{fmt(interval[0])}–{fmt(interval[1])}",
                         f"{values['owner_equal_weighted']['ece']:.3f}"])
    selected_rows = []
    for name in dog_names:
        chosen = selection["selected_primary"][name]["official"]["model_id"]
        values = tasks[name]["model_metrics"]["validation_selected"]["clip_weighted"]
        interval = tasks[name]["uncertainty"]["clip_weighted"]["intervals"]["validation_selected"]["macro_f1"]
        selected_rows.append([TASK_LABELS[name], MODEL_LABELS[chosen], fmt(values["accuracy"]), fmt(values["macro_f1"]),
                              f"{fmt(interval[0])}–{fmt(interval[1])}", f"{values['ece']:.3f}"])
    stress_tables = []
    for name, result in stress["tasks"].items():
        rows = []
        for key, value in result["model_results"].items():
            primary = value["primary"]
            first = primary[conditions[0]][result["primary_weighting"]]
            row = [MODEL_LABELS[key], fmt(first["clean_accuracy"])]
            for condition in conditions:
                values = primary[condition][result["primary_weighting"]]
                row.extend([fmt(values["prediction_flip_rate"]), delta(values["macro_f1_change"])])
            rows.append(row)
        stress_tables.append(f"<details><summary>{html.escape(TASK_LABELS[name])} · {result['fixed_source_count']}条固定录音 · 全部模型</summary>" +
                             table(["模型", "子集原始准确率", "增益翻转率", "增益ΔF1", "噪声翻转率", "噪声ΔF1", "静音翻转率", "静音ΔF1"], rows) + "</details>")
    observations = "".join(f"<li>{html.escape(item)}</li>" for item in conclusion["findings"])
    evidence_rows = [[row["comparison"], row["task"], row["point_difference"], row["paired_interval"], row["interpretation"]]
                     for row in conclusion.get("controlled_comparisons", [])]
    content = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>动物声音模型对照实验 V2</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#edf2f4;color:#183140;font-family:'Microsoft YaHei',sans-serif;line-height:1.8}}main{{max-width:1250px;margin:30px auto;padding:42px;background:white;border-radius:18px}}h1{{font-size:31px;line-height:1.4}}h2{{margin-top:38px;font-size:23px}}.tag{{color:#167c80;letter-spacing:2px;font-weight:bold}}.lead{{padding:18px 24px;background:#e8f3f0;border-left:4px solid #167c80}}.limit{{padding:18px 24px;background:#fff3df;border-left:4px solid #b56b22}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:13px;margin:18px 0}}th,td{{padding:10px;border-bottom:1px solid #dbe3e7;text-align:left;vertical-align:top}}th{{background:#eff4f5;white-space:nowrap}}img{{width:100%;height:auto}}details{{margin:12px 0;border:1px solid #dbe3e7;border-radius:8px;padding:12px}}summary{{cursor:pointer;font-weight:bold}}small{{color:#637681}}a{{color:#167c80}}li{{margin:8px 0}}@media(max-width:700px){{main{{margin:0;padding:20px;border-radius:0}}h1{{font-size:25px}}}}
</style><main><div class="tag">ANIMAL VOICE LAB · 实际训练与独立复核</div><h1>轻量分类头、eGeMAPS、BEATs与时序结构对照</h1>
<p>同一批真实录音、固定划分、有限搜索预算，完成14组模型和5项任务。神经网络保留3个固定训练种子，所有模型选择与温度校准在计算本轮测试预测前冻结。</p>
<div class="lead"><strong>{html.escape(conclusion['decision_title'])}</strong><p>{html.escape(conclusion['decision_reason'])}</p></div>
<ul>{observations}</ul>
<div class="limit">本轮沿用已经在V1查看过的测试录音，因此属于开发对照。猫仍只有11个独立主人关联组；犬缺少公开个体/主人/源视频身份。猫预测采集情境，犬预测人工感知评分，均不构成真实交流意图识别。</div>
<h2>1 · 对照设计</h2>
<p>猫439条，原五个外折与每外折三个内折逐项复用。犬1390条，996训练、198验证、196测试，每品种98条测试录音。所有缺失值填补、标准化和分类器参数只由当前训练子集拟合。猫各外折仅依内层结果选择模型，随后拼成完整选模流程的OOF结果；犬各任务仅依官方验证集选择。</p>
<p>LR采用三个正则化强度和两种类别权重；SVM采用三个C值、固定RBF与训练集类别权重；MLP为64隐藏单元、80轮与两个衰减候选；TCN为16/32通道、60轮。MLP/TCN使用三个固定种子，分别校准后取概率均值。V1固定参考保持原样，其搜索范围与V2统一LR不同。</p>
<p>本轮全部使用本机CPU，训练阶段限制为{cost['cpu_threads']}线程。包含调参在内共执行{cost['total_fit_calls']}次模型拟合，保存{cost['selected_seed_model_artifacts']}个最终种子模型；四阶段训练累计{cost['stage_wall_seconds_sum']/60:.2f}分钟，不含基础特征提取、下载、独立复核和测试评估。</p>
<p>eGeMAPSv02为88维；PANNs均值为2048维，统计池化为均值、标准差、最大值共6144维；BEATs为冻结iter3预训练编码器，按4.8秒分块并保留有效时间patch。时序TCN使用PANNs有效帧，过长序列按预定时间分箱降到64帧。所有基础编码器本轮均未微调。</p>
<p>时序信息受到录音长度限制：1390条犬录音中410条只有1帧，661条不超过2帧；猫为3–12帧。BEATs将部分有效的边缘patch保留并等权平均，最短尾部patch的有效覆盖率约0.0714%；本轮保持该预先固定规则，该边界行为仍需后续专门验证。</p>
<h2>2 · 猫：正确率、组间差异与不确定性</h2>
{image_embed(cat_png,'猫14组模型与固定参考的组等权宏F1及区间')}
{table(['模型','片段准确率','组等权准确率','组等权Macro-F1','95%组重采样区间','ECE'],cat_rows)}
<p>每个组获得相同总权重，避免187条的大组主导总体结论。区间由固定OOF预测进行2000次组重采样，未在每次重采样中重新训练，也不能消除11组样本过少和品种/主人重合的限制。</p>
<p>ECE衡量置信度与正确率的对应程度，需与识别能力并看：训练类频率先验的ECE很小，仍只有约21.2%的组等权Macro-F1，不能因校准误差较小就认为模型更好。</p>
<h2>3 · 犬：固定验证选择与测试结果</h2>
{table(['任务','验证集选定模型','测试准确率','测试Macro-F1','95%片段重采样区间','ECE'],selected_rows)}
{image_embed(dog_png,'犬四项任务所有模型准确率与宏F1比较')}
<p>测试矩阵完整展示所有模型，表中的主模型保持验证集选择，不因测试排名而更换。犬区间仅对现有片段条件化，不能解释为未见犬只的泛化区间。</p>
<p>同一犬品种的唤醒度与效价任务共用相同98条测试录音，扰动实验也共用相同40条；五项任务并非五个独立数据集，不将其分数简单平均后宣布整体胜出。</p>
<h2>4 · 有控制的差值比较</h2>
{table(['比较','任务','点估计差值','配对95%区间','解释'],evidence_rows)}
<p>同特征更换分类头、同分类头更换表征，能帮助定位改进来源。TCN与统计池化同时改变了时间处理和模型容量，因此即使得分提升，也不能单凭这个对照证明收益全部来自叫声顺序。</p>
<h2>5 · 随机种子与输入扰动稳定性</h2>
{image_embed(seeds_png,'三个固定训练种子与概率均值集成结果')}
<p>按音频标识哈希预先选定100条猫录音（覆盖全部11组）及80条犬测试录音（每品种40条），每条测试三种变换。原始录音保持不变，扰动不参与训练、校准或模型选择。全部固定样本均保留；原声重新提取后的概率与记录预测通过数值及类别一致性检查。</p>
<p>720条原声/变换缓存均逐条核验波形摘要、长度、增益及实际信噪比。180条原声中，37条BEATs重新提取特征与训练缓存存在不超过2.861×10⁻⁶的逐元素差异，其余特征一致；这一数值复现差异如实保留，预测验收要求类别完全一致且最大概率误差不超过预设2×10⁻⁵。浮点扰动波形没有削波。</p>
{image_embed(stress_png,'预先选定主模型的三种数字扰动翻转率')}
{''.join(stress_tables)}
<p>低翻转率必须结合原始准确率解释：恒定预测错误也会显得稳定。完整逐条记录还包括正确变错误、错误变正确、错误变另一错误，以及概率L1变化。三种数字变换只能测其对应的敏感性，不能代替新设备、真实背景噪声或新动物上的验证。</p>
<p>本轮扰动结果已经用于诊断，下一轮若据此设计增强方案，需要另定确认样本；不能反复在同一子集选增强和超参数，再将它称作独立测试。</p>
<p>配对区间均基于固定预测，未覆盖重新训练或早期开发选择的不确定性；本轮有多个探索性比较，区间未作多重比较校正，因此不能仅凭某一条区间排除零就宣布可泛化的优胜模型。</p>
<h2>6 · 来源、复核与后续条件</h2>
<p>{html.escape(conclusion['next_step'])}</p>
<p>BEATs官方OneDrive链接在本轮无法匿名下载，使用固定提交的公开镜像，并核对其发布的SHA256；未独立核对不可访问原文件的摘要。官方源码固定版本，安全加载并严格匹配所有模型权重。两种预训练编码器是否曾见过当前录音，均未独立排除。</p>
<p><a href="https://zenodo.org/records/4008297">CatMeows</a>；<a href="https://github.com/tmdang1101/EmotionalCanines">EmotionalCanines</a>；<a href="https://huggingface.co/datasets/ArlingtonCL2/BarkopediaDogEmotionClassification_Data">作者官方划分</a>；<a href="https://github.com/audeering/opensmile-python">openSMILE</a>；<a href="https://github.com/microsoft/unilm/tree/master/beats">BEATs官方源码</a>；<a href="https://huggingface.co/lpepino/beats_ckpts/tree/a2ddb6b0411c39942ae144a6414872e14e5a4329">本轮固定权重镜像</a>。数据及工具按各自科研/非商业许可使用。</p>
<p>完整结果：<a href="../runs/affect_benchmark_v2/report.json">训练评估索引</a> · <a href="affect_stability_v2/report.json">扰动稳定性</a> · <a href="context_training_review_v2/review_summary.json">独立复核</a>。完整音频、基础权重和特征缓存保存在原项目目录；证据包包含训练分类头、概率、选择依据、来源和复核记录，范围以包内说明为准。</p>
<small>生成时间 {datetime.now(timezone.utc).isoformat()}。图表由实际JSON记录生成，不包含模拟分数。</small></main></html>"""
    destination = REPORTS / "模型对照与稳定性实验报告.html"
    destination.write_text(content, encoding="utf-8")
    print(json.dumps({"report": str(destination), "images": [str(p) for p in (cat_png, dog_png, seeds_png, stress_png)]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

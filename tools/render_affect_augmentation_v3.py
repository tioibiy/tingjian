"""Render the reviewed augmentation and boundary comparison with all controls."""
from __future__ import annotations
import base64
import csv
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT/"reports"
DIRECTORY=REPORTS/"affect_augmentation_v3"
TASKS={"cat_context":"猫 · 采集情境","dog_husky_arousal":"哈士奇 · 唤醒度","dog_husky_valence":"哈士奇 · 效价","dog_shiba_arousal":"柴犬 · 唤醒度","dog_shiba_valence":"柴犬 · 效价"}
FEATURES={"egemaps88":"eGeMAPS","panns_mean":"PANNs","beats_mean":"BEATs"}
REGIMES={"clean":"原始输入","gain":"增益增强","noise":"噪声增强","silence":"静音增强","combined":"三种增强集合",
    "center_uniform":"短片段居中补零","right_coverage":"覆盖率加权","center_coverage":"居中＋覆盖率加权"}
CONDITIONS={"gain_low":"增益×0.35","gain_high":"增益×1.6","noise20":"20dB白噪声","noise30":"30dB白噪声","silence":"前150/后300ms静音","composite":"低增益＋噪声＋静音"}


def read(path):return json.loads(Path(path).read_text(encoding="utf8"))
def percent(value):return f"{value*100:.1f}%"
def points(value):return f"{value*100:+.1f}"
def label(model):
    if model=="clean_selected":return "仅原始输入选模"
    if model=="selected_primary":return "本轮21组选模"
    family,regime=model.split("__")
    return FEATURES[family]+" · "+REGIMES[regime]
def table(headers,rows):return "<div class='scroll'><table><thead><tr>"+"".join("<th>"+html.escape(str(x))+"</th>" for x in headers)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+html.escape(str(x))+"</td>" for x in row)+"</tr>" for row in rows)+"</tbody></table></div>"
def image(path,alt):return f"<img alt='{html.escape(alt,quote=True)}' src='data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}'>"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    matplotlib.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":10})
    summary=read(DIRECTORY/"summary.json")
    conclusion=read(DIRECTORY/"conclusion.json")
    if summary["status"]!="complete" or conclusion["status"]!="reviewed":raise ValueError("Require completed analysis and reviewed interpretation")
    reports={name:read(ROOT/entry["path"]) for name,entry in summary["task_reports"].items()}
    figures=DIRECTORY/"figures";figures.mkdir(parents=True,exist_ok=True)
    outputs=[]
    fig,ax=plt.subplots(figsize=(11,5.5),layout="constrained")
    for i,(task,r) in enumerate(reports.items()):
        effect=r["controlled_comparisons"][-1]["conditions"]["clean"]["classification"]["macro_f1"]
        lo,hi=np.array(effect["ci95"])*100
        ax.plot([lo,hi],[i,i],color="#287b83",linewidth=2.1)
        ax.scatter(effect["delta"]*100,i,color="#1b485a",s=48,zorder=3)
        ax.text(hi+.3,i,f"{effect['delta']*100:+.1f} [{lo:+.1f}, {hi:+.1f}]",va="center",fontsize=9)
    ax.axvline(0,color="#667680",linestyle="--",linewidth=1)
    ax.set_yticks(range(len(reports)),[TASKS[x] for x in reports]);ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 差值（百分点）：本轮21组选模 − 仅原始输入选模")
    ax.set_title("原始录音上的差值与配对95%区间\n两条管线均只用clean验证数据选模；区间未包含重训/选模不确定性")
    ax.margins(x=.25);ax.grid(axis="x",alpha=.2)
    path=figures/"primary_comparison.png";fig.savefig(path,dpi=170);plt.close(fig);outputs.append(path)

    def heatmap(values,columns,title,filename,*,lower_better=False):
        vmax=max(1.,float(np.max(np.abs(values))))
        fig,ax=plt.subplots(figsize=(max(11,len(columns)*1.1),5.4),layout="constrained")
        im=ax.imshow(values,cmap="RdBu_r" if lower_better else "RdBu",vmin=-vmax,vmax=vmax,aspect="auto")
        ax.set_xticks(range(len(columns)),columns,rotation=25,ha="right")
        ax.set_yticks(range(len(reports)),[TASKS[x] for x in reports])
        for row in range(len(reports)):
            for col in range(len(columns)):
                ax.text(col,row,f"{values[row,col]:+.1f}",ha="center",va="center",color="white" if abs(values[row,col])>.65*vmax else "#1b2531")
        ax.set_title(title,pad=14)
        fig.colorbar(im,ax=ax,label="百分点（蓝色表示该指标方向更好）",shrink=.8)
        path=figures/filename;fig.savefig(path,dpi=170);plt.close(fig);outputs.append(path)
        return path

    flip=np.array([[r["stability"][c]["selected_primary"]["prediction_flip_rate"]-r["stability"][c]["clean_selected"]["prediction_flip_rate"] for c in CONDITIONS] for r in reports.values()])*100
    heatmap(flip,list(CONDITIONS.values()),"六种扰动的翻转率差值：本轮21组选模 − 仅原始输入选模\n负值＝类别更稳定；必须同时检查正确率和F1","stability_change.png",lower_better=True)
    aug=[f+"__"+regime for f in FEATURES for regime in ("gain","noise","silence","combined")]
    vals=np.array([[r["metrics"]["clean"][m]["macro_f1"]-r["metrics"]["clean"][m.split("__")[0]+"__clean"]["macro_f1"] for m in aug] for r in reports.values()])*100
    heatmap(vals,[FEATURES[m.split("__")[0]]+"\n"+REGIMES[m.split("__")[1]] for m in aug],"12组增强对照：原始评估录音的Macro-F1差值\n每组都减去相同表征的原始输入LR基线，未按测试排名筛选","augmentation_effects.png")
    boundary=[f+"__"+regime for f in ("panns_mean","beats_mean") for regime in ("center_uniform","right_coverage","center_coverage")]
    vals=np.array([[r["metrics"]["clean"][m]["macro_f1"]-r["metrics"]["clean"][m.split("__")[0]+"__clean"]["macro_f1"] for m in boundary] for r in reports.values()])*100
    heatmap(vals,[FEATURES[m.split("__")[0]]+"\n"+REGIMES[m.split("__")[1]] for m in boundary],"6组边界对照：原始评估录音的Macro-F1差值\n猫录音无需短片段补零；犬test仅11条<320ms、2条<175ms","boundary_effects.png")

    csv_rows=[]
    for task,r in reports.items():
        for condition,models in r["metrics"].items():
            for model,metrics in models.items():
                row={"task":task,"model_id":model,"condition":condition,"weighting":r["weighting"],"original_recordings":r["original_recordings"]}
                row.update({k:metrics[k] for k in ("accuracy","macro_f1","balanced_accuracy","log_loss","ece")})
                row.update({k:(r["stability"][condition][model][k] if condition!="clean" else "") for k in ("prediction_flip_rate","mean_total_variation","correct_to_wrong_rate","wrong_to_correct_rate")})
                csv_rows.append(row)
    with (DIRECTORY/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    rows=[]
    for task,r in reports.items():
        a,b=(r["metrics"]["clean"][m] for m in ("clean_selected","selected_primary"))
        effect=r["controlled_comparisons"][-1]["conditions"]["clean"]["classification"]["macro_f1"]
        rows.append([TASKS[task],r["original_recordings"],"主人等权" if r["dataset"]=="cat" else "片段等权",percent(a["accuracy"]),percent(b["accuracy"]),f"{a['macro_f1']:.3f} → {b['macro_f1']:.3f}",f"{points(effect['delta'])} [{points(effect['ci95'][0])}, {points(effect['ci95'][1])}]"])
    content=["<div class='eyebrow'>ANIMAL VOICE LAB · 第三轮输入对照</div><h1>输入增强与短音频边界实验</h1>",
        "<p>21组冻结表征＋线性分类器，5项任务，189个最终模型。增益、白噪声、首尾静音增强只进入训练；选参、校准和管线选择只使用clean验证数据。没有微调编码器，也没有使用GPU。</p>",
        "<div class='lead'><strong>"+html.escape(conclusion["headline"])+"</strong><p>"+html.escape(conclusion["explanation"])+"</p></div>",
        "<div class='limit'>这批CatMeows/EmotionalCanines评估录音此前已被查看，本轮是开发对照。635条原始音频对应831条任务观测；犬的两个情绪维度共用录音，不能把它们当作独立样本。新扰动不等于新录音。</div>",
        "<h2>1 · 原始录音的正确率与F1</h2><p>“仅原始输入选模”从三个本轮clean LR中选择；“本轮21组选模”从全部固定方案中选择。两者都使用相同验证规则，表格不按测试得分另挑赢家。猫的主指标按11个主人关联组等权，犬按各品种98条测试录音等权。</p>",
        table(["任务","原录音数","主权重","仅原始输入正确率","本轮选模正确率","Macro-F1","F1差值与95%区间／百分点"],rows),
        image(outputs[0],"两条验证选模管线的F1差值和配对区间"),
        "<h2>2 · 增强和边界处理分别带来了什么</h2><p>训练增益范围−9到+6dB，白噪声SNR 20到35dB，前后静音各50到250ms。单项训练保留clean与一种增强副本；三种增强集合保留clean和三个独立副本。每条原录音的总训练权重始终为1，不通过复制数量放大正则化预算。</p>",
        image(outputs[2],"全部12个训练增强对照的clean F1差值"),
        "<p>边界实验全用clean训练：比较原右补零、同长度居中补零，以及均匀或覆盖率加权聚合。PANNs的覆盖率只使用名义时间格，不能解释为准确的CNN感受野修复。新增静音属于有效输入；内部补零才属于缺失支持。</p>",
        image(outputs[3],"全部6个边界处理对照的clean F1差值"),
        "<h2>3 · 同一录音受扰动后是否稳定</h2><p>六种扰动覆盖全部439条猫录音和196条犬测试录音。以下差值比较两条预先按clean验证选择的管线。类别不变可能只是持续预测错误，因此同时报告正确率、F1、翻转率以及正确→错误的转移。</p>",
        image(outputs[1],"六种统一扰动的预测翻转率变化")]
    for finding in conclusion["findings"]:
        if finding["topic"] in ("stability_tradeoff","clean_selection_vs_stress"):
            content.append("<p>"+html.escape(finding["text"])+"</p>")
    for task,r in reports.items():
        rows=[]
        for condition in CONDITIONS:
            a,b=(r["stability"][condition][m] for m in ("clean_selected","selected_primary"))
            rows.append([CONDITIONS[condition],percent(a["prediction_flip_rate"])+" → "+percent(b["prediction_flip_rate"]),percent(a["transformed_accuracy"])+" → "+percent(b["transformed_accuracy"]),f"{a['transformed_macro_f1']:.3f} → {b['transformed_macro_f1']:.3f}",percent(a["correct_to_wrong_rate"])+" → "+percent(b["correct_to_wrong_rate"]),f"{a['mean_total_variation']:.3f} → {b['mean_total_variation']:.3f}"])
        content.append("<details><summary>"+TASKS[task]+"：六种扰动完整指标（仅原始输入选模 → 本轮选模）</summary>"+table(["扰动","翻转率","扰动后正确率","扰动后F1","正确→错误","概率总变差"],rows)+"</details>")
    durations=read(REPORTS/"affect_v3_original_duration_strata.json")
    rows=[["猫（全部外折）",439,*durations["cat"]["all"]["bins"]],["犬（官方test）",196,*durations["dog"]["test"]["bins"]]]
    content.extend(["<h2>4 · 短录音的证据范围</h2>",table(["集合","数量","<175ms","175–320ms","320–640ms","≥640ms"],rows),
        "<p>分层按增强前的原始时长固定。犬test只有11条会触发PANNs居中补零，只有2条会触发BEATs居中补零；训练端的短录音变化还会改变整个分类器及验证选参，因此影响不只发生在这几条test上。当前规模不足以可靠判断极短录音的泛化提升。猫的居中处理应与原处理完全相同，作为阴性对照。所有组的四个时长层、每层类别数和空层均保存在机器可读报告中。</p>",
        "<h2>5 · 新数据寻找与实际核验</h2><p>本次核查12项候选，尚未取得同时满足原任务标签兼容、音频可得、身份可审计的外部确认集。这不是断言此类数据不存在。</p>",
        "<p>已实际取得并核验 <a href='https://zenodo.org/records/18972388'>Dog Play Pant</a>：17犬、30会话、约124.70分钟录音，2055条犬声音标注，其中223条与Human标注相交。它有犬编号和会话编号，但没有主人编号，没有原任务的三等级情绪标签，也不含哈士奇或柴犬。本轮没有把玩耍情境映射为积极情绪，也没有在它上面凑出外部正确率。</p>",
        "<p><a href='https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset'>DogSpeak</a>包含犬编号及目标犬种，但没有所需情绪标签；<a href='https://github.com/aster-droide/feline-age-prediction'>猫年龄数据</a>已实际下载小样，仍缺经核实的原三情境逐条标签。新犬源的Zenodo API与作者README许可表述不一致，已保留两者，当前仅按非商业课程研究范围使用。</p>",
        "<p><a href='affect_external_v3/candidate_summary_zh.txt'>中文调查摘要</a> · <a href='affect_external_v3/candidate_survey.json'>12项候选与证据</a> · <a href='affect_external_v3/dog_play_pant_audit.json'>新犬源完整审计</a></p>",
        "<h2>6 · 全部模型与复现记录</h2><p>下表保留协议顺序，不按test分数排序。95%区间使用2000次配对重采样；猫抽主人关联组，犬抽原录音。对照属于探索性分析，没有多重比较校正，也没有包含训练与选模的不确定性。</p>"])
    for task,r in reports.items():
        rows=[]
        for model,m in r["metrics"]["clean"].items():
            rows.append([label(model),percent(m["accuracy"]),f"{m['macro_f1']:.3f}",f"{m['log_loss']:.3f}",f"{m['ece']:.3f}",percent(r["stability"]["noise20"][model]["prediction_flip_rate"]),percent(r["stability"]["silence"][model]["prediction_flip_rate"])])
        choices="；".join("折"+fold+"："+label(choice["model_id"]) for fold,choice in r["selected_primary_by_fold"].items())
        content.append("<details><summary>"+TASKS[task]+"：21组与两条派生管线</summary><p>验证选择："+html.escape(choices)+"</p>"+table(["方案","clean正确率","clean F1","Log loss","ECE","20dB噪声翻转率","静音翻转率"],rows)+"</details>")
    replay=summary["clean_prediction_replay"]
    content.extend([f"<p>重复计算核验：635条原始音频、189个最终模型、17451条source-model预测；最大概率绝对差 {replay['max_probability_abs_error']:.3g}，类别差异 {replay['argmax_differences']} 条。主训练缓存4305条扰动全部独立重建，36份主缓存和108份扰动缓存均保留来源与校验记录。</p>",
        "<p><a href='affect_augmentation_v3/metrics.csv'>全部805行指标CSV</a> · <a href='affect_augmentation_v3/summary.json'>汇总JSON</a> · <a href='context_training_review_v3/review_summary.json'>独立复核</a></p>",
        "<div class='lead'><strong>后续依据</strong><p>"+html.escape(conclusion["next_step"])+"</p></div>"])
    style="*{box-sizing:border-box}body{margin:0;background:#edf3f4;color:#173442;font-family:'Microsoft YaHei',sans-serif;line-height:1.8}main{max-width:1320px;margin:28px auto;padding:40px;background:#fff;border-radius:16px}h1{font-size:32px;line-height:1.35}h2{margin-top:38px;font-size:23px}.eyebrow{color:#287b83;font-weight:700;letter-spacing:1px}.lead,.limit{padding:18px 24px;margin:20px 0;border-left:4px solid #287b83;background:#eaf5f2}.limit{border-color:#bd7a32;background:#fff4e3}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}th,td{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #dbe5e8}th{background:#edf3f4;white-space:nowrap}img{display:block;width:100%;height:auto;margin:16px 0}details{border:1px solid #dbe5e8;border-radius:8px;padding:14px;margin:12px 0}summary{font-weight:700;cursor:pointer}a{color:#176c77}@media(max-width:700px){main{margin:0;padding:20px;border-radius:0}h1{font-size:26px}}"
    path=REPORTS/"输入增强与短音频边界实验报告.html"
    path.write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>输入增强与短音频边界实验</title><style>"+style+"</style><main>"+"\n".join(content)+"</main></html>",encoding="utf8")
    print(json.dumps({"report":str(path),"csv_rows":len(csv_rows),"figures":[p.relative_to(ROOT).as_posix() for p in outputs]},ensure_ascii=False))


if __name__=="__main__":main()

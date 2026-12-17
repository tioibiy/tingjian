"""Render the offline comparison and the model-specific workbench descriptor."""
from pathlib import Path
import base64
import io
import json

import numpy as np
import soundfile as sf

from soundscape_species import DATA, DEFAULT_RUN as RUN, ROOT, read, lines, require, file_sha256, write_json

OUT = ROOT / "reports/soundscape_v1"


def pct(x):
    return f"{x:.1%}"


def table(header, body):
    fields = "".join(f"<th>{k}</th>" for k in header)
    values = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in body)
    return f'<div class="scroll"><table><thead><tr>{fields}</tr></thead><tbody>{values}</tbody></table></div>'


def examples():
    items = lines(RUN / "soundscape_predictions.jsonl")
    rows = {r["id"]:r for r in lines(DATA / "soundscape_test.jsonl")}
    clips = []
    for title, before, after in [("纠正的样本", False, True), ("新增的错误", True, False)]:
        chosen = next(p for p in items if (p["release"]["label"] == p["species"]) == before and
                      (p["selected"]["label"] == p["species"]) == after)
        r = rows[chosen["id"]]
        require(file_sha256(r["audio_path"]) == r["sha256"], "Audio example changed")
        x, rate = sf.read(r["audio_path"])
        gain = .7 / max(np.max(np.abs(x)), 1e-12)
        buf = io.BytesIO()
        sf.write(buf, x * gain, rate, format="FLAC", subtype="PCM_16")
        src = base64.b64encode(buf.getvalue()).decode()
        decision = "采纳" if chosen["selected"]["accepted"] else "暂缓判断"
        clips.append(f'''<div class="clip"><b>{title}</b><p>标注为 <i>{chosen["species"]}</i><br>
原版首选 {chosen["release"]["label"]}<br>声景版首选 {chosen["selected"]["label"]}<br>声景版最终结果为{decision}</p>
<audio controls preload="none" src="data:audio/flac;base64,{src}"></audio>
<small>{chosen["id"]} · {chosen["project"]} · 增益 {20*np.log10(gain):+.1f} dB</small></div>''')
    return "".join(clips)


def main():
    selection = read(RUN / "selection.json")
    confirm = read(RUN / "confirmation.json")
    external = read(RUN / "external_regression.json")
    require(confirm["selection_sha256"] == file_sha256(RUN / "selection.json"), "Selection record changed")
    require(selection["model_sha256"] == external["model_sha256"] == file_sha256(RUN / "model.joblib"), "Model changed")
    require(selection["selected"]["config"] == dict(source="combined", dims=2048, C=10, native_weight=2), "Update interpretation for new config")
    sc, xc = confirm["soundscape"], confirm["historical_xc"]
    cases = [("预留声景",sc,"sc"), ("原XC测试",xc,"xc"), ("历次外测切片",external,"all")]
    by_source = [("TR011",sc,"TR011"), ("TR016",sc,"TR016"), ("声景验证",selection["validation"],"sc"),
                 ("XC验证",selection["validation"],"xc")]
    bars, decisions, f1 = [], [], []
    for name, result, part in cases + by_source:
        a, b = result["release"][part], result["selected"][part]
        assert a["n"] == b["n"]
        f1.append([name, a["n"], a["species_present"], f'{a["macro_f1"]:.3f}', f'{b["macro_f1"]:.3f}',
                   f'{a["correct"]} → {b["correct"]}', f'{pct(a["accuracy"])} → {pct(b["accuracy"])}'])
        if len(bars) == 3:
            continue
        bars.append(f'''<div class="case"><b>{name}</b><span>{a["n"]:,} 段</span>
<div class="track"><div style="width:{a['accuracy']*100}%"></div></div><span>{pct(a["accuracy"])}</span>
<div class="track fresh"><div style="width:{b['accuracy']*100}%"></div></div><strong>{pct(b["accuracy"])}</strong></div>''')
        for model, m in [("原版",a),("声景版",b)]:
            decisions.append([name, model, f'{m["accepted"]}/{m["n"]}', pct(m["accepted"]/m["n"]),
                              f'{m["accepted_correct"]}/{m["accepted"]}', pct(m["accepted_correct"]/m["accepted"])])
    comparison = []
    for title, key in [("原版模型", {"source":"release"}), ("仅用BirdNET原始分数", {"source":"native"}),
                       ("XC训练", {"source":"xc","dims":2048,"C":10,"native_weight":0}),
                       ("加入声景训练", {"source":"combined","dims":2048,"C":10,"native_weight":0}),
                       ("XC训练并融合原始分数", {"source":"xc","dims":2048,"C":10,"native_weight":2}),
                       ("加入声景并融合原始分数", selection["selected"]["config"])]:
        candidate = next(c for c in selection["candidates"] if c["config"] == key)
        comparison.append([title] + [f'{candidate[d]["correct"]}/{candidate[d]["n"]}' for d in ("xc","sc")]
                          + [f'{candidate[d]["macro_f1"]:.3f}' for d in ("xc","sc")])
    note = "声景试用版 · 预留声景138段中，第一候选命中91段。超过采纳阈值的34段中有33段正确。鸣叫类型沿用原模型。"
    descriptor = {"stage":"soundscape_preview", "model_path":(RUN / "model.joblib").relative_to(ROOT).as_posix(),
                  "model_sha256":selection["model_sha256"], "species_head":selection["selected"]["config"],
                  "type_head":"unchanged XC MLP", "note":note, "species_count":34, "type_count":7,
                  "confirmation":sc["selected"]["sc"], "release_unchanged":True}
    write_json(OUT / "candidate.json", descriptor)
    page = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>野外声景中的鸟种识别</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f2;color:#19372e;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}
main{{width:min(1050px,95%);margin:24px auto 60px}}header,section{{padding:clamp(18px,3.4vw,38px);background:white;border:1px solid #dbe6df;border-radius:16px;margin:16px auto}}
header{{color:#fbfaf5;background:#113e33;border:0}}header p{{max-width:46em;color:#e2f3e7}}header small{{color:#b9ddc8}}h1{{font-size:clamp(25px,4vw,39px);line-height:1.2;margin:16px 0}}
h2{{font-size:22px;line-height:1.4;margin:0 0 12px}}p{{margin:12px 0}}.grid{{display:grid;gap:18px;grid-template-columns:repeat(auto-fit,minmax(min(100%,245px),1fr))}}
.case{{display:grid;grid-template-columns:1fr 62px;align-items:center;gap:6px 12px;font-variant-numeric:tabular-nums}}
.case span,.case strong{{text-align:right;font-size:14px}}.track{{height:12px;background:#eef1ec;border-radius:4px;overflow:hidden}}.track div{{height:100%;background:#81949d}}
.fresh div{{background:#0e775b}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}}
td,th{{padding:9px 11px;text-align:right;white-space:nowrap;border-bottom:1px solid #e3eae4}}th{{font-size:14px;background:#eef4ef}}td:first-child,th:first-child{{text-align:left}}
.clip{{background:#edf5ef;border-radius:12px;padding:18px;min-width:0}}audio{{width:100%;display:block;margin:10px 0}}
small,footer{{color:#4d695d;font-size:14px}}a,strong{{color:#076748}}summary{{cursor:pointer;font-weight:600}}details{{margin-top:20px}}section p:last-child{{margin-bottom:0}}.legend{{font-size:14px;color:#596d78;margin:0 0 14px}}
@media print{{body{{background:white}}section,header{{break-inside:avoid}}header,header p,header small{{color:#19372e;background:white}}audio{{display:none}}}}
</style></head><body><main>
<header><small>数据结构大作业　/　鸟鸣识别　/　2026年12月12日</small><h1>野外声景中的鸟种识别</h1>
<p>在两个预留项目的138段录音中，声景版把52个原先排错的鸟种放到了第一位，同时新增12个错误，净增40次命中。两个项目的首选正确率均有提升。</p></header>
<section><h2>第一候选命中率</h2><p class="legend">上行灰色为原版，下行绿色为声景版。统计包含暂缓判断的录音。</p><div class="grid">{''.join(bars)}</div>
<p>预留声景来自137段原录音，覆盖23个鸟种。TR011占110段，贡献36次净增命中。TR016有28段，净增4次。两个来源的难度有差异，结果适用于这批已给定边界的单鸟片段。</p>
{table(["样本","片段","鸟种","原版F1","声景版F1","命中数","命中率"], f1)}
<small>F1按每批实际出现的鸟种取宏平均。验证集用于选模，原XC测试和历次外测用于回归检查。历史外测包含训练范围之外的鸟种。</small></section>
<section><h2>模型何时给出明确判断</h2>
<p>声景版对每段录音排序后，再按验证集选出的阈值决定是否采纳。预留声景中，它采纳了34次，其中33次正确。其余104段在工作台显示第一候选，供人工核查。</p>
{table(["样本","模型","采纳数","覆盖率","采纳且正确","采纳后正确率"], decisions)}
<p>历史外测切片来自143段原录音。声景版给出的348次明确判断中有117次错误。麦克风环境和目标鸟种会影响结果，页面分数仅供排序。下一轮应优先分析高分误判与同窗多鸟的关系。</p></section>
<section><h2>听一听判断发生变化的片段</h2><div class="grid">{examples()}</div>
<p><small>按清单顺序各取首条。试听版统一把峰值调整到0.7，评估使用原始裁片。录音来自<a href="https://zenodo.org/records/21821133">CEB v1.1</a>，署名CEB数据集作者，遵循<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。</small></p></section>
<section><h2>数据扩充贡献了多少</h2>
<p>在相同分类器和融合权重下，增加2,382段声景训练样本后，声景验证集从146段命中增加到157段。原版到声景版的总变化还包含分类器调整和BirdNET原始分数的贡献。</p>
{table(["训练方案","XC命中","声景命中","XC宏F1","声景宏F1"], comparison)}
<details open><summary>训练与评估方法</summary>
<p>从1,356段原录音选出2,820个窗口，剔除1个边界越界的窗口。原XC训练和验证角色固定。声景按项目划分，音频和来源分组使用并查集合并，身份审计覆盖5,197条记录。匿名声景的录音者身份及BirdNET预训练数据重合情况仍属未知。</p>
<p>先用原流程拟合线性分类器，再就鸟种任务比较42个方案。两个验证集的宏F1等权，要求XC宏F1相对原版回落至多0.02。选中方案采用2,048维特征，向量经L2归一化后送入逻辑回归，C取10。将其输出与BirdNET中34个对应鸟种的原始分数按1比2相加，再作softmax。两个验证集均要求至少采纳20条且正确率达到85%，由此得到分数阈值{selection["validation"]["selected"]["sc"]["threshold"]:.8f}。</p>
<p>鸣叫类型沿用原有分类器，XC历史测试中两版均答对456段。鸟种与类型同时正确的次数从341增至366。历史外测中，处于两项任务支持范围的1,837段里，同时正确的次数从630增至724。新的声景确认集只评鸟种。</p></details>
</section><footer>BirdNET V2.4 · <a href="https://zenodo.org/records/15050749">模型与许可</a>　｜　CEB v1.1 · 已知事件边界下的分类实验</footer>
</main></body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()

"""Build a human-readable delivery report from frozen experiment artifacts."""
from __future__ import annotations
import html
import json
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def table(headers, rows):
    return "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" + "\n".join(
        "| " + " | ".join(str(v) for v in row) + " |" for row in rows) + "\n"


def main():
    selection = read(ROOT / "reports/selection.json")
    run = Path(selection["selected_run"])
    report = read(run / "report.json")
    assert report["test"]["status"] == "final_evaluation_complete"
    assert hashlib.sha256((run / "model.joblib").read_bytes()).hexdigest() == selection["selected_model_sha256"]
    bootstrap = read(ROOT / "reports/independent_review/final_test_bootstrap.json")
    external = read(ROOT / "runs/ceb_external_v1/report.json")
    external_bootstrap = read(ROOT / "reports/independent_review/final_external_bootstrap.json")
    legacy = read(ROOT / "reports/legacy_snapshot/verification.json")
    test = report["test"]
    model_rel = (run / "model.joblib").relative_to(ROOT).as_posix()
    supported = selection["candidates"][0]["supported_labels"]
    candidate_rows = [[c["feature"], pct(c["validation_species_accuracy"]), pct(c["validation_type_accuracy"]),
                       pct(c["validation_joint_accuracy"]), f'{c["validation_selection_score"]:.4f}'] for c in selection["candidates"]]
    internal_rows = []
    for task, label in (("species", "鸟种"), ("type", "鸣叫类型")):
        ci = bootstrap["metrics"][task]["ci95_percentile"]["accuracy"]
        internal_rows.append([label, test[task]["count"], pct(test[task]["accuracy"]),
                              f"{pct(ci[0])}–{pct(ci[1])}", f'{test[task]["macro_f1_present_truth_classes"]:.4f}'])
    ci = bootstrap["metrics"]["joint_species_type"]["ci95_percentile"]["accuracy"]
    internal_rows.append(["鸟种和类型同时正确", test["type"]["count"], pct(test["joint_species_and_type_accuracy"]),
                          f"{pct(ci[0])}–{pct(ci[1])}", "—"])
    rejection_rows = []
    for task, label in (("species", "鸟种"), ("type", "类型")):
        item = test[task]["rejection"]
        rejection_rows.append([label, item["accepted_count"], pct(item["coverage"]), pct(item["accepted_accuracy"])])
    external_rows = []
    for key, label in (("all_canonical_events", "所有合格抽样事件（含范围外真值）"),
                       ("trained_species_and_type_scope", "鸟种与类型均在训练范围内")):
        item = external[key]
        joint_ci = external_bootstrap[key]["metrics"]["joint_species_type"]["ci95_percentile"]["accuracy"]
        external_rows.append([label, item["species"]["count"], pct(item["species"]["accuracy"]),
                              pct(item["type"]["accuracy"]), pct(item["joint_species_and_type_accuracy"]),
                              f"{pct(joint_ci[0])}–{pct(joint_ci[1])}"])
    type_names = {"song": "歌声", "call": "一般鸣叫", "alarm call": "警戒鸣叫", "contact call": "联系鸣叫",
                  "flight call": "飞行鸣叫", "drumming": "啄击鼓声", "excitement call": "兴奋相关鸣叫",
                  "interaction call": "互动鸣叫（未支持）"}
    labels, matrix = test["type"]["confusion_labels"], test["type"]["confusion_matrix"]
    type_rows = []
    for i, label in enumerate(labels):
        count = sum(matrix[i])
        if count:
            type_rows.append([type_names.get(label, label), count, matrix[i][i], pct(matrix[i][i] / count)])
    note = (f"研究试运行：分组测试鸟种 {pct(test['species']['accuracy'])}、类型 {pct(test['type']['accuracy'])}；"
            f"声景真值切片在训练类别范围内，两者同时正确 {pct(external['trained_species_and_type_scope']['joint_species_and_type_accuracy'])}。"
            "警报等少样本类别仍弱。优先使用清晰单鸟短片段；不支持 fight，也不翻译具体想法。")
    release = {"schema": "birdcall-local-release-v1", "stage": "research", "model_path": model_rel,
               "model_sha256": selection["selected_model_sha256"], "feature": selection["selected_feature"],
               "note": note, "species_count": len(supported["species"]), "type_count": len(supported["type"]),
               "test": {"count": test["species"]["count"], "species_accuracy": test["species"]["accuracy"],
                        "type_accuracy": test["type"]["accuracy"], "joint_accuracy": test["joint_species_and_type_accuracy"]},
               "external_evaluated_events": external["evaluated_events"], "meaning_translation_validated": False}
    (ROOT / "reports/release.json").write_text(json.dumps(release, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sections = [
        ("鸟鸣识别方向 · 首轮可运行交付", f"2026-10-20。新项目位于 bird-call-lab；原多动物项目原位保留。\n\n{note}"),
        ("实现范围", f"支持 {len(supported['species'])} 个鸟种、{len(supported['type'])} 个全局鸣叫类别：" +
         "、".join(type_names[t] for t in supported["type"]) + "。每个鸟种并非都具备全部类别的训练数据。\n\n"
         "输入 WAV、FLAC、MP3、OGG，输出鸟种与类型候选、分数、未知提示及用途解释。推荐单鸟单类型、不超过 5 秒的清晰片段。"
         "模型支持多种音频格式，但不实现整段声景事件定位或重叠鸟鸣分离。\n\n"
         "fight（争斗）没有进入训练；flight call 是飞行鸣叫。interaction call 训练仅 6 段、3 个原录音、2 位录音者，未达到支持门槛。"),
        ("数据与划分", "完整 CEB v1.1 训练包已与官方 MD5 核对。筛得 2,992 个强时间标注片段、1,241 段原录音、460 位录音者，"
         "实际片段总长 4,212.69 秒。所有本地裁剪文件与解码 PCM 的 SHA256 均通过独立复核。\n\n"
         "按录音者、原录音、文件与解码音频身份联合分组，形成 459 组；训练/验证/测试分别为 1,694/684/614 段。"
         "真实比例约 56.6%/22.9%/20.5%，没有为凑固定比例拆开来源组。未发现上述身份跨划分交叉；任意编辑后的近重复和未披露场次关系尚不能排除。\n\n"
         "最低训练支持为 10 段、5 个独立来源组。该门槛仅依据训练数据修订，让 18 段警报声、14 段兴奋相关鸣叫进入模型；三条正式路线使用完全一致的划分与门槛。"),
        ("仅以验证集选择模型", table(["特征", "鸟种正确率", "类型正确率", "两者同时正确", "选择分数：平均 Macro-F1"], candidate_rows) +
         f"\n最终选择 {selection['selected_feature']}；分类头设置为 {json.dumps(selection['selected_config'], ensure_ascii=False)}。"
         "比较 linear/MLP、C=0.1/1/10，以及全局/预测鸟种条件类型头。部分 MLP 候选在 350 轮上限未收敛，日志保留。"
         "验证集反复用于候选与拒识阈值选择，因此验证成绩不作为最终泛化结果。"),
        ("封存测试集：一次最终评估", table(["任务", "片段数", "Top-1 正确率", "95% 分组自助区间", "Macro-F1"], internal_rows) +
         f"\n测试共有 {bootstrap['independent_test_groups']} 个来源组。独立程序复算逐样本预测，并按组抽样 1,000 次。"
         "区间保留组内相关性，但不能消除预训练暴露、近重复或未披露场次造成的偏差。所有范围外真值保留在总体指标中。"),
        ("拒识后的覆盖率与正确率", table(["任务", "接受片段数", "覆盖率", "被接受片段正确率"], rejection_rows) +
         "\n阈值只在验证集选择，目标 85% 不是保证。高接受正确率必须同时看覆盖率；分数不是校准概率。"
         "对未见鸟种、人声、噪声的拒识能力没有独立验证。"),
        ("各类声音的测试表现", table(["类型", "测试片段数", "判断正确数", "该类召回率"], type_rows) +
         "\n小样本类别的百分比不稳定；完整按鸟种与类型的结果、混淆矩阵和独立组数保存在最终训练报告中。"),
        ("是否只根据鸟种猜类型", table(["方法", "测试类型正确率"], [
            ["本模型", pct(test["type"]["accuracy"])],
            ["训练集全局多数类型", pct(test["global_majority_type_baseline"]["accuracy"])],
            ["按预测鸟种选训练集最常见类型", pct(test["type_prior_using_predicted_species"]["accuracy"])],
            ["已知真实鸟种时选最常见类型（诊断基线，不可用于普通推理）", pct(test["type_prior_using_ground_truth_species"]["accuracy"])]])),
        ("独立声景外测", table(["范围", "片段数", "鸟种正确率", "类型正确率", "两者同时正确", "联合95%组区间"], external_rows) +
         f"\n事先声明按行号 SHA256 选择最多 2,000 个事件，固定过滤后实际评估 {external['evaluated_events']} 个；"
         f"其中 {external['in_scope_event_count']} 个在鸟种与类型训练范围内，占 {pct(external['in_scope_event_fraction'])}。"
         f"来自 {external['evaluated_parent_count']} 段原录音、{external['evaluated_independent_group_count']} 个可识别来源组。"
         "保留有重叠声音的事件，外测结果未用于选模或修改阈值。\n\n"
         f"全量外测的鸟种/类型 Macro-F1 仅 {external['all_canonical_events']['species']['macro_f1_present_truth_classes']:.4f}/"
         f"{external['all_canonical_events']['type']['macro_f1_present_truth_classes']:.4f}；"
         f"训练范围内子集为 {external['trained_species_and_type_scope']['species']['macro_f1_present_truth_classes']:.4f}/"
         f"{external['trained_species_and_type_scope']['type']['macro_f1_present_truth_classes']:.4f}。"
         "类型的总体正确率主要受歌声占比高影响，不能证明各类型可靠。\n\n" +
         table(["范围", "本模型类型正确率", "始终猜训练集多数类型（歌声）"], [
             ["全量事件", pct(external['all_canonical_events']['type']['accuracy']), pct(external['all_canonical_events']['global_majority_type_baseline']['accuracy'])],
             ["训练范围内", pct(external['trained_species_and_type_scope']['type']['accuracy']), pct(external['trained_species_and_type_scope']['global_majority_type_baseline']['accuracy'])]]) + "\n"
         "这是已知真值起止时间的事件分类，不能称为整段野外声景检测准确率。外测录音者与精确地点未披露，"
         "只核对了原录音/文件/PCM 的精确身份；不能据此保证所有独立性。"),
        ("能否翻译具体想法", "目前这份数据只能训练标注类型和有限的可能用途，无法核实一句具体的内心独白。"
         "更接近科学意义的翻译是：限定一个鸟种与少数情境，用同步行为视频、个体信息及回放对照，验证某种信号传递什么信息、引发什么反应。"
         "日本山雀已有组合鸣叫与蛇相关警报的实验支持；这说明有限交流含义可研究，不代表任意鸟鸣都可逐句翻译。"
         "需要补充行为证据，增加 GPU 本身不能补齐语义标签。"),
        ("原项目、环境与交付边界", "原项目 30,023 个文件、约 8.85 GiB 保留。15,436 个文件以 SHA256 核验，14,587 个大文件或二进制以大小/修改时间核验；"
         "这是原位保留和校验清单，并非独立灾备副本。旧实验没有重新训练，新模型与记录独立存放。\n\n"
         "本次使用独立服务器目录与环境，RTX PRO 6000 的分配实例完成 BEATs 特征计算；BirdNET 使用本机 CPU 完成。"
         "本次 GPU 额度已释放，服务器文件保留。下载已通过直连完成，没有配置本机代理。"
         "48 项项目测试通过；外测逐事件预测独立复算、1,942 个外测片段文件与解码 PCM 哈希核验通过。"
         "预训练编码器是否见过部分 XC 录音未知，成绩不能解读为完全从零泛化。\n\n"
         f"最终模型 SHA256：{selection['selected_model_sha256']}。完整实验、划分、逐样本预测、来源、许可和复算结果随项目保留。"),
    ]
    markdown = "\n\n".join(("# " if i == 0 else "## ") + title + "\n\n" + body for i, (title, body) in enumerate(sections)) + "\n"
    sources = [("CEB v1.1 数据", "https://zenodo.org/records/21821133"), ("XC API 与 type 标注", "https://xeno-canto.org/explore/api"),
               ("BirdNET 迁移训练说明", "https://birdnet-team.github.io/BirdNET-Analyzer/dev/best-practices/training.html"),
               ("日本山雀组合鸣叫研究", "https://www.nature.com/articles/ncomms10986"),
               ("蛇相关警报实验", "https://pmc.ncbi.nlm.nih.gov/articles/PMC5816198/")]
    markdown += "\n## 来源\n\n" + "\n".join(f"- [{label}]({url})" for label, url in sources) + "\n"
    (ROOT / "reports/final_report.md").write_text(markdown, encoding="utf-8")
    def render_body(body):
        blocks, current = [], []
        for line in body.splitlines() + [""]:
            if line.startswith("| "):
                current.append(line)
            else:
                if current:
                    cells = [[c.strip() for c in row.strip("|").split("|")] for row in current]
                    blocks.append("<div class='table'><table><thead><tr>" + "".join("<th>" + html.escape(x) + "</th>" for x in cells[0]) +
                                  "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + html.escape(x) + "</td>" for x in row) + "</tr>" for row in cells[2:]) + "</tbody></table></div>")
                    current = []
                if line:
                    blocks.append("<p>" + html.escape(line) + "</p>")
        return "\n".join(blocks)
    page = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>鸟鸣识别实验报告</title><style>body{font:16px/1.8 system-ui,'Microsoft YaHei',sans-serif;color:#173d32;background:#f4f7f2;max-width:1100px;margin:auto;padding:40px 24px}h1{font-size:36px;line-height:1.3}h2{font-size:23px;margin:32px 0 12px}section{background:white;border:1px solid #dbe4da;border-radius:14px;padding:24px;margin:18px 0}p{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #dbe4da;padding:12px;text-align:left}th{background:#ecf2e8}.table{overflow:auto}a{color:#176b4a}@media print{body{background:white;padding:0}section{break-inside:avoid}}</style><main>"
    for i, (title, body) in enumerate(sections):
        tag = "h1" if i == 0 else "h2"
        page += f"<section><{tag}>{html.escape(title)}</{tag}>{render_body(body)}</section>"
    page += "<section><h2>来源</h2><ul>" + "".join(f"<li><a href='{url}'>{label}</a></li>" for label, url in sources) + "</ul></section></main></html>"
    (ROOT / "reports/final_report.html").write_text(page, encoding="utf-8")
    print(json.dumps(release, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Export matched, blinded audio pairs without reading evaluation scores.

Only distribute output/participant. The output/private folder identifies models.
The allocation seed is generated once, kept private, and persisted for replay.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import secrets
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animal_voice.common import file_hash, object_hash, write_json
from animal_voice.evaluation import LISTENING_COLUMNS, SCORE_FIELDS, load_run_items


COLUMNS = LISTENING_COLUMNS + ("pair_id", "slot", "pair_preference")
MATCH_FIELDS = ("label", "scenario", "prompt", "seed", "duration_seconds")
ADAPTER_FIELDS = {"adapter_path", "adapter_sha256", "adapter_strength"}


def match_runs(base_file, lora_file):
    sources, runs, indexed = {}, {}, {}
    for role, filename in (("base", base_file), ("lora", lora_file)):
        filename = Path(filename).resolve()
        run, items = load_run_items(filename)
        planned = run["plan"]["jobs"]
        if (run.get("status") != "complete" or run.get("requested_jobs") != len(planned)
                or len(items) != len(planned) or not items):
            raise ValueError("Both runs must be complete with every planned job; no silent partial selection")
        mapping = {}
        for item in items:
            job = item["job"]
            if any(field not in job for field in MATCH_FIELDS) or not str(job["prompt"]).strip():
                raise ValueError("Each job needs label, scenario, prompt, seed and duration")
            signature = tuple(job[field] for field in MATCH_FIELDS)
            if signature in mapping:
                raise ValueError("Duplicate matching signature within one run")
            if item["record"].get("seed") != job["seed"]:
                raise ValueError("Completed seed differs from its planned seed")
            if abs(item["record"].get("duration_seconds", -1) - job["duration_seconds"]) > .02:
                raise ValueError("Completed duration differs from its planned duration")
            mapping[signature] = item
        digest = file_hash(filename)
        sources[digest] = {"role": role, "run_path": str(filename), "status": run["status"], "generator": run["plan"]["config"]}
        runs[role] = {"record": run, "sha256": digest, "path": filename}
        indexed[role] = mapping
    if runs["base"]["sha256"] == runs["lora"]["sha256"]:
        raise ValueError("Base and LoRA must be different run records")
    if set(indexed["base"]) != set(indexed["lora"]):
        raise ValueError("Runs do not have identical label/scenario/prompt/seed/duration coverage")
    configs = {role: value["record"]["plan"]["config"] for role, value in runs.items()}
    if configs["base"].get("adapter_path") or runs["base"]["record"].get("model", {}).get("adapter"):
        raise ValueError("Base run must not include an adapter")
    adapter = runs["lora"]["record"].get("model", {}).get("adapter", {})
    if (not configs["lora"].get("adapter_path") or not adapter.get("sha256")
            or adapter["sha256"] != configs["lora"].get("adapter_sha256")
            or adapter.get("strength") != configs["lora"].get("adapter_strength", 1.0)):
        raise ValueError("LoRA run needs matching adapter configuration and recorded provenance")
    plain = {role: {key: value for key, value in config.items() if key not in ADAPTER_FIELDS} for role, config in configs.items()}
    if plain["base"] != plain["lora"]:
        raise ValueError("Generation settings must match except for adapter fields")
    for field in ("source_repo", "resolved_revision", "effective_config_sha256"):
        if runs["base"]["record"].get("model", {}).get(field) != runs["lora"]["record"].get("model", {}).get(field):
            raise ValueError(f"Underlying model provenance differs: {field}")
    return runs, indexed, sources


def select_pairs(signatures, count, seed):
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("pairs must be a positive integer")
    groups = defaultdict(list)
    for signature in sorted(signatures):
        groups[signature[:2]].append(signature)
    if count > len(signatures):
        raise ValueError("Requested pair count exceeds complete matched coverage")
    rng = random.Random(seed)
    groups = dict(sorted(groups.items()))
    for items in groups.values():
        rng.shuffle(items)
    strata = list(groups)
    rng.shuffle(strata)
    selected = []
    while len(selected) < count:
        for stratum in strata:
            if groups[stratum] and len(selected) < count:
                selected.append(groups[stratum].pop())
    return selected


def make_html(public):
    embedded = json.dumps(public, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return HTML.replace("__PUBLIC_DATA__", embedded)


def prepare(base_file, lora_file, output_dir, *, pairs=48, selection_seed=20261016, allocation_seed=None):
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Output directory already exists; preserve previous allocation and ratings")
    runs, indexed, sources = match_runs(base_file, lora_file)
    chosen = select_pairs(list(indexed["base"]), pairs, selection_seed)
    allocation_seed = secrets.randbits(128) if allocation_seed is None else allocation_seed
    rng = random.Random(allocation_seed)
    rng.shuffle(chosen)
    base_slots = ["A"] * (pairs // 2) + ["B"] * (pairs - pairs // 2)
    rng.shuffle(base_slots)
    # Verify every selected source before creating any output. Quality scores are never read.
    for signature in chosen:
        for role in ("base", "lora"):
            item = indexed[role][signature]
            if item["path"].suffix.lower() != ".wav" or file_hash(item["path"]) != item["record"]["sha256"].lower():
                raise ValueError("Selected WAV hash does not match run record")
    participant, private = output / "participant", output / "private"
    (participant / "audio").mkdir(parents=True)
    private.mkdir()
    rows, trials, public_pairs, private_pairs = [], [], [], []
    for number, (signature, base_slot) in enumerate(zip(chosen, base_slots), 1):
        pair_id = f"pair_{number:04d}"
        prompt = signature[2]
        public_pair = {"pair_id": pair_id, "prompt": prompt, "clips": []}
        private_pair = {"pair_id": pair_id, "matching_job": dict(zip(MATCH_FIELDS, signature)), "base_slot": base_slot}
        for slot in ("A", "B"):
            role = "base" if slot == base_slot else "lora"
            item = indexed[role][signature]
            trial_id = f"{pair_id}_{slot}"
            relative = f"audio/{trial_id}.wav"
            copied = participant / relative
            shutil.copyfile(item["path"], copied)
            if file_hash(copied) != item["record"]["sha256"].lower():
                raise RuntimeError("Copied audio hash mismatch")
            row = {field: "" for field in COLUMNS}
            row.update(trial_id=trial_id, audio_file=relative, prompt=prompt, pair_id=pair_id, slot=slot)
            rows.append(row)
            public_pair["clips"].append({"trial_id": trial_id, "audio_file": relative, "slot": slot})
            trials.append({"trial_id": trial_id, "pair_id": pair_id, "slot": slot, "audio_file": relative, "prompt": prompt,
                           "role": role, "run_sha256": runs[role]["sha256"], "job_id": item["job"]["job_id"],
                           "label": signature[0], "scenario": signature[1], "seed": signature[3],
                           "original_path": str(item["path"]), "audio_sha256": item["record"]["sha256"]})
        public_pairs.append(public_pair)
        private_pairs.append(private_pair)
    bundle_id = secrets.token_hex(12)
    public = {"schema_version": "animal-voice-paired-listening-participant-v1", "bundle_id": bundle_id,
              "status": "template_created_not_scored", "pair_count": pairs, "clip_count": pairs * 2,
              "rating_fields": list(SCORE_FIELDS), "columns": list(COLUMNS), "pairs": public_pairs}
    write_json(participant / "listening.json", {**public, "ratings": rows})
    with (participant / "listening.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (participant / "index.html").write_text(make_html(public), encoding="utf-8")
    (participant / "说明.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    strata_counts = Counter((signature[0], signature[1]) for signature in chosen)
    all_strata = {signature[:2] for signature in indexed["base"]}
    key = {"schema_version": "animal-voice-listening-v1", "kind": "matched-pairs",
           "bundle_id": bundle_id, "status": "template_created_not_scored", "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "human_ratings_available": False, "sources": sources, "trials": trials, "pairs": private_pairs,
           "selection_seed": selection_seed, "private_allocation_seed": allocation_seed,
           "selection_policy": "Shuffle seed choices within each label/scenario stratum, then take round-robin across shuffled strata. No generated audio or evaluation score is inspected for selection.",
           "allocation_policy": "Shuffle selected pairs and a balanced A/B identity vector with a one-time private seed. Persist this key; do not distribute seeds or mapping to participants.",
           "matching_fields": list(MATCH_FIELDS), "available_pairs": len(indexed["base"]), "selected_pairs": pairs,
           "default_requested_pairs": 48, "explicit_nondefault_pair_count": pairs != 48,
           "coverage": {"available_strata": len(all_strata), "selected_strata": len(strata_counts),
                        "missing_strata": [list(x) for x in sorted(all_strata - strata_counts.keys())],
                        "by_label_scenario": [{"label": label, "scenario": scenario, "pairs": count} for (label, scenario), count in sorted(strata_counts.items())],
                        "base_in_slot_A": base_slots.count("A"), "base_in_slot_B": base_slots.count("B")},
           "script_sha256": file_hash(__file__), "audio_processing": "Byte-for-byte copies, verified against recorded SHA256; no normalization or filtering.",
           "participant_files_sha256": {str(path.relative_to(participant)).replace("\\", "/"): file_hash(path) for path in sorted(participant.rglob("*")) if path.is_file()},
           "warning": "PRIVATE ANSWER KEY. Share only participant/. This export contains no human scores or quality conclusion."}
    write_json(private / "answer_key.json", key)
    return {"status": "template_created_not_scored", "pair_count": pairs, "clip_count": 2 * pairs,
            "selected_strata": len(strata_counts), "available_strata": len(all_strata), "human_ratings_available": False,
            "participant_folder": str(participant), "private_key": str(private / "answer_key.json")}


INSTRUCTIONS = """声音配对盲听
打开 index.html 即可离线播放和填写。整份 participant 文件夹应保持原样，包含 audio。
请使用同一设备和固定舒适音量，独立判断，不查看模型来源。音频不会自动播放。
每组 A 与 B 对应相同提示词。可反复播放，按 1–5 分评价，越高越好；无法判断请留空，不填 0。
类别符合：声音是否符合提示词中的动物或声音类别，1 明显不符，3 部分符合，5 清楚符合。
自然程度：是否像自然动物录音，1 明显人工，3 混合，5 自然；不要求物种专家认证。
控制符合：次数、间隔、渐弱等是否符合提示词，1 不符，3 部分符合，5 清楚符合。
干净程度：是否没有无关人声、音乐、异常失真，1 严重干扰，3 部分干扰，5 基本没有。
配对偏好：综合提示词匹配与声音质量选择 A、B、无明显差异或无法判断，也可留空。
填写匿名参与者编号，再导出 CSV 或 JSON。页面尽力在当前浏览器保存进度，但离线浏览器可能禁用保存，导出文件才是可靠备份。
可在同一份页面导入先前导出的 JSON 继续评分。CSV 的四维评分可交给现有 listening-summary 命令汇总。
未填写的评分保持空白；本文件夹本身没有任何人工评分结果。主观评分不证明生物真实性。
"""


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>声音配对盲听</title><style>
:root{color-scheme:light;--ink:#20322e;--muted:#63746e;--accent:#17674d;--line:#d8e2da}*{box-sizing:border-box}body{margin:0;background:#f1f4ef;color:var(--ink);font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1100px;margin:auto;padding:32px 22px 80px}h1{font-size:30px;margin:0}h2{font-size:20px;margin:0}p{margin:8px 0}.muted,small{color:var(--muted)}.top,.pair,details{background:white;border:1px solid var(--line);border-radius:16px;padding:22px;margin-bottom:20px}.toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:18px}button,.file{border:1px solid var(--line);border-radius:9px;padding:10px 14px;cursor:pointer;background:white;color:var(--ink);font:inherit}button.primary{background:var(--accent);color:white;border-color:var(--accent)}input,select,textarea{font:inherit;border:1px solid var(--line);border-radius:7px;padding:8px;background:white;color:var(--ink);max-width:100%}#rater{width:180px}.pairhead{display:flex;justify-content:space-between;gap:16px}.prompt{background:#f1f5f0;padding:14px 16px;border-radius:9px;margin:14px 0}.clips{display:grid;grid-template-columns:1fr 1fr;gap:20px}.clip{border:1px solid var(--line);border-radius:12px;padding:18px}.slot{font-size:21px;font-weight:700}audio{display:block;width:100%;margin:12px 0 20px}.rating{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:11px 0}.rating select{min-width:135px}textarea{width:100%;resize:vertical}label.stack{display:block;margin-top:12px}.preference{padding-top:18px;display:flex;flex-wrap:wrap;align-items:center;gap:12px}#save-state{min-height:25px}summary{cursor:pointer;font-weight:600}.help{display:grid;grid-template-columns:1fr 1fr;gap:8px 24px}footer{margin-top:30px}.sticky{position:sticky;top:0;background:#f1f4efee;backdrop-filter:blur(8px);border-bottom:1px solid var(--line);padding:12px 0;z-index:3;margin-bottom:18px}a{color:var(--accent)}@media(max-width:740px){.clips,.help{grid-template-columns:1fr}main{padding:20px 12px}.top,.pair,details{padding:16px}.toolbar{align-items:stretch}.rating select{min-width:120px}}
</style></head><body><main>
<header class="top"><div class="muted">独立判断 · 可以重复播放 · 无法判断请留空</div><h1>声音配对盲听</h1><p>每组两段声音对应同一个提示词。请分别评分，再记录整体偏好。全程使用固定、舒适的音量。</p>
<div class="toolbar"><label>匿名参与者编号 <input id="rater" placeholder="例如 P01" maxlength="80" autocomplete="off"></label><button id="export-csv" class="primary">导出 CSV</button><button id="export-json">导出 JSON 备份</button><label class="file">导入 JSON<input id="import-json" type="file" accept=".json" hidden></label><button id="clear">清空本页评分</button></div><p id="save-state" class="muted" role="status"></p></header>
<details><summary>评分标准与操作说明</summary><div class="help"><p><b>类别符合</b><br>1 明显不符，3 部分符合，5 清楚符合提示中的动物/声音。</p><p><b>自然程度</b><br>1 明显人工，3 混合，5 像自然动物录音。</p><p><b>控制符合</b><br>1 不符，3 部分符合，5 清楚符合次数、间隔、渐弱等要求。</p><p><b>干净程度</b><br>1 严重干扰，3 部分干扰，5 基本没有杂音、失真或无关人声/音乐。</p></div><p>所有评分均为整数 1–5，越高越好。不确定的维度留空。配对偏好综合考虑提示词匹配与声音质量，不等于物种专家认证。可分几次完成；请及时导出 JSON 备份，之后可以导入继续。</p><p>本页不会自动播放或发送网络请求。浏览器内保存可能受离线文件权限限制，导出文件才是可靠备份。不要更改原始音频、提示词或文件名。</p></details>
<div class="sticky"><b id="progress"></b><span class="muted"> · 填完 A、B 的八项评分计为一组完成；允许部分填写。</span></div><section id="pairs"></section><footer class="muted">请将导出的评分文件交给组织者。未填项目保持空白，无人工评分时不产生质量结论。</footer></main>
<script id="public-data" type="application/json">__PUBLIC_DATA__</script><script>
"use strict";
const DATA=JSON.parse(document.getElementById("public-data").textContent), STORE="paired-listening:"+DATA.bundle_id;
const FIELDS=DATA.rating_fields, TITLES=["类别符合","自然程度","控制符合","干净程度"];
const blank=()=>({rater_id:"",ratings:Object.fromEntries(DATA.pairs.flatMap(p=>p.clips.map(c=>[c.trial_id,Object.fromEntries([...FIELDS,"heard_label","notes"].map(k=>[k,""]))]))),preferences:Object.fromEntries(DATA.pairs.map(p=>[p.pair_id,""]))});
let state=blank(),storageOk=true;const status=document.getElementById("save-state");
try{const saved=localStorage.getItem(STORE);if(saved)state=validate(JSON.parse(saved));}catch(e){storageOk=false;status.textContent="未能恢复浏览器内进度。请使用导出 JSON 备份。";}
function validate(value){if(!value||typeof value.rater_id!=="string"||!value.ratings||!value.preferences)throw Error("评分数据格式无效");const clean=blank();clean.rater_id=value.rater_id.slice(0,80);for(const p of DATA.pairs){const pref=value.preferences[p.pair_id]??"";if(!["","A","B","tie","cannot_judge"].includes(pref))throw Error("配对偏好无效");clean.preferences[p.pair_id]=pref;for(const c of p.clips){const row=value.ratings[c.trial_id];if(!row)throw Error("评分条目不完整");for(const f of FIELDS){let v=row[f]??"";if(v!==""&&(!Number.isInteger(Number(v))||Number(v)<1||Number(v)>5))throw Error("评分必须为 1–5 或空白");clean.ratings[c.trial_id][f]=v===""?"":Number(v);}for(const f of ["heard_label","notes"]){if(typeof(row[f]??"")!=="string")throw Error("备注格式无效");clean.ratings[c.trial_id][f]=row[f]??"";}}}return clean;}
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
function select(options,value,onchange){const n=el("select");for(const [v,t]of options){const o=el("option",t);o.value=v;n.append(o);}n.value=value;n.onchange=()=>onchange(n.value);return n;}
function update(){const full=DATA.pairs.filter(p=>p.clips.every(c=>FIELDS.every(f=>state.ratings[c.trial_id][f]!==""))).length;const rated=Object.values(state.ratings).filter(r=>FIELDS.some(f=>r[f]!=="")).length;document.getElementById("progress").textContent=`${full} / ${DATA.pair_count} 组完整评分，${rated} / ${DATA.clip_count} 段已填写`;try{localStorage.setItem(STORE,JSON.stringify(state));storageOk=true;}catch(e){storageOk=false;}status.textContent=storageOk?"进度已保存到当前浏览器。完成或暂停前请导出备份。":"当前浏览器不能保存进度，请及时导出 JSON 备份。";}
function render(){document.getElementById("rater").value=state.rater_id;const root=document.getElementById("pairs");root.replaceChildren();DATA.pairs.forEach((p,i)=>{const card=el("article",undefined,"pair"),head=el("div",undefined,"pairhead");head.append(el("h2",`第 ${i+1} 组`),el("small",p.pair_id));card.append(head,el("p",p.prompt,"prompt"));const clips=el("div",undefined,"clips");for(const c of p.clips){const box=el("section",undefined,"clip");box.append(el("div",c.slot,"slot"));const audio=el("audio");audio.controls=true;audio.preload="none";audio.src=c.audio_file;audio.setAttribute("aria-label",`第 ${i+1} 组，声音 ${c.slot}`);audio.addEventListener("play",()=>document.querySelectorAll("audio").forEach(other=>{if(other!==audio)other.pause();}));box.append(audio);FIELDS.forEach((f,j)=>{const label=el("label",undefined,"rating");label.append(el("span",TITLES[j]),select([["","未评分"],["1","1"],["2","2"],["3","3"],["4","4"],["5","5"]],state.ratings[c.trial_id][f],v=>{state.ratings[c.trial_id][f]=v===""?"":Number(v);update();}));box.append(label);});for(const [f,title]of[["heard_label","实际听到的类别（可选）"],["notes","备注（可选）"]]){const label=el("label",title,"stack"),input=el(f==="notes"?"textarea":"input");input.value=state.ratings[c.trial_id][f];if(f==="notes")input.rows=2;input.oninput=()=>{state.ratings[c.trial_id][f]=input.value;update();};label.append(input);box.append(label);}clips.append(box);}card.append(clips);const pref=el("label","整体更偏好哪一段？","preference");pref.append(select([["","未选择"],["A","A"],["B","B"],["tie","无明显差异"],["cannot_judge","无法判断"]],state.preferences[p.pair_id],v=>{state.preferences[p.pair_id]=v;update();}));card.append(pref);root.append(card);});update();}
function rows(){return DATA.pairs.flatMap(p=>p.clips.map(c=>({trial_id:c.trial_id,audio_file:c.audio_file,prompt:p.prompt,rater_id:state.rater_id.trim(),...state.ratings[c.trial_id],pair_id:p.pair_id,slot:c.slot,pair_preference:state.preferences[p.pair_id]})));}
function allowExport(){if(!state.rater_id.trim()){alert("请先填写匿名参与者编号。");document.getElementById("rater").focus();return false;}return true;}
function download(text,type,ext){const blob=new Blob([text],{type}),url=URL.createObjectURL(blob),a=el("a");a.href=url;a.download="listening_"+state.rater_id.trim().replace(/[^a-zA-Z0-9_-]/g,"_")+"."+ext;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
document.getElementById("rater").oninput=e=>{state.rater_id=e.target.value;update();};
document.getElementById("export-csv").onclick=()=>{if(!allowExport())return;const quote=v=>'"'+String(v??"").replace(/"/g,'""')+'"';download("\uFEFF"+[DATA.columns,...rows().map(r=>DATA.columns.map(k=>r[k]))].map(r=>r.map(quote).join(",")).join("\r\n")+"\r\n","text/csv;charset=utf-8","csv");};
document.getElementById("export-json").onclick=()=>{if(!allowExport())return;download(JSON.stringify({schema_version:"animal-voice-paired-listening-ratings-v1",bundle_id:DATA.bundle_id,exported_at_utc:new Date().toISOString(),...state,rows:rows()},null,2),"application/json","json");};
document.getElementById("import-json").onchange=async e=>{const file=e.target.files[0];if(!file)return;try{const parsed=JSON.parse(await file.text());if(parsed.schema_version!=="animal-voice-paired-listening-ratings-v1"||parsed.bundle_id!==DATA.bundle_id)throw Error("文件不属于这份盲听包");const checked=validate(parsed);if(confirm("导入将替换本页当前评分。请确认已备份现有评分。")){state=checked;render();}}catch(error){alert("导入失败："+error.message);}e.target.value="";};
document.getElementById("clear").onclick=()=>{if(confirm("清空当前页面全部评分？已导出的文件不受影响。")){state=blank();render();}};
render();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--lora-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=48)
    parser.add_argument("--selection-seed", type=int, default=20261016)
    parser.add_argument("--allocation-seed", type=int, help="Private replay seed. Omit for a new secret allocation; never publish this value.")
    args = parser.parse_args()
    print(json.dumps(prepare(args.base_run, args.lora_run, args.output_dir, pairs=args.pairs,
                             selection_seed=args.selection_seed, allocation_seed=args.allocation_seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

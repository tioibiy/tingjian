"use strict";
const $ = id => document.getElementById(id);
const state = {animal: "cat", file: null, fileUrl: null, config: null, jobs: [], selected: {recognize: [], generate: []}, signatures: {}, view: "recognition"};
const pageInfo = {
  recognition: ["声音识别", "听见它们的声音。", "从一段声音开始，探索猫狗的发声状态与鸟类的鸣叫。"],
  generation: ["条件生成", "让不同的条件，发出声音。", "用单独训练的条件模型生成猫狗叫声，试听每一次变化。"],
  comparison: ["训练前后对照", "改变了什么，听一听。", "保留相同条件下的全部结果，对照模型表现与真实听感。"],
  quality: ["听感实验", "让耳朵来做比较。", "相同条件、相同种子，听波形处理与微调强度带来的变化。"]
};
function node(tag, text, cls) { const el = document.createElement(tag); if (text !== undefined) el.textContent = text; if (cls) el.className = cls; return el; }
function error(message) { $("notice").textContent = message; $("notice").hidden = !message; }
async function api(path, options) {
  const response = await fetch(path, options); const value = await response.json();
  if (!response.ok) throw new Error(value.error || "请求未成功，请稍后再试"); return value;
}
function post(path, value) { return api(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(value)}); }
function show(view) {
  state.view = view; document.querySelectorAll(".view").forEach(el => el.hidden = el.id !== view);
  document.querySelectorAll(".nav").forEach(el => { const active = el.dataset.view === view; el.classList.toggle("active", active); el.setAttribute("aria-current", active ? "page" : "false"); });
  const [crumb, title, subtitle] = pageInfo[view]; $("breadcrumb").textContent = crumb; $("page-title").textContent = title; $("page-subtitle").textContent = subtitle;
  if (view === "comparison") loadComparison().catch(e => error(e.message));
  if (view === "quality") loadQuality().catch(e => error(e.message));
}
document.querySelectorAll(".nav").forEach(el => el.addEventListener("click", () => show(el.dataset.view)));
document.querySelectorAll(".animal").forEach(el => el.addEventListener("click", () => {
  state.animal = el.dataset.animal;
  document.querySelectorAll(".animal").forEach(button => { const active = button === el; button.classList.toggle("selected", active); button.setAttribute("aria-pressed", String(active)); });
  $("recognition-breed-wrap").hidden = state.animal !== "dog";
  $("recognition-scope").textContent = {cat: "猫的模型识别梳毛、等待食物、陌生环境独处三个采集情境。", dog: "请手动指定犬种。唤醒度表示活跃程度，效价表示人工感知的正负倾向。", bird: "识别 34 个鸟种与 7 类鸣叫。请上传单鸟、单类型的清晰短片段。"}[state.animal];
}));
function chooseFile(file) {
  if (!file) return; error("");
  if (file.size > 30 * 1024 * 1024 || !file.size) { error("音频不能为空且不能超过 30 MB"); return; }
  state.file = file; if (state.fileUrl) URL.revokeObjectURL(state.fileUrl); state.fileUrl = URL.createObjectURL(file);
  $("file-title").textContent = file.name; $("file-caption").textContent = (file.size / 1024 / 1024).toFixed(2) + " MB · 点击可更换";
  $("upload-player").src = state.fileUrl; $("upload-player").hidden = false; $("recognize").disabled = false;
}
$("audio-file").addEventListener("change", event => chooseFile(event.target.files[0]));
$("dropzone").addEventListener("dragover", event => { event.preventDefault(); $("dropzone").classList.add("dragover"); });
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragover"));
$("dropzone").addEventListener("drop", event => { event.preventDefault(); $("dropzone").classList.remove("dragover"); chooseFile(event.dataTransfer.files[0]); });
function acceptJobs(result) {
  for (const job of result.jobs) { state.jobs = state.jobs.filter(j => j.id !== job.id); state.jobs.unshift(job); }
  for (const kind of ["recognize", "generate"]) { const jobs = result.jobs.filter(j => j.kind === kind); if (jobs.length) state.selected[kind] = jobs.map(j => j.id); }
  render();
  if (window.matchMedia("(max-width:1100px)").matches && result.jobs.length) {
    $(result.jobs[0].kind === "recognize" ? "recognition-result" : "generation-result").scrollIntoView({behavior: "smooth", block: "center"});
  }
}
$("recognize").addEventListener("click", async () => {
  if (!state.file) return;
  const button = $("recognize"); button.disabled = true; error("");
  try {
    const query = new URLSearchParams({animal: state.animal, filename: state.file.name});
    if (state.animal === "dog") query.set("breed", $("recognition-breed").value);
    acceptJobs(await api("/api/recognize?" + query, {method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: state.file}));
  } catch (e) { error(e.message); } finally { button.disabled = false; }
});
$("try-example").addEventListener("click", async () => {
  error(""); $("try-example").disabled = true;
  try { acceptJobs(await post("/api/example", {id: state.animal === "dog" ? $("recognition-breed").value : state.animal})); }
  catch (e) { error(e.message); } finally { $("try-example").disabled = false; }
});
function genCondition() {
  return $("gen-animal").value === "cat" ? ($("gen-cat-mode").value === "emotion" ? {animal: "cat", emotion: $("gen-emotion").value} : {animal: "cat", context: $("gen-context").value}) :
    {animal: "dog", breed: $("gen-breed").value, arousal: $("gen-arousal").value, valence: $("gen-valence").value};
}
function updateGeneration() {
  const cat = $("gen-animal").value === "cat";
  const pilot = cat && $("gen-cat-mode").value === "emotion";
  $("gen-cat-mode-wrap").hidden = !cat; $("gen-emotion-wrap").hidden = !pilot;
  $("gen-context-wrap").hidden = !cat || pilot; $("gen-dog-fields").hidden = cat;
  if (state.config && !$("gen-emotion").options.length) for (const [key, label] of Object.entries(state.config.cat_emotions)) { const option = node("option", label); option.value = key; $("gen-emotion").append(option); }
  $("generation-scope").textContent = pilot ? "独立小样本模型：作者公开的 50 段猫叫、10 类情绪与行为标签。每类 4 段训练、1 段验证，不能据此认定猫的真实心理状态或可靠的情绪控制。" : cat ? "猫的条件来自真实采集情境，不将情境直接改写为开心或悲伤。" : "低 / 中 / 高唤醒与负 / 中性 / 正效价来自人工视频评分，不等于动物主观情绪。";
  const gen = pilot ? state.config?.cat_emotion_generation : state.config?.generation; if (!gen) return;
  const ready = $("gen-variant").value === "base" ? gen.base_ready : gen.trained_ready;
  $("gen-strength").disabled = $("gen-variant").value === "base";
  $("generate").disabled = !ready;
  const trainingLabels = {not_started: "等待 GPU 训练", loading: "载入训练模型", training: "训练中", failed: "训练未完成", interrupted: "训练已中断", time_budget_stopped: "训练达到时间限制", complete: "训练已完成"};
  $("generation-state").textContent = gen.gpu_busy_with_experiment ? "GPU 正在进行训练或固定对照，请待实验完成后生成新声音。" : gen.trained_ready ? "条件模型已就绪 · 新声音将在本机 GPU 上生成" :
    (trainingLabels[gen.training_status] || gen.training_status) + (gen.total_steps ? ` · ${gen.step} / ${gen.total_steps} 步` : "") + "。训练后模型就绪后可生成。";
}
$("gen-animal").addEventListener("change", updateGeneration); $("gen-variant").addEventListener("change", updateGeneration);
$("gen-cat-mode").addEventListener("change", updateGeneration);
$("generate-form").addEventListener("submit", async event => {
  event.preventDefault(); error(""); $("generate").disabled = true;
  try { acceptJobs(await post("/api/generate", {condition: genCondition(), seed: Number($("gen-seed").value), duration_seconds: Number($("gen-duration").value), variant: $("gen-variant").value, strength: Number($("gen-strength").value), output_mode: $("gen-output-mode").value})); }
  catch (e) { error(e.message); } finally { updateGeneration(); }
});
function player(url) { const audio = node("audio"); audio.controls = true; audio.preload = "none"; audio.src = url; return audio; }
function anchor(text, href, download) { const a = node("a", text); a.href = href; if (download) a.download = download; return a; }
function actions(job) {
  const box = node("div", undefined, "job-actions");
  box.append(anchor("记录 JSON", job.record_url, job.id + ".json"));
  if (job.audio_url) box.append(anchor("下载音频", job.audio_url, job.id + "." + job.audio_extension));
  if (job.kind === "generate" && job.status === "completed" && !job.request.condition.emotion) {
    const button = node("button", "送去识别"); button.type = "button";
    button.addEventListener("click", async () => { button.disabled = true; try { acceptJobs(await post("/api/analyze-generated", {id: job.id})); show("recognition"); } catch (e) { error(e.message); } finally { button.disabled = false; } });
    box.append(button);
  }
  return box;
}
function pending(job) {
  const el = node("div", undefined, "generating");
  if (job.status === "queued" || job.status === "running") el.append(node("span", undefined, "spinner"));
  el.append(node("span", job.message)); return el;
}
function recognitionResult(job) {
  const box = node("div"); box.append(node("p", job.title, "result-title")); if (job.status !== "completed") { box.append(pending(job)); return box; }
  for (const item of job.result.summary) {
    const section = node("section", undefined, "prediction"); section.append(node("div", item.title, "result-title"), node("div", item.label, "result-label"));
    if (item.low_confidence) section.append(node("p", "模型把握不足，建议保留判断。", "result-note warn"));
    for (const value of [...item.scores].sort((a, b) => b.score - a.score)) {
      const row = node("div", undefined, "score-row"); const meter = node("meter"); meter.min = 0; meter.max = 1; meter.value = value.score; meter.setAttribute("aria-label", value.label + "分数");
      row.append(node("span", value.label), meter, node("span", (value.score * 100).toFixed(1) + "%")); section.append(row);
    } box.append(section);
  }
  box.append(node("p", job.result.note + " 百分数为模型分数，不是正确率。", "result-note"));
  if (job.audio_url) box.append(player(job.audio_url)); box.append(actions(job)); return box;
}
function generationResult(job) {
  const box = node("div", undefined, "generated-result"); box.append(node("h3", job.title), node("div", `种子 ${job.request.seed} · ${job.request.duration_seconds} 秒`, "job-meta"));
  if (job.status !== "completed") box.append(pending(job));
  else { box.append(player(job.audio_url), node("p", job.result.note, "result-note"), actions(job)); }
  return box;
}
function render() {
  for (const [kind, target] of [["recognize", "recognition-result"], ["generate", "generation-result"]]) {
    if (!state.selected[kind].length) { const first = state.jobs.find(j => j.kind === kind); if (first) state.selected[kind] = [first.id]; }
    const jobs = state.selected[kind].map(id => state.jobs.find(j => j.id === id)).filter(Boolean);
    const signature = JSON.stringify(jobs);
    if (jobs.length && state.signatures[target] !== signature) {
      $(target).replaceChildren(...jobs.map(kind === "recognize" ? recognitionResult : generationResult)); state.signatures[target] = signature;
    }
  }
  const container = $("history"); if (!state.jobs.length) return;
  container.querySelector(".history-empty")?.remove(); $("history-count").textContent = state.jobs.length;
  const ids = new Set();
  for (const job of state.jobs.slice(0, 16)) {
    ids.add(job.id); let card = container.querySelector(`[data-job="${job.id}"]`); const signature = JSON.stringify(job);
    if (card && card.dataset.signature === signature) continue;
    const fresh = node("article", undefined, "job-card"); fresh.dataset.job = job.id; fresh.dataset.signature = signature;
    const title = node("div"); const button = node("button", job.title, "text-button");
    button.addEventListener("click", () => { state.selected[job.kind] = [job.id]; show(job.kind === "recognize" ? "recognition" : "generation"); render(); window.scrollTo({top: 0, behavior: "smooth"}); });
    title.append(button, node("div", new Date(job.created_at).toLocaleString("zh-CN", {hour12: false}), "job-meta"));
    fresh.append(title);
    if (job.audio_url && job.status === "completed") fresh.append(player(job.audio_url));
    else fresh.append(node("div", job.message, "job-status " + job.status));
    fresh.append(actions(job)); if (card) card.replaceWith(fresh); else container.append(fresh);
  }
  for (const el of [...container.children]) if (!ids.has(el.dataset.job)) el.remove();
  // Reorder existing nodes without rebuilding their players or interrupting playback.
  state.jobs.slice(0, 16).forEach((job, index) => { const card = container.querySelector(`[data-job="${job.id}"]`); if (container.children[index] !== card) container.insertBefore(card, container.children[index] || null); });
}
let comparisonSignature = "";
async function loadComparison() {
  const endpoint = "/api/" + $("comparison-profile").value;
  const report = await api(endpoint); if (endpoint !== "/api/" + $("comparison-profile").value) return;
  const signature = endpoint + JSON.stringify(report); if (signature === comparisonSignature) return; comparisonSignature = signature;
  const box = $("comparison-content"); box.replaceChildren();
  if (report.status !== "complete") { box.append(node("p", "对照实验尚未完成。完成后，这里会展示全部条件和配对音频。", "result-note")); return; }
  const metrics = node("div", undefined, "comparison-summary");
  for (const [value, caption] of [[report.pair_count, "配对条件与种子"], [report.audio_count, "真实生成音频"], [report.human_ratings_count || 0, "已完成盲听评分"]]) { const el = node("div", caption, "metric"); el.prepend(node("strong", String(value))); metrics.append(el); }
  box.append(metrics, node("p", report.conclusion, "scope"));
  if (report.validation_loss) box.append(node("p", `固定验证面板损失：${report.validation_loss.before.toFixed(4)} → ${report.validation_loss.after.toFixed(4)}。损失变化不等于自然度或情绪控制已改善。`, "scope"));
  if (report.proxy_agreement) {
    const table = node("table"); const header = node("tr");
    for (const text of ["识别器与请求标签一致", "训练前", "训练后"]) header.append(node("th", text)); table.append(header);
    for (const [key, title] of Object.entries({cat_context: "猫采集情境", dog_arousal: "犬唤醒度", dog_valence: "犬效价"})) {
      const row = node("tr"); row.append(node("td", title));
      for (const variant of ["base", "trained"]) { const score = report.proxy_agreement[variant][key]; row.append(node("td", `${score.matched} / ${score.total}（${(100 * score.fraction).toFixed(1)}%）`)); }
      table.append(row);
    }
    box.append(table, node("p", "这是原识别器在生成声音上的一致性，不是独立的情绪准确率。", "scope"));
  }
  const select = node("select"); select.setAttribute("aria-label", "选择配对试听条件");
  report.pairs.forEach((pair, i) => { const option = node("option", pair.label + " · 种子 " + pair.seed); option.value = String(i); select.append(option); });
  const pairBox = node("div", undefined, "comparison-pair");
  function change() { pairBox.replaceChildren(); const pair = report.pairs[Number(select.value)]; for (const variant of ["base", "trained"]) { const card = node("div", undefined, "generated-result"); card.append(node("h3", variant === "base" ? "训练前 · 基础模型" : "训练后 · 条件模型"), player(pair[variant].audio_url), anchor("下载 WAV", pair[variant].audio_url, pair.id + "-" + variant + ".wav")); pairBox.append(card); } }
  select.addEventListener("change", change); box.append(select, pairBox, anchor("下载完整对照记录", endpoint, $("comparison-profile").value + ".json")); change();
}
$("comparison-profile").addEventListener("change", () => loadComparison().catch(e => error(e.message)));
let qualitySignature = "";
async function loadQuality() {
  const report = await api("/api/quality"); const signature = JSON.stringify(report);
  if (signature === qualitySignature) return; qualitySignature = signature;
  const box = $("quality-content"); box.replaceChildren();
  if (report.status !== "complete") { box.append(node("p", `听感实验：${report.completed || 0} / ${report.total || 248} 段。完成后会显示全部试听条件。`, "model-state")); return; }
  const metrics = node("div", undefined, "comparison-summary");
  for (const [number, text] of [[report.generation_count, "真实生成"], [report.group_count, "条件与种子组合"], [report.human_ratings_count, "人工评分"]]) { const card = node("div", text, "metric"); card.prepend(node("strong", String(number))); metrics.append(card); }
  box.append(metrics, node("p", report.conclusion, "scope"));
  const field = node("label", "选择试听条件", "field"); const select = node("select"); select.id = "quality-group";
  report.groups.forEach((g, i) => { const o = node("option", g.label + " · 种子 " + g.seed); o.value = String(i); select.append(o); }); field.append(select);
  const modeField = node("label", "比较内容", "field"); const mode = node("select"); mode.id = "quality-mode";
  for (const [value, text] of [["clipping", "波形处理 · 原强度 1"], ["strength", "微调强度 · 0 / 0.25 / 0.5 / 1"]]) { const o = node("option", text); o.value = value; mode.append(o); } modeField.append(mode);
  const blindLabel = node("label", undefined, "quality-blind"); const blind = node("input"); blind.type = "checkbox"; blind.checked = true; blind.id = "quality-blind"; blindLabel.append(blind, document.createTextNode(" 隐藏版本名称，先盲听"));
  const cards = node("div", undefined, "comparison-pair"); const detail = node("p", undefined, "scope");
  function change() {
    cards.replaceChildren(); const group = report.groups[Number(select.value)];
    const ids = mode.value === "clipping" ? group.clipping_order : group.strength_order;
    ids.forEach((id, index) => {
      const sample = group.variants[id]; const card = node("div", undefined, "generated-result");
      card.append(node("h3", blind.checked ? `样本 ${String.fromCharCode(65 + index)}` : sample.label), player(sample.audio_url), anchor("下载试听音频", sample.audio_url, group.id + "-sample-" + (index + 1) + ".wav"));
      cards.append(card);
    });
    detail.textContent = "本组已匹配响度；只调整整体音量，未添加降噪或音效。听完可取消隐藏，查看对应版本。当前没有人工评分，尚不能认定某档整体更自然。";
  }
  select.addEventListener("change", change); mode.addEventListener("change", change); blind.addEventListener("change", change);
  box.append(field, modeField, blindLabel, cards, detail, anchor("下载完整实验记录", "/api/quality", "quality-comparison.json")); change();
}
async function refresh() {
  try {
    const [config, response] = await Promise.all([api("/api/config"), api("/api/jobs")]);
    state.config = config; state.jobs = response.jobs; updateGeneration(); render();
    if (state.view === "comparison") await loadComparison();
    if (state.view === "quality") await loadQuality();
  } catch (e) { error("暂时无法连接本地服务，请确认启动窗口仍然开启。" + e.message); }
  finally { setTimeout(refresh, 2500); }
}
refresh();

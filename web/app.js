"use strict";
const $ = (id) => document.getElementById(id);
const state = {config: null, jobs: [], summary: null, filterSummary: null, filterChoices: null, filters: {label: "", model: "", seed: ""}, selected: null, submitting: false, audioUrl: null, waveformBuffer: null};
const annotation = {jobs: [], selected: null, record: null, events: [], dirty: false, editingDirty: false, editingId: null, editVersion: 0, uploading: false, saving: false, reloading: false, audioUrl: null, stopAt: null};
const categoryNames = {animal: "动物", environment: "环境", human: "人声", music: "音乐", unknown: "未知声音", silence: "静音"};
const statusNames = {queued: "等待执行", running: "正在运行", completed: "生成完成", failed: "生成失败", cancelled: "已取消", interrupted: "已中断"};
const qualityFlagNames = {duration_mismatch: "实际时长与请求有偏差", sample_rate_mismatch: "采样率与预期不同", non_finite_samples: "存在无效采样数值", near_full_scale_samples: "存在接近满幅的样本", out_of_nominal_range: "存在超出标准幅度范围的样本", silent_or_very_quiet_audio: "整体声音较轻或接近静音"};
const number = (value, places = 2) => typeof value === "number" && Number.isFinite(value) ? value.toFixed(places) : "—";
const percent = (value) => typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `请求失败（${response.status}）`);
  return body;
}
function showError(message) { $("global-error").textContent = message; $("global-error").hidden = !message; }
function labelName(label) { return state.config?.labels.find((entry) => entry.id === label)?.name || (label === 'generic_bird' ? '鸟鸣（泛指）' : label); }
function scenarioName(scenario) { return state.config?.scenarios.find((entry) => entry.id === scenario)?.name || scenario; }
function selectedJob() { return state.jobs.find((job) => job.id === state.selected); }
function modelName(model) { return [model?.backend, model?.model_id].filter(Boolean).join(" / ") || "未记录模型"; }
function experimentName(model) { return model?.experiment_name || "默认方案"; }

function renderConfiguration(config) {
  state.config = config;
  const select = $("animal");
  const previous = select.value;
  select.replaceChildren();
  ["bird", "mammal", "amphibian", "insect"].forEach((group) => {
    const labels = config.labels.filter((label) => label.group === group).sort((a, b) => (a.id === "songbird" ? -1 : b.id === "songbird" ? 1 : 0));
    if (!labels.length) return;
    const optgroup = document.createElement("optgroup"); optgroup.label = labels[0].group_name;
    labels.forEach((label) => { const option = document.createElement("option"); option.value = label.id; option.textContent = label.name; optgroup.append(option); });
    select.append(optgroup);
  });
  if (previous && config.labels.some((label) => label.id === previous)) select.value = previous;
  const choices = $("scenario-options"); choices.replaceChildren();
  config.scenarios.forEach((scenario, index) => {
    const label = document.createElement("label"); label.className = "scenario-choice";
    const input = document.createElement("input"); input.type = "radio"; input.name = "scenario"; input.value = scenario.id; input.checked = index === 0;
    const text = document.createElement("span"); text.textContent = scenario.name; label.append(input, text); choices.append(label);
  });
  $("duration").min = config.limits.min_duration_seconds; $("duration").max = config.limits.max_duration_seconds;
  $("duration").value = Math.max(config.limits.min_duration_seconds, Math.min(config.limits.max_duration_seconds, Number($("duration").value) || 5));
  const durationPresets = $("duration-presets"); durationPresets.replaceChildren();
  (config.duration_presets_seconds || [5, 30, 60, 120].filter((value) => value <= config.limits.max_duration_seconds)).forEach((value) => {
    const button = document.createElement("button"); button.type = "button"; button.textContent = `${value} 秒`; button.dataset.duration = value;
    button.addEventListener("click", () => { $("duration").value = value; updateDurationPresets(); }); durationPresets.append(button);
  });
  updateDurationPresets();
  $("duration-note").textContent = `当前服务支持 ${config.limits.min_duration_seconds}–${config.limits.max_duration_seconds} 秒。长音频通常需要更多等待时间。`;
  const settings = config.annotations || {};
  $("annotation-upload-button").disabled = !settings.enabled;
  const formats = (settings.formats || ["wav"]).map((item) => String(item).toLowerCase());
  $("annotation-file").accept = formats.map((item) => `.${item}`).join(",");
  $("annotation-format-note").textContent = settings.enabled ? `支持 ${formats.map((item) => item.toUpperCase()).join(" / ")}，最长 ${settings.max_duration_seconds / 60} 分钟，最大 ${Math.round(settings.max_bytes / 1024 / 1024)} MB。格式与时长以实际解码结果为准。` : "当前服务未启用音频标注。重启最新工作台服务后可使用。";
  if (settings.enabled) $("annotation-format-note").textContent += settings.automatic_available ? "首次分析将校验并加载本地模型。" : "当前自动模型未就绪，上传后可手动标注。";
  $("annotation-location-note").textContent = settings.processing_location || "音频在当前工作台处理，不会发送给第三方音频服务。";
  if (settings.taxonomy?.length) {
    const suggestions = $("event-label-suggestions"); suggestions.replaceChildren();
    [...new Set([...settings.taxonomy.map((entry) => entry.display_name || entry.label), "未知声音", "静音"])].forEach((name) => { const option = document.createElement("option"); option.value = name; suggestions.append(option); });
  }
  renderAvailability();
}
function renderAvailability() {
  const ready = Boolean(state.config?.executor_ready);
  $("generate-button").disabled = !ready || state.submitting;
  $("generate-button").firstElementChild.textContent = state.submitting ? "正在提交…" : "开始生成";
  $("executor-label").textContent = ready ? "生成服务已连接 · 任务按顺序运行" : "生成服务未连接 · 可试听历史声音";
  $("executor-dot").className = `status-dot ${ready ? "" : "offline"}`;
  $("executor-note").textContent = ready ? "首条任务可能需要加载模型；进度会显示在右侧。" : "当前可浏览并试听已生成的结果，启动生成服务后可创建声音。";
}
function updateDurationPresets() { document.querySelectorAll("#duration-presets button").forEach((button) => button.setAttribute("aria-pressed", String(Number(button.dataset.duration) === Number($("duration").value)))); }
$("duration").addEventListener("input", updateDurationPresets);

function drawWaveform() {
  const canvas = $("waveform"), buffer = state.waveformBuffer;
  if (!buffer || canvas.hidden) return;
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 500, height = 130;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const ctx = canvas.getContext("2d"); ctx.scale(ratio, ratio); ctx.clearRect(0, 0, width, height);
  const samples = buffer.getChannelData(0), bars = Math.floor(width / 4), stride = Math.max(1, Math.floor(samples.length / bars));
  ctx.strokeStyle = "#c4d49c"; ctx.lineWidth = 2; ctx.lineCap = "round";
  for (let i = 0; i < bars; i++) {
    let peak = 0; const begin = i * stride, end = Math.min(begin + stride, samples.length);
    for (let j = begin; j < end; j++) peak = Math.max(peak, Math.abs(samples[j]));
    const half = Math.max(.7, Math.min(1, peak) * 51), x = (i + .5) * width / bars;
    ctx.beginPath(); ctx.moveTo(x, height / 2 - half); ctx.lineTo(x, height / 2 + half); ctx.stroke();
  }
}
async function loadWaveform(url) {
  try {
    const response = await fetch(url); if (!response.ok) return;
    const context = new (window.AudioContext || window.webkitAudioContext)();
    try {
      const buffer = await context.decodeAudioData(await response.arrayBuffer());
      if (url !== state.audioUrl) return;
      state.waveformBuffer = buffer; $("waveform").hidden = false; $("wave-empty").hidden = true; drawWaveform();
    } finally { await context.close(); }
  } catch (_) {
    // Native audio controls remain usable when waveform decoding is unsupported.
    if (url === state.audioUrl) { $("empty-heading").textContent = "真实音频已就绪"; $("empty-description").textContent = "当前浏览器未能绘制波形，可使用下方播放器试听。"; }
  }
}

function renderSelected() {
  const job = selectedJob();
  if (!job) {
    const audio = $("audio-player"); audio.pause(); audio.removeAttribute("src"); audio.load();
    state.audioUrl = null; state.waveformBuffer = null;
    ["audio-player", "waveform", "task-progress", "download-audio", "download-record", "retry-job", "cancel-job"].forEach((id) => { $(id).hidden = true; });
    $("wave-empty").hidden = false; $("job-state").textContent = "等待任务"; $("job-state").className = "badge neutral";
    $("result-label").textContent = "尚无选中任务"; $("result-duration").textContent = "—";
    $("empty-heading").textContent = "选择一条记录，或创建新的声音"; $("empty-description").textContent = "可以按动物、模型方案和种子筛选历史声音。";
    $("result-message").textContent = "当前筛选下没有选中任务。";
    ["metric-duration", "metric-format", "metric-peak", "metric-silence", "metric-clipping", "metric-time", "detail-seed", "detail-model", "detail-experiment", "detail-sampling"].forEach((id) => { $(id).textContent = "—"; });
    $("evaluation-status").textContent = "等待真实结果"; $("quality-flags").textContent = "这些指标描述音频文件，不证明动物类别正确或听感自然。"; $("detail-prompt").textContent = "选择任务后显示。";
    return;
  }
  const active = ["queued", "running"].includes(job.status), ready = job.status === "completed" && job.audio_url;
  $("job-state").textContent = statusNames[job.status] || job.status; $("job-state").className = `badge ${job.status}`;
  $("result-label").textContent = `${labelName(job.task.label)} · ${scenarioName(job.task.scenario)}`;
  $("result-duration").textContent = `${job.task.duration_seconds} SEC / SEED ${job.task.seed}`;
  $("result-message").textContent = job.error || job.message || "";
  $("task-progress").hidden = !active;
  $("progress-message").textContent = job.message || "等待执行";
  $("progress-fill").className = typeof job.progress === "number" ? "" : "indeterminate";
  $("progress-fill").style.width = typeof job.progress === "number" ? `${job.progress * 100}%` : "";
  $("cancel-job").hidden = !job.can_cancel;
  $("retry-job").hidden = active || !state.config?.executor_ready;
  $("download-record").hidden = false; $("download-record").href = job.record_url; $("download-record").download = `${job.id}.json`;
  $("download-audio").hidden = !ready;
  const audio = $("audio-player"); audio.hidden = !ready;
  if (ready) {
    $("download-audio").href = `${job.audio_url}?download=1`; $("download-audio").download = `${job.id}.wav`;
    if (state.audioUrl !== job.audio_url) {
      audio.pause(); state.audioUrl = job.audio_url; state.waveformBuffer = null;
      audio.src = job.audio_url; $("waveform").hidden = true; $("wave-empty").hidden = false;
      $("empty-heading").textContent = "真实音频已就绪"; $("empty-description").textContent = "正在读取实际音频波形…";
      loadWaveform(job.audio_url);
    }
  } else {
    if (state.audioUrl) { audio.pause(); audio.removeAttribute("src"); audio.load(); }
    state.audioUrl = null; state.waveformBuffer = null; $("waveform").hidden = true; $("wave-empty").hidden = false;
    $("empty-heading").textContent = active ? (job.status === "queued" ? "声音正在等待它的顺序" : "正在准备这一段声音") : "这条任务没有可用音频";
    $("empty-description").textContent = active ? "结果就绪后可手动试听，不会自动播放。" : "完整状态已保留。可以检查原因后按同样条件重试。";
  }
  const metrics = job.metrics || {};
  $("metric-duration").textContent = typeof metrics.duration_seconds === "number" ? `${number(metrics.duration_seconds)} s` : "—";
  $("metric-format").textContent = metrics.sample_rate ? `${number(metrics.sample_rate / 1000, 1)} kHz / ${metrics.channels}` : "—";
  $("metric-peak").textContent = number(metrics.peak_amplitude, 4);
  $("metric-silence").textContent = percent(metrics.silent_window_fraction);
  $("metric-clipping").textContent = percent(metrics.near_full_scale_sample_fraction);
  $("metric-time").textContent = typeof metrics.generation_seconds === "number" ? `${number(metrics.generation_seconds, 1)} s` : "—";
  $("evaluation-status").textContent = !ready ? "等待真实结果" : metrics.evaluation_status === "measured" ? "已计算文件指标" : metrics.evaluation_status === "run_record" ? "来自真实运行记录" : "仅完成基础文件核验";
  const flags = Array.isArray(metrics.quality_flags) ? metrics.quality_flags : [];
  $("quality-flags").textContent = `${flags.length ? `自动检查提示：${flags.map((flag) => typeof flag === "string" ? qualityFlagNames[flag] || flag : JSON.stringify(flag)).join("；")}。` : ""}这些指标不证明动物类别正确或听感自然；独立听评仍需完成。`;
  $("detail-seed").textContent = String(job.task.seed);
  $("detail-model").textContent = modelName(job.model || state.config?.model);
  $("detail-experiment").textContent = experimentName(job.model);
  $("detail-sampling").textContent = `${job.model?.num_inference_steps ?? "未记录"} / ${job.model?.guidance_scale ?? "未记录"}`;
  $("detail-prompt").textContent = job.task.prompt;
}

function renderHistory() {
  const summary = state.summary;
  $("completed-count").textContent = String(summary?.completed_audio ?? state.jobs.filter((job) => job.status === "completed" && job.audio_url).length);
  $("active-count").textContent = String(summary?.active_jobs ?? state.jobs.filter((job) => ["queued", "running"].includes(job.status)).length);
  $("completed-count-label").textContent = summary ? "已生成音频" : "当前列表音频";
  const filtered = Object.values(state.filters).some(Boolean);
  $("history-scope").textContent = summary ? `共 ${summary.total_jobs} 条记录，${filtered ? `筛选匹配 ${state.filterSummary?.matching_jobs ?? state.jobs.length} 条，` : ""}当前展示最近 ${summary.displayed_jobs} 条。可选择同一动物和种子，对比不同模型方案。` : `当前展示最近 ${state.jobs.length} 条记录；顶部统计仅计本列表。`;
  $("history-empty-heading").textContent = filtered ? "没有符合条件的任务" : "还没有真实运行记录";
  $("history-empty-description").textContent = filtered ? "尝试调整动物、模型方案或种子；重置可查看全部记录。" : "完成第一条生成后，可以在这里试听、下载或比较不同随机种子的结果。";
  updateHistoryFilterOptions();
  $("history-empty").hidden = state.jobs.length > 0; $("history-table-wrap").hidden = state.jobs.length === 0;
  const body = $("history-body"); body.replaceChildren();
  state.jobs.forEach((job) => {
    const row = document.createElement("tr"); if (job.id === state.selected) row.className = "selected";
    const title = document.createElement("td"), button = document.createElement("button"); button.className = "job-link"; button.type = "button";
    const name = document.createElement("span"), scenario = document.createElement("small"); name.textContent = labelName(job.task.label); scenario.textContent = scenarioName(job.task.scenario); button.append(name, scenario);
    button.addEventListener("click", () => { state.selected = job.id; renderHistory(); renderSelected(); }); title.append(button); row.append(title);
    const modelCell = document.createElement("td"); modelCell.className = "history-model-cell";
    const model = document.createElement("span"), experiment = document.createElement("small"); model.textContent = modelName(job.model); experiment.textContent = experimentName(job.model); modelCell.append(model, experiment); row.append(modelCell);
    const status = document.createElement("td"), badge = document.createElement("span"); badge.className = `badge ${job.status}`; badge.textContent = statusNames[job.status] || job.status; status.append(badge); row.append(status);
    const created = job.created_at ? new Date(job.created_at).toLocaleString("zh-CN", {month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"}) : "未记录";
    [job.task.duration_seconds + " 秒", job.task.seed, created, job.source === "run_record" ? "真实运行记录" : "工作台"].forEach((value) => { const cell = document.createElement("td"); cell.textContent = String(value); row.append(cell); });
    body.append(row);
  });
}
async function refresh() {
  const filters = new URLSearchParams(Object.entries(state.filters).filter(([, value]) => value !== ""));
  const query = filters.toString();
  const {jobs, summary, filter_summary, filters: choices} = await api("/api/jobs" + (query ? `?${query}` : ""));
  if (query !== new URLSearchParams(Object.entries(state.filters).filter(([, value]) => value !== "")).toString()) return;
  state.jobs = jobs; state.summary = summary || null; state.filterSummary = filter_summary || null; state.filterChoices = choices || null;
  if (!state.selected && jobs.length) state.selected = jobs[0].id;
  if (state.selected && !jobs.some((job) => job.id === state.selected)) state.selected = jobs[0]?.id || null;
  renderHistory(); renderSelected();
}
function updateHistoryFilterOptions() {
  const groups = state.filterChoices?.models || [], labels = state.filterChoices?.labels || [];
  [["history-model-filter", groups.map((model) => ({id: model.id, text: `${experimentName(model)} · ${modelName(model)}${model.num_inference_steps ? ` · ${model.num_inference_steps} 步` : ""}${typeof model.guidance_scale === "number" ? ` / ${model.guidance_scale}` : ""}（${model.count}）` })), "全部方案", state.filters.model], ["history-animal-filter", labels.map((label) => ({id: label.id, text: `${label.name}（${label.count}）`})), "全部动物", state.filters.label]].forEach(([id, entries, caption, selected]) => {
    const select = $(id), signature = JSON.stringify(entries);
    if (select.dataset.options !== signature) {
      const pendingValue = select.value;
      select.replaceChildren(); const all = document.createElement("option"); all.value = ""; all.textContent = caption; select.append(all);
      entries.forEach((entry) => { const option = document.createElement("option"); option.value = entry.id; option.textContent = entry.text; select.append(option); });
      select.dataset.options = signature;
      select.value = entries.some((entry) => entry.id === pendingValue) ? pendingValue : selected;
    }
  });
}
function clearHistoryFilters() {
  state.filters = {label: "", model: "", seed: ""};
  ["history-animal-filter", "history-model-filter", "history-seed-filter"].forEach((id) => { $(id).value = ""; });
}
async function submit(payload) {
  state.submitting = true; renderAvailability(); showError("");
  try { const job = await api("/api/jobs", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)}); clearHistoryFilters(); state.selected = job.id; await refresh(); }
  catch (error) { showError(error.message); }
  finally { state.submitting = false; renderAvailability(); }
}
$("generation-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!state.config?.executor_ready || state.submitting) return;
  const data = new FormData(event.currentTarget);
  submit({label: data.get("label"), scenario: data.get("scenario"), duration_seconds: Number(data.get("duration_seconds")), seed: Number(data.get("seed")), description: data.get("description")});
});
$("new-seed").addEventListener("click", () => { const random = new Uint32Array(1); crypto.getRandomValues(random); $("seed").value = String(random[0]); });
$("description").addEventListener("input", () => { $("description-count").textContent = `${$("description").value.length} / 400`; });
$("retry-job").addEventListener("click", () => { const job = selectedJob(); if (job) submit(job.request); });
$("cancel-job").addEventListener("click", async () => {
  const job = selectedJob(); if (!job) return;
  $("cancel-job").disabled = true;
  try { await api(`/api/jobs/${job.id}/cancel`, {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"}); await refresh(); }
  catch (error) { showError(error.message); }
  finally { $("cancel-job").disabled = false; }
});
$("refresh-history").addEventListener("click", () => refresh().catch((error) => showError(error.message)));
$("history-filters").addEventListener("submit", (event) => {
  event.preventDefault();
  state.filters = {label: $("history-animal-filter").value, model: $("history-model-filter").value, seed: $("history-seed-filter").value};
  state.selected = null; refresh().catch((error) => showError(error.message));
});
$("history-clear-filters").addEventListener("click", () => {
  clearHistoryFilters();
  state.selected = null; refresh().catch((error) => showError(error.message));
});
window.addEventListener("resize", drawWaveform);
async function poll() { try { await Promise.all([refresh(), refreshAnnotations()]); } catch (error) { showError(`无法读取本地服务：${error.message}`); } finally { setTimeout(poll, document.hidden ? 10000 : 3000); } }
async function start() {
  try { renderConfiguration(await api("/api/config")); await Promise.all([refresh(), refreshAnnotations()]); setTimeout(poll, 3000); }
  catch (error) { showError(`无法连接本地服务：${error.message}`); $("executor-label").textContent = "本地服务不可用"; $("executor-note").textContent = "请确认服务正在运行，再刷新页面。"; }
}

function setTab(name) {
  ["generation", "annotation"].forEach((tab) => {
    const selected = tab === name;
    $(`${tab}-tab`).setAttribute("aria-selected", String(selected)); $(`${tab}-tab`).tabIndex = selected ? 0 : -1;
    $(`${tab}-panel`).hidden = !selected;
  });
  if (name === "generation") drawWaveform();
}
["generation", "annotation"].forEach((name) => {
  $(`${name}-tab`).addEventListener("click", () => setTab(name));
  $(`${name}-tab`).addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const target = event.key === "Home" ? "generation" : event.key === "End" ? "annotation" : name === "generation" ? "annotation" : "generation";
    setTab(target); $(`${target}-tab`).focus();
  });
});
function formatTime(value) {
  const safe = Number.isFinite(value) ? Math.max(0, value) : 0;
  return `${Math.floor(safe / 60)}:${(safe % 60).toFixed(2).padStart(5, "0")}`;
}
function editableEvent(event) {
  return Object.fromEntries(["id", "start_seconds", "end_seconds", "label", "display_name", "category"].map((key) => [key, event[key]]));
}
function annotationPendingEdits() { return annotation.dirty || annotation.editingDirty; }
function renderAnnotationControls() {
  const editingBlocked = annotation.saving || annotation.uploading;
  $("annotation-save").disabled = !annotation.dirty || editingBlocked || annotation.editingDirty;
  $("annotation-save").textContent = annotation.saving ? "正在保存…" : "保存标签";
  $("annotation-reload").textContent = annotation.reloading ? "正在载入…" : annotationPendingEdits() ? "放弃未保存修改并载入" : "重新载入已保存标签";
  $("annotation-reload").disabled = editingBlocked || annotation.reloading;
  $("annotation-new-event").disabled = editingBlocked;
  $("annotation-history").disabled = editingBlocked;
  document.querySelectorAll("#event-form input, #event-form select, #event-form button").forEach((element) => { element.disabled = editingBlocked; });
  $("annotation-save-state").textContent = annotation.editingDirty ? "当前声段尚未应用到时间表" : annotation.dirty ? "有未保存的修改" : annotation.record?.edited_at ? "标签已保存" : "尚未修改";
  ["annotation-download-json", "annotation-download-csv"].forEach((id) => { $(id).hidden = annotationPendingEdits(); });
  $("annotation-export-note").textContent = annotationPendingEdits() ? "先应用并保存修改，再导出最新标签。" : "导出保存后的标签与时间范围；JSON 同时保留自动分析原稿。";
}
function renderAnnotationEvents() {
  const events = [...annotation.events].sort((a, b) => a.start_seconds - b.start_seconds || a.end_seconds - b.end_seconds);
  const body = $("annotation-events-body"); body.replaceChildren();
  events.forEach((event) => {
    const row = document.createElement("tr"); if (event.id === annotation.editingId) row.className = "selected";
    const title = document.createElement("td"), button = document.createElement("button"); button.type = "button"; button.className = "job-link"; button.textContent = event.display_name || event.label;
    button.addEventListener("click", () => openEvent(event.id)); title.append(button); row.append(title);
    const source = event.source === "human" ? "人工" : event.source === "activity_heuristic" ? "活动检测" : "模型初稿";
    [formatTime(event.start_seconds), formatTime(event.end_seconds), categoryNames[event.category] || event.category, source, typeof event.score === "number" ? number(event.score, 3) : "—"].forEach((value) => { const cell = document.createElement("td"); cell.textContent = value; row.append(cell); });
    body.append(row);
  });
  $("annotation-no-events").hidden = events.length > 0;
  const timeline = $("annotation-timeline"); timeline.replaceChildren();
  const duration = annotation.record?.duration_seconds || 1;
  Object.entries(categoryNames).forEach(([category, name]) => {
    const entries = events.filter((event) => event.category === category); if (!entries.length) return;
    const row = document.createElement("div"); row.className = "timeline-row";
    const label = document.createElement("span"); label.className = "timeline-label"; label.textContent = name;
    const track = document.createElement("div"); track.className = "timeline-track";
    const laneEnds = [];
    entries.forEach((event) => {
      let lane = laneEnds.findIndex((end) => end <= event.start_seconds); if (lane < 0) lane = laneEnds.length;
      laneEnds[lane] = event.end_seconds;
      const segment = document.createElement("button"); segment.type = "button"; segment.className = `timeline-segment category-${category}`;
      segment.style.left = `${event.start_seconds / duration * 100}%`; segment.style.width = `${(event.end_seconds - event.start_seconds) / duration * 100}%`; segment.style.top = `${lane * 28 + 3}px`;
      segment.textContent = event.display_name || event.label; segment.title = `${segment.textContent} · ${formatTime(event.start_seconds)}–${formatTime(event.end_seconds)}`; segment.setAttribute("aria-label", segment.title);
      segment.addEventListener("click", () => { openEvent(event.id); $("annotation-audio").currentTime = event.start_seconds; }); track.append(segment);
    });
    track.style.height = `${Math.max(1, laneEnds.length) * 28 + 6}px`;
    const cursor = document.createElement("span"); cursor.className = "timeline-cursor"; cursor.setAttribute("aria-hidden", "true"); track.append(cursor);
    row.append(label, track); timeline.append(row);
  });
  updateAnnotationTime(); renderAnnotationControls();
}
function renderAnnotation() {
  const record = annotation.record; if (!record) return;
  const ready = record.status === "completed", active = ["queued", "running", "uploading"].includes(record.status);
  $("annotation-state").textContent = ready ? "可编辑标签" : statusNames[record.status] || record.status;
  $("annotation-state").className = `badge ${record.status}`;
  $("annotation-filename").textContent = record.filename;
  $("annotation-format").textContent = ready ? `${number(record.sample_rate / 1000, 1)} kHz / ${record.channels} 声道` : "—";
  $("annotation-message").textContent = record.error || record.message;
  $("annotation-placeholder").hidden = ready || active;
  $("annotation-progress").hidden = !active;
  $("annotation-progress-fill").className = typeof record.progress === "number" ? "" : "indeterminate";
  $("annotation-progress-fill").style.width = typeof record.progress === "number" ? `${record.progress * 100}%` : "";
  $("annotation-cancel").hidden = !record.can_cancel;
  $("annotation-editor").hidden = !ready;
  $("annotation-details").hidden = !ready;
  $("annotation-audio").hidden = !ready;
  $("annotation-mode").textContent = ready ? record.annotation_mode === "manual_only" ? "仅手动标注 · 未生成自动标签" : "自动初稿 · 需要试听核对" : "";
  if (annotation.audioUrl !== record.audio_url) {
    const audio = $("annotation-audio"); audio.pause(); annotation.stopAt = null; annotation.audioUrl = record.audio_url;
    if (record.audio_url) audio.src = record.audio_url; else { audio.removeAttribute("src"); audio.load(); }
  }
  if (ready) {
    $("annotation-seek").max = record.duration_seconds; $("annotation-total-time").textContent = formatTime(record.duration_seconds);
    $("annotation-download-json").href = record.json_url; $("annotation-download-csv").href = record.csv_url;
    $("annotation-download-json").download = `${record.id}.json`; $("annotation-download-csv").download = `${record.id}.csv`;
    const analysis = record.analysis || {}, method = analysis.method;
    $("annotation-method").textContent = record.annotation_mode === "manual_only" ? `音频已完成格式和时长检查，自动标注未运行。${analysis.model?.reason || "本地自动模型尚未就绪。"}` : typeof method === "string" ? method : "自动初稿按声音类别分别检测，允许同时出现多个标签；保存后的人工修改与自动分析原稿分开保留。";
    const list = $("annotation-limitations"); list.replaceChildren();
    const limitations = Array.isArray(analysis.limitations) ? analysis.limitations : [];
    [...limitations, "模型分数未经校准，不是可靠概率；自动标签与边界均需人工核对。"].forEach((text) => { const item = document.createElement("li"); item.textContent = typeof text === "string" ? text : JSON.stringify(text); list.append(item); });
    renderAnnotationEvents();
  }
}
async function refreshAnnotations() {
  if (!state.config?.annotations?.enabled) return;
  const listing = await api("/api/annotations"); annotation.jobs = listing.jobs;
  const select = $("annotation-history"); select.replaceChildren();
  if (!listing.jobs.length) { const option = document.createElement("option"); option.value = ""; option.textContent = "还没有上传记录"; select.append(option); }
  listing.jobs.forEach((record) => { const option = document.createElement("option"); option.value = record.id; option.textContent = `${record.filename} · ${record.status === "completed" ? "可编辑" : statusNames[record.status] || record.status}`; select.append(option); });
  $("annotation-history-scope").textContent = listing.total_jobs ? `共 ${listing.total_jobs} 条记录，展示最近 ${listing.jobs.length} 条。` : "";
  if (!annotation.selected && listing.jobs.length) annotation.selected = listing.jobs[0].id;
  select.value = annotation.selected || "";
  if (annotation.selected) {
    const selected = annotation.selected, editVersion = annotation.editVersion, record = await api(`/api/annotations/${selected}`);
    if (selected !== annotation.selected) return;
    if (editVersion === annotation.editVersion && !annotationPendingEdits() && annotation.editingId === null && !annotation.saving && !annotation.reloading && record.revision >= (annotation.record?.revision || 0)) {
      annotation.record = record; annotation.events = structuredClone(record.events || []);
    }
    renderAnnotation();
  }
}
async function selectAnnotation(identity) {
  if (annotation.uploading || annotation.saving) { $("annotation-history").value = annotation.selected; return; }
  if (annotationPendingEdits()) { $("annotation-history").value = annotation.selected; showError("当前标签尚未保存。请先应用声段并保存标签，再切换音频。"); return; }
  annotation.editVersion += 1;
  annotation.selected = identity; annotation.record = null; annotation.events = []; annotation.editingId = null;
  $("event-form").hidden = true; await refreshAnnotations();
}
$("annotation-history").addEventListener("change", (event) => selectAnnotation(event.target.value).catch((error) => showError(error.message)));
$("annotation-upload-form").addEventListener("submit", async (event) => {
  event.preventDefault(); if (annotation.uploading) return;
  if (annotationPendingEdits()) { showError("请先保存当前标签，再上传另一段音频。"); return; }
  const file = $("annotation-file").files[0], settings = state.config?.annotations;
  if (!file || !settings?.enabled) return;
  if (file.size > settings.max_bytes || file.size < 12) { showError(`请选择不超过 ${Math.round(settings.max_bytes / 1024 / 1024)} MB 的有效音频。`); return; }
  annotation.uploading = true; annotation.editVersion += 1; renderAnnotationControls(); showError(""); $("annotation-upload-button").disabled = true; $("annotation-upload-button").firstElementChild.textContent = "正在上传…";
  try {
    const record = await api(`/api/annotations?filename=${encodeURIComponent(file.name)}`, {method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file});
    annotation.editVersion += 1;
    annotation.selected = record.id; annotation.record = record; annotation.events = []; annotation.editingId = null; $("event-form").hidden = true;
    renderAnnotation(); await refreshAnnotations();
  } catch (error) { showError(error.message); }
  finally { annotation.uploading = false; renderAnnotationControls(); $("annotation-upload-button").disabled = !settings.enabled; $("annotation-upload-button").firstElementChild.textContent = "上传并准备标注"; }
});
function openEvent(identity = null) {
  if (annotation.saving || annotation.uploading) return;
  if (annotation.editingDirty) { showError("请先应用当前声段，或点“取消编辑”后再选择其他声段。"); return; }
  annotation.editVersion += 1;
  const duration = annotation.record.duration_seconds, found = annotation.events.find((event) => event.id === identity);
  const start = Math.min($("annotation-audio").currentTime || 0, Math.max(0, duration - .1));
  const event = found || {id: `event-${crypto.randomUUID()}`, start_seconds: start, end_seconds: Math.min(duration, start + 1), category: "animal", label: "", display_name: ""};
  annotation.editingId = event.id; $("event-form").hidden = false;
  $("event-form-heading").textContent = found ? "编辑声段" : "添加声段";
  $("event-start").step = "any"; $("event-end").step = "any";
  $("event-start").value = String(event.start_seconds); $("event-end").value = String(event.end_seconds);
  $("event-start").max = duration; $("event-end").max = duration;
  $("event-category").value = event.category; $("event-label").value = event.display_name || event.label;
  $("event-delete").hidden = !found;
  $("event-close").textContent = "取消编辑";
  $("event-score-note").textContent = typeof event.score === "number" ? `模型分数 ${number(event.score, 3)}（未校准，不是可靠概率）。修改后将记为人工标签。` : found?.source === "activity_heuristic" ? "该声段来自音频活动检测，具体声音需要试听核对。" : "起止时间以秒计；允许与其他声段重叠。";
  renderAnnotationEvents(); $("event-label").focus();
}
$("annotation-new-event").addEventListener("click", () => openEvent());
$("event-form").addEventListener("input", () => { annotation.editVersion += 1; annotation.editingDirty = true; renderAnnotationControls(); });
$("event-close").addEventListener("click", () => { annotation.editVersion += 1; annotation.editingDirty = false; annotation.editingId = null; $("event-form").hidden = true; renderAnnotationEvents(); });
function eventBounds() {
  const start = Number($("event-start").value), end = Number($("event-end").value);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= end || end > annotation.record.duration_seconds) throw new Error("请设置有效起止时间：开始早于结束，且不超过音频时长。");
  return {start_seconds: start, end_seconds: end};
}
$("event-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (annotation.saving || annotation.uploading) return;
  try {
    const bounds = eventBounds(), name = $("event-label").value.trim(); if (!name) throw new Error("请填写标签名称。");
    const previous = annotation.events.find((item) => item.id === annotation.editingId);
    const entry = {id: annotation.editingId, ...bounds, category: $("event-category").value, display_name: name, label: previous && name === previous.display_name ? previous.label : name, source: "human", score: null, confidence: null};
    annotation.editVersion += 1;
    annotation.events = annotation.events.filter((item) => item.id !== entry.id).concat(entry); annotation.dirty = true; annotation.editingDirty = false;
    $("event-form").hidden = true; annotation.editingId = null; showError(""); renderAnnotationEvents();
  } catch (error) { showError(error.message); }
});
$("event-delete").addEventListener("click", () => { annotation.editVersion += 1; annotation.events = annotation.events.filter((event) => event.id !== annotation.editingId); annotation.dirty = true; annotation.editingDirty = false; annotation.editingId = null; $("event-form").hidden = true; renderAnnotationEvents(); });
["start", "end"].forEach((edge) => $(`event-mark-${edge}`).addEventListener("click", () => { $(`event-${edge}`).value = String(Math.min(annotation.record.duration_seconds, Math.floor(($("annotation-audio").currentTime || 0) * 1000) / 1000)); annotation.editVersion += 1; annotation.editingDirty = true; renderAnnotationControls(); }));
$("event-play").addEventListener("click", async () => {
  try { const bounds = eventBounds(), audio = $("annotation-audio"); annotation.stopAt = bounds.end_seconds; audio.currentTime = bounds.start_seconds; await audio.play(); }
  catch (error) { showError(error.message); }
});
function updateAnnotationTime() {
  const current = $("annotation-audio").currentTime || 0, duration = annotation.record?.duration_seconds || 1;
  $("annotation-current-time").textContent = formatTime(current); $("annotation-seek").value = current;
  document.querySelectorAll(".timeline-cursor").forEach((cursor) => { cursor.style.left = `${Math.min(100, current / duration * 100)}%`; });
  if (annotation.stopAt !== null && current >= annotation.stopAt) { $("annotation-audio").pause(); annotation.stopAt = null; }
}
$("annotation-audio").addEventListener("timeupdate", updateAnnotationTime);
$("annotation-seek").addEventListener("input", (event) => { annotation.stopAt = null; $("annotation-audio").currentTime = Number(event.target.value); updateAnnotationTime(); });
$("annotation-save").addEventListener("click", async () => {
  if (!annotation.dirty || annotation.editingDirty || annotation.saving || annotation.uploading) return;
  annotation.editVersion += 1;
  annotation.saving = true; renderAnnotationControls();
  try {
    const record = await api(`/api/annotations/${annotation.selected}/events`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({revision: annotation.record.revision, events: annotation.events.map(editableEvent)})});
    annotation.record = record; annotation.events = structuredClone(record.events); annotation.dirty = false; showError(""); renderAnnotation();
  } catch (error) { showError(error.message); }
  finally { annotation.saving = false; renderAnnotationControls(); }
});
$("annotation-reload").addEventListener("click", async () => {
  if (!annotation.selected || annotation.saving || annotation.uploading || annotation.reloading) return;
  const selected = annotation.selected, editVersion = annotation.editVersion;
  annotation.reloading = true; renderAnnotationControls();
  try {
    const record = await api(`/api/annotations/${selected}`);
    if (selected !== annotation.selected) return;
    if (editVersion !== annotation.editVersion) { showError("载入期间有新的操作，已保留当前内容。需要放弃修改时请再次载入。"); return; }
    annotation.record = record; annotation.events = structuredClone(record.events || []);
    annotation.dirty = false; annotation.editingDirty = false; annotation.editingId = null; $("event-form").hidden = true;
    renderAnnotation(); showError("");
  }
  catch (error) { if (selected === annotation.selected && editVersion === annotation.editVersion) showError(error.message); }
  finally { annotation.reloading = false; renderAnnotationControls(); }
});
$("annotation-cancel").addEventListener("click", async () => {
  try { await api(`/api/annotations/${annotation.selected}/cancel`, {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"}); await refreshAnnotations(); }
  catch (error) { showError(error.message); }
});
window.addEventListener("beforeunload", (event) => { if (annotationPendingEdits()) { event.preventDefault(); event.returnValue = ""; } });
start();

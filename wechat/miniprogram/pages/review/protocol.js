/* Match the desktop export formats without sending scores to the inference service. */
const PAIR_SCHEMA = 'animal-voice-paired-listening-ratings-v1'
const DIMENSIONS = {
  codec: [
    ['naturalness_1_to_5', '自然度'], ['metallic_1_to_5', '金属感']
  ],
  lora: [
    ['naturalness', '自然度'], ['metallic_artifact', '金属感'],
    ['background_contamination', '背景污染'], ['condition_match', '条件符合度']
  ],
  paired: [
    ['semantic_match_1_5', '类别符合'], ['naturalness_1_5', '自然程度'],
    ['control_match_1_5', '控制符合'], ['artifact_absence_1_5', '干净程度']
  ]
}
const quality = [['naturalness', '自然度'], ['speech_contamination', '人声干扰'], ['music_contamination', '音乐干扰']]
const scores = [1, 2, 3, 4, 5]
const preferences = ['', 'A', 'B', 'tie', 'cannot_judge']
const stamp = () => new Date().toISOString()
function fresh() {
  return {person: '', ratings: {}, preferences: {}, reviews: {}}
}
function original(r, bird) {
  return bird ? {begin: 0, end: r.duration, note: ''} : {
    start_seconds: r.start_seconds || 0, end_seconds: r.end_seconds || Math.min(5, Math.floor(r.duration_seconds * 1000) / 1000),
    audio_id: r.audio_id, source_sha256: r.sha256, observed_animal: '', call_type: '', caption: '',
    naturalness: '', speech_contamination: '', music_contamination: '', reviewer: '', target_confirmed: false
  }
}
function range(r, draft, bird) {
  const a = bird ? draft.begin : draft.start_seconds
  const b = bird ? draft.end : draft.end_seconds
  const length = bird ? r.duration : r.duration_seconds
  if (a === '' || b === '' || !(Number(a) >= 0 && Number(a) < Number(b) && Number(b) <= length + 1e-6)) {
    throw Error('请在录音范围内填写起点和终点')
  }
  if (!bird && (b - a < 0.3 || b - a > 5.000001)) throw Error('请选取 0.3 至 5 秒的片段')
  return [Number(a), Number(b)]
}
function judge(r, draft, decision, bird) {
  const d = Object.assign({}, draft, {decision, reviewed_at: stamp()})
  if (bird) {
    const [begin, end] = range(r, d, true)
    return Object.assign(d, {begin, end, parent_begin: +(r.start_seconds + begin).toFixed(6),
      parent_end: +(r.start_seconds + end).toFixed(6)})
  }
  for (const k of ['reviewer', 'caption', 'call_type']) d[k] = d[k].trim()
  for (const k of ['start_seconds', 'end_seconds']) {
    if (d[k] !== '') d[k] = Number.isFinite(+d[k]) ? +d[k] : ''
  }
  d.target_confirmed = decision === 'accept'
  if (d.target_confirmed) {
    range(r, d, false)
    if (r.technical_flags && r.technical_flags.length) throw Error('这段录音未通过技术检查，请选用其他素材')
    if (r.label !== d.observed_animal || !d.call_type) throw Error('请核对目标动物并填写叫声类型')
    if (![4, 5].includes(d.naturalness) || d.speech_contamination !== 0 || d.music_contamination !== 0) {
      throw Error('保留时自然度至少 4 分，人声和音乐干扰均为 0 分')
    }
    if (!d.reviewer || d.caption.length < 8) throw Error('请填写审核人和至少 8 个字符的英文描述')
  }
  return d
}
function quota(r) { return r.split === 'train' ? 10 : 3 }
function group(r) { return r.label + '/' + r.split }
function nextNeeded(rows, reviews, rejected) {
  const counts = {}
  rows.forEach(r => {
    if ((reviews[r.audio_id] || {}).decision === 'accept') counts[group(r)] = (counts[group(r)] || 0) + 1
  })
  const needed = r => !(reviews[r.audio_id] || {}).decision && (counts[group(r)] || 0) < quota(r)
  if (rejected) {
    const i = rows.findIndex(r => !r.first_batch && group(r) === group(rejected) && needed(r))
    if (i >= 0) return i
  }
  return rows.findIndex(needed)
}
function samples(kind, row, mode) {
  if (kind !== 'lora') return row.clips || []
  return row[mode].map((clip, i) => ({
    src: clip.src, slot: 'ABCD'[i], trial_id: [mode, row.group_id, clip.sample_id].join(':')
  }))
}
function complete(kind, row, state, mode) {
  if (!DIMENSIONS[kind]) return Boolean((state.reviews[row.audio_id || row.id] || {}).decision)
  return samples(kind, row, mode).every(c => DIMENSIONS[kind].every(([field]) => {
    const v = (state.ratings[c.trial_id] || {})[field]
    return v === 'na' || scores.includes(v)
  }))
}
function csv(cols, rows) {
  const quote = v => {
    let s = v == null ? '' : String(v)
    if (/^[\s]*[=+@-]/.test(s)) s = "'" + s
    return '"' + s.replace(/"/g, '""') + '"'
  }
  const lines = [cols].concat(rows.map(row => cols.map(key => row[key])))
  return '\ufeff' + lines.map(line => line.map(quote).join(',')).join('\r\n') + '\r\n'
}
function importPairs(data, input) {
  if (!input || input.schema_version !== PAIR_SCHEMA || input.bundle_id !== data.bundle_id) {
    throw Error('请选择当前配对试听的 JSON 备份')
  }
  if (typeof input.rater_id !== 'string' || !input.ratings || !input.preferences) throw Error('评分文件字段缺失')
  const state = fresh()
  state.person = input.rater_id.slice(0, 80)
  data.items.forEach(p => {
    const pref = input.preferences[p.pair_id] || ''
    if (!preferences.includes(pref)) throw Error('配对偏好值有误')
    state.preferences[p.pair_id] = pref
    p.clips.forEach(c => {
      const row = input.ratings[c.trial_id]
      if (!row) throw Error('缺少配对记录')
      const v = {}
      for (const f of data.rating_fields) {
        const val = row[f] == null ? '' : row[f]
        if (val !== '' && !scores.includes(Number(val))) throw Error('评分范围为 1 至 5')
        v[f] = val === '' ? '' : Number(val)
      }
      for (const f of ['notes', 'heard_label']) {
        if (row[f] != null && typeof row[f] !== 'string') throw Error('备注应为文字')
        v[f] = row[f] || ''
      }
      state.ratings[c.trial_id] = v
    })
  })
  return state
}
function exportPairs(data, state, asCsv) {
  const person = state.person.trim()
  if (!person) throw Error('请先填写听评者代号')
  const base = 'listening_' + person.replace(/[^a-zA-Z0-9_-]/g, '_')
  const rows = [], ratings = {}, prefs = {}
  data.items.forEach(p => {
    const pref = state.preferences[p.pair_id] || ''
    prefs[p.pair_id] = pref
    p.clips.forEach(c => {
      const d = state.ratings[c.trial_id] || {}
      const entry = {}
      for (const f of data.rating_fields.concat(['heard_label', 'notes'])) entry[f] = d[f] || ''
      ratings[c.trial_id] = entry
      rows.push(Object.assign({trial_id: c.trial_id, audio_file: c.audio_file, prompt: p.prompt, rater_id: person,
        pair_id: p.pair_id, slot: c.slot, pair_preference: pref}, entry))
    })
  })
  if (asCsv) return [base + '.csv', csv(data.columns, rows)]
  return [base + '.json', JSON.stringify({schema_version: PAIR_SCHEMA, bundle_id: data.bundle_id,
    exported_at_utc: stamp(), rater_id: person, ratings, preferences: prefs, rows}, null, 2)]
}
function exportPanel(kind, data, state, asCsv) {
  const {items} = data
  const file = (name, value) => [name, JSON.stringify(value, null, 2)]
  if (kind === 'paired') return exportPairs(data, state, asCsv)
  if (kind === 'codec') {
    const rows = []
    items.forEach(p => p.clips.forEach(c => rows.push(Object.assign(
      {pair_id: p.pair_id, variant: c.slot}, state.ratings[c.trial_id] || {}
    ))))
    return ['ratings.csv', csv(['pair_id', 'variant', 'naturalness_1_to_5', 'metallic_1_to_5', 'notes'], rows)]
  }
  if (kind === 'lora') {
    const rows = []
    items.forEach(p => ['strength', 'clipping'].forEach(mode => {
      const order = samples(kind, p, mode)
      p[mode].forEach((c, i) => {
        const d = state.ratings[order[i].trial_id] || {}
        const row = {group_id: p.group_id, mode, sample_id: c.sample_id, presentation_position: i + 1, note: d.note || ''}
        DIMENSIONS.lora.forEach(([key]) => { row[key] = d[key] || null })
        rows.push(row)
      })
    }))
    return file('listening_ratings.json', {schema: 'animal-lora-human-ratings-v3', panel_id: data.panel_id,
      participant_id: state.person, exported_at: stamp(), rows})
  }
  const reviews = []
  items.forEach(r => {
    const d = state.reviews[r.audio_id || r.id]
    if (!d || !d.decision) return
    if (kind === 'rare') {
      const record = Object.assign({}, r, d)
      delete record.src
      reviews.push(record)
    } else reviews.push(d)
  })
  if (!reviews.length) throw Error('请先完成一条核听')
  if (kind === 'rare') {
    return file('rare_call_reviews.json', {schema: 'birdcall-human-review-v1', usage: 'review_only',
      inputs: data.inputs, queue_sha256: data.queue_sha256, exported_at: stamp(), reviews})
  }
  return file(kind === 'priority' ? 'human_reviews_priority.json' : 'human_reviews.json',
    {schema: 'generation-quality-human-review-v3', reviews})
}
module.exports = {DIMENSIONS, quality, scores, preferences, fresh, original, range, judge, quota, group, nextNeeded,
  samples, complete, importPairs, exportPanel}

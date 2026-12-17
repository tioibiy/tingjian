const sample = require('../../demo/annotation')
const key = 'annotation:local:v1:' + sample.audio.source_sha256
const columns = ['id', 'start_seconds', 'end_seconds', 'label', 'display_name', 'category', 'source', 'score', 'score_type']

function read() {
  const saved = wx.getStorageSync(key)
  const edited = saved && Array.isArray(saved.events)
  return {
    local: true, id: 'annotation-demo', status: 'completed', filename: '雨中的动物声',
    annotation_mode: 'automatic', audio_url: sample.audio.playback_path,
    channels: sample.channels, sample_rate: sample.sample_rate, duration_seconds: sample.duration_seconds,
    revision: edited ? saved.revision : 0, edited_at: edited ? saved.edited_at : '',
    events: (edited ? saved.events : sample.events).map(e => Object.assign({}, e))
  }
}

function save(record, events) {
  if (read().revision !== record.revision) throw new Error('示例已在其他页面修改，请重新载入')
  const next = {
    events: events.map(e => e.source === 'human'
      ? Object.assign({}, e, { score: null, confidence: null, score_type: 'human_annotation' }) : e),
    revision: record.revision + 1, edited_at: new Date().toISOString()
  }
  wx.setStorageSync(key, next)
  return read()
}

function escapeCsv(value) {
  let text = value == null ? '' : String(value)
  if (/^[=+@-]/.test(text)) text = "'" + text
  return '"' + text.replace(/"/g, '""') + '"'
}

function serialize(record, events, kind) {
  if (kind === 'json') {
    const result = Object.assign({}, record, { events, analysis: sample, human_reviewed: record.revision > 0 })
    return JSON.stringify(result, null, 2) + '\n'
  }
  const lines = events.map(e => columns.map(field => escapeCsv(e[field])).join(','))
  return '\ufeff' + [columns.join(',')].concat(lines).join('\r\n') + '\r\n'
}

module.exports = { read, save, serialize, sample }

const api = require('../../utils/api')
const local = require('./local')
const { assignTracks } = require('../../utils/tracks')

const groups = ['animal', 'environment', 'human', 'music', 'unknown', 'silence']
const groupNames = ['动物', '环境', '人声', '音乐', '未知声音', '静音']
const states = {
  queued: '等待分析', running: '分析中', uploading: '上传中',
  completed: '已完成', cancelled: '已取消', failed: '失败', interrupted: '已中断'
}
const fields = ['id', 'start_seconds', 'end_seconds', 'category', 'label', 'display_name']
const pageSize = 25

function stamp(seconds) {
  const n = Math.round(seconds * 100)
  return Math.floor(n / 6000) + ':' + String(Math.floor(n / 100) % 60).padStart(2, '0') +
    '.' + String(n % 100).padStart(2, '0')
}

function summary(event) {
  const source = event.source === 'human' ? '人工' : event.source === 'activity_heuristic' ? '活动检测' : '模型初稿'
  return {
    id: event.id, name: event.display_name || event.label, category: event.category,
    kind: groupNames[groups.indexOf(event.category)], interval: stamp(event.start_seconds) + ' 至 ' + stamp(event.end_seconds),
    source: source + (typeof event.score === 'number' ? ' · ' + event.score.toFixed(3) : '')
  }
}

// Each category gets a separate track. Reuse the first vacant lane, even for same-label overlaps.
function timeline(events, duration) {
  return groups.map((group, index) => {
    const rows = events.filter(e => e.category === group)
    const lanes = assignTracks(rows.map(e => ({ start: e.start_seconds, end: e.end_seconds })))
    let laneCount = 0
    const clips = rows.map((e, i) => {
      const lane = lanes[i]
      laneCount = Math.max(laneCount, lane + 1)
      const width = (e.end_seconds - e.start_seconds) * 100 / duration
      return {
        id: e.id, name: width > 8 ? (e.display_name || e.label).slice(0, 10) : '',
        x: (e.start_seconds * 100 / duration).toFixed(4),
        w: width.toFixed(4), y: lane * 52 + 4
      }
    })
    return { group, title: groupNames[index], clips, height: laneCount * 52 + 8 }
  }).filter(track => track.clips.length)
}

Page({
  data: {
    groupNames, jobs: [], historyIndex: 0, total: 0, connected: false, busy: '', error: '',
    current: null, ready: false, pending: false, playing: false, elapsed: '0:00.00',
    position: 0, percent: 0, dirty: false, editing: false, draft: null,
    tracks: [], entries: [], count: 0, page: 1, pages: 1, details: false
  },

  onLoad() {
    this._events = []
    this._jobs = []
    this._playToken = 0
    this._pollToken = 0
    this._config = { max_events: 2000 }
    this._setTags(local.sample.tags.map(([display_name, category]) => ({ display_name, category })))
    this.setData({ credits: local.sample.sources })
    this.demo()
  },
  onShow() {
    this._visible = true
    if (api.current().localOnly) {
      this._clearPoll()
      this.setData({connected:false})
      return
    }
    this._schedule()
    if (!this.data.connected) this.connect(true)
  },
  onHide() {
    this._visible = false
    this._clearPoll()
    this.stop()
  },
  onUnload() { this.onHide() },

  _fail(error) {
    const text = error.message || error.errMsg || String(error)
    if (/cancel/i.test(text)) return
    this.setData({ error: text })
    wx.showToast({ title: text.slice(0, 25), icon: 'none' })
  },
  async _run(busy, work) {
    if (this.data.busy) return
    this._clearPoll()
    this.setData({ busy, error: '' })
    try {
      await work()
    } catch (error) {
      this._fail(error)
    } finally {
      this.setData({ busy: '' })
      this._schedule()
    }
  },
  _clearPoll() {
    clearTimeout(this._timer)
    ++this._pollToken
  },
  _schedule() {
    this._clearPoll()
    if (!this._visible || !this.data.pending || this.data.busy) return
    const token = this._pollToken
    this._timer = setTimeout(async () => {
      try {
        const record = await api.get('/annotation/' + this.data.current.id)
        if (token !== this._pollToken) return
        this._display(record)
        this._schedule()
      } catch (error) {
        if (token === this._pollToken) this._fail(error)
      }
    }, 1500)
  },

  _setTags(taxonomy) {
    this._suggestions = taxonomy.concat([
      { display_name: '未知声音', category: 'unknown' }, { display_name: '静音', category: 'silence' }
    ])
    this.setData({ suggestions: this._suggestions.map(e => e.display_name) })
  },
  demo() {
    if (!this._canChange()) return
    this._clearPoll()
    this._display(local.read())
  },
  settings() {
    if (this.data.connected) this.connect()
    else wx.navigateTo({ url: '/pages/connection/index' })
  },
  async connect(quiet) {
    if (this.data.connecting || this.data.busy) return
    this.setData({ connecting: true, error: '' })
    try {
      if (quiet === true) await api.get('/health', 2500)
      const list = await api.get('/annotation')
      const cfg = list.config
      this._config = cfg
      this._jobs = list.jobs
      this._setTags(cfg.taxonomy)
      this.setData({
        connected: true, total: list.total_jobs,
        formats: cfg.formats.join(' / ').toUpperCase(), maxMinutes: cfg.max_duration_seconds / 60,
        maxMB: Math.floor(cfg.max_bytes / 1048576), automatic: cfg.automatic_available
      })
      this._history(this.data.current)
    } catch (error) {
      this.setData({ connected: false })
      if (quiet !== true) this._fail(error)
    } finally {
      this.setData({ connecting: false })
    }
  },
  _history(record) {
    if (record && record.local) record = null
    let index = record ? this._jobs.findIndex(item => item.id === record.id) : -1
    if (record) {
      const item = { id: record.id, filename: record.filename, status: record.status }
      if (index < 0) {
        this._jobs.unshift(item)
        index = 0
      } else this._jobs[index] = item
    }
    this.setData({
      jobs: this._jobs.map((item, i) => (i + 1) + '. ' + item.filename + ' · ' + (states[item.status] || item.status)),
      historyIndex: Math.max(index, 0)
    })
  },
  _display(record) {
    const ready = record.status === 'completed'
    const same = this.data.current && this.data.current.id === record.id
    if (!same) { this.stop(); this._cursor(0) }
    this._events = record.events || []
    const current = Object.assign({}, record)
    delete current.events
    this._history(record)
    this.setData({
      current, ready, pending: ['uploading', 'queued', 'running'].includes(record.status),
      status: states[record.status] || record.status,
      progress: Math.round((record.progress || 0) * 100),
      durationMs: ready ? Math.max(1, Math.round(record.duration_seconds * 1000)) : 1,
      duration: ready ? stamp(record.duration_seconds) : '',
      format: ready ? (record.sample_rate / 1000).toFixed(1) + ' kHz · ' + record.channels + ' 声道' : '',
      manual: record.annotation_mode === 'manual_only',
      dirty: false, editing: false, draft: null, error: ''
    })
    this._render(same ? this.data.page : 1)
    this._guard()
  },
  _guard() {
    const needed = this.data.dirty || this.data.editing
    if (needed && !this._guarded && wx.enableAlertBeforeUnload) {
      wx.enableAlertBeforeUnload({ message: '当前修改尚待保存，退出将丢弃修改。' })
    } else if (!needed && this._guarded && wx.disableAlertBeforeUnload) {
      wx.disableAlertBeforeUnload()
    }
    this._guarded = needed
  },
  _canChange() {
    if (this.data.dirty || this.data.editing) {
      this._fail(new Error('请先应用并保存修改，或重新载入已存标签'))
      return false
    }
    return !this.data.busy
  },
  choose() {
    if (!this._canChange()) return
    this._run('选择录音', async () => {
      const file = await api.chooseAudio()
      if (!file) return
      if (file.size > this._config.max_bytes) throw new Error('文件大小上限为 ' + this.data.maxMB + ' MB')
      this.stop()
      this.setData({ busy: '上传录音' })
      const record = await api.upload('/annotation?filename=' + encodeURIComponent(file.name), file.path, {})
      this.setData({ total: this.data.total + 1 })
      this._display(record)
    })
  },
  select(e) {
    if (!this._canChange()) return
    const item = this._jobs[Number(e.detail.value)]
    this._run('载入录音', async () => this._display(await api.get('/annotation/' + item.id)))
  },
  reload() {
    const load = () => this._run('载入标签', async () => {
      const current = this.data.current
      this._display(current.local ? local.read() : await api.get('/annotation/' + current.id))
    })
    if (!this.data.dirty && !this.data.editing) return load()
    wx.showModal({
      title: '重新载入标签', content: '这会丢弃本页的修改，恢复上次保存的标签。',
      confirmText: '重新载入', success: res => { if (res.confirm) load() }
    })
  },
  restore() {
    if (this.data.busy || !this.data.current.local) return
    wx.showModal({
      title: '恢复示例初稿', content: '时间轴将换回模型初稿。点击保存标签后，本机记录会同步更新。',
      confirmText: '恢复初稿', success: res => {
        if (!res.confirm) return
        this._events = local.sample.events.slice()
        this.setData({ dirty: true })
        this.close()
        this._render(1)
      }
    })
  },
  cancel() {
    this._run('取消分析', async () =>
      this._display(await api.post('/annotation/' + this.data.current.id + '/cancel', {})))
  },

  _cursor(seconds) {
    const duration = (this.data.current && this.data.current.duration_seconds) || 1
    const time = Math.min(Math.max(0, seconds), duration)
    this._seconds = time
    this.setData({ position: Math.round(time * 1000), elapsed: stamp(time), percent: time * 100 / duration })
  },
  stop() {
    ++this._playToken
    this._dragging = false
    if (this.data.playing) { api.stop(); this.setData({ playing: false }) }
  },
  async _play(start, end) {
    this.stop()
    const token = this._playToken
    this._cursor(start)
    this.setData({ playing: true })
    try {
      await api.play(this.data.current.audio_url, start, end, () => {
        if (token === this._playToken) this.setData({ playing: false })
      }, seconds => {
        if (token === this._playToken && !this._dragging && Number.isFinite(seconds)) this._cursor(seconds)
      })
    } catch (error) {
      if (token === this._playToken) { this.stop(); this._fail(error) }
    }
  },
  toggle() {
    if (this.data.playing) return this.stop()
    const duration = this.data.current.duration_seconds
    this._play(this._seconds >= duration - 0.01 ? 0 : this._seconds || 0, duration)
  },
  drag(e) {
    this._dragging = true
    const seconds = Math.min(e.detail.value / 1000, this.data.current.duration_seconds)
    this.setData({ elapsed: stamp(seconds), percent: seconds * 100 / this.data.current.duration_seconds })
  },
  seek(e) {
    this._dragging = false
    const seconds = Math.min(e.detail.value / 1000, this.data.current.duration_seconds)
    if (this.data.playing && seconds < this.data.current.duration_seconds) this._play(seconds, this.data.current.duration_seconds)
    else { this.stop(); this._cursor(seconds) }
  },
  reset() { this.stop(); this._cursor(0) },
  _render(page) {
    this._events.sort((a, b) => a.start_seconds - b.start_seconds || a.end_seconds - b.end_seconds ||
      (a.id === b.id ? 0 : a.id < b.id ? -1 : 1))
    this.setData({
      tracks: timeline(this._events, this.data.current.duration_seconds), count: this._events.length,
      pages: Math.max(1, Math.ceil(this._events.length / pageSize))
    })
    this._showPage(page)
  },
  _showPage(number) {
    const page = Math.max(1, Math.min(this.data.pages, number))
    this.setData({ page, entries: this._events.slice((page - 1) * pageSize, page * pageSize).map(summary) })
  },
  turn(e) {
    this._showPage(this.data.page + Number(e.currentTarget.dataset.step))
    wx.pageScrollTo({ selector: '#event-list', duration: 150 })
  },

  edit(e) {
    if (this.data.busy) return
    if (this.data.editing) return this._fail(new Error('请先应用当前声段或取消编辑'))
    const item = this._events.find(event => event.id === e.currentTarget.dataset.id)
    const duration = this.data.current.duration_seconds
    const start = Math.min(this._seconds || 0, Math.max(0, duration - 0.1))
    if (item) { this.stop(); this._cursor(item.start_seconds) }
    const draft = item ? {
      id: item.id, start: String(item.start_seconds), end: String(item.end_seconds),
      name: item.display_name || item.label, category: groups.indexOf(item.category), source: summary(item).source
    } : {
      id: 'clip-' + Date.now() + '-' + Math.floor(Math.random() * 100000),
      start: String(start), end: String(Math.min(duration, Number((start + 1).toFixed(6)))), name: '', category: 0
    }
    this.setData({ draft, error: '' }, () => wx.pageScrollTo({ selector: '#player', duration: 180 }))
  },
  change(e) {
    const key = e.currentTarget.dataset.field
    let value = e.detail.value
    if (key === 'category') value = Number(value)
    this.setData({ ['draft.' + key]: value, editing: true })
    this._guard()
  },
  mark(e) {
    const key = e.currentTarget.dataset.field
    const time = Math.min(this.data.current.duration_seconds, Math.round((this._seconds || 0) * 1000) / 1000)
    this.setData({ ['draft.' + key]: String(time), editing: true })
    this._guard()
  },
  suggest(e) {
    const choice = this._suggestions[Number(e.detail.value)]
    this.setData({ 'draft.name': choice.display_name, 'draft.category': groups.indexOf(choice.category), editing: true })
    this._guard()
  },
  close() {
    this.setData({ draft: null, editing: false, error: '' })
    this._guard()
  },
  _bounds() {
    const draft = this.data.draft
    const start = Number(draft.start), end = Number(draft.end)
    if (draft.start === '' || draft.end === '' || !(0 <= start && start < end && end <= this.data.current.duration_seconds)) {
      this._fail(new Error('请让开始时间早于结束时间，且两端都落在录音内'))
      return null
    }
    return { start_seconds: start, end_seconds: end }
  },
  preview() {
    const bounds = this._bounds()
    if (bounds) this._play(bounds.start_seconds, bounds.end_seconds)
  },
  apply() {
    if (this.data.busy) return
    const draft = this.data.draft, bounds = this._bounds()
    if (!bounds) return
    const name = draft.name.trim()
    if (!name) return this._fail(new Error('请填写标签名称'))
    if (/[\x00-\x1f]/.test(name)) return this._fail(new Error('标签中请使用可见字符'))
    const previous = this._events.find(e => e.id === draft.id)
    if (!previous && this._events.length >= this._config.max_events) return this._fail(new Error('已达声段数量上限'))
    const item = Object.assign({}, bounds, {
      id: draft.id, display_name: name, label: previous && name === previous.display_name ? previous.label : name,
      category: groups[draft.category], source: 'human'
    })
    if (previous && fields.every(k => previous[k] === item[k])) return this.close()
    this._events = this._events.filter(e => e.id !== item.id).concat(item)
    this.setData({ dirty: true })
    this.close()
    this._render(this.data.page)
  },
  remove() {
    if (this.data.busy) return
    const draft = this.data.draft
    wx.showModal({
      title: '删除声段', content: '保存标签后，此声段将从时间表中移除。', confirmText: '删除',
      success: res => {
        if (!res.confirm) return
        this._events = this._events.filter(e => e.id !== draft.id)
        this.setData({ dirty: true })
        this.close()
        this._render(this.data.page)
      }
    })
  },
  save() {
    if (this.data.editing || !this.data.dirty) return
    this._run('保存标签', async () => {
      if (this.data.current.local) {
        this._display(local.save(this.data.current, this._events))
        wx.showToast({ title: '已存至本机' })
        return
      }
      const events = this._events.map(item => {
        const row = {}
        fields.forEach(k => { row[k] = item[k] })
        return row
      })
      const record = await api.post('/annotation/' + this.data.current.id + '/events', {
        revision: this.data.current.revision, events
      })
      this._display(record)
      wx.showToast({ title: '标签已保存' })
    })
  },
  download(e) {
    if (!this._canChange()) return
    const kind = e.currentTarget.dataset.kind
    const record = this.data.current
    const filename = record.id + '.' + kind
    this._run('导出文件', () => record.local
      ? api.exportFile(filename, local.serialize(record, this._events, kind))
      : api.save(record[kind + '_url'], filename))
  },
  details() { this.setData({ details: !this.data.details }) }
})

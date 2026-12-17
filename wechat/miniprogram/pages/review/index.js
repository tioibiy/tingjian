const api = require('../../utils/api')
const P = require('./protocol')
const TASKS = [
  {key: 'priority', title: '猫狗首批核听', count: '26 段', detail: '建议选段共 83 秒。剔除后会补入同组录音。'},
  {key: 'full', title: '完整原音审核', count: '250 段', detail: '查看原音标签与技术检查结果。'},
  {key: 'rare', title: '稀有鸣叫核听', count: '132 段', detail: '核实警戒和兴奋鸣叫，标记发声区间。'},
  {key: 'soundscape', title: '野外声景试听', count: '2 例', detail: '比较新旧鸟种模型的判断。'},
  {key: 'codec', title: '编解码试听', count: '6 组', detail: '比较原音与重建音频的自然度和金属感。'},
  {key: 'lora', title: '微调强度盲听', count: '62 组', detail: '可切换四版本试听和两版本波形处理试听。'},
  {key: 'paired', title: '配对盲听', count: '48 组', detail: '逐项评分后选出更喜欢的版本。'}
]
const NAMES = {cat: '猫', dog: '狗', train: '训练', validation: '验证', accept: '保留', reject: '剔除',
  match: '符合提示', uncertain: '存疑', 'alarm call': '警戒鸣叫', 'excitement call': '兴奋鸣叫'}
// Keep the frozen A/B order and the two matched stereo waveforms from the public codec panel.
const DEMO = {
  revision: 'pair06-9c2dc9d0-b02ea0cd',
  items: [{
    label: 'dog', duration_seconds: 0.794875283446712, source_id: '107190',
    author: 'praesius', license: 'CC BY 3.0', source_url: 'https://freesound.org/people/praesius/sounds/107190/',
    pair_id: 'pair_06', clips: ['A', 'B'].map(slot => ({
      slot, trial_id: 'pair_06_' + slot, src: '/demo/codec_pair_06_' + slot + '.wav'
    }))
  }]
}
const title = (r, kind, i) => {
  if (kind === 'rare') return r.name + ' · ' + r.source_group + ' · ' + r.csv_row
  if (kind === 'soundscape') return r.title
  if (kind === 'paired') return '配对 ' + (i + 1)
  if (kind === 'lora') return r.description
  if (kind === 'codec') return NAMES[r.label] + ' · ' + r.duration_seconds.toFixed(2) + ' 秒'
  return NAMES[r.label] + ' · ' + NAMES[r.split] + ' · ' + (kind === 'priority' ?
    (r.first_batch ? '首批 ' : '候补 ') + r.group_rank : '#' + r.source_id)
}
function warn(e) {
  wx.showToast({title: e.message || e.errMsg || String(e), icon: 'none', duration: 2600})
}
function scrollTop() { wx.pageScrollTo({scrollTop: 0, duration: 0}) }
const withHint = r => Object.assign({}, r, {hintName: NAMES[r.hint] || ''})
const fields = (dims, row) => dims.map(([key, label]) => ({
  key, label, value: row[key] == null ? '' : row[key],
  choices: key.includes('_contamination') && key !== 'background_contamination' ? [0, 1, 2, 3] : P.scores
}))

Page({
  data: {
    tasks: TASKS, busy: false, kind: '', mode: 'strength', error: '', playing: '', at: 0, saved: true,
    animalOptions: [{key: 'cat', label: '猫'}, {key: 'dog', label: '狗'}, {key: 'other', label: '其他或混合'}],
    prefLabels: ['请选择', 'A', 'B', '无明显差异', '难以判断'],
    filters: [], species: [], filter: 0, sp: 0, row: {}, form: {}, choices: [], total: 0, idx: 0
  },
  onLoad(q) { if (q.kind) this.load(q.kind) },
  onShow() {
    const g = getApp().globalData
    if (g && g.reviewKind) {
      const k = g.reviewKind
      g.reviewKind = ''
      this.load(k)
    }
  },
  onHide() { this.stop() },
  onUnload() { this.stop() },
  open(e) { this.load(e.currentTarget.dataset.kind) },
  async load(kind) {
    let demo = kind === 'demo'
    if (demo) kind = 'codec'
    const task = TASKS.find(t => t.key === kind)
    if (!task) return
    const token = this.request = {}
    this.stop()
    this.setData({busy: true, error: '', kind: ''})
    try {
      let data = DEMO
      if (!demo) {
        try { data = await api.get('/review/' + kind) }
        catch (err) {
          if (kind !== 'codec') throw err
          demo = true
        }
      }
      if (token !== this.request) return
      this.panel = data
      this.storageKey = 'listening:' + kind + ':' + data.revision
      let saved = true
      try { this.state = wx.getStorageSync(this.storageKey) || P.fresh() }
      catch (_) { this.state = P.fresh(); saved = false }
      const groups = kind === 'rare' ? Array.from(new Set(data.items.map(r => r.source_group))) : []
      const filters = ['全部来源', '每段原录音首条'].concat(groups)
      this.setData({kind, task, demo, mode: 'strength', saved, person: this.state.person,
        filters, filter: 0, sp: 0, refs: (data.refs || []).map(withHint), metrics: data.metrics || {},
        isBlind: !!P.DIMENSIONS[kind], isPet: kind === 'priority' || kind === 'full'})
      this.filterRows()
      scrollTop()
    } catch (err) {
      if (token === this.request) this.setData({error: err.message || '加载失败，请检查工作台连接', kind: ''})
    } finally {
      if (token === this.request) this.setData({busy: false})
    }
  },
  back() {
    this.request = null
    this.stop()
    this.setData({kind: '', busy: false, error: ''})
    scrollTop()
  },
  persist() {
    try {
      wx.setStorageSync(this.storageKey, this.state)
      if (!this.data.saved) this.setData({saved: true})
    } catch (err) { this.setData({saved: false}) }
  },
  filterRows() {
    const {kind, mode, filter, filters, sp} = this.data
    let list = this.panel.items
    if (kind === 'rare') {
      if (filter === 1) list = list.filter(r => r.first_parent)
      if (filter >= 2) list = list.filter(r => r.source_group === filters[filter])
      const species = ['全部鸟种'].concat(Array.from(new Set(list.map(r => r.name))))
      this.setData({species})
      if (sp) list = list.filter(r => r.name === species[sp])
    }
    this.list = list
    const index = kind === 'priority' ? P.nextNeeded(list, this.state.reviews)
      : list.findIndex(r => !P.complete(kind, r, this.state, mode))
    this.display(Math.max(0, index))
  },
  changeFilter(e) {
    if (e.currentTarget.dataset.key === 'filter') this.setData({filter: +e.detail.value, sp: 0})
    else this.setData({sp: +e.detail.value})
    this.filterRows()
  },
  display(idx) {
    if (idx < 0 || idx >= this.list.length) return
    this.stop()
    const {kind, mode, isBlind, isPet} = this.data
    const r = this.list[idx]
    const row = withHint(r)
    row.title = title(r, kind, idx)
    row.length = (r.duration || r.duration_seconds || 0).toFixed(3)
    row.flags = (r.technical_flags || []).join('、')
    row.labels = (r.call_labels || []).join('、')
    const defaults = isBlind || kind === 'soundscape' ? {} : P.original(r, !isPet)
    const form = Object.assign(defaults, this.state.reviews[r.audio_id || r.id] || {})
    this.setData({idx, total: this.list.length, row, form, at: 0, position: 0,
      result: NAMES[form.decision] || '待核听', petScores: isPet ? fields(P.quality, form) : [],
      preference: P.preferences.indexOf(this.state.preferences[r.pair_id] || ''),
      samples: this.showSamples(r, kind, mode)})
    this.progress()
  },
  showSamples(r, kind, mode) {
    return P.samples(kind, r, mode).map(c => {
      const d = this.state.ratings[c.trial_id] || {}
      return {src: c.src, id: c.trial_id, slot: c.slot, heard: d.heard_label || '',
        note: d.notes || d.note || '', scores: fields(P.DIMENSIONS[kind], d)}
    })
  },
  progress() {
    const {kind, mode} = this.data
    if (kind === 'soundscape') {
      this.setData({choices: this.list.map(r => r.title)})
      return
    }
    const isComplete = r => P.complete(kind, r, this.state, mode)
    const choices = this.list.map((r, i) => (isComplete(r) ? '✓ ' : '') +
      (kind === 'lora' ? (i + 1) + ' · ' : '') + title(r, kind, i))
    let stat = '已完成 ' + this.panel.items.filter(isComplete).length + ' / ' + this.panel.items.length
    if (kind === 'priority') {
      const groups = this.list.filter(x => x.group_rank === 1)
      stat = '已保留  ' + groups.map(g => {
        const n = this.list.filter(x => P.group(x) === P.group(g) &&
          (this.state.reviews[x.audio_id] || {}).decision === 'accept').length
        return NAMES[g.label] + NAMES[g.split] + ' ' + n + '/' + P.quota(g)
      }).join('   ')
    }
    this.setData({choices, stat})
  },
  step(e) { this.display(this.data.idx + Number(e.currentTarget.dataset.step)); scrollTop() },
  jump(e) { this.display(+e.detail.value) },
  todo() {
    const {idx, kind, mode} = this.data
    for (let n = 1; n <= this.list.length; n++) {
      const i = (idx + n) % this.list.length
      if (!P.complete(kind, this.list[i], this.state, mode)) {
        this.display(i)
        scrollTop()
        return
      }
    }
    warn('本组已完成')
  },
  stop() {
    this.playToken = null
    api.stop()
    if (this.data.playing) this.setData({playing: ''})
  },
  async play(e) {
    const {src, clip, ref} = e.currentTarget.dataset
    const {row, form, kind} = this.data
    const key = src || (clip ? 'clip' : 'full')
    if (this.data.playing === key) { this.stop(); return }
    this.stop()
    const token = this.playToken = {}
    const finish = () => {
      if (token === this.playToken) { this.playToken = null; this.setData({playing: ''}) }
    }
    try {
      const [a, b] = clip ? P.range(row, form, kind === 'rare') : [0, undefined]
      this.setData({playing: key})
      await api.play(src || row.src, a, b, finish, t => {
        if (token === this.playToken && !ref && !src) this.setData({at: +t.toFixed(2), position: Math.round(t * 1000)})
      })
    } catch (err) { finish(); warn(err) }
  },
  seek(e) {
    this.stop()
    this.setData({at: e.detail.value / 1000, position: +e.detail.value})
  },
  fromCursor() {
    const {row, at} = this.data
    if (at >= (row.duration || row.duration_seconds)) return warn('请向前移动游标')
    if (this.data.playing === 'cursor') { this.stop(); return }
    this.stop()
    const token = this.playToken = {}
    this.setData({playing: 'cursor'})
    const finish = () => { if (token === this.playToken) this.setData({playing: ''}) }
    Promise.resolve(api.play(row.src, +at, undefined, finish, t => {
      if (token === this.playToken) this.setData({at: +t.toFixed(2), position: Math.round(t * 1000)})
    })).catch(e => { finish(); warn(e) })
  },
  mark(e) {
    const key = e.currentTarget.dataset.key
    const v = ['clip', 'full', 'cursor'].includes(this.data.playing) ? api.currentTime() : this.data.at
    this.edit({[key]: +v.toFixed(3)})
  },
  restore() {
    const {kind, row} = this.data
    const d = P.original(row, kind === 'rare')
    this.edit(kind === 'rare' ? {begin: d.begin, end: d.end} : {start_seconds: d.start_seconds, end_seconds: d.end_seconds})
  },
  input(e) {
    const {key, value} = e.currentTarget.dataset
    this.edit({[key]: value === undefined ? e.detail.value : value})
  },
  edit(change) {
    const {form, row, kind, isPet} = this.data
    const d = Object.assign({}, form, change)
    const id = row.audio_id || row.id
    delete d.reviewed_at
    if (kind === 'rare' && d.decision) {
      try { Object.assign(d, P.judge(row, d, d.decision, true)) }
      catch (_) { delete d.decision }
    } else {
      delete d.decision
      if (isPet) d.target_confirmed = false
    }
    this.state.reviews[id] = d
    this.setData({form: d, result: NAMES[d.decision] || '草稿', petScores: isPet ? fields(P.quality, d) : []})
    this.persist()
    if (d.decision !== form.decision) this.progress()
  },
  decide(e) {
    const decision = e.currentTarget.dataset.vote
    const {kind, row, form} = this.data
    const id = row.audio_id || row.id
    try {
      if (!decision) this.edit({decision: ''})
      else {
        const saved = P.judge(row, form, decision, kind === 'rare')
        this.state.reviews[id] = saved
        this.persist()
        this.setData({form: saved, result: NAMES[decision]})
        this.progress()
        if (kind === 'priority') {
          const next = P.nextNeeded(this.list, this.state.reviews, decision === 'reject' ? row : null)
          if (next >= 0) { this.display(next); scrollTop() }
          else warn('首批已完成，可导出核听记录')
        }
      }
    } catch (err) { warn(err) }
  },
  modeChange(e) {
    this.setData({mode: e.currentTarget.dataset.mode})
    this.display(this.data.idx)
  },
  rate(e) {
    const {key, id, value} = e.currentTarget.dataset
    const ratings = this.state.ratings
    const d = ratings[id] || {}
    if (value === undefined) d[key] = e.detail.value
    else d[key] = d[key] === value ? '' : value
    ratings[id] = d
    this.persist()
    if (value !== undefined) {
      const {row, mode, kind} = this.data
      this.setData({samples: this.showSamples(row, kind, mode)})
      this.progress()
    }
  },
  personChange(e) {
    this.state.person = e.detail.value
    this.persist()
  },
  prefer(e) {
    const i = +e.detail.value
    this.state.preferences[this.data.row.pair_id] = P.preferences[i]
    this.setData({preference: i})
    this.persist()
  },
  async exportFile(e) {
    try {
      const [name, data] = P.exportPanel(this.data.kind, this.panel, this.state, e.currentTarget.dataset.type === 'csv')
      await api.exportFile(this.data.demo ? 'ratings_preview.csv' : name, data)
    } catch (err) { warn(err) }
  },
  replacePairState(state, key) {
    wx.showModal({title: '替换当前配对评分？', content: '已导出的备份会保留。', success: res => {
      if (res.confirm && key === this.storageKey && this.data.kind === 'paired') {
        this.state = state
        this.setData({person: state.person})
        this.persist()
        this.filterRows()
      }
    }})
  },
  resetPairs() { this.replacePairState(P.fresh(), this.storageKey) },
  importPairs() {
    const key = this.storageKey, panel = this.panel
    wx.chooseMessageFile({count: 1, type: 'file', extension: ['json'], success: res => {
      const f = res.tempFiles[0]
      if (f.size > 1024 * 1024) return warn('备份文件过大')
      wx.getFileSystemManager().readFile({filePath: f.path, encoding: 'utf8', fail: warn, success: io => {
        try { this.replacePairState(P.importPairs(panel, JSON.parse(io.data.replace(/^\uFEFF/, ''))), key) }
        catch (err) { warn(err) }
      }})
    }, fail: e => { if (!/cancel/.test(e.errMsg)) warn(e) }})
  }
})

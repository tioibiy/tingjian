const api = require('../../utils/api')

function time(value) {
  const hundredths = Math.round(value * 100)
  return Math.floor(hundredths / 6000) + ':' +
    String(Math.floor(hundredths / 100) % 60).padStart(2, '0') + '.' +
    String(hundredths % 100).padStart(2, '0')
}

function selection(start, duration) {
  const end = Math.min(start + 5, duration)
  return {
    start, startText: String(start), range: time(start) + ' 至 ' + time(end),
    ticks: Math.round(start * 10), length: (end - start).toFixed(2),
    played: 0, position: time(start)
  }
}

Page({
  data: {
    q: '', term: '', page: 1, pages: 0, total: 0, status: '', message: '', items: [],
    selected: null, error: '', busy: false, reading: '', playing: false, saving: false
  },
  onLoad() {
    this._request = 0
    this._choice = 0
    this._audio = 0
  },
  onShow() {
    this._visible = true
    if (this.data.status !== 'ready' || this.data.busy) this.load(this.data.page, this.data.term)
  },
  onHide() {
    this._visible = false
    this._request++
    this._choice++
    clearTimeout(this._poll)
    this.stop()
    this.setData({ reading: '' })
  },
  onUnload() { this.onHide() },
  fail(e) {
    const message = e.message || e.errMsg || String(e)
    if (this._visible && !/cancel/i.test(message)) this.setData({ error: message })
  },
  async load(page, term, refresh) {
    clearTimeout(this._poll)
    const request = ++this._request
    this._choice++
    this.stop()
    this.setData({ busy: true, term, error: '', selected: null, reading: '' })
    try {
      const result = await api.get('/china?page=' + page + '&q=' + encodeURIComponent(term) + (refresh ? '&refresh=1' : ''))
      if (request !== this._request) return
      const { page: current, pages, total, status, message, items } = result
      this.setData({ page: current, pages, total, status, message, items, busy: false })
      if (status === 'indexing') this._poll = setTimeout(() => this.load(page, term), 1500)
    } catch (e) {
      if (request !== this._request) return
      this.setData({ busy: false, items: [], message: '', status: 'error' })
      this.fail(e)
    }
  },
  enter(e) { this.setData({ q: e.detail.value }) },
  search() { this.load(1, this.data.q.trim()) },
  clear() { this.setData({ q: '' }); this.load(1, '') },
  refresh() { this.load(1, this.data.q.trim(), true) },
  turn(e) {
    const page = this.data.page + Number(e.currentTarget.dataset.step)
    if (this.data.busy || page < 1 || page > this.data.pages) return
    this.load(page, this.data.term)
    wx.pageScrollTo({ scrollTop: 0, duration: 150 })
  },
  async choose(e) {
    const item = this.data.items[e.currentTarget.dataset.index]
    if (!item || this.data.busy) return
    const choice = ++this._choice
    this.stop()
    this.setData({ selected: null, reading: item.id, error: '' })
    try {
      const info = await api.get('/china/' + item.id + '/info')
      if (choice !== this._choice) return
      this.setData({
        selected: item, duration: info.duration, durationText: time(info.duration),
        maxTicks: Math.floor((info.duration - 0.05) * 10),
        rate: info.sampleRate / 1000, ...selection(0, info.duration)
      })
    } catch (e) {
      if (choice === this._choice) this.fail(e)
    } finally {
      if (choice === this._choice) {
        this.setData({ reading: '' })
        wx.pageScrollTo({ scrollTop: 0, duration: 150 })
      }
    }
  },
  move(e) {
    this.stop()
    this.setData({ ...selection(e.detail.value / 10, this.data.duration), error: '' })
  },
  typeStart(e) {
    this.stop()
    this.setData({ startText: e.detail.value, error: '' })
  },
  applyStart() {
    const start = Number(this.data.startText)
    if (!this.data.startText.trim() || !Number.isFinite(start) || start < 0 || start > this.data.duration - 0.05) {
      this.setData({ error: '请填写有效起点，录音末尾至少保留 0.05 秒。' })
      return false
    }
    this.setData({ ...selection(start, this.data.duration), error: '' })
    return true
  },
  path() {
    return '/china/' + this.data.selected.id + '/clip.wav?start=' + encodeURIComponent(String(this.data.start))
  },
  stop() {
    this._audio++
    if (this.data.playing) {
      api.stop()
      this.setData({ playing: false })
    }
  },
  async listen() {
    if (this.data.playing) { this.stop(); return }
    if (!this.data.selected || !this.applyStart()) return
    const id = ++this._audio
    const start = this.data.start
    this.setData({ playing: true })
    try {
      await api.play(this.path(), 0, undefined, () => {
        if (id === this._audio) this.setData({ playing: false })
      }, elapsed => {
        if (id === this._audio) this.setData({
          played: Math.min(100, Math.round(100 * elapsed / this.data.length)),
          position: time(Math.min(start + elapsed, this.data.duration))
        })
      })
    } catch (e) {
      if (id === this._audio) { this.setData({playing:false}); this.fail(e) }
    }
  },
  async save() {
    if (this.data.saving || !this.data.selected || !this.applyStart()) return
    this.stop()
    this.setData({ saving: true })
    try {
      const name = this.data.selected.name.replace(/\.[^.]+$/, '').replace(/[^\w.\u3400-\u9fff-]/g, '_')
      await api.save(this.path(), name.slice(0, 60) + '_' + this.data.start + 's.wav')
    } catch (e) { this.fail(e) } finally { this.setData({ saving: false }) }
  },
  identify() {
    if (!this.data.selected || !this.applyStart()) return
    this.stop()
    const app = getApp()
    app.pendingAudio = { path: this.path(), kind: 'bird', name: this.data.selected.name + ' · ' + this.data.range }
    wx.switchTab({ url: '/pages/identify/index', fail: e => { app.pendingAudio = null; this.fail(e) } })
  }
})

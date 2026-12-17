const api = require('../../utils/api')
const { records, coverage } = require('../../demo/records')
const { readAudio, waveform, RECORDER_OPTIONS, modelAudio } = require('../../utils/petAudio')
const { predict } = require('../../utils/petModel')
const birdRecorder = { duration: 5000, sampleRate: 44100, numberOfChannels: 1,
  encodeBitRate: 128000, format: 'mp3' }
const animals = [
  { key: 'bird', name: '鸟鸣', detail: '鸟种与鸣叫类型' },
  { key: 'cat', name: '猫叫', detail: '猫叫的采集情境' },
  { key: 'dog', name: '犬吠', detail: '声音的唤醒度与效价' }
]
const models = [{ key: 'soundscape', name: '野外声景' }, { key: 'original', name: '单鸟原版' }]
const breeds = [{ key: 'husky', name: '哈士奇' }, { key: 'shiba', name: '柴犬' }]
const demoNames = { bird: '林间鸟鸣', cat: '家猫叫声', husky: '哈士奇', shiba: '柴犬' }
const busy = row => row && ['queued', 'running'].includes(row.status)
const keyOf = (animal, breed) => animal === 'dog' ? breed : animal
const seconds = n => typeof n === 'number' ? n.toFixed(2) + ' 秒' : ''
const errorText = e => (e && (e.message || e.errMsg)) || '连接出现问题，请稍后重试。'
const percent = v => v < .0001 ? '< 0.01%' : (v * 100).toFixed(v > .999 ? 4 : 2) + '%'

function demoSource(key) {
  const row = records[key]
  return { type: 'demo', key, name: demoNames[key] + '示例', path: row.audio_url,
    duration: seconds(row.audio_info.duration_seconds), bars: row.audio_info.waveform, credit: row.audio_info.source.credit }
}
function summaryOf(row) {
  return (row.result && row.result.summary || []).map(group => ({
    ...group,
    thresholdText: typeof group.threshold === 'number' ? percent(group.threshold) : '',
    scores: group.scores.slice().sort((a, b) => b.score - a.score).map(item => ({
      ...item, width: Math.max(.5, Math.min(100, item.score * 100)), text: percent(item.score)
    }))
  }))
}
function historyOf(rows) {
  return rows.map(row => {
    const date = new Date(row.created_at)
    const two = value => ('0' + value).slice(-2)
    const time = [two(date.getMonth() + 1), two(date.getDate())].join('/') + ' ' +
      [two(date.getHours()), two(date.getMinutes())].join(':')
    const detail = row.result ? row.result.summary.map(item => item.label).join(' · ') : row.message
    return { id: row.id, title: row.title, time, detail }
  })
}

Page({
  data: {
    animals, breeds, models, animal: 'bird', breed: 'husky', model: 'soundscape',
    connection: 'checking', source: demoSource('bird'), playing: false,
    recording: false, recordTime: '0.0', progress: 0, loading: false, status: '',
    result: null, summary: [], history: [], moreHistory: false, showCoverage: false,
    coverage, filtered: coverage, search: '', error: ''
  },
  onLoad() {
    this.version = 0
    this.syncId = 0
  },
  onShow() {
    this.visible = true
    const app = getApp()
    const pending = app.pendingAudio
    if (pending) {
      app.pendingAudio = null
      this.reset({ animal: pending.kind, breed: pending.breed || 'husky',
        source: { type: 'incoming', name: pending.name || '生成录音', path: pending.path } })
    }
    const version = this.version
    this.sync().then(ok => {
      if (!ok || version !== this.version || !this.visible) return
      if (pending) this.analyse()
      else if (this.currentId) this.poll(this.currentId, version)
    })
  },
  onPullDownRefresh() {
    this.sync().then(() => {
      if (this.currentId && this.data.connection === 'online') this.poll(this.currentId, this.version)
    }).finally(() => wx.stopPullDownRefresh())
  },
  onHide() {
    this.visible = false
    this.syncId++
    clearTimeout(this.nextPoll)
    api.stop()
    if (this.localVersion === this.version) {
      this.version++
      this.setData({ loading: false, status: '' })
    }
    if (this.data.recording) {
      this.discard = true
      this.stopRecording()
    }
  },
  onUnload() {
    this.onHide()
    clearInterval(this.timer)
    if (this.recorder) {
      if (this.recorder.offStop) this.recorder.offStop(this.onRecorded)
      if (this.recorder.offError) this.recorder.offError(this.onRecordError)
    }
  },
  async sync() {
    const id = ++this.syncId
    try {
      const res = await api.get('/identify', 6000)
      if (this.syncId !== id) return false
      this.setData({ connection: 'online', history: historyOf(res.jobs), coverage: res.coverage,
        filtered: this.filterRows(res.coverage, this.data.search) })
      return true
    } catch (e) {
      if (this.syncId === id) {
        this.setData({ connection: 'offline', history: [] })
        if (this.currentId) this.setData({ loading: false, status: '', error: '连接已断开，重新连接后可在最近识别中查看结果。' })
      }
      return false
    }
  },
  reset(patch) {
    api.stop()
    clearTimeout(this.nextPoll)
    this.currentId = ''
    this.version++
    this.setData({ result: null, summary: [], loading: false, status: '', error: '',
      playing: false, progress: 0, ...patch })
  },
  changeAnimal(e) {
    const animal = e.currentTarget.dataset.key
    if (animal === this.data.animal || this.data.recording || this.data.loading) return
    const current = this.data.source
    const source = current.type === 'demo' ? demoSource(keyOf(animal, this.data.breed)) : current
    this.reset({ animal, source, showCoverage: false })
  },
  switchOption(e) {
    if (this.data.recording || this.data.loading) return
    const key = e.currentTarget.dataset.key
    if (this.data.animal === 'dog' && key !== this.data.breed) {
      this.reset({ breed: key, source: this.data.source.type === 'demo' ? demoSource(key) : this.data.source })
    } else if (this.data.animal === 'bird' && key !== this.data.model) {
      this.reset({ model: key })
    }
  },
  useDemo() {
    if (this.data.recording || this.data.loading) return
    this.reset({ source: demoSource(keyOf(this.data.animal, this.data.breed)) })
  },
  async play() {
    if (this.data.recording) return
    if (this.data.playing) { api.stop(); this.setData({ playing: false, progress: 0 }); return }
    const version = this.version
    this.setData({ playing: true, progress: 0 })
    try {
      await api.play(this.data.source.path, 0, undefined, () => {
        if (version === this.version) this.setData({ playing: false, progress: 0 })
      }, time => {
        const length = parseFloat(this.data.source.duration)
        if (version === this.version && length) this.setData({ progress: 48 * time / length })
      })
    } catch (e) {
      if (version === this.version) this.setData({ playing: false, progress: 0, error: errorText(e) })
    }
  },
  async choose() {
    if (this.data.recording || this.data.loading) return
    const version = this.version
    api.stop()
    try {
      const file = await api.chooseAudio()
      if (!file || this.version !== version) return
      if (file.size > 30 * 1024 * 1024) throw new Error('请选择30 MB以内的录音。')
      this.reset({ source: { ...file, type: 'local' } })
    } catch (e) {
      if (this.version === version && !/cancel|取消/i.test(errorText(e))) this.setData({ error: errorText(e) })
    }
  },
  record() {
    if (this.data.loading || this.requesting) return
    if (this.data.recording) { this.stopRecording(); return }
    api.stop()
    const version = this.version
    this.requesting = true
    wx.authorize({
      scope: 'scope.record',
      success: () => {
        if (!this.visible || version !== this.version || this.data.loading) return
        if (!this.recorder) {
          this.recorder = wx.getRecorderManager()
          this.recorder.onStop(this.onRecorded)
          this.recorder.onError(this.onRecordError)
        }
        this.discard = false
        this.setData({ recording: true, recordTime: '0.0', error: '' })
        const start = Date.now()
        this.timer = setInterval(() => {
          this.setData({ recordTime: Math.min(5, (Date.now() - start) / 1000).toFixed(1) })
        }, 100)
        try {
          const options = this.data.animal === 'bird' ? birdRecorder : RECORDER_OPTIONS
          this.recordFormat = options.format
          this.recorder.start({ ...options })
        } catch (e) { this.onRecordError() }
      },
      fail: () => { this.setData({ error: '在小程序设置里授权麦克风后即可录音，也可以从聊天中选择声音文件。' }) },
      complete: () => { this.requesting = false }
    })
  },
  stopRecording() {
    clearInterval(this.timer)
    if (this.recorder) this.recorder.stop()
  },
  onRecorded(res) {
    clearInterval(this.timer)
    this.setData({ recording: false })
    if (this.discard) return
    if (res.duration < (this.recordFormat === 'wav' ? 200 : 100) || !res.tempFilePath) {
      this.setData({ error: '这段录音太短，请重新录制。' })
      return
    }
    this.reset({ source: { name: '现场录音.' + this.recordFormat, type: 'local', path: res.tempFilePath,
      duration: seconds(res.duration / 1000) } })
  },
  onRecordError() {
    clearInterval(this.timer)
    this.setData({ recording: false, error: '录音中断，请检查麦克风权限或选择已有录音。' })
  },
  async analyseOnDevice() {
    const { source, animal, breed, recording, loading } = this.data
    if (!this.visible || loading || recording || animal === 'bird' ||
        (source.type !== 'local' && source.type !== 'demo')) return
    this.reset({ loading: true, status: '正在本机分析' })
    const version = this.version
    this.localVersion = version
    const key = keyOf(animal, breed)
    const started = new Date()
    try {
      const { samples, sampleRate } = await readAudio(source.path)
      if (this.version !== version || !this.visible) return
      const input = modelAudio(samples, sampleRate, key)
      const result = predict(input.samples, input.sampleRate, key)
      const request = { animal, breed: animal === 'dog' ? breed : null,
        model: 'animal-context-acoustic-83-v1', model_sample_rate: input.sampleRate, filename: source.name }
      const info = { duration_seconds: samples.length / sampleRate, sample_rate: sampleRate,
        channels: 1, waveform: waveform(samples) }
      if (source.type === 'demo') {
        request.example = key
        info.source = records[key].audio_info.source
      }
      this.showResult({ id: 'device-' + key + '-' + started.getTime(), kind: 'recognize',
        status: 'completed', offline: true, device: true, title: source.name,
        created_at: started.toISOString(), finished_at: new Date().toISOString(),
        request, audio_info: info, result })
    } catch (e) {
      if (this.version === version) {
        this.setData({ loading: false, status: '', error: (e && (e.message || e.errMsg)) || '本机分析失败，请重新录音。' })
      }
    } finally {
      if (this.localVersion === version) this.localVersion = null
    }
  },
  previewDemo() {
    if (this.data.loading || this.data.recording || this.data.source.type !== 'demo') return
    this.reset({})
    this.showResult(records[this.data.source.key])
  },
  async analyse() {
    if (this.data.loading || this.data.recording) return
    const { source, animal, breed, model } = this.data
    if (this.data.connection !== 'online') {
      if (source.type === 'demo' && !(animal === 'bird' && model === 'original')) return this.previewDemo()
      if (source.type === 'local' && animal !== 'bird') return this.analyseOnDevice()
    }
    this.reset({})
    const version = this.version
    this.setData({ loading: true, status: '正在连接识别服务' })
    const body = { animal, model, filename: source.name }
    if (animal === 'dog') body.breed = breed
    try {
      if (source.type === 'demo') body.example = source.key
      if (source.type === 'incoming') body.source = source.path
      if (source.type === 'history') body.reuse = source.id
      const row = source.type === 'local' ? await api.upload('/identify', source.path, body)
        : await api.post('/identify', body)
      if (version !== this.version) return
      this.setData({ connection: 'online' })
      this.follow(row, version)
    } catch (e) {
      if (version === this.version) {
        this.setData({ loading: false, status: '', error: errorText(e) })
        this.sync()
      }
    }
  },
  async poll(id, version) {
    clearTimeout(this.nextPoll)
    if (!this.visible || version !== this.version) return
    try {
      const row = await api.get('/identify/' + id, 6000)
      if (version === this.version) this.follow(row, version)
    } catch (e) {
      if (version === this.version) this.setData({ loading: false, status: '', error: errorText(e) })
    }
  },
  follow(row, version) {
    if (busy(row)) {
      this.currentId = row.id
      this.setData({ loading: true, status: row.message || '正在识别' })
      if (this.visible) this.nextPoll = setTimeout(() => this.poll(row.id, version), 900)
      return
    }
    this.currentId = ''
    this.showResult(row)
    this.sync()
  },
  showResult(row) {
    const info = row.audio_info || {}
    if (row.status !== 'completed') {
      this.setData({ loading: false, error: row.message || '这次识别已中断，请重试。', status: '' })
      return
    }
    this.setData({ loading: false, result: row, status: '', summary: summaryOf(row), error: '',
      'source.bars': info.waveform || [], 'source.duration': seconds(info.duration_seconds),
      'source.credit': info.source ? info.source.credit : '' },
    () => { if (this.visible) wx.pageScrollTo({ selector: '#analysis', duration: 260 }) })
  },
  async openHistory(e) {
    if (this.data.recording || this.data.loading) return
    this.reset({})
    const version = this.version
    try {
      const row = await api.get('/identify/' + e.currentTarget.dataset.id)
      if (version !== this.version) return
      const req = row.request
      this.setData({ animal: req.animal, breed: req.breed || 'husky',
        model: req.animal === 'bird' && req.model === 'original' ? 'original' : 'soundscape',
        source: { type: 'history', id: row.id, name: row.title, path: row.audio_url } })
      this.follow(row, version)
    } catch (e) { if (version === this.version) this.setData({ error: errorText(e) }) }
  },
  async save(e) {
    const row = this.data.result
    const record = e.currentTarget.dataset.kind === 'record'
    try {
      if (row.offline && record) await api.exportFile((row.device ? row.id : this.data.source.key) + '.json', JSON.stringify(row, null, 2))
      else if (record) await api.save(row.record_url, row.id + '.json')
      else await api.save(row.audio_url, row.id + '.' + row.audio_extension)
    } catch (e) { wx.showToast({ title: errorText(e), icon: 'none' }) }
  },
  filterRows(rows, search) {
    const q = search.trim().toLowerCase()
    return rows.filter(row => (row.name + row.latin + row.types).toLowerCase().includes(q))
  },
  searchBirds(e) {
    const search = e.detail.value
    this.setData({ search, filtered: this.filterRows(this.data.coverage, search) })
  },
  toggleCoverage() { this.setData({ showCoverage: !this.data.showCoverage }) },
  toggleHistory() { this.setData({ moreHistory: !this.data.moreHistory }) },
  connection() { wx.navigateTo({ url: '/pages/connection/index' }) },
  library() { wx.navigateTo({ url: '/pages/china/index' }) }
})

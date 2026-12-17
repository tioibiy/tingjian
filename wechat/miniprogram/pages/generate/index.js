const api = require('../../utils/api')
const root = '/generation'
const status = {
  completed: '已完成', running: '生成中', queued: '排队中', failed: '生成失败',
  interrupted: '已中断', cancelled: '已取消'
}
const flags = {
  near_full_scale_samples: '部分采样接近满幅',
  out_of_nominal_range: '采样超出标准幅度',
  silent_or_very_quiet_audio: '整体音量偏低'
}
const kinds = ['猫叫情境', '犬叫评分', '猫叫标签', '多动物']
const descriptions = [
  '按采集时的情境生成猫叫。每次可用同一个种子生成训练前后的两段声音。',
  '唤醒度表示活跃程度，效价表示人听到犬叫时感知的正负倾向。',
  '试验模型采用原作者的行为与情绪标签，每类用 4 段猫叫训练。适合比较听感。',
  '从 13 种声音中选择，补充节奏或强弱变化。长音频会占用更多显存。'
]
const profiles = ['main', 'pilot', 'strength']
const choices = {
  variant: {trained: '条件模型', base: '基础模型', both: '训练前后各一段'},
  strength: {'1': '1 · 完整微调', '0.5': '0.5', '0.25': '0.25', '0': '0 · 关闭微调'},
  output_mode: {safe: '保留波形', legacy: '旧版截断'}
}
const formLabels = {
  context: '采集情境', emotion: '声音标签', breed: '犬种', arousal: '唤醒度', valence: '效价',
  label: '动物', scenario: '发声方式', variant: '模型', strength: '微调强度', output_mode: '波形处理'
}
const fields = [['context'], ['breed', 'arousal', 'valence'], ['emotion'], ['label', 'scenario']]
const baseForm = {
  context: 'B', emotion: 'Happy', breed: 'husky', arousal: 'Medium', valence: 'Neutral',
  label: 'songbird', scenario: 'single', variant: 'trained', strength: '1', output_mode: 'safe',
  duration_seconds: '5', seed: '101', description: ''
}
function formData(config, kind, form) {
  if (!config) return {}
  const all = Object.assign({}, choices, {
    context: config.cat_contexts, emotion: config.cat_emotions, breed: config.breeds,
    arousal: config.arousal, valence: config.valence, label: config.labels, scenario: config.scenarios
  })
  const keys = fields[kind].slice()
  if (kind !== 3) {
    keys.push('variant')
    if (form.variant !== 'base') keys.push('strength')
    keys.push('output_mode')
  }
  const controls = keys.map(key => {
    const ids = key === 'strength' ? ['1', '0.5', '0.25', '0'] : Object.keys(all[key])
    return {key, ids, label: formLabels[key], options: ids.map(k => all[key][k]), index: ids.indexOf(form[key])}
  })
  const model = kind === 2 ? config.cat_emotion_generation : config.generation
  const ready = kind === 3 || form.variant === 'base' ? model.base_ready : model.trained_ready
  const countId = ['cat_' + form.context, ['dog', form.breed, form.arousal, form.valence].join('_'), 'cat_emotion_' + form.emotion][kind]
  const count = kind < 3 ? model.condition_counts[countId] : 0
  const note = !ready ? (model.gpu_busy_with_experiment ? 'GPU 正在执行实验，请稍后刷新。' : '请在电脑上检查本机模型与 GPU 环境。') :
    kind === 3 ? 'Stable Audio 3 · Small SFX Base' : '该条件有 ' + (count || 0) + ' 段训练音频，模型已训练 ' + model.step + ' 步。'
  return {controls, ready: !!ready && (kind === 3 || count > 0), note, maxSeconds: kind === 3 ? config.max_seconds : model.max_duration_seconds}
}
function modelText(m) {
  return [m.experiment_name, m.model_id, m.num_inference_steps && (m.num_inference_steps + ' 步'), m.guidance_scale != null ? 'CFG ' + m.guidance_scale : ''].filter(Boolean).join(' · ')
}
function fmt(n, digits, unit) {
  return typeof n === 'number' ? n.toFixed(digits) + (unit || '') : ''
}
function decorate(job) {
  const m = job.metrics || {}
  const peak = m.peak_amplitude == null ? m.peak : m.peak_amplitude
  const stats = [
    ['采样率', m.sample_rate && fmt(m.sample_rate / 1000, 1, ' kHz')],
    ['声道', m.channels], ['峰值', fmt(peak, 4)], ['生成用时', fmt(m.generation_seconds, 1, ' 秒')],
    ['静音占比', m.silent_window_fraction != null ? fmt(m.silent_window_fraction * 100, 1, '%') : ''],
    ['接近满幅', m.near_full_scale_sample_fraction != null ? fmt(m.near_full_scale_sample_fraction * 100, 2, '%') : '']
  ].filter(p => p[1] !== '' && p[1] != null).map(p => ({label: p[0], value: p[1]}))
  const when = new Date(job.created_at)
  const stamp = !isNaN(when.getTime()) ? (when.getMonth() + 1) + '月' + when.getDate() + '日 ' + ('0' + when.getHours()).slice(-2) + ':' + ('0' + when.getMinutes()).slice(-2) : ''
  return Object.assign({}, job, {
    modelText: modelText(job.model), state: status[job.status] || job.status, stamp, stats,
    durationMs: Math.round(job.request.duration_seconds * 1000),
    bars: (job.wave || []).map((value,id) => ({id, height: Math.min(100, value + 2)})),
    warnings: (m.quality_flags || []).map(k => flags[k] || k).join('，'),
    treatment: job.request.condition ? choices.output_mode[job.request.output_mode] + ' · 强度 ' + job.request.strength : ''
  })
}
const emptyFilters = {label: '', model: '', seed: ''}
Page({
  data: {
    tabs: ['生成', '历史任务', '对比试听'], tab: 0,
    kinds, descriptions, kind: 0, form: baseForm, presets: [5, 30, 60, 120],
    loading: true, ready: false, busy: false, offline: false, error: '', playing: '', playhead: '', position: 0, elapsed: '0.0',
    samples: [
      {title:'训练前', audio:'/demo/generate-base.wav'},
      {title:'训练后', audio:'/demo/generate-trained.wav'}
    ],
    filters: emptyFilters, offset: 0, history: [], detail: [], dirty: false,
    profileNames: ['猫狗条件', '猫叫标签', '听感实验'], profile: 0,
    mode: 'strength', blind: true, group: 0, groupNames: [], tracks: []
  },
  onShow() {
    this.alive = true
    this.load()
  },
  onHide() {
    this.alive = false
    this.epoch = (this.epoch || 0) + 1
    clearTimeout(this.timer)
    this.stop()
  },
  onUnload() { this.onHide() },
  openPet() { wx.switchTab({url:'/pages/pet/index'}) },
  connect() { wx.navigateTo({url:'/pages/connection/index'}) },
  showError(e) {
    if (this.alive) this.setData({error: e.message || e.errMsg || String(e)})
  },
  async load() {
    const epoch = this.epoch = (this.epoch || 0) + 1
    clearTimeout(this.timer)
    this.setData({error: ''})
    try {
      const {tab, kind, form} = this.data
      if (tab === 0) {
        const config = await api.get(root + '/config', 5000)
        if (epoch !== this.epoch) return
        this.config = config
        this.setData(formData(config, kind, form))
      } else if (tab === 1) {
        await this.fetchHistory(epoch)
      } else {
        await this.fetchExperiment(epoch)
      }
      if (epoch === this.epoch) this.setData({offline: false})
    } catch (e) {
      if (epoch === this.epoch) {
        this.setData({offline: true})
        if (!api.current().localOnly) this.showError(e)
      }
    }
    finally { if (epoch === this.epoch) this.setData({loading: false}) }
  },
  tabChange(e) {
    this.switchTo(Number(e.currentTarget.dataset.index))
  },
  switchTo(tab, patch) {
    this.stop()
    this.setData(Object.assign({tab, loading: true, detail: [], error: ''}, patch || {}))
    this.load()
  },
  changeKind(e) {
    const kind = Number(e.currentTarget.dataset.index)
    const form = Object.assign({}, this.data.form)
    if (kind !== 3 && Number(form.duration_seconds) > 5) form.duration_seconds = '5'
    this.setData(Object.assign({kind, form, error: ''}, formData(this.config, kind, form)))
  },
  pick(e) {
    const c = this.data.controls[Number(e.currentTarget.dataset.index)]
    const form = Object.assign({}, this.data.form, {[c.key]: c.ids[Number(e.detail.value)]})
    this.setData(Object.assign({form, error: ''}, formData(this.config, this.data.kind, form)))
  },
  field(e) { this.setData({['form.' + e.currentTarget.dataset.name]: e.detail.value}) },
  preset(e) { this.setData({'form.duration_seconds': String(e.currentTarget.dataset.value)}) },
  randomSeed() { this.setData({'form.seed': String(Math.floor(Math.random() * 4294967296))}) },
  async submit() {
    if (!this.data.ready || this.data.busy) return
    const {form, kind, maxSeconds} = this.data
    const seed = Number(form.seed)
    const duration = Number(form.duration_seconds)
    if (!/^[0-9]{1,10}$/.test(form.seed) || seed >= 4294967296) return this.showError(new Error('种子取 0 至 4294967295 的整数。'))
    if (!isFinite(duration) || duration < 1 || duration > maxSeconds) return this.showError(new Error('请输入 1 至 ' + maxSeconds + ' 秒的时长。'))
    const payload = {seed, duration_seconds: duration}
    if (kind === 3) {
      Object.assign(payload, {label: form.label, scenario: form.scenario, description: form.description})
    } else {
      const condition = {animal: kind === 1 ? 'dog' : 'cat'}
      fields[kind].forEach(k => {condition[k] = form[k]})
      Object.assign(payload, {condition, variant: form.variant, output_mode: form.output_mode, strength: Number(form.strength)})
    }
    this.setData({busy: true, error: ''})
    try {
      const result = await api.post(root + '/jobs', payload)
      if (this.alive) {
        this.switchTo(1, {filters: emptyFilters, offset: 0, selected: result.ids, dirty: false})
        wx.pageScrollTo({scrollTop: 0, duration: 150})
      }
    } catch (e) { this.showError(e) }
    finally { this.setData({busy: false}) }
  },
  async fetchHistory(epoch) {
    const {filters, offset, selected} = this.data
    const qs = Object.keys(filters).map(k => k + '=' + encodeURIComponent(filters[k])).join('&')
    const list = await api.get(root + '/jobs?offset=' + offset + '&' + qs)
    if (this.epoch !== epoch) return
    const ids = (selected || []).filter(id => !list.indexing || !/^(history-|web-)/.test(id))
    const detail = await Promise.all(ids.map(id => api.get(root + '/jobs/' + id)))
    if (this.epoch !== epoch) return
    const labelIds = [''].concat(Object.keys(list.labels))
    const modelIds = [''].concat(Object.keys(list.models))
    const labelOptions = labelIds.map(k => k ? list.labels[k] : '全部动物')
    const modelOptions = modelIds.map(k => k ? modelText(list.models[k]) : '全部方案')
    this.setData({
      history: list.jobs.map(decorate), total: list.total, matched: list.matched, completed: list.completed,
      active: list.active, indexing: list.indexing, indexError: list.index_error,
      labelIds, modelIds, labelOptions, modelOptions, detail: detail.map(decorate),
      labelIndex: Math.max(0, labelIds.indexOf(filters.label)), modelIndex: Math.max(0, modelIds.indexOf(filters.model))
    })
    if (list.indexing || list.active || detail.some(job => job.can_cancel)) {
      this.timer = setTimeout(() => {if (this.alive && this.epoch === epoch && !this.data.dirty) this.load()}, 2500)
    }
  },
  selectFilter(e) {
    const key = e.currentTarget.dataset.name
    const value = Number(e.detail.value)
    this.setData({['filters.' + key]: this.data[key + 'Ids'][value], [key + 'Index']: value, dirty: true})
  },
  seedFilter(e) {
    const value = String(e.detail.value)
    if (value && (!/^[0-9]{1,10}$/.test(value) || Number(value) >= 4294967296)) {
      wx.showToast({title:'种子上限为 4294967295', icon:'none'})
      return this.data.filters.seed
    }
    this.setData({'filters.seed': value, dirty: true})
    return value
  },
  search() { this.switchTo(1, {selected: [], offset: 0, dirty: false}) },
  reset() { this.switchTo(1, {selected: [], offset: 0, filters: emptyFilters, dirty: false}) },
  pageBy(e) {
    const offset = this.data.offset + Number(e.currentTarget.dataset.step)
    if (offset >= 0 && offset < this.data.matched) this.switchTo(1, {selected: [], offset, dirty: false})
    wx.pageScrollTo({scrollTop: 0, duration: 150})
  },
  selectJob(e) {
    this.stop()
    this.setData({selected: [e.currentTarget.dataset.id], detail: []})
    this.load()
    wx.pageScrollTo({scrollTop: 0, duration: 150})
  },
  collapse() { this.stop(); this.setData({selected: [], detail: []}); this.load() },
  async cancel(e) {
    try {
      await api.post(root + '/jobs/' + e.currentTarget.dataset.id + '/cancel', {})
      if (this.alive) this.load()
    } catch (err) { this.showError(err) }
  },
  retry(e) {
    const req = this.data.detail[Number(e.currentTarget.dataset.index)].request
    const c = req.condition
    const kind = c ? (c.animal === 'dog' ? 1 : c.emotion ? 2 : 0) : 3
    const form = Object.assign({}, baseForm, req, c || {}, {
      duration_seconds: String(req.duration_seconds), seed: String(req.seed),
      strength: String(req.strength == null ? 1 : req.strength)
    })
    this.switchTo(0, {kind, form})
    wx.pageScrollTo({scrollTop: 0, duration: 150})
  },
  identify(e) {
    const job = this.data.detail[Number(e.currentTarget.dataset.index)]
    this.stop()
    getApp().pendingAudio = Object.assign({path: job.audio_url}, job.identify)
    wx.switchTab({url: '/pages/identify/index'})
  },
  profileChange(e) {
    this.stop()
    this.setData({profile: Number(e.currentTarget.dataset.index), group: 0, tracks: [], groupNames: [], blind: true})
    this.load()
  },
  async fetchExperiment(epoch) {
    const profile = profiles[this.data.profile]
    const report = await api.get(root + '/compare/' + profile)
    if (epoch !== this.epoch) return
    this.report = report
    const metrics = []
    if (report.proxy) {
      const labels = {cat_context: '猫叫情境', dog_arousal: '犬叫唤醒度', dog_valence: '犬叫效价'}
      Object.keys(labels).forEach(k => {
        const score = v => report.proxy[v][k].matched + '/' + report.proxy[v][k].total
        metrics.push({name: labels[k], before: score('base'), after: score('trained')})
      })
    }
    this.setData({
      groupNames: report.groups.map(g => g.label + ' · 种子 ' + g.seed), metrics,
      reportUrl: root + '/compare/' + profile + '/record.json',
      loss: report.loss ? fmt(report.loss.before, 4) + ' → ' + fmt(report.loss.after, 4) : '',
      ratings: report.ratings
    })
    this.changeTrack(this.data.group, this.data.mode, this.data.blind)
  },
  changeTrack(group, mode, blind) {
    this.stop()
    const data = this.report.groups[group]
    const study = this.data.profile === 2
    const tracks = data[study ? mode : 'pair'].map((track, index) => ({
      title: study && blind ? '样本 ' + String.fromCharCode(65 + index) : track.name,
      audio: track.url + '/audio.wav', source: track.url + '/source.wav'
    }))
    this.setData({group, mode, blind, tracks})
  },
  selectGroup(e) { this.changeTrack(Number(e.detail.value), this.data.mode, this.data.blind) },
  stepGroup(e) {
    const count = this.report.groups.length
    this.changeTrack((this.data.group + Number(e.currentTarget.dataset.step) + count) % count, this.data.mode, this.data.blind)
  },
  switchMode(e) { this.changeTrack(this.data.group, e.currentTarget.dataset.mode, this.data.blind) },
  blindChange(e) { this.changeTrack(this.data.group, this.data.mode, e.detail.value) },
  review() {
    getApp().globalData.reviewKind = 'lora'
    wx.switchTab({url: '/pages/review/index'})
  },
  stop() {
    this.playToken = (this.playToken || 0) + 1
    api.stop()
    this.setData({playing: '', playhead: '', elapsed: '0.0', position: 0})
  },
  seek(e) {
    const {url, end} = e.currentTarget.dataset
    const elapsed = e.detail.value >= Number(end) ? 0 : Number(e.detail.value)
    this._start(url, elapsed)
  },
  play(e) {
    const url = e.currentTarget.dataset.url
    if (url === this.data.playing) {
      this.playToken++
      api.stop()
      this.setData({playing: ''})
      return
    }
    return this._start(url, url === this.data.playhead ? this.data.position : 0)
  },
  async _start(url, start) {
    this.stop()
    const token = this.playToken
    this.setData({playing: url, playhead: url, position: start, elapsed: fmt(start/1000, 1), error: ''})
    try {
      await api.play(url, start/1000, undefined, () => {
        if (this.alive && token === this.playToken) this.setData({playing: '', playhead: '', elapsed: '0.0', position: 0})
      }, seconds => {
        if (this.alive && token === this.playToken && Number.isFinite(seconds)) {
          this.setData({position: Math.round(seconds * 1000), elapsed: seconds.toFixed(1)})
        }
      })
    } catch (err) {
      if (token === this.playToken) { this.stop(); this.showError(err) }
    }
  },
  async save(e) {
    const {url, file} = e.currentTarget.dataset
    try { await api.save(url.replace('/audio.wav', '/source.wav'), file) }
    catch (err) { this.showError(err) }
  }
})

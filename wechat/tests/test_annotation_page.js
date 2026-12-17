// Node-only page regression. Simulate wx events and the API, including a stale analysis poll.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const crypto = require('node:crypto')
const local = require('../miniprogram/pages/annotate/local')
const tracks = require('../miniprogram/utils/tracks')
const source = fs.readFileSync(path.join(__dirname, '../miniprogram/pages/annotate/index.js'), 'utf8')
const markup = fs.readFileSync(path.join(__dirname, '../miniprogram/pages/annotate/index.wxml'), 'utf8')

const record = {
  id: 'test', status: 'completed', filename: '示例.wav', revision: 0, duration_seconds: 3.12345,
  sample_rate: 32000, channels: 1, annotation_mode: 'automatic', audio_url: '/a', csv_url: '/c', json_url: '/j',
  events: [0, 1].map(i => ({
    id: 'event-' + i, category: 'animal', label: 'bird', display_name: '鸟鸣',
    start_seconds: i, end_seconds: i + 2, source: 'model', score: 0.5
  }))
}
const listing = {
  jobs: [record], total_jobs: 1,
  config: { taxonomy: [], formats: ['wav'], automatic_available: true, max_duration_seconds: 300,
    max_bytes: 104857600, max_events: 2000 }
}
let page, posted, downloaded, playback, timer, releasePoll, exported, offline = true
const memory = new Map()
global.wx = {
  showToast() {}, pageScrollTo() {}, showModal(opts) { opts.success({ confirm: true }) },
  getStorageSync: key => memory.get(key),
  setStorageSync: (key, value) => memory.set(key, JSON.parse(JSON.stringify(value)))
}
const api = {
  current: () => ({localOnly:offline}),
  get: async url => {
    if (offline) throw new Error('offline')
    if (url === '/annotation') return listing
    if (url === '/annotation/pending') return new Promise(resolve => { releasePoll = resolve })
    return record
  },
  post: async (url, body) => {
    posted = body
    return Object.assign({}, record, { revision: 1, events: body.events })
  },
  save: async (url, name) => { downloaded = [url, name] },
  exportFile: async (name, content) => { exported = { name, content } },
  play: (...args) => { playback = args },
  stop: () => {}
}
vm.runInNewContext(source, {
  require: id => id === './local' ? local : id === '../../utils/tracks' ? tracks : api, wx: global.wx,
  Page: obj => { page = obj }, setTimeout: fn => { timer = fn }, clearTimeout() {}
})
page.setData = (patch, next) => {
  for (const [key, val] of Object.entries(patch)) {
    const parts = key.split('.')
    const last = parts.pop()
    parts.reduce((obj, k) => obj[k], page.data)[last] = val
  }
  if (next) next()
}
function event(dataset, value) { return { currentTarget: { dataset }, detail: { value } } }
function tick() { return new Promise(resolve => setImmediate(resolve)) }

async function run() {
  for (const [, handler] of markup.matchAll(/bind\w+="(\w+)"/g)) {
    assert.equal(typeof page[handler], 'function', 'Missing handler: ' + handler)
  }
  page.onLoad()
  page.onShow()
  await tick()
  assert.equal(page.data.connected, false)
  assert.equal(page.data.current.local, true)
  assert.equal(page.data.error, '')
  const wavPath = path.join(__dirname, 'fixtures/annotation.wav')
  if (fs.existsSync(wavPath)) {
    const wav = fs.readFileSync(wavPath)
    assert.ok(wav.length < 300000)
    assert.equal(crypto.createHash('sha256').update(wav).digest('hex'), local.sample.audio.source_sha256)
    assert.equal(wav.readUInt32LE(24), local.sample.sample_rate)
    assert.equal((wav.length - 44) / wav.readUInt32LE(28), local.sample.duration_seconds)
  } else console.log('SKIP fixtures/annotation.wav is absent. Skipping WAV integrity and format checks.')
  assert.equal(page.data.count, 5)
  const animals = page.data.tracks.find(track => track.group === 'animal')
  assert.equal(animals.height, 112)
  assert.deepEqual(Array.from(animals.clips, clip => clip.y), [4, 56, 4])
  page.toggle()
  assert.equal(playback[0], '/demo/annotation.mp3')
  const playbackPath = path.join(__dirname, '../miniprogram', playback[0])
  if (fs.existsSync(playbackPath)) {
    const playbackFile = fs.readFileSync(playbackPath)
    assert.equal(crypto.createHash('sha256').update(playbackFile).digest('hex'),local.sample.audio.playback_sha256)
  } else console.log('SKIP demo/annotation.mp3 is absent. Skipping the MP3 digest check.')
  page.edit(event({ id: 'event_00001' }))
  page.change(event({ field: 'name' }, '=听见蟋蟀'))
  page.apply()
  page.save()
  await tick()
  assert.equal(posted, undefined)
  page.download(event({ kind: 'json' }))
  await tick()
  assert.equal(exported.name, 'annotation-demo.json')
  const file = JSON.parse(exported.content)
  assert.equal(file.analysis.events[0].display_name, '蟋蟀鸣叫')
  assert.equal(file.events[0].display_name, '=听见蟋蟀')
  assert.equal(file.events[0].source, 'human')
  assert.equal(file.analysis.sources.length, 4)
  page.download(event({ kind: 'csv' }))
  await tick()
  assert.ok(exported.content.includes("'=听见蟋蟀"))
  page.restore()
  assert.equal(page.data.entries[0].name, '蟋蟀鸣叫')
  page.reload()
  await tick()
  assert.equal(page.data.entries[0].name, '=听见蟋蟀')
  offline = false
  await page.connect()
  assert.equal(page.data.connected, true)
  assert.equal(page.data.current.local, true)
  page.select(event({}, 0))
  await tick()
  assert.equal(page.data.count, 2)
  assert.notEqual(page.data.tracks[0].clips[0].y, page.data.tracks[0].clips[1].y)
  page.toggle()
  page.drag(event({}, 2000))
  playback[4](1)
  assert.equal(page.data.elapsed, '0:02.00')
  page.seek(event({}, 1200))
  assert.equal(playback[1], 1.2)
  playback[4](1.205)
  page.edit(event({}))
  assert.equal(page.data.draft.start, '1.205')
  page.change(event({ field: 'name' }, '猫叫'))
  page.change(event({ field: 'end' }, '4'))
  page.apply()
  assert.ok(page.data.error)
  page.change(event({ field: 'end' }, '2.1'))
  page.preview()
  assert.equal(playback[1], 1.205)
  assert.equal(playback[2], 2.1)
  page.apply()
  assert.equal(page.data.count, 3)
  assert.equal(page.data.dirty, true)
  page.download(event({ kind: 'json' }))
  assert.equal(downloaded, undefined)
  page.save()
  await tick()
  assert.equal(posted.revision, 0)
  assert.equal(posted.events.length, 3)
  assert.equal(posted.events[0].score, undefined)
  assert.equal(page.data.current.revision, 1)
  page.download(event({ kind: 'csv' }))
  await tick()
  assert.deepEqual(downloaded, ['/c', 'test.csv'])
  page.edit(event({ id: 'event-1' }))
  page.remove()
  assert.equal(page.data.count, 2)
  page.reload()
  await tick()
  assert.equal(page.data.dirty, false)
  page._display({ id: 'pending', status: 'running', filename: '待处理.wav' })
  page._schedule()
  const oldPoll = timer()
  page.select(event({}, 1))
  await tick()
  releasePoll({ id: 'pending', status: 'failed' })
  await oldPoll
  assert.equal(page.data.current.id, 'test')
  page.demo()
  assert.equal(page.data.entries[0].name, '=听见蟋蟀')
  assert.equal(page.data.jobs.length, 2)
  page.onUnload()
  console.log('Annotation interactions passed')
}
run().catch(error => { console.error(error); process.exitCode = 1 })

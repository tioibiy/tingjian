// Exercise the homepage with stubbed WeChat I/O and real recorded model outputs.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const demo = require('../miniprogram/demo/records')
const petAudio = require('../miniprogram/utils/petAudio')
const petModel = require('../miniprogram/utils/petModel')
const base = path.join(__dirname, '../miniprogram/pages/identify/index.')
const markup = fs.readFileSync(base + 'wxml', 'utf8')
const definition = fs.readFileSync(base + 'js', 'utf8')
let page, online = false, submitted, upload, recording, played, exported
let network = 0, deferRead = false, resumeRead
const sample = name => fs.readFileSync(path.join(__dirname, '../miniprogram/demo', name))
const mockFile = file => file === 'wxfile://input' ? Buffer.alloc(20) :
  sample(file.startsWith('wxfile://') ? 'cat.wav' : path.basename(file))
const app = {}
const recorder = {
  onStop(fn) { this.finish = fn },
  onError(fn) { this.error = fn },
  start(options) { recording = options },
  stop() { this.finish({duration: 1250, tempFilePath:'wxfile://record.' + recording.format}) }
}
const wx = global.wx = {
  pageScrollTo() {}, stopPullDownRefresh() {},
  authorize(options) { options.success(); options.complete() },
  getRecorderManager() { return recorder },
  getFileSystemManager() {
    return {
      stat({ path, success }) { success({ stats: { size: mockFile(path).length } }) },
      readFile({ filePath, success }) {
        const raw = mockFile(filePath)
        const done = () => success({ data: raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length) })
        if (deferRead) resumeRead = done
        else done()
      }
    }
  }
}
const response = { ...demo.records.bird, offline:false, audio_url:'/identify/abc/audio', id:'abc' }
const api = {
  async get(url) {
    network++
    if (!online) throw new Error('offline')
    return url === '/identify' ? {jobs:[response], coverage:demo.coverage} : response
  },
  async post(url, body) { network++; submitted = body; return response },
  async upload(url, temp, body) { network++; upload = { temp, body }; return response },
  async chooseAudio() { return {name:'clip.flac', path:'wxfile://input', size:4000} },
  async play(url, start, end, done, tick) { played = url; tick(.2); done() },
  async exportFile(file, contents) { exported = [file, JSON.parse(contents)] },
  stop() {}
}
vm.runInNewContext(definition, {
  require: id => ({ records: demo, api, petAudio, petModel })[path.basename(id)], getApp: () => app, wx,
  Page: obj => { page = obj }, setInterval, clearInterval, setTimeout, clearTimeout
})
for (const key of Object.keys(page)) {
  if (typeof page[key] === 'function') page[key] = page[key].bind(page)
}
page.setData = (changes, next) => {
  for (const [field, value] of Object.entries(changes)) {
    const keys = field.split('.')
    const tail = keys.pop()
    keys.reduce((row, key) => row[key], page.data)[tail] = value
  }
  if (next) next()
}
const event = dataset => ({ currentTarget: {dataset} })
const wait = () => new Promise(resolve => setImmediate(resolve))
async function run() {
  for (const [, tag] of markup.matchAll(/<([a-z-]+)\b/g)) {
    assert.ok(['view','text','button','input','block'].includes(tag), tag)
  }
  for (const [, handler] of markup.matchAll(/bind\w+="(\w+)"/g)) {
    assert.equal(typeof page[handler], 'function', handler)
  }
  for (const key of Object.keys(demo.records)) {
    const {record_url, ...expected} = require('./fixtures/' + key + '.json')
    assert.equal(record_url,'/demo/' + key + '.json')
    assert.deepEqual(demo.records[key], expected)
  }
  page.onLoad()
  page.onShow()
  await wait()
  assert.equal(page.data.connection, 'offline')
  await page.play()
  assert.equal(played, '/demo/bird.wav')
  await page.analyse()
  assert.equal(page.data.summary[0].low_confidence, true)
  assert.equal(page.data.summary[1].label, '联系鸣叫')
  await page.save(event({kind:'record'}))
  assert.equal(exported[0], 'bird.json')
  page.searchBirds({detail: {value:'Certhia'}})
  assert.ok(page.data.filtered.length > 0)
  page.changeAnimal(event({key:'dog'}))
  page.switchOption(event({key:'shiba'}))
  await page.analyse()
  assert.equal(page.data.result.request.breed, 'shiba')
  const startCount = network
  for (const key of ['husky', 'shiba']) {
    page.switchOption(event({key}))
    await page.analyseOnDevice()
    assert.equal(page.data.result.device, true)
    assert.equal(page.data.result.request.breed, key)
    assert.equal(page.data.result.request.example, key)
    assert.equal(page.data.summary.length, 2)
    assert.equal(page.data.source.bars.length, 48)
    assert.equal(page.data.source.credit, demo.records[key].audio_info.source.credit)
  }
  page.changeAnimal(event({key:'cat'}))
  await page.analyseOnDevice()
  assert.equal(page.data.result.device, true)
  assert.equal(page.data.result.audio_info.sample_rate, 8000)
  assert.equal(page.data.summary[0].scores.length, 3)
  await page.analyse()
  assert.equal(page.data.result.request.animal, 'cat')
  assert.equal(page.data.result, demo.records.cat)
  page.record()
  assert.equal(recording.format, 'wav')
  assert.equal(recording.sampleRate, 16000)
  page.record()
  await page.analyse()
  assert.equal(page.data.result.device, true)
  assert.equal(page.data.result.request.filename, '现场录音.wav')
  await page.save(event({kind:'record'}))
  assert.match(exported[0], /^device-cat-\d+\.json$/)
  assert.ok(exported[1].result.summary.length)
  assert.ok(!JSON.stringify(exported[1]).includes('wxfile://'))
  assert.equal(network, startCount)
  // A late filesystem response must never replace a later selection.
  deferRead = true
  const pending = page.analyseOnDevice()
  await wait()
  assert.equal(page.data.loading, true)
  page.onHide()
  assert.equal(page.data.loading, false)
  page.onShow()
  page.useDemo()
  page.previewDemo()
  resumeRead()
  await pending
  assert.equal(page.data.result, demo.records.cat)
  deferRead = false
  online = true
  await page.sync()
  page.record()
  assert.equal(recording.duration, 5000)
  page.record()
  assert.equal(page.data.source.duration, '1.25 秒')
  const pairedCount = network
  await page.analyseOnDevice()
  assert.equal(page.data.result.device, true)
  assert.equal(network, pairedCount)
  assert.equal(upload, undefined)
  await page.analyse()
  assert.equal(upload.temp, 'wxfile://record.wav')
  await page.choose()
  const beforeError = network
  await page.analyseOnDevice()
  assert.equal(page.data.loading, false)
  assert.equal(page.data.result, null)
  assert.match(page.data.error, /WAV/)
  assert.equal(network, beforeError)
  await page.analyse()
  assert.equal(upload.temp, 'wxfile://input')
  await page.openHistory(event({id:'abc'}))
  page.switchOption(event({key:'original'}))
  await page.analyse()
  assert.equal(submitted.model, 'original')
  assert.equal(submitted.reuse, 'abc')
  page.record()
  assert.equal(recording.format, 'mp3')
  assert.equal(recording.sampleRate, 44100)
  page.record()
  await page.analyse()
  assert.equal(upload.temp, 'wxfile://record.mp3')
  page.onHide()
  app.pendingAudio = {kind:'bird', name:'sample', path:'/china/abc/clip.wav?start=10'}
  page.onShow()
  await wait()
  assert.equal(submitted.source, '/china/abc/clip.wav?start=10')
  assert.equal(app.pendingAudio, null)
  page.onUnload()
  console.log('Identification page regression passed.')
}
run().catch(error => { console.error(error); process.exitCode = 1 })

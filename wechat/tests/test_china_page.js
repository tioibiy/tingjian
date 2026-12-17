const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')

const base = path.resolve(__dirname, '../miniprogram/pages/china/index')
const app = {}
const ids = ['a'.repeat(32), 'b'.repeat(32)]
const items = ids.map((id, i) => ({id, name: 'Abroscopus.' + i + '.wav', folder: 'A'}))
const calls = []
let page, timer, play, saved, routed, release
const api = {
  get: async route => {
    calls.push(route)
    if (route.endsWith('/info')) {
      if (route.includes(ids[1])) return new Promise(resolve => { release = resolve })
      return {duration: 11.2, sampleRate: 44100, channels: 1}
    }
    if (calls.length === 1) return {status: 'indexing', message: '整理中', items: [], page: 1, total: 0, pages: 0}
    return {status: 'ready', message: '就绪', items, page: 1, total: 2, pages: 1}
  },
  play: (...args) => { play = args },
  stop: () => {},
  save: async (...args) => { saved = args }
}
vm.runInNewContext(fs.readFileSync(base + '.js', 'utf8'), {
  Page: obj => { page = obj }, getApp: () => app, require: () => api,
  setTimeout: fn => { timer = fn }, clearTimeout() {},
  wx: { pageScrollTo() {}, switchTab: config => { routed = config.url } }
})
page.setData = obj => Object.assign(page.data, obj)
const select = index => page.choose({currentTarget: {dataset: {index}}})
const input = value => ({detail: {value}})
const tick = () => new Promise(resolve => setImmediate(resolve))
async function run() {
  for (const [, name] of fs.readFileSync(base + '.wxml', 'utf8').matchAll(/bind\w+="(\w+)"/g)) {
    assert.equal(typeof page[name], 'function', name)
  }
  page.onLoad()
  page.onShow()
  await tick()
  assert.equal(page.data.status, 'indexing')
  await timer()
  assert.equal(page.data.total, 2)
  page.enter(input('Abroscopus &'))
  page.search()
  await tick()
  assert.equal(calls.at(-1), '/china?page=1&q=Abroscopus%20%26')
  const old = select(1)
  await select(0)
  release({duration: 234, sampleRate: 8000})
  await old
  assert.equal(page.data.duration, 11.2)
  page.move(input(81))
  assert.equal(page.data.length, '3.10')
  page.listen()
  const expected = '/china/' + ids[0] + '/clip.wav?start=8.1'
  assert.equal(play[0], expected)
  play[4](1.55)
  assert.equal(page.data.played, 50)
  play[3]()
  assert.equal(page.data.playing, false)
  await page.save()
  assert.equal(saved[0], expected)
  assert.equal(saved[1], 'Abroscopus.0_8.1s.wav')
  page.typeStart(input('11.2'))
  page.identify()
  assert.ok(page.data.error)
  assert.equal(routed, undefined)
  page.typeStart(input('2.5'))
  page.identify()
  assert.equal(routed, '/pages/identify/index')
  assert.equal(app.pendingAudio.kind, 'bird')
  assert.equal(app.pendingAudio.path, '/china/' + ids[0] + '/clip.wav?start=2.5')
  page.refresh()
  await tick()
  assert.match(calls.at(-1), /refresh=1$/)
  page.onUnload()
  console.log('China page interactions passed')
}
run().catch(error => { console.error(error); process.exitCode = 1 })

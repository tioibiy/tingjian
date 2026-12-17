/* Drive the native page against real, public manifests and ephemeral test-only scores. */
const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')
const path = require('node:path')
const panels = JSON.parse(fs.readFileSync(0, 'utf8'))
const protocol = require('../miniprogram/pages/review/protocol')
const storage = new Map()
let lastFile, warning, page
const api = {
  get: async url => panels[url.split('/').pop()],
  stop() {},
  play: async (src, begin, end, stop, update) => { update(begin + 0.1); stop() },
  exportFile: async (name, content) => { lastFile = {name, content} }
}
const wx = {
  showToast: o => { warning = o.title },
  pageScrollTo() {},
  getStorageSync: key => storage.get(key),
  setStorageSync: (key, value) => storage.set(key, JSON.parse(JSON.stringify(value)))
}
const script = path.join(__dirname, '../miniprogram/pages/review/index.js')
vm.runInNewContext(fs.readFileSync(script, 'utf8'), {
  wx, require: name => name === './protocol' ? protocol : api, Page: obj => {
    page = Object.assign(obj, {setData(values) { Object.assign(this.data, values) }})
  }
})
function ev(dataset, value) { return {currentTarget: {dataset}, detail: {value}} }
async function run() {
  await page.load('priority')
  const first = page.data.row
  await page.play(ev({clip: true}))
  assert.equal(page.data.playing, '')
  page.decide(ev({vote: 'accept'}))
  assert.ok(warning)
  page.decide(ev({vote: 'reject'}))
  assert.equal(page.data.row.first_batch, false)
  assert.equal(page.data.row.label, first.label)
  assert.equal(page.data.row.split, first.split)
  page.display(0)
  page.edit({observed_animal: first.label, call_type: 'test', reviewer: 'fixture', caption: 'Test fixture.',
    naturalness: 4, speech_contamination: 0, music_contamination: 0})
  page.decide(ev({vote: 'accept'}))
  await page.exportFile(ev({}))
  assert.equal(lastFile.name, 'human_reviews_priority.json')
  const training = lastFile.content
  assert.equal(JSON.parse(training).reviews[0].target_confirmed, true)
  await page.load('priority')
  page.display(0)
  assert.equal(page.data.form.decision, 'accept')
  page.input(ev({key: 'call_type'}, 'change'))
  assert.equal(page.data.form.decision, undefined)
  await page.load('full')
  assert.equal(page.data.total, 250)
  assert.equal(page.data.form.decision, undefined)
  await page.load('rare')
  page.changeFilter(ev({key: 'filter'}, 1))
  assert.equal(page.data.total, 38)
  page.edit({begin: '0.2', end: '0.7'})
  page.decide(ev({vote: 'uncertain'}))
  page.edit({note: 'test'})
  await page.exportFile(ev({}))
  const rare = JSON.parse(lastFile.content)
  assert.equal(rare.usage, 'review_only')
  const r = rare.reviews[0]
  assert.equal(r.parent_begin, r.start_seconds + 0.2)
  assert.equal(r.note, 'test')
  assert.equal(r.src, undefined)
  page.decide(ev({vote: ''}))
  assert.equal(page.data.form.decision, undefined)
  await page.load('demo')
  assert.equal(page.data.total, 1)
  assert.equal(page.data.demo, true)
  page.rate(ev({id: page.data.samples[0].id, key: 'naturalness_1_to_5', value: 2}))
  await page.exportFile(ev({}))
  assert.equal(lastFile.name, 'ratings_preview.csv')
  assert.match(lastFile.content, /"pair_06","A","2"/)
  await page.load('codec')
  assert.equal(page.data.demo, false)
  assert.equal(page.state.ratings.pair_06_A, undefined)
  page.rate(ev({id: page.data.samples[0].id, key: 'naturalness_1_to_5', value: 5}))
  await page.exportFile(ev({}))
  assert.match(lastFile.content, /"pair_01","A","5"/)
  await page.load('lora')
  assert.equal(page.data.samples.length, 4)
  page.rate(ev({id: page.data.samples[0].id, key: 'condition_match', value: 'na'}))
  page.modeChange(ev({mode: 'clipping'}))
  assert.equal(page.data.samples.length, 2)
  await page.exportFile(ev({}))
  const lora = JSON.parse(lastFile.content)
  assert.equal(lora.rows.length, 372)
  assert.equal(lora.rows[0].condition_match, 'na')
  assert.equal(lora.rows[4].condition_match, null)
  await page.load('paired')
  page.personChange(ev({}, 'fixture'))
  page.rate(ev({id: page.data.samples[0].id, key: 'control_match_1_5', value: 4}))
  page.prefer(ev({}, 2))
  await page.exportFile(ev({}))
  const paired = JSON.parse(lastFile.content)
  const restored = protocol.importPairs(panels.paired, paired)
  assert.equal(paired.rows.length, 96)
  assert.equal(paired.rows[0].pair_preference, 'B')
  assert.equal(restored.ratings[page.data.samples[0].id].control_match_1_5, 4)
  paired.bundle_id = 'other'
  assert.throws(() => protocol.importPairs(panels.paired, paired))
  await page.exportFile(ev({type: 'csv'}))
  assert.equal(lastFile.content.trim().split('\r\n').length, 97)
  await page.load('soundscape')
  page.step(ev({step: '1'}))
  assert.equal(page.data.idx, 1)
  process.stdout.write(training)
}
run().catch(err => { console.error(err); process.exitCode = 1 })

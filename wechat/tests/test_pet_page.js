// Run the page with its real player and only a local WeChat device stub.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const tracks = require('../miniprogram/demo/petTracks')
const credits = require('../tools/pet_sources.json')
const api = require('../miniprogram/utils/api')
let page, audio, starts = 0, storage, failBeforeStart = false
const event = id => ({currentTarget:{dataset:{id}}})
global.Page = obj => {
  page = obj
  page.setData = patch => Object.assign(page.data,patch)
}
global.wx = {
  getStorageSync() { return storage },
  setStorageSync(k,value) { storage = value },
  createInnerAudioContext() {
    return audio = {
      onPlay(f) { this.begin=f }, onEnded(f) { this.finish=f }, onTimeUpdate(f) { this.tick=f },
      onError(f) { this.error=f }, stop() { this.stopped = true }, destroy() { this.destroyed = true },
      play() { if (failBeforeStart) return this.error(); starts++; this.begin() }
    }
  }
}
require('../miniprogram/pages/pet/index')
async function run() {
  page.onLoad()
  assert.equal(starts,0)
  assert.equal(page.data.total,33)
  assert.equal(credits.length,33)
  assert.equal(new Set(credits.map(s=>s.sha256)).size,33)
  const ids = new Set()
  for (const animal of ['cat','dog']) {
    page.changeTab(event(animal))
    assert.equal(page.data.groups.length,4)
    for (const group of page.data.groups) {
      const count = starts
      page.changeGroup(event(group.id))
      assert.equal(count,starts)
      assert.ok(page.data.list.length >= 2)
      for (const row of page.data.list) {
        assert.equal(row.group,group.id)
        assert.equal(row.animal,animal)
        ids.add(row.id)
        assert.match(row.path,/^\/demo\/pet-[-a-z0-9]+\.mp3$/)
        assert.equal(row.bars.length,36)
        assert.equal(Math.max(...row.bars),100)
        assert.ok(row.duration > .75 && row.duration < 4)
        const raw = fs.readFileSync(path.join(__dirname,'../miniprogram',row.path))
        const source = credits.find(t=>t.file === path.basename(row.path))
        assert.equal(crypto.createHash('sha256').update(raw).digest('hex'),source.mp3_sha256)
        if (row.breed) assert.equal(source.label.toLowerCase(),group.id+' / positive')
        await page.play(event(row.id))
        assert.equal(audio.src,row.path)
        assert.equal(audio.autoplay,false)
        assert.equal(audio.volume,.45)
        audio.currentTime = row.duration / 2
        audio.tick()
        assert.equal(page.data.progress,18)
        const before = starts
        audio.finish()
        assert.equal(starts,before)
        assert.equal(page.data.playing,'')
        assert.ok(audio.destroyed)
      }
    }
  }
  assert.equal(ids.size,tracks.length)
  assert.equal(starts,33)
  const [first, second] = page.data.list.map(t=>event(t.id))
  await page.play(first)
  const prev = audio
  await page.play(second)
  assert.ok(prev.stopped)
  prev.finish()
  assert.equal(page.data.playing,second.currentTarget.dataset.id)
  await page.play(second)
  assert.ok(audio.stopped)
  const late = page.play(first)
  page.changeGroup(event('low'))
  await late
  assert.equal(page.data.playing,'')
  page.changeGroup(event('daily'))
  page.favorite(first)
  page.onLoad()
  page.changeTab(event('saved'))
  assert.equal(page.data.list.length,1)
  await page.play(first)
  page.favorite(first)
  assert.ok(audio.stopped)
  assert.equal(page.data.list.length,0)
  page.changeTab(event('cat'))
  const cat = event(page.data.list[0].id)
  await page.play(cat)
  page.onHide()
  assert.ok(audio.stopped && audio.destroyed)
  assert.equal(page.data.progress,0)
  failBeforeStart = true
  await page.play(cat)
  assert.match(page.data.error,/播放失败/)
  page.onUnload()
  console.log('All 33 offline clips, source hashes, volume, favourites and playback lifecycle passed')
}
run().catch(e=>{ api.stop();console.error(e); process.exitCode=1 })

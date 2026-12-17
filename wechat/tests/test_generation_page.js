const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const dir = path.resolve(__dirname, '../miniprogram/pages/generate')
let page, postBody, destination, audio, download, cursor, lastStart
const app = {globalData:{}}
const config = {
  generation: {base_ready:true, trained_ready:true, max_duration_seconds:5, condition_counts:{cat_B:40, dog_husky_Medium_Neutral:10}, step:600},
  cat_emotion_generation: {base_ready:true, trained_ready:true, max_duration_seconds:5, condition_counts:{cat_emotion_Happy:4}, step:100},
  cat_contexts:{B:'梳毛'}, cat_emotions:{Happy:'愉快'}, breeds:{husky:'哈士奇'}, arousal:{Medium:'中'}, valence:{Neutral:'中性'},
  labels:{songbird:'鸟鸣'}, scenarios:{single:'单次'}, max_seconds:120
}
const job = {
  id: 'abc', status: 'completed', model:{model_id:'small-sfx-base'}, metrics:{peak_amplitude:0.65},
  request: {condition:{animal:'cat', context:'B'},seed:0, duration_seconds:3, variant:'trained',strength:1,output_mode:'safe'},
  identify:{kind:'cat'}, audio_url:'/generation/jobs/abc/audio.wav', task:{prompt:'test'}
}
const api = {
  current: () => ({localOnly:false}),
  get:async url => {
    if (url === '/generation/config') return config
    if (url.startsWith('/generation/jobs?')) return {jobs:[job], labels:{cat:'猫'}, models:{a:job.model}, total:1, active:0, matched:1, completed:1, indexing:false, index_error:''}
    if (url === '/generation/jobs/abc') return job
    if (url.startsWith('/generation/compare/')) {
      const tracks = [{name:'强度 1',url:'audio/1'}, {name:'强度 0',url:'audio/0'}]
      return {groups:[{label:'试验',seed:211,strength:tracks,pair:tracks,clipping:tracks}], ratings:0}
    }
    throw new Error('unexpected route ' + url)
  },
  post: async (url, data) => { postBody = data; return {ids:['abc']} },
  stop: () => {},
  play: async (url, start, end, stopped, progress) => { audio = url; cursor = progress; lastStart = start },
  save: async url => { download = url }
}
vm.runInNewContext(fs.readFileSync(path.join(dir,'index.js'), 'utf8'), {
  require:() => api, wx:{pageScrollTo(){}, switchTab(e){destination = e.url}}, getApp:() => app,
  Page:obj => {page = obj}, setTimeout, clearTimeout
})
page.setData = patch => {
  Object.entries(patch).forEach(([name, value]) => {
    const parts = name.split('.')
    const last = parts.pop()
    parts.reduce((obj, k) => obj[k], page.data)[last] = JSON.parse(JSON.stringify(value))
  })
}
const ev = (dataset, value) => ({currentTarget:{dataset}, detail:{value}})
const tick = () => new Promise(resolve => setImmediate(resolve))
async function run() {
  for (const [, handler] of fs.readFileSync(path.join(dir,'index.wxml'),'utf8').matchAll(/(?:catch|bind)\w+="(\w+)"/g)) {
    assert.equal(typeof page[handler], 'function', handler)
  }
  page.onShow()
  await tick()
  assert.equal(page.data.ready,true)
  page.field(ev({name:'seed'},'4294967296'))
  await page.submit()
  assert.ok(page.data.error)
  page.field(ev({name:'seed'},'0'))
  page.changeKind(ev({index:1}))
  await page.submit()
  await tick()
  assert.equal(postBody.seed,0)
  assert.equal(postBody.condition.breed,'husky')
  assert.equal(page.data.tab,1)
  assert.equal(page.data.detail[0].stats[0].value,'0.6500')
  await page.play(ev({url:job.audio_url}))
  assert.equal(audio,job.audio_url)
  cursor(1.3)
  assert.equal(page.data.position,1300)
  await page.play(ev({url:job.audio_url}))
  assert.equal(page.data.playing,'')
  await page.play(ev({url:job.audio_url}))
  assert.equal(lastStart,1.3)
  page.seek(ev({url:job.audio_url,end:3000},2150))
  assert.equal(lastStart,2.15)
  await page.save(ev({url:job.audio_url,file:'sound.wav'}))
  assert.equal(download, '/generation/jobs/abc/source.wav')
  page.identify(ev({index:0}))
  assert.equal(destination, '/pages/identify/index')
  assert.equal(app.pendingAudio.kind,'cat')
  page.retry(ev({index:0}))
  await tick()
  assert.equal(page.data.kind,0)
  page.changeKind(ev({index:2}))
  await page.submit()
  await tick()
  assert.equal(postBody.condition.emotion,'Happy')
  page.switchTo(0)
  await tick()
  page.changeKind(ev({index:3}))
  page.preset(ev({value:120}))
  await page.submit()
  await tick()
  assert.equal(postBody.duration_seconds,120)
  assert.equal(postBody.label,'songbird')
  assert.equal(postBody.condition,undefined)
  page.switchTo(2)
  await tick()
  page.profileChange(ev({index:2}))
  await tick()
  assert.equal(page.data.tracks[0].title,'样本 A')
  page.blindChange(ev({},false))
  assert.equal(page.data.tracks[0].title,'强度 1')
  page.review()
  assert.equal(app.globalData.reviewKind,'lora')
  assert.equal(destination,'/pages/review/index')
  api.get = async () => {throw new Error('offline')}
  page.switchTo(0)
  await tick()
  assert.equal(page.data.offline,true)
  for (const sample of page.data.samples) {
    const data = fs.readFileSync(path.join(dir,'../..', sample.audio))
    assert.equal(data.toString('ascii',0,4),'RIFF')
    assert.equal(data.readUInt32LE(24),12000)
    assert.equal(data.readUInt32LE(40),120000)
    await page.play(ev({url:sample.audio}))
    assert.equal(audio,sample.audio)
  }
  page.onHide()
  console.log('Generation page tests passed')
}
run().catch(err => {console.error(err);process.exitCode=1})

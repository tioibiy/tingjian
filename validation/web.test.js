'use strict'
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict'), test=require('node:test')
const vm=require('node:vm')
const root=path.resolve(__dirname,'..')
const page=fs.readFileSync(path.join(root,'dist/index.html'),'utf8')
const code=page.match(/<script>([\s\S]+)<\/script>/)[1]
new vm.Script(code)
const env={Float32Array,DataView,Uint8Array,atob}
env.window=env
vm.createContext(env)
const ui=fs.readFileSync(path.join(root,'public/app.js'),'utf8').replace(/\r\n/g,'\n')
assert.ok(code.endsWith(ui))
vm.runInContext(code.slice(0,-ui.length),env)
const core=env.TJCore
test('standalone build, 8 embedded clips and local inference',()=>{
  assert.equal(env.examples.length,8)
  assert.ok(!/<script[^>]+src=|<link[^>]+href=/i.test(page))
  assert.ok(page.includes("connect-src 'none'"))
  const {samples,rate}=core.pcm(Uint8Array.from(atob(env.examples.find(x=>x.mode==='bird').bytes),x=>x.charCodeAt(0)).buffer)
  assert.equal(core.analyze(samples,rate,0,1.22,'bird').candidates[0].label,'沼泽山雀')
  assert.throws(()=>core.analyze(samples,rate,0,.05,'bird'))
  assert.throws(()=>core.analyze(samples,rate,-1,.5,'cat'))
  assert.throws(()=>core.analyze(new Float32Array(90000),8000,0,11,'husky'))
  assert.throws(()=>core.analyze(new Float32Array(8000),8000,0,1,'shiba'))
})
test('pet inference identical to mini program for all five heads',()=>{
  const model=require('../wechat/miniprogram/utils/petModel')
  for(const rate of [8000,22050,24000,48000]){
    const y=Float32Array.from({length:rate},(_,i)=>Math.sin(1590*i/rate)*.2*Math.cos(32*i/rate))
    for(const mode of ['cat','shiba','husky']){
      const a=core.analyze(y,rate,0,1,mode)
      assert.equal(JSON.stringify(a.summary),JSON.stringify(model.predict(y,rate,mode).summary))
    }
  }
})
test('interval history, minimal lanes, undo branches and export',()=>{
  const h=core.history()
  h.update({start:1,end:3,label:'=4,5"'})
  h.update({start:0,end:2,label:'鸟鸣\t2'})
  h.update({start:2,end:3,label:'声段'})
  assert.deepEqual(Array.from(env.TJTracks.assignTracks(h.rows)),[0,1,0])
  h.undo();h.undo();h.redo();h.update({start:2,end:3,label:'新段'})
  assert.ok(!h.canRedo)
  assert.match(core.output('txt',h.rows),/^0.000000\t2.000000\t鸟鸣 2\n/)
  assert.ok(core.output('csv',h.rows).includes('"\'=4,5"""'))
  assert.equal(JSON.parse(core.output('json',h.rows)).rows.length,3)
  assert.throws(()=>core.output('csv',[]))
})

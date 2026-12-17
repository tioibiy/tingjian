const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const root = path.resolve(__dirname, '../miniprogram')
let seen, uploaded, played, current, rejected, key, record
global.wx = {
  env:{USER_DATA_PATH:'wxfile://usr'},
  getStorageSync:()=>key,
  setStorageSync:(k,v)=>{ key=v },
  request(opts) {
    seen = opts
    if (rejected) opts.success({statusCode:403,data:{error:'连接码错误'}})
    else opts.success({statusCode:200,data:{app:'tingjian-wechat-v1',ready:true}})
  },
  uploadFile(opts) {
    uploaded = opts
    opts.success({statusCode:200,data:'{"id":"test"}'})
  },
  downloadFile(opts) {
    seen = opts
    opts.success({statusCode:200,tempFilePath:'wxfile://tempTest'})
  },
  createInnerAudioContext() {
    current = {
      onPlay(f) {this.begin=f},onEnded(f){this.finish=f},onTimeUpdate(f){this.tick=f},
      onError(f){this.error=f},stop(){},destroy(){},play(){played=this.src;this.begin()}
    }
    return current
  },
  getFileSystemManager() {
    return {writeFile({filePath,data,success}){record={filePath,data};success()}}
  },
  shareFileMessage(opts) {record.share=opts.fileName}
}
const api = require('../miniprogram/utils/api')
async function main() {
  const app = JSON.parse(fs.readFileSync(path.join(root,'app.json')))
  for(const name of app.pages) {
    for(const ext of ['.wxml','.wxss','.json','.js']) assert(fs.existsSync(path.join(root,name+ext)),name+ext)
    JSON.parse(fs.readFileSync(path.join(root,name+'.json')))
  }
  for(const row of app.tabBar.list) {
    assert(app.pages.includes(row.pagePath))
    for(const icon of [row.iconPath,row.selectedIconPath]) assert(fs.statSync(path.join(root,icon)).size < 40000)
  }
  assert.equal(api.current().host,api.LOCAL)
  assert.equal(api.current().localOnly,true)
  await api.connect('192.168.2.4','0123456789')
  assert.equal(key,'http://192.168.2.4:8770')
  assert.equal(seen.header['X-Tingjian-Pair'],'0123456789')
  assert.equal(seen.url,key+'/api/health')
  assert.throws(()=>api.address('http://8.8.8.8:80'))
  assert.throws(()=>api.address('192.168.2.1/extra'))
  assert.throws(()=>api.address('172.32.1.5'))
  rejected=true
  await assert.rejects(api.connect('192.168.2.3','1234567890'),/连接码错误/)
  assert.equal(api.current().host,key)
  rejected=false
  await api.connect(api.LOCAL)
  assert.equal(api.current().code,'')
  const result = await api.upload('/identify','wxfile://test',{animal:'cat',breed:null})
  assert.equal(result.id,'test')
  assert.deepEqual(uploaded.formData,{animal:'cat'})
  assert.equal(uploaded.name,'file')
  let ended=0, now=0
  await api.play('/china/123/clip.wav?start=2.5',0.2,1,()=>{ended++},v=>{now=v})
  assert.ok(seen.url.endsWith('?start=2.5&play=1'))
  assert.equal(played,'wxfile://tempTest')
  assert.equal(current.startTime,.2)
  current.currentTime=1.1
  current.tick()
  assert.equal(ended,1)
  assert.equal(now,1)
  for(const f of fs.readdirSync(path.join(root,'demo')).filter(x=>x.endsWith('.wav'))) {
    await api.play('/demo/'+f,0,undefined,()=>{ended++})
    assert.equal(played,'/demo/'+f)
    current.finish()
  }
  await api.exportFile('one.csv','片段,分数')
  assert.equal(record.share,'one.csv')
  assert.equal(record.data,'片段,分数')
  // A phone never probes an address remembered from an earlier session.
  key = 'http://192.168.2.4:8770'
  global.wx.getDeviceInfo = () => ({platform:'ios'})
  delete require.cache[require.resolve('../miniprogram/utils/api')]
  const phone = require('../miniprogram/utils/api')
  assert.equal(phone.current().localOnly,true)
  assert.equal(phone.current().host,key)
  seen = uploaded = undefined
  await assert.rejects(phone.get('/identify'),/本机模式/)
  await assert.rejects(phone.post('/generation/jobs',{}),/本机模式/)
  await assert.rejects(phone.upload('/identify','wxfile://cat.wav',{}),/本机模式/)
  await assert.rejects(phone.play('/review/01.wav'),/本机模式/)
  await phone.play('/demo/cat.wav')
  current.finish()
  assert.equal(seen,undefined)
  assert.equal(uploaded,undefined)
  await phone.connect(key,'0123456789')
  assert.equal(phone.current().localOnly,false)
  assert.equal(seen.header['X-Tingjian-Pair'],'0123456789')
  phone.disconnect()
  assert.equal(phone.current().code,'')
  await assert.rejects(phone.get('/identify'),/本机模式/)
  const savedRequest = wx.request
  for (const [errMsg, expected] of [
    ['request:fail url not in domain list', /打开调试/],
    ['request:fail NSURLErrorDomain Code=-1001', /超时/],
    ['request:fail NSURLErrorDomain Code=-1004', /端口/],
    ['request:fail NSURLErrorDomain Code=-1009 Local network prohibited', /本地网络权限/]
  ]) {
    wx.request = opts => opts.fail({errMsg})
    await assert.rejects(phone.connect(key,'0123456789'),expected)
    assert.equal(phone.current().localOnly,true)
  }
  wx.request = savedRequest
  console.log('Native client contract passed')
}
main().catch(e=>{api.stop();console.error(e);process.exitCode=1})

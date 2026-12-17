const APP = 'tingjian-wechat-v1'
const LOCAL = 'http://127.0.0.1:8770'
const HOST_KEY = 'tingjian:computer'
let computer = null
let player = null
let epoch = 0
let lastDownload = null
let timer = null
let onStop = null
let abortLoad = null

function address(input) {
  const raw = String(input || '').trim().replace(/\/+$/, '').replace(/^http:\/\//i, '')
  const match = raw.match(/^(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?::(\d{1,5}))?$/)
  if (match) {
    const oct = match[1].split('.').map(Number)
    const port = Number(match[2] || 8770)
    const privateHost = oct[0] === 10 || (oct[0] === 172 && oct[1] >= 16 && oct[1] <= 31)
      || (oct[0] === 192 && oct[1] === 168) || match[1] === '127.0.0.1'
    if (privateHost && oct.every(v => v < 256) && port > 0 && port <= 65535) {
      return 'http://' + oct.join('.') + ':' + port
    }
  }
  throw new Error('请填入服务窗口显示的局域网地址')
}
function current() {
  if (!computer) {
    let host = LOCAL
    try { host = address(wx.getStorageSync(HOST_KEY) || LOCAL) } catch (_) {}
    // Pair explicitly for this session. Never probe a remembered address on launch.
    computer = {host, code: '', localOnly:true}
  }
  return computer
}
function disconnect() {
  stop()
  lastDownload = null
  computer = {host:current().host, code:'', localOnly:true}
}
function needsComputer() {
  return Promise.reject(new Error('本机模式下可使用内置样本。此功能请先连接电脑。'))
}
function headers(pair) {
  return {'X-Tingjian-Client': APP, 'X-Tingjian-Pair': pair.code || ''}
}
function offline(err) {
  const msg = String(err && (err.errMsg || err.message) || '')
  if (/cancel/i.test(msg)) return new Error('已取消')
  // NSURLErrorDomain also appears in ordinary iOS network errors.
  if (/url not in domain list|domain (?:is )?not (?:configured|allowed|in (?:the )?list)|invalid domain|合法域名|域名校验|域名不在|must be https|https required/i.test(msg)) {
    return new Error('微信拦截了局域网地址。请点小程序右上角「···」，在「开发调试」中选「打开调试」。若菜单直接显示「打开调试」，点它即可。重新打开后再连接。')
  }
  if (/local network prohibited|local network permission|permission denied|局域网权限|本地网络权限/i.test(msg)) {
    return new Error('手机限制了微信访问本地网络。请在系统设置里检查微信的本地网络权限。')
  }
  if (/timeout|timed out|超时|\b-?1001\b/i.test(msg)) return new Error('电脑响应超时。请确认手机与电脑连接同一 Wi-Fi，并用手机浏览器测试电脑地址。')
  if (/connection refused|connection_refused|could not connect|failed to connect|无法连接|拒绝连接|-1004/i.test(msg)) {
    return new Error('电脑端口连接失败。请保持「启动手机预览服务」窗口开启，核对地址和端口。')
  }
  if (/network is unreachable|not connected to the internet|no route to host|network_changed|-1009/i.test(msg)) {
    return new Error('手机暂时无法访问电脑所在网络。请确认两台设备接入同一 Wi-Fi。')
  }
  if (/ssl|tls|certificate|app transport security|-1022/i.test(msg)) {
    return new Error('微信或系统限制了这次 HTTP 请求。请检查手机开发版的调试状态。')
  }
  return new Error('请启动电脑端服务，或从识别页连接电脑。')
}
function unwrap(res) {
  const data = typeof res.data === 'string' ? JSON.parse(res.data) : res.data
  if (res.statusCode >= 200 && res.statusCode < 300) return data
  throw new Error(data && data.error || '请求失败 ' + res.statusCode)
}
function request(method, path, data, timeout, pair) {
  const host = pair || current()
  if (host.localOnly) return needsComputer()
  return new Promise((resolve, reject) => {
    wx.request({
      url: host.host + '/api' + path, method, data, timeout:timeout || 30000,
      header: Object.assign(headers(host), {'content-type':'application/json'}),
      success(res) { try { resolve(unwrap(res)) } catch (e) { reject(e) } },
      fail(err) { reject(offline(err)) }
    })
  })
}
async function connect(host, code) {
  host = address(host)
  if (host.indexOf('http://127.0.0.1:') === 0) code = ''
  else if (!/^\d{10}$/.test(code)) throw new Error('请填写电脑端显示的10位连接码')
  const which = {host, code}
  const status = await request('GET','/health',undefined,4500,which)
  if (!status || status.app !== APP) throw new Error('地址对应的服务与听见不匹配')
  stop()
  lastDownload = null
  computer = {...which, localOnly:false}
  try { wx.setStorageSync(HOST_KEY,host) } catch (_) {}
}
function get(path, timeout) { return request('GET',path,undefined,timeout) }
function post(path, data) { return request('POST',path,data) }
function upload(path, filePath, values) {
  if (current().localOnly) return needsComputer()
  const formData = {}
  Object.keys(values || {}).forEach(k => {
    if (values[k] != null) formData[k] = String(values[k])
  })
  return new Promise((resolve,reject) => wx.uploadFile({
    url:current().host + '/api' + path, name:'file', filePath, formData, header:headers(current()), timeout:120000,
    success(res) { try { resolve(unwrap(res)) } catch (e) { reject(e) } },
    fail(e) { reject(offline(e)) }
  }))
}
function chooseAudio() {
  return new Promise((resolve,reject) => wx.chooseMessageFile({
    count:1, type:'file', extension:['wav','flac','mp3','ogg','WAV','FLAC','MP3','OGG'],
    success(res) {
      const f=res.tempFiles[0]
      if (!f || !f.path) return reject(new Error('请重新选择音频'))
      resolve({path:f.path,name:f.name || 'record.wav',size:f.size})
    },
    fail(err) { reject(/cancel/i.test(err.errMsg) ? new Error('已取消') : new Error('请从微信聊天文件里选择音频')) }
  }))
}
function demo(path) { return /^\/demo\/[a-zA-Z0-9_.-]+$/.test(path) }
function download(path, forPlay) {
  if (demo(path)) return Promise.resolve(path)
  if (!/^\/(review|generation|annotation|china|identify)\//.test(path)) {
    if (forPlay && /^(wxfile:|https?:\/\/(tmp|usr)\/|file:)/.test(path)) return Promise.resolve(path)
    return Promise.reject(new Error('音频路径无效'))
  }
  if (current().localOnly) return needsComputer()
  const url = current().host + '/api' + path + (forPlay ? (path.includes('?') ? '&' : '?') + 'play=1' : '')
  if (forPlay && lastDownload && lastDownload.url === url) return Promise.resolve(lastDownload.file)
  return new Promise((resolve,reject) => wx.downloadFile({
    url, header:headers(current()), timeout:120000,
    success(res) {
      if (res.statusCode !== 200) {
        let error = '下载失败，请刷新录音列表'
        try { error = JSON.parse(wx.getFileSystemManager().readFileSync(res.tempFilePath,'utf8')).error || error } catch (_) {}
        return reject(new Error(error))
      }
      if (forPlay) lastDownload = {url, file:res.tempFilePath}
      resolve(res.tempFilePath)
    },
    fail(e) { reject(offline(e)) }
  }))
}
function currentTime() { return player ? Number(player.currentTime || 0) : 0 }
function stop() {
  epoch++
  clearInterval(timer)
  timer = null
  const previous = player, done = onStop, pending = abortLoad
  player = null
  onStop = null
  abortLoad = null
  if (previous) { previous.stop(); previous.destroy() }
  if (pending) pending()
  if (done) done()
}
async function play(path, start, end, done, tick, volume) {
  stop()
  const token = epoch
  const source = await download(path, true)
  if (token !== epoch) return
  const audio = wx.createInnerAudioContext()
  player = audio
  onStop = done
  const from = Math.max(0, Number(start) || 0)
  audio.startTime = from
  audio.autoplay = false
  if (typeof volume === 'number' && Number.isFinite(volume)) audio.volume = Math.max(0, Math.min(1, volume))
  return new Promise((resolve, reject) => {
    let began = false
    let last = -1
    let watchdog
    const loaded = () => { clearTimeout(watchdog); resolve() }
    abortLoad = loaded
    const fail = () => {
      if (token !== epoch) return
      clearTimeout(watchdog)
      abortLoad = null
      if (began) wx.showToast({title:'播放中断',icon:'none'})
      else reject(new Error(demo(path) ? '请核对小程序示例音频包，导入步骤见源码范围文档。' : '音频播放失败，请检查音频文件和设备。'))
      lastDownload = null
      stop()
    }
    const update = () => {
      if (token !== epoch) return
      const now = currentTime()
      if (end != null && Number(end) > from && now >= Number(end)) {
        if (tick) tick(Number(end))
        stop()
      } else if (tick && now !== last && now >= from - 0.03) { last = now; tick(now) }
    }
    audio.onPlay(() => {
      if (token !== epoch) return
      began = true
      loaded()
      clearInterval(timer)
      timer = setInterval(update, end == null ? 150 : 45)
    })
    audio.onTimeUpdate(update)
    audio.onEnded(() => { if (token === epoch) stop() })
    audio.onError(fail)
    watchdog = setTimeout(fail, 13000)
    audio.src = source
    audio.play()
  })
}
function present(name, local) {
  if (typeof wx.shareFileMessage === 'function') {
    wx.shareFileMessage({filePath:local, fileName:name, fail() {
      wx.showToast({title:'文件已存到小程序',icon:'none'})
    }})
  } else wx.showModal({title:'已保存到小程序',content:local,showCancel:false})
  return local
}
function safeName(name) {
  const cleaned = String(name || 'result.json').replace(/[\\/:*?"<>|\u0000-\u001f]/g,'_').slice(-110)
  if (!cleaned || /^\.+$/.test(cleaned)) throw new Error('文件名无效')
  return cleaned
}
async function save(path, filename) {
  const temp = await download(path, false)
  const name = safeName(filename)
  const local = wx.env.USER_DATA_PATH + '/' + Date.now() + '_' + name
  await new Promise((resolve,reject) => wx.getFileSystemManager().copyFile({
    srcPath:temp, destPath:local, success:resolve, fail() { reject(new Error('保存失败，请检查小程序可用空间')) }
  }))
  return present(name,local)
}
async function exportFile(filename, content) {
  const name = safeName(filename)
  const local = wx.env.USER_DATA_PATH + '/' + Date.now() + '_' + name
  const data = typeof content === 'string' ? content : JSON.stringify(content, null, 2)
  await new Promise((resolve,reject) => wx.getFileSystemManager().writeFile({
    filePath:local, data, encoding:'utf8', success:resolve, fail() { reject(new Error('保存失败，请检查小程序可用空间')) }
  }))
  return present(name, local)
}
module.exports = {get,post,upload,chooseAudio,play,stop,currentTime,save,exportFile,current,connect,disconnect,LOCAL,address}

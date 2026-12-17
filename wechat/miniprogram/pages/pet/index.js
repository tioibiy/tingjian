const api = require('../../utils/api')
// The source distribution offers a subset of the original listening shelf.
function installed(path) {
  if (typeof wx.getFileSystemManager !== 'function') return true
  const fs = wx.getFileSystemManager()
  if (!fs.accessSync && !fs.readFileSync) return true
  for (const name of [path, path.slice(1)]) {
    try {
      if (fs.accessSync) fs.accessSync(name)
      else fs.readFileSync(name)
      return true
    } catch (_) {}
  }
  return false
}
const tracks = require('../../demo/petTracks').filter(t => installed(t.path))
const favoriteKey = 'tingjian:pet-favorites:v1'
const categories = {
  cat: [
    {id:'happy', name:'开心', description:'录音集把这组猫叫标为开心。听听每一声的尾音。'},
    {id:'rest', name:'休息', description:'休息时录下的低声呼噜。可以先自己听，留意呼吸的节奏。'},
    {id:'hunt', name:'捕猎', description:'录音集归在捕猎相关场景的猫叫。留意短音之间的停顿。'},
    {id:'daily', name:'日常', description:'从听到铃声到等着开饭，标题来自录音者的现场描述。'}
  ],
  dog: [
    {id:'low', name:'平静', description:'观看原视频的人给出了正向评价，觉得狗狗当时比较平静。'},
    {id:'medium', name:'活跃', description:'观看原视频的人给出了正向评价，评定的兴奋程度居中。'},
    {id:'high', name:'兴奋', description:'观看原视频的人给出了正向评价，觉得狗狗当时很兴奋。'},
    {id:'daily', name:'日常', description:'散步前和开饭前的叫声。标题来自录音者的现场描述。'}
  ]
}
for (const animal of Object.keys(categories)) {
  categories[animal] = categories[animal].filter(group =>
    tracks.some(t => t.animal === animal && t.group === group.id))
}
const tabs = [{id:'cat', name:'猫咪'}, {id:'dog', name:'狗狗'}, {id:'saved', name:'收藏'}]
  .filter(t => t.id === 'saved' || categories[t.id].length)
const names = {cat:'猫咪', dog:'狗狗'}
const groupOf = t => categories[t.animal].find(c => c.id === t.group)
function credits(t) {
  if (t.by) return t.by + ' · ' + t.license + ' · ' + t.url
  if (t.animal === 'dog') return 'EmotionalCanines · ' + t.ref + ' · ' + t.group + ' / Positive'
  return 'Cat Sound DB · ' + t.ref + ' · ' + ({happy:'Happy',rest:'Resting',hunt:'HuntingMind'})[t.group]
}
function readSaved() {
  try {
    const saved = wx.getStorageSync(favoriteKey)
    if (Array.isArray(saved)) return tracks.filter(t => saved.includes(t.id)).map(t => t.id)
  } catch (_) {}
  return []
}
Page({
  data: {
    tabs, total:tracks.length, active:'cat', group:'happy', groups:[], list:[], savedCount:0,
    title:'', description:'', playing:'', progress:0, details:false, error:''
  },
  onLoad() {
    this.token = 0
    this.saved = readSaved()
    const initial = tabs[0].id
    this.render(initial, initial === 'saved' ? '' : categories[initial][0].id)
  },
  render(active, group) {
    const groups = categories[active] || []
    const selected = groups.find(g => g.id === group)
    const list = tracks.filter(t => active === 'saved' ? this.saved.includes(t.id) :
      t.animal === active && t.group === group).map(t => ({
        ...t, saved:this.saved.includes(t.id), time:t.duration.toFixed(1) + ' 秒', credit:credits(t),
        label:active === 'saved' ? names[t.animal] + ' · ' + groupOf(t).name : ''
      }))
    this.setData({active, group, groups, list, savedCount:this.saved.length,
      title:selected ? selected.name : '我的收藏',
      description:selected ? selected.description : '收藏保存在这台设备上，轻点星标即可移出。'})
  },
  changeTab(e) {
    const active = e.currentTarget.dataset.id
    if (active === this.data.active || !tabs.some(t => t.id === active)) return
    this.stop()
    this.render(active, active === 'saved' ? '' : categories[active][0].id)
  },
  changeGroup(e) {
    const id = e.currentTarget.dataset.id
    if (this.data.group === id || !this.data.groups.some(g => g.id === id)) return
    this.stop()
    this.render(this.data.active, id)
  },
  favorite(e) {
    const id = e.currentTarget.dataset.id
    if (!this.data.list.some(t => t.id === id)) return
    const next = this.saved.includes(id) ? this.saved.filter(k => k !== id) : this.saved.concat(id)
    try { wx.setStorageSync(favoriteKey, next) }
    catch (_) { wx.showToast({title:'收藏保存失败，请检查设备空间',icon:'none'}); return }
    this.saved = next
    if (this.data.active === 'saved' && this.data.playing === id) this.stop()
    this.render(this.data.active, this.data.group)
  },
  stop() {
    ++this.token
    api.stop()
    this.setData({playing:'', progress:0, error:''})
  },
  async play(e) {
    const id = e.currentTarget.dataset.id
    const track = this.data.list.find(t => t.id === id)
    if (!track) return
    if (id === this.data.playing) { this.stop(); return }
    const token = ++this.token
    this.setData({playing:id, progress:0, error:''})
    try {
      await api.play(track.path, 0, undefined, () => {
        if (token === this.token) this.setData({playing:'', progress:0})
      }, now => {
        if (token === this.token) this.setData({progress:Math.round(track.bars.length * now / track.duration)})
      }, .45)
    } catch (_) {
      if (token === this.token) this.setData({playing:'', progress:0, error:'播放失败，请检查设备音频输出后重试。'})
    }
  },
  details() { this.setData({details:!this.data.details}) },
  onHide() { this.stop() },
  onUnload() { this.stop() }
})

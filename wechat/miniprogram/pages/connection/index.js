const api = require('../../utils/api')
Page({
  data: {host:'',code:'',local:false,dev:false,localOnly:false,connecting:false,error:'',probe:''},
  onLoad() {
    const entry = api.current()
    const dev = typeof wx.getDeviceInfo === 'function' && wx.getDeviceInfo().platform === 'devtools'
    const local = entry.host === api.LOCAL && !!dev
    this.setData({dev,local,localOnly:entry.localOnly,host: entry.host === api.LOCAL ? '' : entry.host,code:entry.code})
  },
  useLocal() {
    if (this.data.connecting) return
    api.disconnect()
    wx.navigateBack()
  },
  mode(e) {
    if (!this.data.connecting) this.setData({local:this.data.dev && e.currentTarget.dataset.mode === 'local',error:'',probe:''})
  },
  change(e) { this.setData({[e.currentTarget.dataset.field]:e.detail.value,error:'',probe:''}) },
  copyProbe() {
    if (this.data.probe) wx.setClipboardData({data:this.data.probe})
  },
  async check() {
    if (this.data.connecting) return
    this.setData({connecting:true,error:'',probe:''})
    let probe = ''
    try {
      const address = api.address(this.data.local ? api.LOCAL : this.data.host)
      if (!this.data.local) {
        if (address.startsWith('http://127.0.0.1:')) throw new Error('手机请使用电脑窗口显示的 Wi-Fi 地址，127.0.0.1 指向手机本身。')
        if (!/^\d{10}$/.test(this.data.code)) throw new Error('请填写电脑服务窗口显示的10位连接码。')
        probe = address + '/'
      }
      await api.connect(address, this.data.code)
      wx.showToast({title:'已连接电脑',icon:'success'})
      wx.navigateBack()
    } catch (e) { this.setData({error:e.message,probe}) }
    finally { this.setData({connecting:false}) }
  }
})

App({
  globalData: {reviewKind: ''},
  pendingAudio: null,
  onHide() { require('./utils/api').stop() }
})

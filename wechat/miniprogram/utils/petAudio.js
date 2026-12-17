// Keep the recording for replay and export. Prepare a copy at training rate for inference.
const RECORDER_OPTIONS = { duration: 5000, sampleRate: 16000, numberOfChannels: 1, format: 'wav' }
const MAX_BYTES = 4 * 1024 * 1024
const FORMAT = '请录制一段声音，或选用标准 PCM WAV 文件。'
const INVALID = '录音文件损坏，请重新录制或选择完整的 WAV 文件。'
const TOO_BIG = '手机识别支持 4 MB 以内的短录音，可用电脑分析大文件。'

function checkFormat(rate, channels, frames) {
  if (!Number.isInteger(rate) || rate < 8000 || rate > 48000 || (channels !== 1 && channels !== 2)) {
    throw new Error('请使用 8 至 48 kHz 的单声道或双声道录音。')
  }
  if (!Number.isInteger(frames) || frames < rate * 0.2 || frames > rate * 10) {
    throw new Error('手机识别支持 0.2 至 10 秒的录音。')
  }
}

function readWav(view) {
  // "fmt " and "data" can be separated by padded metadata chunks.
  const limit = view.getUint32(4, true) + 8
  if (limit !== view.byteLength || view.getUint32(8) !== 0x57415645) throw new Error(INVALID)
  let format, channels, rate, bits, stride, data, size
  for (let pos = 12; pos < limit;) {
    if (pos + 8 > limit) throw new Error(INVALID)
    const tag = view.getUint32(pos)
    const n = view.getUint32(pos + 4, true)
    pos += 8
    if (pos + n > limit) throw new Error(INVALID)
    if (tag === 0x666d7420) { // fmt
      if (format !== undefined || n < 16) throw new Error(INVALID)
      format = view.getUint16(pos, true)
      channels = view.getUint16(pos + 2, true)
      rate = view.getUint32(pos + 4, true)
      stride = view.getUint16(pos + 12, true)
      bits = view.getUint16(pos + 14, true)
      if (format === 0xfffe) { // WAVE_FORMAT_EXTENSIBLE, standard audio subformat GUID
        if (n < 40 || view.getUint16(pos + 16, true) < 22 || view.getUint16(pos + 16, true) > n - 18 ||
            view.getUint32(pos + 28) !== 0x00001000 || view.getUint32(pos + 32) !== 0x800000aa ||
            view.getUint32(pos + 36) !== 0x00389b71) throw new Error(FORMAT)
        format = view.getUint32(pos + 24, true)
      }
      if (!(format === 1 && [8, 16, 24, 32].includes(bits)) && !(format === 3 && bits === 32)) {
        throw new Error(FORMAT)
      }
      if (!stride || stride !== channels * bits / 8 || view.getUint32(pos + 8, true) !== rate * stride) {
        throw new Error(INVALID)
      }
    } else if (tag === 0x64617461) { // data
      if (data !== undefined) throw new Error(INVALID)
      data = pos
      size = n
    }
    pos += n + (n & 1)
  }
  if (data === undefined || !stride || size % stride) throw new Error(INVALID)
  const count = size / stride
  checkFormat(rate, channels, count)
  const samples = new Float32Array(count)
  const step = bits / 8
  function value(pos) {
    if (format === 3) return view.getFloat32(pos, true)
    if (bits === 8) return (view.getUint8(pos) - 128) / 128
    if (bits === 16) return view.getInt16(pos, true) / 32768
    if (bits === 24) return (view.getUint16(pos, true) + (view.getInt8(pos + 2) << 16)) / 8388608
    return view.getInt32(pos, true) / 2147483648
  }
  for (let i = 0, p = data; i < count; i++, p += stride) {
    samples[i] = channels === 1 ? value(p) : (value(p) + value(p + step)) / 2
  }
  return { samples, sampleRate: rate }
}

async function readMp3(bytes) {
  // Bound the size sent to native decoders. WAV works even without Web Audio.
  const unsupported = new Error('当前设备无法解码这段录音。' + FORMAT)
  if (bytes.byteLength > 512 * 1024) throw new Error('请使用 512 KB 以内的短 MP3，或选用 PCM WAV 文件。')
  if (!wx.createWebAudioContext) throw unsupported
  let context, timer
  try {
    let decoded
    try {
      context = wx.createWebAudioContext()
      decoded = await new Promise((resolve, reject) => {
        timer = setTimeout(reject, 8000)
        const result = context.decodeAudioData(bytes, resolve, reject)
        if (result && typeof result.then === 'function') result.then(resolve, reject)
      })
    } catch (_) { throw unsupported }
    if (!decoded || typeof decoded.getChannelData !== 'function') throw unsupported
    const { sampleRate, numberOfChannels, length } = decoded
    checkFormat(sampleRate, numberOfChannels, length)
    const samples = new Float32Array(length)
    for (let c = 0; c < numberOfChannels; c++) {
      const channel = decoded.getChannelData(c)
      if (!channel || channel.length !== length) throw unsupported
      for (let i = 0; i < length; i++) samples[i] += channel[i] / numberOfChannels
    }
    return { samples, sampleRate }
  } finally {
    clearTimeout(timer)
    if (context && context.close) {
      try { Promise.resolve(context.close()).catch(() => {}) } catch (_) {}
    }
  }
}

async function localBytes(path) {
  const fs = wx.getFileSystemManager()
  const demo = /^\/demo\/[a-zA-Z0-9_.-]+\.(wav|mp3)$/i.test(path)
  const fail = () => new Error('录音读取失败，请重新选择文件或录音。')
  const read = filePath => new Promise((resolve, reject) => fs.readFile({
    filePath, success: res => resolve(res.data), fail: () => reject(fail())
  }))
  // Packaged files may use a root-relative path without the leading slash.
  if (demo) return read(path).catch(() => read(path.slice(1)))
  if (!path || (/^https?:/i.test(path) && !/^https?:\/\/(tmp|usr)\//i.test(path))) throw fail()
  const size = await new Promise((resolve, reject) => fs.stat({
    path, success: res => resolve(res.stats && res.stats.size), fail: () => reject(fail())
  }))
  if (!Number.isInteger(size) || size <= 0) throw fail()
  if (size > MAX_BYTES) throw new Error(TOO_BIG)
  return read(path)
}

async function readAudio(path) {
  const bytes = await localBytes(path)
  if (!bytes || bytes.byteLength < 12) throw new Error(INVALID)
  if (bytes.byteLength > MAX_BYTES) throw new Error(TOO_BIG)
  const view = new DataView(bytes)
  const header = view.getUint32(0)
  let audio
  if (header === 0x52494646) audio = readWav(view) // RIFF
  else if ((header >>> 8) === 0x494433 || (header >>> 21) === 0x7ff) audio = await readMp3(bytes)
  else throw new Error(FORMAT)
  const samples = audio.samples
  // Test AC energy, so a constant DC offset cannot pass as a sound.
  let sum = 0, energy = 0
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) throw new Error(INVALID)
    const x = Math.max(-1, Math.min(1, samples[i]))
    samples[i] = x
    sum += x
    energy += x * x
  }
  if (energy / samples.length - (sum / samples.length) ** 2 < 1e-7) {
    throw new Error('这段录音声音太轻，请在安静处靠近声源重新录制。')
  }
  return audio
}

function waveform(samples) {
  const bars = []
  let high = 0, pos = 0
  for (let i = 1; i <= 48; i++) {
    const end = Math.floor(i * samples.length / 48)
    let peak = 0
    while (pos < end) peak = Math.max(peak, Math.abs(samples[pos++]))
    bars.push(peak)
    high = Math.max(high, peak)
  }
  return bars.map(p => Math.max(5, Math.round(100 * Math.sqrt(p / (high || 1)))))
}

function modelAudio(samples, sampleRate, key) {
  const target = key === 'cat' ? 8000 : 16000
  if (sampleRate === target) return {samples, sampleRate}
  // Windowed sinc with a low-pass cutoff at the lower Nyquist frequency.
  // Limit the number of fractional delays for unusual input sample rates.
  const scale = Math.min(1, target / sampleRate)
  const radius = Math.ceil(10 / scale)
  const out = new Float32Array(Math.round(samples.length * target / sampleRate))
  const kernels = []
  for (let n = 0; n < out.length; n++) {
    const position = n * sampleRate / target
    const center = Math.floor(position)
    const phase = Math.round((position - center) * 256)
    if (!kernels[phase]) {
      const kernel = new Float64Array(2 * radius + 1)
      let sum = 0
      for (let i = -radius; i <= radius; i++) {
        const x = i - phase / 256
        if (Math.abs(x) >= radius) continue
        const y = Math.PI * x * scale
        const w = Math.PI * x / radius
        const window = .42 + .5 * Math.cos(w) + .08 * Math.cos(2 * w)
        kernel[i + radius] = window * (y === 0 ? 1 : Math.sin(y) / y)
        sum += kernel[i + radius]
      }
      for (let i = 0; i < kernel.length; i++) kernel[i] /= sum
      kernels[phase] = kernel
    }
    const kernel = kernels[phase]
    const start = Math.max(0, center - radius)
    const end = Math.min(samples.length, center + radius + 1)
    let value = 0
    for (let i = start; i < end; i++) value += samples[i] * kernel[i - center + radius]
    out[n] = Math.max(-1, Math.min(1, value))
  }
  return {samples:out, sampleRate:target}
}

module.exports = { readAudio, waveform, RECORDER_OPTIONS, modelAudio }

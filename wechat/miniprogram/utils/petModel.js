// Native-rate acoustic features matching src/animal_voice/context_training.py.
// Only the five small linear classifiers are needed at runtime.
const heads = require('./petWeights')
const EPS = 1e-12
const BANDS = 40
const MFCC = 13

// Radix-2 FFT. Fill the real input in bit-reversed order, then reuse both
// buffers for every frame. Only positive-frequency power is retained.
function fftPlan(size) {
  const reverse = new Uint16Array(size)
  const cos = new Float64Array(size / 2)
  const sin = new Float64Array(size / 2)
  for (let i = 1; i < size; i++) {
    reverse[i] = (reverse[i >> 1] >> 1) | ((i & 1) * (size >> 1))
  }
  for (let i = 0; i < size / 2; i++) {
    cos[i] = Math.cos(2 * Math.PI * i / size)
    sin[i] = -Math.sin(2 * Math.PI * i / size)
  }
  const real = new Float64Array(size)
  const imag = new Float64Array(size)
  const power = new Float64Array(size / 2 + 1)
  function transform() {
    imag.fill(0)
    for (let half = 1; half < size; half *= 2) {
      const step = size / (half * 2)
      for (let base = 0; base < size; base += half * 2) {
        for (let i = base, k = 0; i < base + half; i++, k += step) {
          const j = i + half
          const r = cos[k] * real[j] - sin[k] * imag[j]
          const v = sin[k] * real[j] + cos[k] * imag[j]
          real[j] = real[i] - r
          imag[j] = imag[i] - v
          real[i] += r
          imag[i] += v
        }
      }
    }
    for (let i = 0; i < power.length; i++) {
      power[i] = real[i] * real[i] + imag[i] * imag[i]
    }
    return power
  }
  return { reverse, real, transform }
}

// Keep only the nonzero intervals of the triangular filters.
function melFilters(rate, binHz) {
  const first = Math.log(1 + 20 / 700)
  const last = Math.log(1 + rate / 1400)
  const edges = []
  for (let k = 0; k <= BANDS + 1; k++) {
    edges.push(700 * (Math.exp(first + (last - first) * k / (BANDS + 1)) - 1))
  }
  const filters = []
  for (let k = 0; k < BANDS; k++) {
    const lo = edges[k], mid = edges[k + 1], hi = edges[k + 2]
    const start = Math.ceil(lo / binHz)
    const end = Math.floor(Math.min(rate / 2, hi) / binHz)
    const weights = new Float64Array(end - start + 1)
    let sum = 0
    for (let i = 0; i < weights.length; i++) {
      const hz = (i + start) * binHz
      weights[i] = Math.max(0, Math.min((hz - lo) / (mid - lo), (hi - hz) / (hi - mid)))
      sum += weights[i]
    }
    for (let i = 0; i < weights.length; i++) weights[i] /= Math.max(sum, EPS)
    filters.push({ start, weights })
  }
  return filters
}

// First 13 rows of the orthonormal DCT-II matrix, independent of sample rate.
const dct = new Float64Array(MFCC * BANDS)
for (let i = 0; i < MFCC; i++) {
  for (let k = 0; k < BANDS; k++) {
    dct[i * BANDS + k] = Math.sqrt((i ? 2 : 1) / BANDS) * Math.cos(Math.PI * (k + 0.5) * i / BANDS)
  }
}

function quantile(sorted, q) {
  const pos = q * (sorted.length - 1)
  const lo = Math.floor(pos)
  return sorted[lo] + (sorted[Math.ceil(pos)] - sorted[lo]) * (pos - lo)
}

function summarize(series, features) {
  const n = series[0].length
  for (let i = 0; i < series.length; i++) {
    const x = series[i]
    let total = 0, variance = 0
    for (let t = 0; t < n; t++) total += x[t]
    const mean = total / n
    for (let t = 0; t < n; t++) variance += (x[t] - mean) * (x[t] - mean)
    const std = Math.sqrt(variance / n)
    if (i < MFCC) {
      let delta = 0
      for (let t = 1; t < n; t++) delta += Math.abs(x[t] - x[t - 1])
      x.sort()
      features[i] = mean
      features[MFCC + i] = std
      features[2 * MFCC + i] = quantile(x, 0.1)
      features[3 * MFCC + i] = quantile(x, 0.9)
      features[4 * MFCC + i] = delta / Math.max(1, n - 1)
    } else {
      const index = 5 * MFCC + (i - MFCC) * 2
      features[index] = mean
      features[index + 1] = std
    }
  }
}

function acousticFeatures(samples, sampleRate, rejectSilence = false) {
  if (!(samples instanceof Float32Array) || samples.length < 2) throw new Error('请提供一段单声道录音。')
  if (!Number.isInteger(sampleRate) || sampleRate < 8000 || sampleRate > 48000) {
    throw new Error('请选择采样率在 8 到 48 kHz 之间的录音。')
  }
  if (samples.length > sampleRate * 30) throw new Error('请选择 30 秒以内的录音。')
  let min = Infinity, max = -Infinity, energy = 0
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i]
    if (!Number.isFinite(x) || Math.abs(x) > 1) throw new Error('音频数据异常，请重新录音。')
    min = Math.min(min, x)
    max = Math.max(max, x)
    energy += x * x
  }
  const rms = Math.sqrt(energy / samples.length)
  if (rejectSilence && (rms < 1e-5 || max - min < 1e-5)) {
    throw new Error('声音太轻，请录下一声清晰的叫声。')
  }
  const features = new Float32Array(83)
  features[79] = samples.length / sampleRate
  features[80] = Math.max(Math.abs(min), Math.abs(max))
  features[81] = rms
  features[82] = features[80] / Math.max(EPS, rms)

  const window = Math.round(0.032 * sampleRate)
  // Python round ties to even, relevant for e.g. 22,050 Hz.
  const step = 0.010 * sampleRate
  const hop = step % 2 === 0.5 ? Math.floor(step) : Math.round(step)
  const count = 1 + Math.ceil(Math.max(0, samples.length - window) / hop)
  const hann = new Float64Array(window)
  for (let i = 0; i < window; i++) hann[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (window - 1))
  let size = 1
  while (size < window) size *= 2
  const fft = fftPlan(size)
  const binHz = sampleRate / size
  const filters = melFilters(sampleRate, binHz)
  const mel = new Float64Array(BANDS)
  const previous = new Float64Array(size / 2 + 1)
  const series = []
  for (let i = 0; i < MFCC + 7; i++) series.push(new Float64Array(count))

  for (let t = 0; t < count; t++) {
    const offset = t * hop
    let squares = 0, crossings = 0, lastSign = false
    if (size > window) fft.real.fill(0)
    for (let i = 0; i < window; i++) {
      const value = offset + i < samples.length ? samples[offset + i] : 0
      const sign = value < 0 || Object.is(value, -0)
      if (i && sign !== lastSign) crossings++
      lastSign = sign
      squares += value * value
      fft.real[fft.reverse[i]] = value * hann[i]
    }
    const power = fft.transform()
    for (let k = 0; k < BANDS; k++) {
      const filter = filters[k]
      let total = 0
      for (let i = 0; i < filter.weights.length; i++) {
        total += power[i + filter.start] * filter.weights[i]
      }
      mel[k] = Math.log(Math.max(EPS, total))
    }
    for (let k = 0; k < MFCC; k++) {
      let total = 0
      for (let i = 0; i < BANDS; i++) total += dct[k * BANDS + i] * mel[i]
      series[k][t] = total
    }
    let total = 0, weighted = 0, logPower = 0
    for (let i = 0; i < power.length; i++) {
      total += power[i]
      weighted += power[i] * i * binHz
      logPower += Math.log(Math.max(EPS, power[i]))
    }
    const denom = Math.max(EPS, total)
    const centroid = weighted / denom
    let variance = 0, rolloff = 0, cumulative = 0, flux = 0
    for (let i = 0; i < power.length; i++) {
      const density = power[i] / denom
      const delta = i * binHz - centroid
      variance += density * delta * delta
      if (cumulative < 0.85 && cumulative + density >= 0.85) rolloff = i * binHz
      cumulative += density
      const diff = density - previous[i]
      flux += diff * diff
      previous[i] = density
    }
    series[13][t] = Math.log(Math.max(EPS, Math.sqrt(squares / window)))
    series[14][t] = crossings / (window - 1)
    series[15][t] = centroid
    series[16][t] = Math.sqrt(variance)
    series[17][t] = rolloff
    series[18][t] = Math.exp(logPower / power.length) / Math.max(EPS, total / power.length)
    series[19][t] = t ? Math.sqrt(flux) : 0
  }
  summarize(series, features)
  return features
}

function classify(head, features) {
  const logits = head.weights.map((weights, index) => {
    let value = head.bias[index]
    for (let i = 0; i < weights.length; i++) value += features[i] * weights[i]
    return value
  })
  const best = Math.max(...logits)
  const exp = logits.map(x => Math.exp(x - best))
  const sum = exp.reduce((a, b) => a + b, 0)
  const scores = head.labels.map((label, i) => ({ label, score: exp[i] / sum }))
  const top = scores[logits.indexOf(best)]
  // Dogs have a training-configured cutoff. For cats, flag a split vote
  // in the UI if no class receives half of the total score.
  return { title: head.title, label: top.label, scores,
    low_confidence: top.score < (head.threshold || 0.5) }
}

function predict(samples, sampleRate, key) {
  if (key !== 'cat' && key !== 'husky' && key !== 'shiba') {
    throw new Error('请先选择猫咪或对应犬种。')
  }
  const features = acousticFeatures(samples, sampleRate, true)
  return {
    summary: heads[key].map(head => classify(head, features)),
    note: key === 'cat'
      ? '轻量模型按采集情境给猫叫打分，结果仅供参考。请结合现场环境观察猫咪。'
      : '轻量模型按人的听感评分，结果仅供参考。唤醒度反映声音有多激动，效价反映听感偏向积极还是消极。'
  }
}

module.exports = { acousticFeatures, predict }

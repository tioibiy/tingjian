/* Local bird-call retrieval. Keep extraction identical in Node and browsers. */
;(function (root) {
  'use strict'
  const N = 512, RATE = 24000, HOP = 192, BANDS = 64
  const bitrev = new Uint16Array(N)
  const windowing = new Float64Array(N)
  const cos = new Float64Array(N / 2), sin = new Float64Array(N / 2)
  for (let n = 0; n < N; n++) {
    bitrev[n] = (bitrev[n >> 1] >> 1) | ((n & 1) << 8)
    windowing[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / (N - 1))
    if (n < N / 2) {
      cos[n] = Math.cos(2 * Math.PI * n / N)
      sin[n] = -Math.sin(2 * Math.PI * n / N)
    }
  }

  // Triangular bands, denser at low frequencies. Also reduce wind below 800 Hz.
  const filters = []
  for (let i = 1; i < N / 2; i++) {
    const hz = i * RATE / N
    const pos = (Math.log((hz + 4500) / 4800) / Math.log(14500 / 4800)) * (BANDS + 1) - 1
    const rolloff = Math.min(1, (hz / 800) ** 4)
    for (let j = Math.floor(pos); j <= Math.ceil(pos); j++) {
      if (j >= 0 && j < BANDS) filters.push({ i, j, w: (1 - Math.abs(pos - j)) * rolloff })
    }
  }

  function spectrum(x, off, real, imag) {
    imag.fill(0)
    for (let k = 0; k < N; k++) real[bitrev[k]] = x[off + k] * windowing[k]
    for (let h = 1; h < N; h *= 2) {
      const step = N / (2 * h)
      for (let base = 0; base < N; base += 2 * h) {
        for (let i = base, k = 0; i < base + h; i++, k += step) {
          const j = i + h
          const r = real[j] * cos[k] - imag[j] * sin[k]
          const a = real[j] * sin[k] + imag[j] * cos[k]
          real[j] = real[i] - r
          imag[j] = imag[i] - a
          real[i] += r
          imag[i] += a
        }
      }
    }
    const frame = new Float64Array(BANDS)
    for (const { i, j, w } of filters) frame[j] += w * (real[i] * real[i] + imag[i] * imag[i])
    return frame
  }

  function unit(array, weight = 1) {
    let total = 0
    for (const v of array) total += v * v
    const scale = weight / Math.max(1e-12, Math.sqrt(total))
    return Array.from(array, v => v * scale)
  }

  function extract(samples, rate) {
    if (!(samples instanceof Float32Array) || !Number.isInteger(rate) || rate < 8000 || rate > 96000)
      throw Error('请使用采样率在 8 至 96 kHz 的单声道录音。')
    if (samples.length < rate * 0.15 || samples.length > rate * 10)
      throw Error('请选取 0.15 至 10 秒的鸟鸣。')
    let lo = Infinity, hi = -Infinity, energy = 0
    for (const v of samples) {
      if (!Number.isFinite(v) || Math.abs(v) > 8) throw Error('录音含异常采样。')
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
      energy += v * v
    }
    if (hi - lo < 1e-5 || energy < samples.length * 1e-10) throw Error('声音过轻，请选一段清晰的鸟鸣。')
    const x = new Float32Array(Math.floor(samples.length * RATE / rate))
    for (let i = 0; i < x.length; i++) {
      const p = i * rate / RATE, k = Math.floor(p)
      x[i] = samples[k] + (p - k) * (samples[Math.min(k + 1, samples.length - 1)] - samples[k])
    }
    const frames = [], real = new Float64Array(N), imag = new Float64Array(N)
    let peak = 0
    for (let i = 0; i <= x.length - N; i += HOP) {
      const frame = spectrum(x, i, real, imag)
      frames.push(frame)
      for (const v of frame) peak = Math.max(v, peak)
    }
    if (peak < 1e-10) throw Error('请选择一段包含鸟鸣的录音。')
    const count = frames.length
    const floor = new Float64Array(BANDS), buffer = new Float64Array(count)
    const bands = Array.from({ length: 6 }, () => new Float64Array(BANDS))
    const [average, strong, change, base, concentration, maxima] = bands
    for (let j = 0; j < BANDS; j++) {
      for (let t = 0; t < count; t++) buffer[t] = frames[t][j]
      buffer.sort()
      floor[j] = buffer[Math.floor(count * 0.2)] + 1e-5 * peak
      base[j] = Math.log1p(buffer[Math.floor(count * 0.90)] / (peak * 0.0001))
    }
    let prev = new Float64Array(BANDS)
    const envelope = new Float64Array(count), topBand = new Int32Array(count)
    for (let t = 0; t < count; t++) {
      const f = frames[t]
      let total = 1e-12, best = 0
      for (let j = 0; j < BANDS; j++) {
        const relative = Math.max(0, f[j] - floor[j]) / Math.sqrt(floor[j] * peak)
        f[j] = Math.log1p(2 * relative)
        if (f[j] > best) { best = f[j]; topBand[t] = j }
        total += f[j] * f[j]
        average[j] += f[j]
        strong[j] += f[j] ** 2
        change[j] += Math.abs(f[j] - prev[j])
        maxima[j] = Math.max(maxima[j], f[j])
      }
      for (let j = 0; j < BANDS; j++) concentration[j] += f[j] ** 3 / total
      envelope[t] = best
      prev = f
    }
    const movement = new Float64Array(17), occupancy = new Float64Array(12)
    const correlation = new Float64Array(24)
    for (let t = 0; t < count; t++) {
      const f = frames[t]
      let sum = 0, sq = 1e-12
      for (let j = 0; j < BANDS; j++) { sum += f[j]; sq += f[j] * f[j] }
      occupancy[Math.min(11, Math.floor(1.5 * Math.sqrt(sum * sum / sq)))] += envelope[t]
      if (t) {
        const shift = Math.max(-8, Math.min(8, topBand[t] - topBand[t - 1]))
        movement[shift + 8] += Math.min(envelope[t], envelope[t - 1])
      }
      for (let k = 0; k < 12; k++) {
        const lag = Math.round(1.45 ** k)
        if (lag > t) break
        const older = frames[t - lag]
        let dot = 0
        for (let j = 0; j < BANDS; j++) dot += f[j] * older[j]
        correlation[k] += dot
        correlation[12 + k] += envelope[t] * envelope[t - lag]
      }
    }
    const duration = Math.log(samples.length / rate)
    return Float32Array.from([...bands.flatMap(b => unit(b)), ...unit(movement),
      ...unit(occupancy), ...unit(correlation), duration])
  }

  // Decode once, keeping training examples in a flat signed-byte matrix.
  function decode(text) {
    return Uint8Array.from(atob(text), c => c.charCodeAt(0))
  }
  function unpack(text) {
    const data = new DataView(decode(text).buffer)
    const values = new Float32Array(data.byteLength / 4)
    for (let k = 0; k < values.length; k++) values[k] = data.getFloat32(4 * k, true)
    return values
  }
  let index
  function openIndex() {
    if (index) return index
    const data = root.TJBirdIndex
    if (!data || data.version !== 1) throw Error('鸟鸣索引加载失败，请刷新页面。')
    const mean = unpack(data.mean), scale = unpack(data.scale)
    const transform = unpack(data.transform), classes = decode(data.classes)
    const library = new Int8Array(decode(data.library).buffer)
    const dim = data.acousticDims + data.names.length
    if (mean.length !== 438 || scale.length !== mean.length || transform.length !== dim * mean.length ||
      library.length !== classes.length * dim) throw Error('鸟鸣索引版本错误，请刷新页面。')
    const norms = new Float64Array(classes.length)
    for (let i = 0; i < classes.length; i++) {
      let norm = 0
      for (let k = 0; k < dim; k++) norm += library[i * dim + k] ** 2
      norms[i] = Math.sqrt(norm)
    }
    index = { mean, scale, transform, classes, library, dim, norms, names: data.names }
    return index
  }

  function rank(features) {
    const { mean, scale, transform, classes, library, dim, norms, names } = openIndex()
    const scaled = new Float64Array(mean.length)
    for (let j = 0; j < mean.length; j++) {
      const z = (features[j] - mean[j]) / scale[j]
      scaled[j] = Math.max(-4, Math.min(4, z)) * (j >= 384 ? 2 : 1)
    }
    const projected = new Float64Array(dim)
    for (let k = 0; k < dim; k++) {
      let sum = 0
      for (let j = 0; j < scaled.length; j++) sum += transform[k * scaled.length + j] * scaled[j]
      projected[k] = sum
    }
    // Equal weight for the fitted label coordinates and acoustic coordinates.
    const query = [...unit(projected.subarray(0, names.length), Math.SQRT1_2),
      ...unit(projected.subarray(names.length), Math.SQRT1_2)]
    const votes = new Float64Array(names.length)
    for (let i = 0; i < classes.length; i++) {
      let dot = 0
      for (let k = 0; k < dim; k++) dot += query[k] * library[i * dim + k]
      votes[classes[i]] += Math.exp(15 * dot / norms[i])
    }
    // Log-compress pooled evidence. Scores are not posterior probabilities.
    const best = [], ceiling = Math.log1p(classes.length * Math.exp(15))
    for (let i = 0; i < names.length; i++) {
      const score = Math.log1p(votes[i]) / ceiling
      let at = 0
      while (at < best.length && best[at].score >= score) at++
      if (at < 3) {
        best.splice(at, 0, { ...names[i], score })
        if (best.length > 3) best.pop()
      }
    }
    return best
  }
  function search(samples, rate) {
    return rank(extract(samples, rate))
  }
  const api = { extract, rank, search }
  if (typeof module !== 'undefined' && module.exports) module.exports = api
  else root.TJBirds = api
})(globalThis)

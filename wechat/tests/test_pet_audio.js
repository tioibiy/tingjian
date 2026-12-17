const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const { RECORDER_OPTIONS, readAudio, waveform, modelAudio } = require('../miniprogram/utils/petAudio')

const temp = 'wxfile://tmp_abc'
let input, reads = 0
global.wx = {
  getFileSystemManager() {
    return {
      stat({ path, success, fail }) {
        if (path === temp) success({ stats: { size: input.byteLength } })
        else fail()
      },
      readFile({ filePath, success, fail }) {
        reads++
        if (filePath.startsWith('/demo/')) return fail()
        const file = filePath === temp ? input : fs.readFileSync(path.resolve(__dirname, '../miniprogram', filePath))
        success({ data: file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) })
      }
    }
  }
}

// An odd-length padded JUNK chunk makes a hard-coded 44-byte PCM offset fail.
function makeWav({ bits = 16, channels = 1, rate = 16000, n = rate, format = 1, dc = false } = {}) {
  const stride = channels * bits / 8
  const buf = Buffer.alloc(54 + stride * n)
  buf.write('RIFF')
  buf.writeUInt32LE(buf.length - 8, 4)
  buf.write('WAVEfmt ', 8)
  buf.writeUInt32LE(16, 16)
  buf.writeUInt16LE(format, 20)
  buf.writeUInt16LE(channels, 22)
  buf.writeUInt32LE(rate, 24)
  buf.writeUInt32LE(rate * stride, 28)
  buf.writeUInt16LE(stride, 32)
  buf.writeUInt16LE(bits, 34)
  buf.write('JUNK', 36)
  buf.writeUInt32LE(1, 40)
  buf.write('data', 46)
  buf.writeUInt32LE(stride * n, 50)
  for (let i = 0, p = 54; i < n; i++) {
    for (let c = 0; c < channels; c++, p += bits / 8) {
      const x = (dc || i % 2 ? 1 : -1) * (c ? 0.25 : 0.5)
      if (format === 3) buf.writeFloatLE(x, p)
      else if (bits === 8) buf.writeUInt8(128 + 128 * x, p)
      else buf.writeIntLE(x * 2 ** (bits - 1), p, bits / 8)
    }
  }
  return buf
}

async function main() {
  for (const rate of [8000, 16000, 22050, 44100, 48000]) {
    const tone = hz => Float32Array.from({length: rate}, (_,i) => .25 * Math.sin(2 * Math.PI * hz * i / rate))
    for (const key of ['cat', 'husky']) {
      const input = modelAudio(tone(570),rate,key)
      const target = key === 'cat' ? 8000 : 16000
      assert.equal(input.sampleRate, target)
      assert.equal(input.samples.length, target)
      for (let i = 50; i < target-50; i+=7) {
        assert(Math.abs(input.samples[i] - .25 * Math.sin(2 * Math.PI * 570 * i / target)) < .001)
      }
      if (rate > 1.5 * target) {
        const out = modelAudio(tone(.72 * target),rate,key)
        assert(out.samples.subarray(60, -60).every(x => Math.abs(x) < .001))
      }
    }
  }
  assert.deepEqual(RECORDER_OPTIONS, { duration: 5000, sampleRate: 16000, numberOfChannels: 1, format: 'wav' })
  for (const name of ['cat', 'husky', 'shiba']) {
    const { samples, sampleRate } = await readAudio('/demo/' + name + '.wav')
    assert(samples instanceof Float32Array)
    assert.equal(sampleRate, name === 'cat' ? 8000 : 16000)
    const bars = waveform(samples)
    assert.equal(bars.length, 48)
    assert.equal(Math.max(...bars), 100)
    assert(Math.min(...bars) >= 5)
  }
  for (const bits of [8, 16, 24, 32]) {
    input = makeWav({ bits, channels: 2 })
    const { samples } = await readAudio(temp)
    assert.deepEqual([...samples.slice(0, 2)], [-0.375, 0.375])
  }
  const pcm = makeWav({ rate: 44100 })
  input = Buffer.concat([pcm.subarray(0, 36), Buffer.alloc(24), pcm.subarray(36)])
  input.writeUInt32LE(input.length - 8, 4)
  input.writeUInt32LE(40, 16)
  input.writeUInt16LE(0xfffe, 20)
  input.writeUInt16LE(22, 36)
  input.writeUInt16LE(16, 38)
  input.writeUInt32LE(4, 40)
  input.write('0100000000001000800000aa00389b71', 44, 'hex')
  assert.equal((await readAudio(temp)).samples[1], 0.5)
  input[48] = 1
  await assert.rejects(readAudio(temp), /PCM WAV/)
  for (const n of [3200, 80000, 160000]) {
    input = makeWav({ n, format: 3, bits: 32 })
    const { samples } = await readAudio(temp)
    assert.equal(samples.length, n)
    assert.equal(samples[1], 0.5)
  }
  input.writeFloatLE(NaN, 54)
  await assert.rejects(readAudio(temp), /损坏/)
  for (const n of [3199, 160001]) {
    input = makeWav({ n })
    await assert.rejects(readAudio(temp), /0.2 至 10 秒/)
  }
  input = makeWav({ dc: true })
  await assert.rejects(readAudio(temp), /太轻/)
  input.fill(0, 54)
  await assert.rejects(readAudio(temp), /太轻/)
  for (const opts of [{ rate: 96000 }, { channels: 3 }]) {
    input = makeWav(opts)
    await assert.rejects(readAudio(temp), /单声道/)
  }
  input = makeWav({ format: 6 })
  await assert.rejects(readAudio(temp), /PCM WAV/)
  for (const pos of [4, 16, 28, 40, 50]) {
    input = makeWav()
    input.writeUInt32LE(0xffffffff, pos)
    await assert.rejects(readAudio(temp), /损坏/)
  }
  const previousReads = reads
  input = Buffer.alloc(4 * 1024 * 1024 + 1)
  await assert.rejects(readAudio(temp), /4 MB/)
  await assert.rejects(readAudio('https://example.org/audio.wav'), /读取失败/)
  assert.equal(reads, previousReads)
  input = Buffer.alloc(512 * 1024 + 1)
  input.write('ID3')
  await assert.rejects(readAudio(temp), /512 KB/)
  input = Buffer.alloc(88)
  input.write('ID3')
  await assert.rejects(readAudio(temp), /解码/)
  let closed = 0
  let decoder = (bytes, success) => success({
    sampleRate: 8000, length: 8000, numberOfChannels: 2,
    getChannelData: c => Float32Array.from({ length: 8000 }, (_, i) => i % 2 ? 0 : (c + 1) / 2)
  })
  wx.createWebAudioContext = () => ({ decodeAudioData: decoder, close() { closed++ } })
  assert.equal((await readAudio(temp)).samples[0], 0.75)
  decoder = (_, success, fail) => fail()
  await assert.rejects(readAudio(temp), /解码/)
  assert.equal(closed, 2)
  console.log('Phone audio input passed, including the three bundled pet recordings')
}
main().catch(e => { console.error(e); process.exitCode = 1 })

'use strict'

// node --test validation/bird.test.js
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const crypto = require('node:crypto')
const base = path.resolve(__dirname, '../public/birds')
const script = name => fs.readFileSync(path.join(base, name), 'utf8')
const wav = fs.readFileSync(path.join(base, 'marsh-tit.wav'))
const input = Float32Array.from({ length: (wav.length - 44) / 2 },
  (_, i) => wav.readInt16LE(44 + 2 * i) / 32768)
require('../public/birds/index.js')
const api = require('../public/birds/search.js')

test('the CC0 example has the expected source crop and format', () => {
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF')
  assert.equal(wav.readUInt16LE(22), 1)
  assert.equal(wav.readUInt32LE(24), 32000)
  assert.equal(wav.readUInt16LE(34), 16)
  assert.equal(input.length, 39040)
  const header = Buffer.from('32000:1:float32le')
  const hash = crypto.createHash('sha256').update(header).update(Buffer.from(input.buffer)).digest('hex')
  assert.equal(hash, '1f689c6bfba2d46bf987a432ac58fc9b2484944e44749d4831889f9a90175861')
})

test('browser scripts rank the held-out example identically to Node', () => {
  const scope = vm.createContext({ Float32Array, atob })
  vm.runInContext(script('index.js') + '\n' + script('search.js'), scope)
  assert.equal(scope.TJBirdIndex.names.length, 34)
  assert.equal(atob(scope.TJBirdIndex.classes).length, 1693)
  const result = scope.TJBirds.search(input, 32000)
  assert.equal(result[0].species, 'Poecile palustris')
  assert.equal(new Set(result.map(item => item.species)).size, 3)
  assert.equal(JSON.stringify(result), JSON.stringify(api.search(input, 32000)))
  assert.ok(result.every((item, i) => item.score >= 0 && item.score <= 1 &&
    (!i || item.score <= result[i - 1].score)))
})

test('changes in playback rate and amplitude keep the reference match', () => {
  for (const rate of [16000, 22050, 24000, 44100, 48000, 96000]) {
    const resampled = Float32Array.from({ length: Math.round(input.length * rate / 32000) }, (_, i) => {
      const pos = i * 32000 / rate, k = Math.floor(pos)
      return 0.5 * (input[k] + (pos - k) * ((input[k + 1] || 0) - input[k]))
    })
    assert.equal(api.search(resampled, rate)[0].species, 'Poecile palustris')
  }
})

test('short, long, invalid and silent inputs are rejected', () => {
  for (const [audio, rate] of [[input, 4000], [input, 192000], [input, NaN],
    [input.subarray(0, 4799), 32000], [new Float32Array(320001), 32000],
    [new Float32Array(32000), 32000], [new Float32Array(32000).fill(0.5), 32000],
    [new Float32Array(32000).fill(NaN), 32000], [null, 32000]]) {
    assert.throws(() => api.search(audio, rate))
  }
  assert.equal(api.search(input.slice(0, 4800), 32000).length, 3)
})

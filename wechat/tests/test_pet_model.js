// Standalone checks, run with node wechat/tests/test_pet_model.js.
const assert = require('assert')
const { acousticFeatures, predict } = require('../miniprogram/utils/petModel')

const quiet = new Float32Array(8000)
assert.throws(() => predict(quiet, 8000, 'cat'), /声音太轻/)
assert.throws(() => predict(quiet.fill(0.25), 8000, 'shiba'), /声音太轻/)
assert.throws(() => predict(quiet, 8000, 'dog'), /犬种/)
assert.throws(() => predict(quiet, 8000, 'constructor'), /犬种/)
assert.throws(() => predict(quiet, 4000, 'cat'), /采样率/)
assert.throws(() => predict(new Float32Array(0), 8000, 'cat'), /录音/)
assert.throws(() => predict(new Float32Array(240001), 8000, 'cat'), /30 秒/)
for (const value of [NaN, Infinity, 300]) {
  assert.throws(() => predict(Float32Array.of(0, value), 16000, 'husky'), /音频数据异常/)
}

// The first and last frames can be silent or padded in a real recording.
const single = acousticFeatures(Float32Array.of(-0, 0, 0.5), 8000)
assert.strictEqual(single.length, 83)
assert(single.every(Number.isFinite))
assert.strictEqual(single[80], 0.5)
assert.strictEqual(single[67], Math.fround(1 / 255))
assert.strictEqual(single[77], 0)

for (const rate of [8000, 16000, 22050, 48000]) {
  const samples = Float32Array.from({ length: rate }, (_, i) =>
    i < rate / 8 ? 0 : 0.23 * Math.cos(i * 2 * Math.PI * 467 / rate))
  const initial = samples.slice()
  for (const key of ['cat', 'husky', 'shiba']) {
    const result = predict(samples, rate, key)
    assert.match(result.note, /轻量模型.*参考/)
    assert.strictEqual(result.summary.length, key === 'cat' ? 1 : 2)
    for (const group of result.summary) {
      const scores = group.scores.map(item => item.score)
      assert.strictEqual(scores.length, 3)
      assert(scores.every(p => Number.isFinite(p) && p >= 0 && p <= 1))
      assert(Math.abs(scores.reduce((s, p) => s + p) - 1) < 1e-12)
      const best = Math.max(...scores)
      assert.strictEqual(group.label, group.scores[scores.indexOf(best)].label)
      assert.strictEqual(group.low_confidence, best < (key === 'cat' ? 0.5 : 0.6))
    }
  }
  assert.deepStrictEqual(samples, initial)
}
console.log('Acoustic pet classifier checks passed')

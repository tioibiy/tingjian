'use strict'

// Run with Node.js from the repository root. The JSON on stdout can be saved as a snapshot.
const assert = require('node:assert/strict')
const { firstVacant, scanCount } = require('./tracks-reference')
const { assignTracks } = require('../wechat/miniprogram/utils/tracks')
const rounds = 15
let checksum = 0
function timed(fn, rows, count) {
  const start = process.hrtime.bigint()
  for (let i = 0; i < count; i++) {
    const result = fn(rows)
    checksum += result[i % rows.length]
  }
  return Number(process.hrtime.bigint() - start) / 1e6 / count
}
function measure(fn, rows) {
  // Calibrate each variant independently to limit clock noise on small samples.
  let reps = 1
  while (reps < 32768 && timed(fn, rows, reps) * reps < 5) reps *= 2
  const samples = []
  return {
    collect() { samples.push(timed(fn, rows, reps)) },
    report() {
      const sorted = samples.slice().sort((a, b) => a - b)
      return {
        reps, medianMs: +sorted[Math.floor(rounds / 2)].toFixed(6),
        samplesMs: samples.map(value => +value.toFixed(6))
      }
    }
  }
}
function run(name, rows) {
  const stats = {}
  assert.deepEqual(assignTracks(rows, stats), firstVacant(rows))
  assert.equal(stats.orderChecks, rows.length - 1)
  assert.equal(stats.sortComparisons, 0)
  for (let r = 0; r < 8; r++) {
    timed(firstVacant, rows, 1)
    timed(assignTracks, rows, 1)
  }
  const scan = measure(firstVacant, rows), heaps = measure(assignTracks, rows)
  for (let round = 0; round < rounds; round++) {
    for (const run of (round % 2 === 0 ? [scan, heaps] : [heaps, scan])) run.collect()
  }
  return {
    name, n: rows.length, lanes: stats.trackCount,
    scan: { comparisons: scanCount(rows), ...scan.report() },
    heaps: { ...stats, ...heaps.report() }
  }
}

const make = (n, fn) => Array.from({ length: n }, (_, i) => fn(i))
// Warm both implementations with fractional seconds and track reuse before calibration.
const warmup = make(128, i => ({ start: i / 100, end: (i + 32) / 100 }))
timed(firstVacant, warmup, 1000)
timed(assignTracks, warmup, 1000)
const results = [128, 512, 2000].map(n =>
  run('identical', make(n, () => ({ start: 0, end: 1 }))))
results.push(run('nested', make(2000, i => ({ start: i / 100, end: (4000 - i) / 100 }))))
results.push(run('batches', make(2000, i => {
  const start = Math.floor(i / 500)
  return { start, end: start + 1 }
})))
results.push(run('rolling', make(2000, i => ({ start: i / 100, end: (i + 32) / 100 }))))
results.push(run('disjoint', make(2000, i => ({ start: i / 100, end: (i + 1) / 100 }))))
console.log(JSON.stringify({
  node: process.version, platform: process.platform, arch: process.arch, rounds,
  unit: 'milliseconds per call', results, checksum
}, null, 2))

'use strict'

const assert = require('node:assert/strict')
const vm = require('node:vm')
const fs = require('node:fs')
const tracksFile = require.resolve('../wechat/miniprogram/utils/tracks')
const { assignTracks } = require(tracksFile)
const { firstVacant, scanCount } = require('./tracks-reference')

const browser = { window: {} }
vm.runInNewContext(fs.readFileSync(tracksFile, 'utf8'), browser)
const browserAssign = browser.window.TJTracks.assignTracks
const page = { Page() {}, require: id => id === '../../utils/tracks' ? { assignTracks } : {} }
const pageSource = fs.readFileSync(require.resolve('../wechat/miniprogram/pages/annotate/index'), 'utf8')
vm.runInNewContext(pageSource, page)
const groupNames = ['animal', 'environment', 'human', 'music', 'unknown', 'silence']

// Endpoints at equal times are processed end first to model [start, end).
function peak(rows) {
  const points = []
  for (const row of rows) points.push([row.start, 1], [row.end, -1])
  points.sort((a, b) => a[0] - b[0] || a[1] - b[1])
  let depth = 0, maximum = 0
  for (const [, delta] of points) {
    depth += delta
    maximum = Math.max(maximum, depth)
  }
  return maximum
}

function check(rows) {
  rows.forEach(Object.freeze)
  Object.freeze(rows)
  const order = rows.map((row, i) => ({ ...row, i }))
    .sort((a, b) => a.start - b.start || a.end - b.end || a.i - b.i)
  const expected = firstVacant(order)
  const stats = {}
  const lanes = assignTracks(rows, stats)
  assert.deepEqual(order.map(row => lanes[row.i]), expected)
  assert.deepEqual(lanes, assignTracks(rows))
  assert.deepEqual(lanes, Array.from(browserAssign(rows)))
  assert.equal(lanes.length, rows.length)
  const ends = []
  for (const row of order) {
    const lane = lanes[row.i]
    assert.ok(Number.isInteger(lane) && lane >= 0 && lane <= ends.length)
    assert.ok(lane === ends.length || ends[lane] <= row.start)
    ends[lane] = row.end
  }
  assert.equal(ends.length, peak(rows))
  assert.equal(stats.trackCount, ends.length)
  assert.equal(stats.comparisons, stats.orderChecks + stats.sortComparisons +
    stats.heapComparisons + stats.releaseChecks)
  return lanes
}

function checkPage(rows) {
  // Reproduce the page's pre-sort, including the final string ID tie-break.
  const events = rows.map((row, i) => ({
    id: 'event_' + i, category: groupNames[i % groupNames.length],
    start_seconds: row.start, end_seconds: row.end, label: '雨中动物声'
  })).sort((a, b) => a.start_seconds - b.start_seconds || a.end_seconds - b.end_seconds ||
      (a.id === b.id ? 0 : a.id < b.id ? -1 : 1))
  const duration = rows.reduce((t, row) => Math.max(t, row.end), 1)
  const tracks = page.timeline(events, duration)
  const groups = groupNames.filter(key => events.some(ev => ev.category === key))
  assert.deepEqual(Array.from(tracks, track => track.group), groups)
  for (const track of tracks) {
    const group = events.filter(ev => ev.category === track.group)
    const expected = firstVacant(group.map(ev => ({ start: ev.start_seconds, end: ev.end_seconds })))
    assert.equal(track.height, 8 + 52 * (1 + Math.max(...expected)))
    assert.equal(track.clips.length, group.length)
    track.clips.forEach((clip, index) => {
      const row = group[index]
      assert.equal(clip.id, row.id)
      assert.equal(clip.y, 4 + 52 * expected[index])
      assert.equal(clip.x, (row.start_seconds * 100 / duration).toFixed(4))
      const width = (row.end_seconds - row.start_seconds) * 100 / duration
      assert.equal(clip.w, width.toFixed(4))
      assert.equal(clip.name, width > 8 ? row.label : '')
    })
  }
}

function example(pairs, expected) {
  assert.deepEqual(check(pairs.map(([start, end]) => ({ start, end }))), expected)
}
example([], [])
example([[0, 1]], [0])
example([[0, 3.52], [0, 3.52], [3.52, 3.84], [3.84, 6.08], [6.08, 8]], [0, 1, 0, 0, 0])
example([[1, 2], [0, 5], [0, 1], [2, 3]], [0, 1, 0, 0])
// Track 1 was freed earlier, but track 0 is also available when the third clip starts.
example([[0, 5], [1, 2], [5, 6]], [0, 1, 0])
example([[0, 3], [1, 2], [2, 4], [3, 5]], [0, 1, 1, 0])
example([[0, 1], [1 - Number.EPSILON, 2], [1, 2]], [0, 1, 0])

assert.throws(() => assignTracks(null), TypeError)
for (const row of [null, {}, { start: -1, end: 1 }, { start: 0, end: 0 },
  { start: 2, end: 1 }, { start: '0', end: 3 }, { start: NaN, end: 2 },
  { start: 1, end: Infinity }]) {
  assert.throws(() => assignTracks([row]), RangeError)
}

let seed = 20261217
function randomInt(max) {
  seed ^= seed << 13
  seed ^= seed >>> 17
  seed ^= seed << 5
  return (seed >>> 0) % max
}
const cases = 2000
let total = 0
for (let round = 0; round < cases; round++) {
  const rows = Array.from({ length: randomInt(129) }, () => {
    const start = randomInt(round % 2 ? 16 : 1024)
    return { start: start / 100, end: (start + 1 + randomInt(32)) / 100 }
  })
  check(rows)
  if (round % 4 === 0) checkPage(rows)
  total += rows.length
}
const dense = Array.from({ length: 2000 }, () => ({ start: 0, end: 1 }))
const stats = {}
check(dense)
assignTracks(dense, stats)
assert.equal(scanCount(dense), 1999000)
assert.equal(stats.comparisons, 5997)
console.log('PASS • 7 examples, 9 invalid inputs, ' + cases + ' randomized cases (' + total +
  ' intervals), 500 page layouts and 2000 simultaneous intervals. Seed 20261217.')

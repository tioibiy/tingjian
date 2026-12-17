// A single implementation for the WeChat page and the browser demo.
;(function () {
  'use strict'

  class MinHeap {
    constructor(less) {
      this.data = []
      this.less = less
    }
    get size() { return this.data.length }
    peek() { return this.data[0] }
    push(value) {
      const a = this.data
      let i = a.length
      while (i > 0) {
        const parent = (i - 1) >> 1
        if (!this.less(value, a[parent])) break
        a[i] = a[parent]
        i = parent
      }
      a[i] = value
    }
    pop() {
      const a = this.data
      const first = a[0], tail = a.pop()
      if (a.length === 0) return first
      let i = 0
      while (2 * i + 1 < a.length) {
        let child = 2 * i + 1
        if (child + 1 < a.length && this.less(a[child + 1], a[child])) child++
        if (!this.less(a[child], tail)) break
        a[i] = a[child]
        i = child
      }
      a[i] = tail
      return first
    }
  }

  // Each element represents [start, end) in seconds. Equal times retain input order.
  // Optional counters are intended for reproducible comparisons in validation/.
  function assignTracks(rows, stats) {
    if (!Array.isArray(rows)) throw new TypeError('声段需要使用数组')
    if (stats) Object.assign(stats, {
      orderChecks: 0, sortComparisons: 0, releaseChecks: 0, heapComparisons: 0
    })
    const n = rows.length
    let sorted = true
    for (let i = 0; i < n; i++) {
      const row = rows[i]
      if (!row || !Number.isFinite(row.start) || !Number.isFinite(row.end) ||
          row.start < 0 || row.start >= row.end) {
        throw new RangeError('第 ' + (i + 1) + ' 段的起止时间应满足 0 ≤ 起点 < 终点')
      }
      if (sorted && i > 0) {
        if (stats) stats.orderChecks++
        const prev = rows[i - 1]
        sorted = prev.start < row.start || (prev.start === row.start && prev.end <= row.end)
      }
    }

    // The page has already sorted its events. For other callers sort indices only.
    let order
    if (!sorted) {
      order = Array.from({ length: n }, (_, i) => i)
      order.sort((i, j) => {
        if (stats) stats.sortComparisons++
        return rows[i].start - rows[j].start || rows[i].end - rows[j].end || i - j
      })
    }

    const active = new MinHeap((a, b) => {
      if (stats) stats.heapComparisons++
      return a.end < b.end
    })
    const free = new MinHeap((a, b) => {
      if (stats) stats.heapComparisons++
      return a < b
    })
    const lanes = new Array(n)
    let count = 0
    for (let pos = 0; pos < n; pos++) {
      const i = sorted ? pos : order[pos]
      const row = rows[i]
      // Release every expired track before picking the lowest available number.
      while (active.size) {
        if (stats) stats.releaseChecks++
        if (active.peek().end > row.start) break
        free.push(active.pop().lane)
      }
      const lane = free.size ? free.pop() : count++
      lanes[i] = lane
      active.push({ end: row.end, lane })
    }
    if (stats) {
      stats.trackCount = count
      stats.comparisons = stats.orderChecks + stats.sortComparisons + stats.releaseChecks + stats.heapComparisons
    }
    return lanes
  }

  const api = { assignTracks }
  if (typeof module !== 'undefined' && module.exports) module.exports = api
  if (typeof window !== 'undefined') window.TJTracks = api
})()

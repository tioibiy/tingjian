'use strict'

// The previous page scanned track numbers in ascending order after event sorting.
function firstVacant(sorted) {
  const ends = []
  return sorted.map(row => {
    let lane = ends.findIndex(end => end <= row.start)
    if (lane < 0) lane = ends.length
    ends[lane] = row.end
    return lane
  })
}

// Count separately from timings so measurements exclude instrumentation.
function scanCount(sorted) {
  let comparisons = 0
  const ends = []
  for (const row of sorted) {
    let lane = ends.findIndex(end => {
      comparisons++
      return end <= row.start
    })
    if (lane < 0) lane = ends.length
    ends[lane] = row.end
  }
  return comparisons
}

module.exports = { firstVacant, scanCount }

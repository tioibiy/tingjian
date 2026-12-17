'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const source = fs.readFileSync(path.join(__dirname, '../miniprogram/pages/pet/index.js'), 'utf8')
const tracks = require('../miniprogram/demo/petTracks')
const examples = require('../../public/examples.json')

function open(available) {
  let page
  const files = new Set(available.map(t => t.path.slice(1)))
  vm.runInNewContext(source, {
    Page(p) { page = p },
    wx: {
      getFileSystemManager: () => ({
        accessSync(name) { if (!files.has(name)) throw new Error('missing') }
      }),
      getStorageSync: () => []
    },
    require: id => id.endsWith('petTracks') ? tracks : { stop() {} }
  })
  page.setData = changes => Object.assign(page.data, changes)
  page.onLoad()
  assert.equal(page.data.total, available.length)
  const found = new Set()
  for (const tab of page.data.tabs) {
    if (tab.id === 'saved') continue
    page.changeTab({ currentTarget: { dataset: { id: tab.id } } })
    assert.ok(page.data.list.length > 0)
    for (const group of page.data.groups) {
      page.changeGroup({ currentTarget: { dataset: { id: group.id } } })
      assert.ok(page.data.list.length > 0)
      for (const item of page.data.list) found.add(item.id)
    }
  }
  assert.deepEqual(found, new Set(available.map(t => t.id)))
}

const publicFiles = new Set(examples.map(item => item.path))
const visible = tracks.filter(t => publicFiles.has(t.path.replace('/demo/', 'media/')))
assert.ok(visible.length > 0)
open([])
open(visible)
open(visible.filter(t => t.animal === 'dog'))
open(tracks)
console.log('Listening shelf verified with empty, public, dog-only and complete catalogues')

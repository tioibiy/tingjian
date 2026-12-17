"use strict";

// Execute the real page handlers with deferred requests; no audio or server fixtures.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

function deferred() {
  let resolve, reject;
  const promise = new Promise((accept, decline) => { resolve = accept; reject = decline; });
  return {promise, resolve, reject};
}

function record(id = "audio-A", revision = 0) {
  return {id, revision, status: "completed", filename: id + ".wav", duration_seconds: 5,
    events: [{id: "event-A", start_seconds: 1, end_seconds: 2, label: "dog", display_name: "狗叫", category: "animal", source: "model", score: .7}]};
}

function page() {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {id, value: "", hidden: false, disabled: false, files: [], children: [], dataset: {}, style: {}, listeners: {}, firstElementChild: {textContent: ""},
      addEventListener(event, handler) { this.listeners[event] = handler; },
      replaceChildren() { this.children = []; }, append(...values) { this.children.push(...values); },
      setAttribute() {}, focus() {}, pause() {}, load() {}, currentTime: 0});
    return elements.get(id);
  }
  const controls = ["event-start", "event-end", "event-label", "event-category", "event-close", "event-delete", "event-mark-start", "event-mark-end", "event-play"];
  const context = vm.createContext({structuredClone, URLSearchParams, Uint32Array,
    crypto: {randomUUID: () => "isolated-fixture"},
    document: {getElementById: element, createElement: tag => element("created-" + elements.size + "-" + tag), querySelectorAll: selector => selector.startsWith("#event-form") ? controls.map(element) : []},
    window: {addEventListener() {}}, request: () => { throw new Error("Unexpected request"); }});
  const source = fs.readFileSync(path.join(__dirname, "..", "web", "app.js"), "utf8");
  assert.match(source, /\nstart\(\);\s*$/);
  vm.runInContext(source.replace(/\nstart\(\);\s*$/, "\n") + `
    api = (...args) => request(...args);
    renderAnnotation = () => {};
    renderAnnotationEvents = () => {};
    globalThis.pageState = {annotation, state, selectAnnotation, refreshAnnotations, openEvent, renderAnnotationControls};
  `, context, {filename: "web/app.js"});
  const initial = record();
  Object.assign(context.pageState.annotation, {selected: initial.id, record: initial, events: structuredClone(initial.events)});
  return {...context.pageState, element, request: handler => { context.request = handler; },
    trigger: (id, event = "click") => element(id).listeners[event]({preventDefault() {}, target: element(id)})};
}

test("late reload from another audio cannot replace the current annotation", async () => {
  const ui = page(), response = deferred(), other = record("audio-B");
  ui.request(() => response.promise);
  const pending = ui.trigger("annotation-reload");
  await ui.selectAnnotation(other.id);
  ui.annotation.record = other; ui.annotation.events = other.events;
  response.resolve(record()); await pending;
  assert.equal(ui.annotation.selected, other.id);
  assert.equal(ui.annotation.record, other);
  assert.equal(ui.annotation.events, other.events);
  assert.equal(ui.annotation.reloading, false);
});

test("switching away and back still invalidates the earlier reload", async () => {
  const ui = page(), response = deferred();
  ui.request(() => response.promise);
  const pending = ui.trigger("annotation-reload");
  await ui.selectAnnotation("audio-B"); await ui.selectAnnotation("audio-A");
  const current = record("audio-A", 2);
  ui.annotation.record = current; ui.annotation.events = current.events;
  response.resolve(record()); await pending;
  assert.equal(ui.annotation.record, current);
});

test("new form input during reload preserves an already dirty draft", async () => {
  const ui = page(), response = deferred();
  ui.annotation.dirty = true;
  const draft = structuredClone(ui.annotation.events); draft[0].display_name = "此前草稿";
  ui.annotation.events = draft;
  ui.request(() => response.promise);
  const pending = ui.trigger("annotation-reload");
  ui.element("event-label").value = "新修改";
  ui.trigger("event-form", "input");
  response.resolve(record()); await pending;
  assert.equal(ui.annotation.events, draft);
  assert.equal(ui.annotation.dirty, true);
  assert.equal(ui.annotation.editingDirty, true);
  assert.equal(ui.element("event-label").value, "新修改");
  assert.match(ui.element("global-error").textContent, /已保留当前内容/);
});

test("applied edits made while reload is pending are not discarded", async () => {
  const ui = page(), response = deferred();
  ui.openEvent("event-A");
  ui.request(() => response.promise);
  const pending = ui.trigger("annotation-reload");
  ui.element("event-label").value = "人工校正";
  ui.trigger("event-form", "input"); ui.trigger("event-form", "submit");
  response.resolve(record()); await pending;
  assert.equal(ui.annotation.events[0].display_name, "人工校正");
  assert.equal(ui.annotation.dirty, true);
  assert.equal(ui.annotation.editingDirty, false);
});

test("unchanged reload can discard the requested old draft and blocks duplicate requests", async () => {
  const ui = page(), response = deferred(); let requests = 0;
  ui.annotation.dirty = true;
  ui.request(() => { requests += 1; return response.promise; });
  const pending = ui.trigger("annotation-reload");
  assert.equal(ui.element("annotation-reload").disabled, true);
  await ui.trigger("annotation-reload");
  const saved = record("audio-A", 2); response.resolve(saved); await pending;
  assert.equal(requests, 1);
  assert.equal(ui.annotation.record, saved);
  assert.equal(ui.annotation.dirty, false);
  assert.equal(ui.element("annotation-reload").disabled, false);
});

test("polling keeps the revision bound to an open editor until it closes", async () => {
  const ui = page(), newer = record("audio-A", 1);
  newer.events[0].start_seconds = 3; newer.events[0].end_seconds = 4;
  ui.state.config = {annotations: {enabled: true}};
  ui.openEvent("event-A");
  ui.request(async endpoint => endpoint === "/api/annotations" ? {jobs: [newer], total_jobs: 1} : newer);
  await ui.refreshAnnotations();
  assert.equal(ui.annotation.record.revision, 0);
  assert.equal(Number(ui.element("event-start").value), 1);
  ui.element("event-label").value = "仅修改名称";
  ui.trigger("event-form", "input"); ui.trigger("event-form", "submit");
  assert.equal(ui.annotation.record.revision, 0, "the next save must conflict with the server's revision 1");
  assert.equal(ui.annotation.events[0].start_seconds, 1);
});

test("upload disables editing and switching until the upload finishes", async () => {
  const ui = page(), response = deferred(), original = ui.annotation.record;
  ui.state.config = {annotations: {enabled: true, max_bytes: 1024}};
  ui.element("annotation-file").files = [{name: "new.wav", size: 100}];
  ui.request(() => response.promise);
  const pending = ui.trigger("annotation-upload-form", "submit");
  assert.equal(ui.annotation.uploading, true);
  assert.equal(ui.element("annotation-new-event").disabled, true);
  assert.equal(ui.element("event-label").disabled, true);
  assert.equal(ui.element("annotation-history").disabled, true);
  ui.openEvent("event-A"); await ui.selectAnnotation("audio-B");
  assert.equal(ui.annotation.editingId, null);
  assert.equal(ui.annotation.selected, "audio-A");
  response.reject(new Error("isolated failed upload")); await pending;
  assert.equal(ui.annotation.record, original);
  assert.equal(ui.annotation.uploading, false);
  assert.equal(ui.element("event-label").disabled, false);
});

test("a delayed polling response cannot roll a saved revision backward", async () => {
  const ui = page(), newer = record("audio-A", 2), older = record("audio-A", 1);
  ui.annotation.record = newer; ui.annotation.events = newer.events;
  ui.state.config = {annotations: {enabled: true}};
  ui.request(async endpoint => endpoint === "/api/annotations" ? {jobs: [older], total_jobs: 1} : older);
  await ui.refreshAnnotations();
  assert.equal(ui.annotation.record, newer);
  assert.equal(ui.annotation.events, newer.events);
});

import test from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";

import {
  hitTestObjects,
  parsePickerState,
  partitionPaintStrokes,
  resolveBrushTarget,
  serializePickerState,
} from "../web/segment_picker_model.js";

const APP_STUB_URL = "data:text/javascript," + encodeURIComponent(`
  export const app = {
    registerExtension() {},
  };
`);

const API_STUB_URL = "data:text/javascript," + encodeURIComponent(`
  export const api = {
    addEventListener() {},
    removeEventListener() {},
    apiURL: (u) => u,
    fetchApi: async () => ({ ok: true, json: async () => ({ objects: [] }) }),
    queuePrompt: async () => {},
  };
`);

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.endsWith("/scripts/app.js") || specifier === "../../scripts/app.js") {
      return { url: APP_STUB_URL, shortCircuit: true };
    }
    if (specifier.endsWith("/scripts/api.js") || specifier === "../../scripts/api.js") {
      return { url: API_STUB_URL, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

function makeContextRecorder() {
  const calls = [];
  const ctx = {
    calls,
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    setTransform(...args) { calls.push(["setTransform", ...args]); },
    clearRect(...args) { calls.push(["clearRect", ...args]); },
    fillRect(...args) { calls.push(["fillRect", ...args]); },
    strokeRect(...args) { calls.push(["strokeRect", ...args]); },
    beginPath() { calls.push(["beginPath"]); },
    rect(...args) { calls.push(["rect", ...args]); },
    clip() { calls.push(["clip"]); },
    arc(...args) { calls.push(["arc", ...args]); },
    fill() { calls.push(["fill"]); },
    stroke() { calls.push(["stroke", ctx.strokeStyle]); },
    save() { calls.push(["save"]); },
    restore() { calls.push(["restore"]); },
    drawImage(...args) { calls.push(["drawImage", ...args]); },
    createRadialGradient() {
      return { addColorStop() {} };
    },
    getImageData: (_x, _y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
  };
  return ctx;
}

class FakeElement {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.style = {};
    this.children = [];
    this.listeners = new Map();
    this.attributes = {};
    this.dataset = {};
    this.value = "";
    this.textContent = "";
    this.disabled = false;
    this.checked = false;
    this.isConnected = true;
    this.isContentEditable = false;
    this.width = 300;
    this.height = 150;
    this.clientWidth = 540;
    this.clientHeight = 304;
    this.offsetWidth = 100;
    this.offsetHeight = 36;
    this.scrollHeight = 420;
    this.focusCalls = [];
    this.context = makeContextRecorder();
  }
  append(...nodes) {
    for (const node of nodes) {
      if (!node) continue;
      if (node.parentElement) node.remove();
      node.parentElement = this;
      this.children.push(node);
    }
  }
  replaceChildren(...nodes) {
    for (const child of [...this.children]) child.remove();
    this.append(...nodes);
  }
  remove() {
    if (this.parentElement) {
      this.parentElement.children = this.parentElement.children.filter((c) => c !== this);
      this.parentElement = null;
    }
  }
  set innerHTML(val) {
    if (val === "") this.replaceChildren();
  }
  get innerHTML() {
    return "";
  }
  addEventListener(type, fn) {
    const list = this.listeners.get(type) || [];
    list.push(fn);
    this.listeners.set(type, list);
  }
  removeEventListener(type, fn) {
    const list = this.listeners.get(type) || [];
    this.listeners.set(type, list.filter((f) => f !== fn));
  }
  dispatchEvent(event) {
    const list = this.listeners.get(event.type) || [];
    for (const fn of [...list]) fn(event);
  }
  setAttribute(name, value) { this.attributes[name] = value; }
  getAttribute(name) { return this.attributes[name]; }
  getContext() { return this.context; }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; }
  focus(opts) { this.focusCalls.push(opts); }
  setPointerCapture() {}
  releasePointerCapture() {}
}

function installDomGlobals({ dpr = 1, storedBrush = null } = {}) {
  const windowTarget = new EventTarget();
  windowTarget.devicePixelRatio = dpr;
  const origAdd = windowTarget.addEventListener.bind(windowTarget);
  const origRemove = windowTarget.removeEventListener.bind(windowTarget);
  const activeWindowListeners = [];
  windowTarget.addEventListener = (type, fn, opts) => {
    activeWindowListeners.push([type, fn]);
    return origAdd(type, fn, opts);
  };
  windowTarget.removeEventListener = (type, fn, opts) => {
    const idx = activeWindowListeners.findIndex(([t, f]) => t === type && f === fn);
    if (idx >= 0) activeWindowListeners.splice(idx, 1);
    return origRemove(type, fn, opts);
  };

  globalThis.window = windowTarget;
  globalThis.document = {
    createElement: (tag) => new FakeElement(tag),
  };
  globalThis.getComputedStyle = () => ({
    paddingLeft: "4px",
    paddingRight: "4px",
    paddingTop: "4px",
    paddingBottom: "4px",
    borderLeftWidth: "0px",
    borderRightWidth: "0px",
    borderTopWidth: "0px",
    borderBottomWidth: "0px",
    rowGap: "6px",
    gap: "6px",
  });
  globalThis.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.Image = class {
    constructor() {
      this.complete = true;
      this.naturalWidth = 1024;
      this.naturalHeight = 576;
    }
  };
  const storage = new Map();
  if (storedBrush) storage.set("uc.segment_picker.brush.v1", JSON.stringify(storedBrush));
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
    },
  });
  return { windowTarget, activeWindowListeners, storage };
}

async function createController(opts = {}) {
  const env = installDomGlobals(opts);
  const { SegmentPickerController } = await import("../web/segment_picker.js");
  const stateWidget = { name: "picker_state", value: "{}", options: {} };
  const node = {
    id: 42,
    comfyClass: "UC_SAM3SegmentPicker",
    size: [760, 420],
    widgets: [stateWidget],
    graph: { setDirtyCanvas() {} },
    computeSize: () => [540, 380],
    setSize(next) { this.size = [...next]; },
    setDirtyCanvas() {},
    addDOMWidget(_name, _type, _el, config) {
      return { margin: 0, config };
    },
  };
  const controller = new SegmentPickerController(node);
  return { controller, node, stateWidget, ...env };
}

test("segment picker model handles state, hit testing, brush targeting, and stroke splitting", () => {
  const parsed = parsePickerState('{"selected":["a1","a1"],"added":[{"id":"t1","text":"hat"}],"next":4}');
  assert.deepEqual(parsed.selected, ["a1"]);
  assert.equal(parsed.next, 4);
  assert.equal(serializePickerState(parsed), '{"selected":["a1"],"added":[{"id":"t1","text":"hat"}],"next":4}');

  const hitLarge = new Uint8Array(100).fill(1);
  const hitSmall = new Uint8Array(100).fill(0);
  hitSmall[22] = 1;
  const loadedMasks = new Map([
    ["a1", { w: 10, h: 10, hit: hitLarge }],
    ["a2", { w: 10, h: 10, hit: hitSmall }],
  ]);
  const objects = [
    { id: "a1", area: 0.9, box: [0, 0, 1, 1], remove: false },
    { id: "a2", area: 0.01, box: [0.2, 0.2, 0.1, 0.1], remove: false },
  ];

  assert.equal(hitTestObjects(objects, 0.25, 0.25, loadedMasks), "a2");
  assert.equal(resolveBrushTarget({ r: 0.02, pts: [[0.25, 0.25]] }, objects, ["a1", "a2"], loadedMasks), "a2");
  assert.equal(resolveBrushTarget({ r: 0.02, pts: [[0.8, 0.8]] }, objects, ["a2"], loadedMasks), "a2");

  const split = partitionPaintStrokes(
    [
      { r: 0.02, pts: [[0.1, 0.1]] },
      { r: 0.02, pts: [[0.2, 0.2]], erase: true },
    ],
    false,
  );
  assert.equal(split.keep.length, 2);
  assert.equal(split.keep[1].erase, true);
  assert.equal(split.cut.length, 1);
  assert.equal(split.cut[0].erase, undefined);
});

test("canvas spill containment keeps stageRow shrinkable and sidePanel bounded inside node", async () => {
  const { controller, node } = await createController();
  controller.sidePanel.scrollHeight = 520;
  controller.updateLayout();

  assert.equal(controller.root.style.overflow, "hidden");
  assert.equal(controller.root.style.maxHeight, "100%");
  assert.equal(controller.stage.style.overflow, "hidden");
  assert.equal(controller.stageRow.style.minHeight, "0");
  assert.equal(controller.sidePanel.style.width, "220px");
  assert.equal(controller.sidePanel.style.maxHeight, "100%");
  assert.equal(controller.sidePanel.style.overflowY, "auto");
  assert.ok(controller.layoutPanelWidth >= 220);

  // Resize echo within <= 2px must not mutate manualNodeSize.
  controller.lastAppliedSize = [node.size[0], node.size[1]];
  const beforeManual = [...controller.manualNodeSize];
  node.onResize([node.size[0] + 2, node.size[1] - 1]);
  assert.deepEqual(controller.manualNodeSize, beforeManual);

  // Real user resize stores full node size without subtracting layoutPanelWidth.
  node.onResize([900, 500]);
  assert.equal(controller.manualNodeSize[0], 900);
  assert.equal(controller.manualNodeSize[1], 500);
  controller.dispose();

  // Reloading an already-expanded saved node size must not grow node.size[0] by +226px.
  const saved = await createController();
  saved.node.size = [860, 560];
  saved.controller.manualNodeSize = [860, 560];
  saved.controller.layoutSignature = "";
  saved.controller.updateLayout();
  assert.equal(saved.node.size[0], 860);
  saved.controller.dispose();
});

test("side panel stays visible across modes with single Brush/Cutout model and no legacy erasing flag", async () => {
  const { controller } = await createController({
    storedBrush: { shape: "square", radius: 0.03, opacity: 0.6, hardness: 0.4, erasing: true },
  });

  assert.equal("erasing" in controller.brushSettings, false);
  assert.equal(controller.brushEraserCheckbox, undefined);
  assert.equal(controller.modeButtons.get("eraser").textContent, "Cutout");
  assert.equal(controller.undoButton.disabled, true);
  assert.equal(controller.undoButton.style.opacity, ".35");
  assert.equal(controller.redoButton.disabled, true);
  assert.equal(controller.redoButton.style.opacity, ".35");

  for (const mode of ["select", "points", "cutout_points", "brush", "eraser"]) {
    controller.setMode(mode);
    assert.equal(controller.brushToolbar.style.display, "flex");
    assert.equal(controller.brushCaption.textContent, mode === "eraser" ? "Cutout Brush" : "Brush");
  }
  controller.dispose();
});

test("brush preview overlay applies DPR transform, explicit CSS draw size, clipping, and live Shift cursor", async () => {
  const { controller, windowTarget } = await createController({ dpr: 2 });
  controller.panelData = { session: "s1", image_key: "img1", image_url: "/img", width: 1024, height: 576, objects: [] };
  controller.stage.clientWidth = 540;
  controller.stage.clientHeight = 304;
  controller.setMode("brush");
  controller.pointerCursor = { x: 0.5, y: 0.5 };
  controller.draftStrokes = [{ r: 0.04, shape: "circle", opacity: 0.8, hardness: 0.7, pts: [[0.2, 0.2], [0.5, 0.5]] }];

  controller.draw();

  const strokeCalls = controller.brushPreview.strokeContext.calls;
  assert.ok(strokeCalls.some((c) => c[0] === "setTransform" && c[1] === 2 && c[4] === 2));

  const mainCalls = controller.canvas.context.calls;
  const clipIdx = mainCalls.findIndex((c) => c[0] === "clip");
  const drawIdx = mainCalls.findIndex((c) => c[0] === "drawImage" && c[1] === controller.brushPreview.strokeCanvas);
  assert.ok(clipIdx >= 0 && drawIdx > clipIdx, "brush preview must be clipped to image fit rect");
  assert.deepEqual(mainCalls[drawIdx].slice(2), [0, 0, 540, 304]);

  const whiteStroke = mainCalls.some((c) => c[0] === "stroke" && c[1] === "#ffffff");
  assert.equal(whiteStroke, true);

  // Holding Shift on window flips cursor color immediately without pointermove.
  controller.canvas.context.calls.length = 0;
  windowTarget.dispatchEvent(Object.assign(new Event("keydown"), { key: "Shift" }));
  controller.draw();
  assert.equal(controller.shiftHeld, true);
  assert.equal(controller.canvas.context.calls.some((c) => c[0] === "stroke" && c[1] === "#f43f5e"), true);

  windowTarget.dispatchEvent(Object.assign(new Event("keyup"), { key: "Shift" }));
  assert.equal(controller.shiftHeld, false);

  // Ensure repeated draw does not needlessly resize strokeCanvas.
  let resizeCount = 0;
  const origResize = controller.brushPreview.resize.bind(controller.brushPreview);
  controller.brushPreview.resize = (...args) => { resizeCount++; return origResize(...args); };
  controller.draw();
  assert.equal(resizeCount, 0);
  controller.dispose();
});

test("pointerdown focuses canvas, onKeyDown ignores text inputs, and dispose removes window listeners", async () => {
  const { controller, activeWindowListeners } = await createController();
  controller.panelData = { session: "s1", image_key: "img1", image_url: "/img", width: 1024, height: 576, objects: [] };
  controller.setMode("brush");

  controller.onPointerDown({ button: 0, clientX: 100, clientY: 100, pointerId: 1, shiftKey: false });
  assert.equal(controller.canvas.focusCalls.length, 1);
  assert.deepEqual(controller.canvas.focusCalls[0], { preventScroll: true });

  // Seed one undo entry and verify INPUT target skips picker undo.
  controller.pushUndoSnapshot();
  controller.state.selected = ["a1"];
  let prevented = false;
  controller.onKeyDown({
    key: "z",
    ctrlKey: true,
    shiftKey: false,
    altKey: false,
    target: { tagName: "INPUT", isContentEditable: false },
    preventDefault() { prevented = true; },
    stopPropagation() {},
  });
  assert.equal(prevented, false);
  assert.deepEqual(controller.state.selected, ["a1"]);

  // Non-input target triggers picker undo and redo.
  controller.onKeyDown({
    key: "z",
    ctrlKey: true,
    shiftKey: false,
    altKey: false,
    target: controller.canvas,
    preventDefault() { prevented = true; },
    stopPropagation() {},
  });
  assert.equal(prevented, true);
  assert.deepEqual(controller.state.selected, []);

  controller.onKeyDown({
    key: "z",
    ctrlKey: true,
    shiftKey: true,
    altKey: false,
    target: controller.canvas,
    preventDefault() {},
    stopPropagation() {},
  });
  assert.deepEqual(controller.state.selected, ["a1"]);

  assert.ok(activeWindowListeners.length >= 3);
  controller.dispose();
  assert.equal(activeWindowListeners.length, 0);
});

test("undo/redo restores state and objects without ghost masks and restores cutout masks on failed addEntry", async () => {
  const { controller } = await createController();
  controller.ensureMaskAssets = async () => {};
  controller.panelData = {
    session: "s1",
    image_key: "img1",
    image_url: "/img",
    width: 1024,
    height: 576,
    objects: [{ id: "a1", entry: "auto", mask_url: "/m/a1", area: 0.5, box: [0, 0, 1, 1] }],
  };
  controller.loadedMasks.set("a1", { url: "/m/a1", w: 10, h: 10, hit: new Uint8Array(100) });

  // Simulate adding a brush object b1.
  controller.pushUndoSnapshot();
  controller.state.added = [{ id: "b1", image: "img1", strokes: [{ r: 0.02, pts: [[0.5, 0.5]] }] }];
  controller.state.selected = ["b1"];
  controller.panelData = {
    ...controller.panelData,
    objects: [
      ...controller.panelData.objects,
      { id: "b1", entry: "b1", mask_url: "/m/b1", area: 0.1, box: [0.4, 0.4, 0.2, 0.2] },
    ],
  };
  controller.loadedMasks.set("b1", { url: "/m/b1", w: 10, h: 10, hit: new Uint8Array(100) });

  controller.undoState();
  assert.deepEqual(controller.state.added, []);
  assert.deepEqual(controller.state.selected, []);
  assert.deepEqual(controller.panelData.objects.map((o) => o.id), ["a1"]);
  assert.equal(controller.loadedMasks.has("b1"), false);
  assert.equal(controller.loadedMasks.has("a1"), true);

  controller.redoState();
  assert.deepEqual(controller.panelData.objects.map((o) => o.id), ["a1", "b1"]);
  assert.deepEqual(controller.state.selected, ["b1"]);

  // Stale in-flight applyTargetEdit resolving after undoState() is discarded via mutationEpoch.
  let resolveEdit;
  controller.postJson = () => new Promise((resolve) => { resolveEdit = resolve; });
  const pendingEdit = controller.applyTargetEdit("a1", [{ r: 0.02, pts: [[0.5, 0.5]] }]);
  controller.undoState();
  resolveEdit({ objects: [{ id: "a1", entry: "auto", mask_url: "/m/a1_stale", area: 0.9, box: [0, 0, 1, 1] }] });
  await pendingEdit;
  assert.equal(controller.panelData.objects[0].mask_url, "/m/a1");
  assert.deepEqual(controller.state.added, []);

  // Changing image_key clears history stacks.
  controller.setOutput({ session: "s1", image_key: "img2", image_url: "/img2", width: 1024, height: 576, objects: [] });
  assert.equal(controller.history.undo.length, 0);
  assert.equal(controller.history.redo.length, 0);

  // Failed existingEraser commit restores deleted loadedMasks entry.
  controller.mode = "eraser";
  controller.state.added = [{ id: "e1", remove: true, image: "img2", strokes: [{ r: 0.02, pts: [[0.1, 0.1]] }] }];
  controller.panelData = {
    session: "s1",
    image_key: "img2",
    image_url: "/img2",
    width: 1024,
    height: 576,
    objects: [{ id: "e1", entry: "e1", mask_url: "/m/e1", remove: true, area: 0.1, box: [0, 0, 0.2, 0.2] }],
  };
  const cachedEraser = { url: "/m/e1", w: 10, h: 10, hit: new Uint8Array(100) };
  controller.loadedMasks.set("e1", cachedEraser);
  controller.draftStrokes = [{ r: 0.02, pts: [[0.2, 0.2]] }];
  controller.addEntry = async () => false;
  await controller.commitStrokes();
  assert.equal(controller.loadedMasks.get("e1"), cachedEraser);

  // Stale in-flight addEntry resolving after dispose() is discarded via mutationEpoch.
  delete controller.addEntry;
  let resolveAdd;
  controller.postJson = () => new Promise((resolve) => { resolveAdd = resolve; });
  const addedBeforeDispose = [...controller.state.added];
  const pendingAdd = controller.addEntry({ id: "t99", text: "cat" });
  controller.dispose();
  resolveAdd({ objects: [{ id: "t99", entry: "t99", mask_url: "/m/t99", area: 0.2, box: [0, 0, 0.2, 0.2] }] });
  assert.equal(await pendingAdd, false);
  assert.deepEqual(controller.state.added, addedBeforeDispose);
});

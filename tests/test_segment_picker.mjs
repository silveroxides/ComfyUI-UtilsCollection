import test from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";

import {
  boundPreviewDimensions,
  hitTestObjects,
  parsePickerState,
  partitionPaintStrokes,
  resolveBrushTarget,
  serializePickerState,
} from "../web/segment_picker_model.js";

const APP_STUB_URL = "data:text/javascript," + encodeURIComponent(`
  import { api } from "../../scripts/api.js";
  export const app = {
    extensions: [],
    buildPrompt: null,
    registerExtension(ext) { this.extensions.push(ext); },
    async queuePrompt(index = 0, prompt = null) {
      const resolved = prompt ?? this.buildPrompt?.() ?? null;
      return api.queuePrompt(index, resolved);
    },
  };
`);

const API_STUB_URL = "data:text/javascript," + encodeURIComponent(`
  const listeners = new Map();
  export const api = {
    fetchCalls: [],
    queueCalls: [],
    fetchApiImpl: null,
    queuePromptImpl: null,
    addEventListener(type, fn) {
      const list = listeners.get(type) || [];
      list.push(fn);
      listeners.set(type, list);
    },
    removeEventListener(type, fn) {
      const list = listeners.get(type) || [];
      listeners.set(type, list.filter((f) => f !== fn));
    },
    apiURL: (u) => u,
    async fetchApi(url, opts) {
      this.fetchCalls.push([url, opts]);
      if (this.fetchApiImpl) return this.fetchApiImpl(url, opts);
      return { ok: true, json: async () => ({ objects: [] }) };
    },
    async queuePrompt(index, prompt, ...args) {
      this.queueCalls.push([index, prompt, ...args]);
      if (this.queuePromptImpl) return this.queuePromptImpl(index, prompt, ...args);
      return {};
    },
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

function parseColorRgba(style) {
  if (style && Array.isArray(style.stops) && style.stops.length) {
    return parseColorRgba(style.stops[0][1]);
  }
  if (typeof style === "string" && style.startsWith("#")) {
    const hex = style.slice(1);
    if (hex.length === 6 || hex.length === 8) {
      const r = Number.parseInt(hex.slice(0, 2), 16) || 0;
      const g = Number.parseInt(hex.slice(2, 4), 16) || 0;
      const b = Number.parseInt(hex.slice(4, 6), 16) || 0;
      const a = hex.length === 8 ? (Number.parseInt(hex.slice(6, 8), 16) || 0) : 255;
      return [r, g, b, a];
    }
  }
  return [255, 255, 255, 255];
}

function makeContextRecorder(owner) {
  const calls = [];
  const compositeOps = [];
  const stateStack = [];
  let compositeOp = "source-over";
  let lastPath = null;

  function ensurePixels() {
    const w = Math.max(0, Math.round(owner.width || 0));
    const h = Math.max(0, Math.round(owner.height || 0));
    if (owner._pixelW !== w || owner._pixelH !== h || !owner._pixels) {
      owner._pixelW = w;
      owner._pixelH = h;
      owner._pixels = new Uint8ClampedArray(w * h * 4);
    }
    return { w, h, buf: owner._pixels };
  }

  function fillSpan(x0, y0, x1, y1, rgba, circle = null) {
    const { w, h, buf } = ensurePixels();
    if (!w || !h) return;
    const minX = Math.max(0, Math.floor(x0));
    const minY = Math.max(0, Math.floor(y0));
    const maxX = Math.min(w, Math.ceil(x1));
    const maxY = Math.min(h, Math.ceil(y1));
    const [sr, sg, sb, sa] = rgba;
    const srcA = (sa / 255) * ctx.globalAlpha;
    for (let y = minY; y < maxY; y += 1) {
      for (let x = minX; x < maxX; x += 1) {
        if (circle) {
          const dx = x + 0.5 - circle.cx;
          const dy = y + 0.5 - circle.cy;
          if (dx * dx + dy * dy > circle.r * circle.r) continue;
        }
        const p = (y * w + x) * 4;
        if (compositeOp === "destination-out") {
          buf[p + 3] = Math.round(buf[p + 3] * (1 - srcA));
        } else {
          const dstA = buf[p + 3] / 255;
          const outA = srcA + dstA * (1 - srcA);
          if (outA > 0) {
            buf[p] = Math.round((sr * srcA + buf[p] * dstA * (1 - srcA)) / outA);
            buf[p + 1] = Math.round((sg * srcA + buf[p + 1] * dstA * (1 - srcA)) / outA);
            buf[p + 2] = Math.round((sb * srcA + buf[p + 2] * dstA * (1 - srcA)) / outA);
            buf[p + 3] = Math.round(outA * 255);
          }
        }
      }
    }
  }

  const ctx = {
    calls,
    compositeOps,
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    get globalCompositeOperation() { return compositeOp; },
    set globalCompositeOperation(val) {
      compositeOp = String(val || "source-over");
      compositeOps.push(compositeOp);
    },
    setTransform(...args) { calls.push(["setTransform", ...args]); },
    clearRect(x = 0, y = 0, rw = 0, rh = 0) {
      calls.push(["clearRect", x, y, rw, rh]);
      const { w, h, buf } = ensurePixels();
      const minX = Math.max(0, Math.floor(x));
      const minY = Math.max(0, Math.floor(y));
      const maxX = Math.min(w, Math.ceil(x + rw));
      const maxY = Math.min(h, Math.ceil(y + rh));
      for (let py = minY; py < maxY; py += 1) {
        for (let px = minX; px < maxX; px += 1) {
          const p = (py * w + px) * 4;
          buf[p] = buf[p + 1] = buf[p + 2] = buf[p + 3] = 0;
        }
      }
    },
    fillRect(x, y, rw, rh) {
      calls.push(["fillRect", x, y, rw, rh]);
      fillSpan(x, y, x + rw, y + rh, parseColorRgba(ctx.fillStyle));
    },
    strokeRect(...args) { calls.push(["strokeRect", ...args]); },
    beginPath() {
      lastPath = null;
      calls.push(["beginPath"]);
    },
    rect(x, y, rw, rh) {
      lastPath = { type: "rect", x, y, w: rw, h: rh };
      calls.push(["rect", x, y, rw, rh]);
    },
    clip() { calls.push(["clip"]); },
    arc(cx, cy, r, ...rest) {
      lastPath = { type: "arc", cx, cy, r };
      calls.push(["arc", cx, cy, r, ...rest]);
    },
    fill() {
      calls.push(["fill"]);
      if (!lastPath) return;
      const rgba = parseColorRgba(ctx.fillStyle);
      if (lastPath.type === "arc") {
        const { cx, cy, r } = lastPath;
        fillSpan(cx - r, cy - r, cx + r, cy + r, rgba, { cx, cy, r });
      } else if (lastPath.type === "rect") {
        fillSpan(lastPath.x, lastPath.y, lastPath.x + lastPath.w, lastPath.y + lastPath.h, rgba);
      }
    },
    stroke() { calls.push(["stroke", ctx.strokeStyle]); },
    save() {
      stateStack.push({
        globalCompositeOperation: compositeOp,
        globalAlpha: ctx.globalAlpha,
        fillStyle: ctx.fillStyle,
        strokeStyle: ctx.strokeStyle,
        lineWidth: ctx.lineWidth,
      });
      calls.push(["save"]);
    },
    restore() {
      const prev = stateStack.pop();
      if (prev) {
        compositeOp = prev.globalCompositeOperation;
        ctx.globalAlpha = prev.globalAlpha;
        ctx.fillStyle = prev.fillStyle;
        ctx.strokeStyle = prev.strokeStyle;
        ctx.lineWidth = prev.lineWidth;
      }
      calls.push(["restore"]);
    },
    drawImage(src, ...args) {
      calls.push(["drawImage", src, ...args]);
      if (!src?._pixels || !src._pixelW || !src._pixelH) return;
      const { w: dwTotal, h: dhTotal, buf: dstBuf } = ensurePixels();
      if (!dwTotal || !dhTotal) return;
      let sx = 0, sy = 0, sw = src._pixelW, sh = src._pixelH;
      let dx = 0, dy = 0, dw = sw, dh = sh;
      if (args.length === 2) {
        [dx, dy] = args;
      } else if (args.length === 4) {
        [dx, dy, dw, dh] = args;
      } else if (args.length >= 8) {
        [sx, sy, sw, sh, dx, dy, dw, dh] = args;
      }
      if (dw <= 0 || dh <= 0 || sw <= 0 || sh <= 0) return;
      const minX = Math.max(0, Math.floor(dx));
      const minY = Math.max(0, Math.floor(dy));
      const maxX = Math.min(dwTotal, Math.ceil(dx + dw));
      const maxY = Math.min(dhTotal, Math.ceil(dy + dh));
      for (let py = minY; py < maxY; py += 1) {
        const iy = Math.min(src._pixelH - 1, Math.max(0, Math.floor(sy + ((py + 0.5 - dy) * sh) / dh)));
        for (let px = minX; px < maxX; px += 1) {
          const ix = Math.min(src._pixelW - 1, Math.max(0, Math.floor(sx + ((px + 0.5 - dx) * sw) / dw)));
          const sp = (iy * src._pixelW + ix) * 4;
          const srcA = (src._pixels[sp + 3] / 255) * ctx.globalAlpha;
          if (srcA <= 0) continue;
          const dp = (py * dwTotal + px) * 4;
          if (compositeOp === "destination-out") {
            dstBuf[dp + 3] = Math.round(dstBuf[dp + 3] * (1 - srcA));
          } else {
            const dstA = dstBuf[dp + 3] / 255;
            const outA = srcA + dstA * (1 - srcA);
            if (outA > 0) {
              dstBuf[dp] = Math.round((src._pixels[sp] * srcA + dstBuf[dp] * dstA * (1 - srcA)) / outA);
              dstBuf[dp + 1] = Math.round((src._pixels[sp + 1] * srcA + dstBuf[dp + 1] * dstA * (1 - srcA)) / outA);
              dstBuf[dp + 2] = Math.round((src._pixels[sp + 2] * srcA + dstBuf[dp + 2] * dstA * (1 - srcA)) / outA);
              dstBuf[dp + 3] = Math.round(outA * 255);
            }
          }
        }
      }
    },
    createRadialGradient() {
      const grad = { stops: [], addColorStop(offset, color) { this.stops.push([offset, color]); } };
      return grad;
    },
    putImageData(imgData, dx = 0, dy = 0) {
      calls.push(["putImageData", imgData, dx, dy]);
      const { w, h, buf } = ensurePixels();
      const sw = imgData.width || 0;
      const sh = imgData.height || 0;
      for (let py = 0; py < sh; py += 1) {
        const ty = Math.round(dy + py);
        if (ty < 0 || ty >= h) continue;
        for (let px = 0; px < sw; px += 1) {
          const tx = Math.round(dx + px);
          if (tx < 0 || tx >= w) continue;
          const sp = (py * sw + px) * 4;
          const dp = (ty * w + tx) * 4;
          buf[dp] = imgData.data[sp];
          buf[dp + 1] = imgData.data[sp + 1];
          buf[dp + 2] = imgData.data[sp + 2];
          buf[dp + 3] = imgData.data[sp + 3];
        }
      }
    },
    getImageData(sx = 0, sy = 0, sw = owner.width, sh = owner.height) {
      const { w, h, buf } = ensurePixels();
      const rw = Math.max(0, Math.round(sw));
      const rh = Math.max(0, Math.round(sh));
      const data = new Uint8ClampedArray(rw * rh * 4);
      for (let py = 0; py < rh; py += 1) {
        const fy = Math.round(sy + py);
        if (fy < 0 || fy >= h) continue;
        for (let px = 0; px < rw; px += 1) {
          const fx = Math.round(sx + px);
          if (fx < 0 || fx >= w) continue;
          const sp = (fy * w + fx) * 4;
          const dp = (py * rw + px) * 4;
          data[dp] = buf[sp];
          data[dp + 1] = buf[sp + 1];
          data[dp + 2] = buf[sp + 2];
          data[dp + 3] = buf[sp + 3];
        }
      }
      return { width: rw, height: rh, data };
    },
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
    this._captures = new Set();
    this._pixels = null;
    this._pixelW = 0;
    this._pixelH = 0;
    this.context = makeContextRecorder(this);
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
  setPointerCapture(id) { this._captures.add(id); }
  hasPointerCapture(id) { return this._captures.has(id); }
  releasePointerCapture(id) { this._captures.delete(id); }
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
  globalThis.createImageBitmap = async (blob) => ({ width: blob?.width || 16, height: blob?.height || 16, close() {} });
  globalThis.Image = class {
    constructor() {
      this.complete = true;
      this.naturalWidth = 1024;
      this.naturalHeight = 576;
    }
  };
  const storage = new Map();
  if (storedBrush) storage.set("uc_sam3_picker_brush_settings", JSON.stringify(storedBrush));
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
  const { app } = await import("../../scripts/app.js");
  const { api } = await import("../../scripts/api.js");
  api.fetchCalls.length = 0;
  api.queueCalls.length = 0;
  api.fetchApiImpl = null;
  api.queuePromptImpl = null;
  app.buildPrompt = null;
  const stateWidget = { name: "picker_state", value: "{}", options: {} };
  const node = {
    id: 42,
    comfyClass: "UC_SAM3SegmentPicker",
    size: [760, 420],
    inputs: [],
    widgets: [stateWidget],
    graph: { links: {}, _nodes_by_id: {}, setDirtyCanvas() {} },
    computeSize: () => [540, 380],
    setSize(next) { this.size = [...next]; },
    setDirtyCanvas() {},
    serialize() {
      return {
        id: this.id,
        widgets_values: [stateWidget.value],
        widgets_values_named: { picker_state: stateWidget.value },
      };
    },
    addDOMWidget(_name, _type, _el, config) {
      return { margin: 0, config };
    },
  };
  const controller = new SegmentPickerController(node);
  return { controller, node, stateWidget, app, api, ...env };
}

test("segment picker model handles state, hit testing, brush targeting, stroke splitting, and preview bounds", () => {
  const parsed = parsePickerState('{"selected":["a1","a1"],"added":[{"id":"t1","text":"hat"}],"next":4}');
  assert.deepEqual(parsed.selected, ["a1"]);
  assert.equal(parsed.next, 4);
  assert.equal(serializePickerState(parsed), '{"selected":["a1"],"added":[{"id":"t1","text":"hat"}],"next":4}');

  assert.deepEqual(boundPreviewDimensions(2048, 1024), { width: 1024, height: 512 });
  assert.deepEqual(boundPreviewDimensions(800, 600), { width: 800, height: 600 });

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

test("canvas spill containment aligns stageRow/sidePanel heights, bounds objectList, and preserves reload width", async () => {
  const { controller, node } = await createController();
  controller.sidePanel.scrollHeight = 520;
  controller.panelData = {
    session: "s1",
    image_key: "img1",
    image_url: "/img",
    width: 1024,
    height: 576,
    objects: Array.from({ length: 8 }, (_, idx) => ({
      id: `a${idx + 1}`,
      entry: "auto",
      mask_url: `/m/a${idx + 1}`,
      area: 0.05,
      box: [0, 0, 0.2, 0.2],
    })),
  };
  controller.syncControls();
  [...controller.objectList.children].forEach((chip, idx) => {
    chip.offsetTop = Math.floor(idx / 2) * 32;
    chip.offsetHeight = 26;
  });
  controller.updateLayout();

  assert.equal(controller.root.style.overflow, "hidden");
  assert.equal(controller.root.style.maxHeight, "100%");
  assert.equal(controller.stage.style.overflow, "hidden");
  assert.equal(controller.stage.style.minHeight, "0");
  assert.match(controller.stageRow.style.minHeight, /^\d+px$/);
  assert.equal(controller.sidePanel.style.width, "220px");
  assert.equal(controller.sidePanel.style.height, controller.stageRow.style.minHeight);
  assert.equal(controller.sidePanel.style.maxHeight, "100%");
  assert.equal(controller.sidePanel.style.overflowY, "auto");
  assert.match(controller.objectList.style.maxHeight, /^\d+px$/);
  assert.ok(Number.parseInt(controller.objectList.style.maxHeight, 10) >= 28);
  assert.ok(Number.parseInt(controller.objectList.style.maxHeight, 10) < 120);
  assert.ok(controller.layoutPanelWidth >= 220);
  assert.equal(controller.stateWidget.hidden, true);
  assert.equal(controller.stateWidget.type, "hidden");
  assert.equal(controller.root.style.maxWidth, "100%");
  assert.equal(controller.root.style.minWidth, "0");
  assert.equal(controller.stageRow.style.alignItems, "stretch");
  assert.equal(controller.stageRow.style.maxHeight, "100%");
  assert.equal(controller.canvas.style.position, "absolute");
  assert.equal(controller.canvas.style.maxWidth, "100%");
  assert.equal(controller.canvas.style.maxHeight, "100%");
  assert.equal(controller.promptBar.style.minWidth, "0");
  assert.equal(controller.promptBar.style.maxWidth, "100%");
  assert.equal(controller.promptBar.style.overflow, "hidden");
  assert.equal(controller.objectListGroup.style.minWidth, "0");
  assert.equal(controller.objectListGroup.style.maxWidth, "100%");
  assert.equal(controller.objectListGroup.style.overflow, "hidden");
  assert.equal(controller.caption.style.overflowWrap, "anywhere");

  // Resize echo within <= 2px must not mutate manualNodeSize.
  controller.lastAppliedSize = [node.size[0], node.size[1]];
  const beforeManual = [...controller.manualNodeSize];
  node.onResize([node.size[0] + 2, node.size[1] - 1]);
  assert.deepEqual(controller.manualNodeSize, beforeManual);

  // Real user resize stores base width (subtracting layoutPanelWidth) so inlinePanelLayout stays idempotent.
  node.onResize([900, 500]);
  assert.equal(controller.manualNodeSize[0], 900 - 226);
  assert.equal(controller.manualNodeSize[1], 500);
  controller.dispose();

  // Reloading an already-expanded saved node size must not grow node.size[0] by +226px.
  const saved = await createController();
  saved.node.size = [860, 560];
  saved.controller.manualNodeSize = [860 - 226, 560];
  saved.controller.layoutSignature = "";
  saved.controller.updateLayout();
  assert.equal(saved.node.size[0], 860);
  saved.controller.dispose();

  // Initial layoutMinHeight starts at positive floor (240) and wide images shrink below 360px after setSize re-measure.
  const wide = await createController();
  assert.equal(wide.controller.layoutMinHeight, 240);
  assert.equal(wide.controller.editorWidget.config.getMinHeight(), 240);
  wide.node.size = [400, 300];
  wide.controller.manualNodeSize = [400 - 226, 300];
  wide.controller.panelData = { session: "sw", image_key: "imgw", image_url: "/imgw", width: 2048, height: 512, objects: [] };
  wide.controller.objectListGroup.offsetHeight = 104;
  wide.node.setSize = (next) => {
    wide.node.size = [...next];
    if (next[0] >= 700) wide.controller.objectListGroup.offsetHeight = 52;
  };
  wide.controller.layoutSignature = "";
  wide.controller.updateLayout();
  assert.ok(wide.controller.layoutMinHeight > 0 && wide.controller.layoutMinHeight < 360, `expected < 360px, got ${wide.controller.layoutMinHeight}`);
  assert.equal(wide.controller.editorWidget.config.getMinHeight(), wide.controller.layoutMinHeight);
  wide.controller.dispose();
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

test("brush preview overlay applies DPR transform, offscreen erase compositing, clipping, and live Shift cursor", async () => {
  const { controller, windowTarget } = await createController({ dpr: 2 });
  controller.panelData = { session: "s1", image_key: "img1", image_url: "/img", width: 1024, height: 576, objects: [] };
  controller.stage.clientWidth = 540;
  controller.stage.clientHeight = 304;
  controller.setMode("brush");
  controller.pointerCursor = { x: 0.5, y: 0.5 };

  // Start an active brush stroke on a new local object, then move to trigger PaintLayerCanvas scratch preview.
  controller.onPointerDown({ button: 0, clientX: 120, clientY: 80, pointerId: 1, shiftKey: false });
  controller.onPointerMove({ clientX: 270, clientY: 152, pointerId: 1, shiftKey: false });
  controller.draw();

  const mainCalls = controller.canvas.context.calls;
  assert.ok(mainCalls.some((c) => c[0] === "setTransform" && c[1] === 2 && c[4] === 2));
  assert.ok(
    controller.brushPreview.context.calls.some((c) => c[0] === "setTransform" && c[1] === 1 && c[2] === 0 && c[3] === 0 && c[4] === 1 && c[5] === 0 && c[6] === 0),
    "offscreen brushPreview buffer must reset to identity transform in mask pixel space",
  );
  const clipIdx = mainCalls.findIndex((c) => c[0] === "clip");
  const drawIdx = mainCalls.findIndex((c) => c[0] === "drawImage" && c[1] === controller.brushPreview.canvas);
  assert.ok(clipIdx >= 0 && drawIdx > clipIdx, "brush preview must be clipped to image fit rect");
  assert.deepEqual(mainCalls[drawIdx].slice(2), [0, 0, 540, 303]);

  const whiteStroke = mainCalls.some((c) => c[0] === "stroke" && c[1] === "#ffffff");
  assert.equal(whiteStroke, true);

  // Finish the brush stroke, then start an active Shift-erase stroke and verify destination-out stays off main canvas.
  controller.onPointerEnd({ pointerId: 1 });
  controller.canvas.context.calls.length = 0;
  controller.canvas.context.compositeOps.length = 0;
  controller.brushPreview.context.compositeOps.length = 0;

  controller.onPointerDown({ button: 0, clientX: 270, clientY: 152, pointerId: 2, shiftKey: true });
  controller.draw();
  assert.equal(controller.shiftHeld, true);
  assert.equal(controller.brushPreview.context.compositeOps.includes("destination-out"), true);
  assert.equal(controller.canvas.context.compositeOps.includes("destination-out"), false);
  assert.equal(controller.canvas.context.calls.some((c) => c[0] === "stroke" && c[1] === "#f43f5e"), true);

  // Repeated draw during same active mask must not needlessly resize brushPreview.
  let resizeCount = 0;
  const origResize = controller.brushPreview.resize.bind(controller.brushPreview);
  controller.brushPreview.resize = (...args) => { resizeCount++; return origResize(...args); };
  controller.draw();
  assert.equal(resizeCount, 0);

  windowTarget.dispatchEvent(Object.assign(new Event("keyup"), { key: "Shift" }));
  assert.equal(controller.shiftHeld, false);
  controller.onPointerEnd({ pointerId: 2 });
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

test("client-side painting, undo/redo, resetObjectEdits, and mutationEpoch guards work without per-stroke HTTP", async () => {
  const { controller, stateWidget, api } = await createController();
  let postCalls = 0;
  controller.postJson = async () => {
    postCalls += 1;
    return { objects: [] };
  };
  controller.panelData = {
    session: "s1",
    image_key: "img1",
    image_url: "/img",
    width: 1024,
    height: 576,
    objects: [{ id: "a1", entry: "auto", mask_url: "/m/a1", edits: 1, area: 0.5, box: [0, 0, 1, 1] }],
  };
  controller.loadedMasks.set("a1", { url: "/m/a1", w: 16, h: 9, hit: new Uint8Array(144) });

  // 1. Brush stroke on empty space creates local b1 synchronously with zero HTTP calls.
  controller.setMode("brush");
  controller.onPointerDown({ button: 0, clientX: 270, clientY: 152, pointerId: 1, shiftKey: false });
  controller.onPointerMove({ clientX: 300, clientY: 160, pointerId: 1, shiftKey: false });
  controller.onPointerEnd({ pointerId: 1 });

  assert.equal(api.fetchCalls.length, 0);
  assert.equal(postCalls, 0);
  const afterBrushState = parsePickerState(stateWidget.value);
  assert.equal(afterBrushState.added.length, 1);
  assert.equal(afterBrushState.added[0].id, "b1");
  assert.deepEqual(afterBrushState.selected, ["b1"]);
  const b1Mask = controller.loadedMasks.get("b1");
  assert.ok(b1Mask?.paintLayer, "b1 must have live PaintLayerCanvas");
  assert.equal(b1Mask.url, null);
  assert.ok(b1Mask.hit.some((v) => v === 1), "b1 hit buffer must reflect painted pixels");
  assert.ok(b1Mask.edge, "b1 edge canvas must be built");

  // 2. Second brush stroke targeting b1 increments b1 edits without HTTP, then resetObjectEdits("b1") restores baseAlpha without HTTP.
  controller.onPointerDown({ button: 0, clientX: 270, clientY: 152, pointerId: 2, shiftKey: false });
  controller.onPointerMove({ clientX: 200, clientY: 120, pointerId: 2, shiftKey: false });
  controller.onPointerEnd({ pointerId: 2 });
  assert.equal(api.fetchCalls.length, 0);
  assert.equal(controller.panelData.objects.find((o) => o.id === "b1")?.edits, 1);

  await controller.resetObjectEdits("b1");
  assert.equal(api.fetchCalls.length, 0);
  assert.equal(postCalls, 0);
  assert.equal(controller.panelData.objects.find((o) => o.id === "b1")?.edits, 0);
  assert.equal(parsePickerState(stateWidget.value).added.filter((item) => item.target === "b1").length, 0);

  // 3. Cutout stroke creates local e3 without HTTP; undo/redo restore state, objects, and masks without HTTP.
  controller.setMode("eraser");
  controller.onPointerDown({ button: 0, clientX: 120, clientY: 80, pointerId: 3, shiftKey: false });
  controller.onPointerEnd({ pointerId: 3 });
  assert.equal(api.fetchCalls.length, 0);
  const eraserObj = controller.panelData.objects.find((o) => o.remove && o.mask_url === null);
  assert.ok(eraserObj && eraserObj.id.startsWith("e"));
  assert.equal(controller.loadedMasks.has(eraserObj.id), true);

  controller.undoState();
  assert.equal(controller.panelData.objects.some((o) => o.id === eraserObj.id), false);
  assert.equal(controller.loadedMasks.has(eraserObj.id), false);
  assert.equal(api.fetchCalls.length, 0);

  controller.redoState();
  assert.equal(controller.panelData.objects.some((o) => o.id === eraserObj.id), true);
  assert.equal(controller.loadedMasks.has(eraserObj.id), true);
  assert.equal(api.fetchCalls.length, 0);

  // 4. Stale in-flight resetObjectEdits on server-backed mask_url resolving after undoState() is discarded via mutationEpoch.
  controller.ensureMaskAssets = async () => {};
  let resolveEdit;
  controller.postJson = () => new Promise((resolve) => { resolveEdit = resolve; });
  const pendingReset = controller.resetObjectEdits("a1");
  controller.undoState();
  resolveEdit({ objects: [{ id: "a1", entry: "auto", mask_url: "/m/a1_stale", edits: 0, area: 0.9, box: [0, 0, 1, 1] }] });
  await pendingReset;
  assert.equal(controller.panelData.objects[0].mask_url, "/m/a1");

  // 5. Changing image_key clears history stacks.
  controller.setOutput({ session: "s1", image_key: "img2", image_url: "/img2", width: 1024, height: 576, objects: [] });
  assert.equal(controller.history.undo.length, 0);
  assert.equal(controller.history.redo.length, 0);

  // 5b. Failed addEntry HTTP request preserves existing cutout masks, state, and objects while surfacing error.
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
  const addedBeforeFail = [...controller.state.added];
  const selectedBeforeFail = [...controller.state.selected];
  controller.postJson = async () => {
    const err = new Error("Segmentation failed");
    err.status = 500;
    throw err;
  };
  assert.equal(await controller.addEntry({ id: "t88", text: "dog" }), false);
  assert.equal(controller.loadedMasks.get("e1"), cachedEraser);
  assert.deepEqual(controller.state.added, addedBeforeFail);
  assert.deepEqual(controller.state.selected, selectedBeforeFail);
  assert.equal(controller.panelData.objects.map((o) => o.id).join(","), "e1");
  assert.equal(controller.status.textContent, "Segmentation failed");

  // 6. Stale in-flight addEntry resolving after dispose() is discarded via mutationEpoch.
  let resolveAdd;
  controller.postJson = () => new Promise((resolve) => { resolveAdd = resolve; });
  const addedBeforeDispose = [...controller.state.added];
  const pendingAdd = controller.addEntry({ id: "t99", text: "cat" });
  controller.dispose();
  resolveAdd({ objects: [{ id: "t99", entry: "t99", mask_url: "/m/t99", area: 0.2, box: [0, 0, 0.2, 0.2] }] });
  assert.equal(await pendingAdd, false);
  assert.deepEqual(controller.state.added, addedBeforeDispose);
});

test("ensurePickerQueueHook flushes active strokes, patches prompt inputs/workflow, and builds Segment closure", async () => {
  const { controller, stateWidget, app, api } = await createController();
  controller.panelData = { session: "s1", image_key: "img1", image_url: "/img", width: 1024, height: 576, objects: [] };
  controller.setMode("brush");

  // Start an active brush stroke WITHOUT pointerup.
  controller.onPointerDown({ button: 0, clientX: 270, clientY: 152, pointerId: 1, shiftKey: false });
  controller.onPointerMove({ clientX: 300, clientY: 160, pointerId: 1, shiftKey: false });
  assert.notEqual(controller.activePaint, null);

  await api.queuePrompt(0, {
    output: {
      "1": { class_type: "LoadImage", inputs: {} },
      "42": { class_type: "UC_SAM3SegmentPicker", inputs: { image: ["1", 0], picker_state: "{}" } },
      "99": { class_type: "SaveImage", inputs: { images: ["1", 0] } },
    },
    workflow: {
      nodes: [{ id: 42, widgets_values: ["{}"] }],
    },
  });

  assert.equal(controller.activePaint, null, "queuePrompt hook must flush active strokes");
  const expectedState = stateWidget.value;
  assert.equal(parsePickerState(expectedState).added.length, 1);
  const firstPrompt = api.queueCalls[0][1];
  assert.equal(firstPrompt.output["42"].inputs.picker_state, expectedState);
  assert.equal(firstPrompt.workflow.nodes[0].widgets_values[0], expectedState);

  // Linked picker_state input ([nodeId, slot]) must not be overwritten.
  api.queueCalls.length = 0;
  await api.queuePrompt(0, {
    output: {
      "10": { class_type: "PrimitiveString", inputs: {} },
      "42": { class_type: "UC_SAM3SegmentPicker", inputs: { picker_state: ["10", 0] } },
    },
  });
  assert.deepEqual(api.queueCalls[0][1].output["42"].inputs.picker_state, ["10", 0]);

  // Queueing via Segment button (queueNodeRun) restricts prompt.output via buildOutputClosure.
  api.queueCalls.length = 0;
  app.buildPrompt = () => ({
    output: {
      "1": { class_type: "LoadImage", inputs: {} },
      "42": { class_type: "UC_SAM3SegmentPicker", inputs: { image: ["1", 0], picker_state: "{}" } },
      "99": { class_type: "SaveImage", inputs: { images: ["1", 0] } },
    },
    workflow: {
      nodes: [{ id: 42, widgets_values: ["{}"] }],
    },
  });
  await controller.queueNodeRun();
  const closurePrompt = api.queueCalls[0][1];
  assert.deepEqual(Object.keys(closurePrompt.output).sort(), ["1", "42"]);
  assert.equal(closurePrompt.output["42"].inputs.picker_state, expectedState);
  controller.dispose();
});

test("connected upstream preview downscales >1024px once while preserving aspect ratio and clears on disconnect/mute", async () => {
  const { controller, node } = await createController();
  const upstreamImg = {
    complete: true,
    naturalWidth: 2048,
    naturalHeight: 1024,
    currentSrc: "/view?filename=big.png",
  };
  const upstreamNode = { id: 10, mode: 0, imgs: [upstreamImg] };
  node.inputs = [{ name: "image", link: 7 }];
  node.graph.links = { 7: { id: 7, origin_id: 10, origin_slot: 0 } };
  node.graph._nodes_by_id = { 10: upstreamNode };

  controller.refreshConnectedPreview(true);
  assert.deepEqual(controller.dimensions(), { width: 2048, height: 1024 });
  assert.deepEqual(controller.previewDims(), { width: 1024, height: 512 });
  assert.notEqual(controller.previewImage, upstreamImg);
  assert.equal(controller.previewImage.width, 1024);
  assert.equal(controller.previewImage.height, 512);
  const drawCalls = controller.previewImage.context.calls.filter((c) => c[0] === "drawImage" && c[1] === upstreamImg);
  assert.equal(drawCalls.length, 1);
  assert.deepEqual(drawCalls[0].slice(2), [0, 0, 1024, 512]);

  // Muting upstream clears previewImage and previewDimensions.
  upstreamNode.mode = 2;
  controller.refreshConnectedPreview();
  assert.equal(controller.previewImage, null);
  assert.equal(controller.previewDimensions, null);
  assert.deepEqual(controller.dimensions(), { width: 1024, height: 576 });

  // Unmute then disconnect clears preview again.
  upstreamNode.mode = 0;
  controller.refreshConnectedPreview();
  assert.equal(controller.previewImage?.width, 1024);
  node.inputs[0].link = null;
  controller.refreshConnectedPreview();
  assert.equal(controller.previewImage, null);
  assert.equal(controller.previewDimensions, null);
  controller.dispose();
});

test("reloadFromWidget and setOutput replay unexecuted g*/b* strokes and removeAddedEntry drops dependent g* edits", async () => {
  const { controller, stateWidget } = await createController();
  const origFetch = globalThis.fetch;
  const origCreateImageBitmap = globalThis.createImageBitmap;
  try {
    const serverBitmap = new FakeElement("canvas");
    serverBitmap.width = 100;
    serverBitmap.height = 100;
    const bCtx = serverBitmap.getContext("2d");
    const imgData = bCtx.createImageData(100, 100);
    for (let y = 10; y < 20; y += 1) {
      for (let x = 10; x < 20; x += 1) {
        const p = (y * 100 + x) * 4;
        imgData.data[p] = 255;
        imgData.data[p + 1] = 255;
        imgData.data[p + 2] = 255;
        imgData.data[p + 3] = 255;
      }
    }
    bCtx.putImageData(imgData, 0, 0);
    serverBitmap.close = () => {};

    globalThis.fetch = async (url) => {
      if (url === "/m/o1") return { ok: true, blob: async () => serverBitmap };
      return { ok: false, status: 404, blob: async () => null };
    };
    globalThis.createImageBitmap = async (blob) => blob;

    // 1. Unexecuted g1 targeting unedited server object o1 must replay onto o1's PaintLayerCanvas on setOutput/ensureMaskAssets.
    stateWidget.value = JSON.stringify({
      selected: ["o1"],
      added: [{ id: "g1", image: "img_k", target: "o1", strokes: [{ r: 0.05, pts: [[0.8, 0.8]] }] }],
      next: 2,
    });
    controller.state = parsePickerState(stateWidget.value);
    controller.setOutput({
      session: "s_replay",
      image_key: "img_k",
      width: 100,
      height: 100,
      image_url: "/f",
      objects: [{ id: "o1", label: "person", source: "auto", entry: null, score: 0.9, remove: false, edits: 0, area: 0.01, box: [0.1, 0.1, 0.1, 0.1], mask_url: "/m/o1" }],
    });
    await new Promise((resolve) => setTimeout(resolve, 25));

    const o1Mask = controller.loadedMasks.get("o1");
    assert.ok(o1Mask, "o1 mask must load");
    assert.equal(o1Mask.hit[80 * 100 + 80], 1, "unexecuted g1 stroke must replay onto server mask o1");
    assert.equal(controller.objects().find((obj) => obj.id === "o1")?.edits, 1, "o1.edits must reflect unexecuted g1");

    // 2. reloadFromWidget clearing g1 must revert o1's cached mask & edits, and reloadFromWidget adding g2 to cached b1 must replay g2.
    stateWidget.value = JSON.stringify({
      selected: ["o1", "b1"],
      added: [{ id: "b1", image: "img_k", strokes: [{ r: 0.05, pts: [[0.3, 0.3]] }] }],
      next: 3,
    });
    controller.reloadFromWidget();
    await new Promise((resolve) => setTimeout(resolve, 25));
    assert.equal(controller.loadedMasks.get("o1")?.hit[80 * 100 + 80], 0, "reloadFromWidget must clear removed g1 pixels from o1");
    assert.equal(controller.objects().find((obj) => obj.id === "o1")?.edits, 0, "reloadFromWidget must clear removed g1 edit count on o1");
    assert.equal(controller.loadedMasks.get("b1")?.hit[30 * 100 + 30], 1, "b1 stroke must be present");

    stateWidget.value = JSON.stringify({
      selected: ["o1", "b1"],
      added: [
        { id: "b1", image: "img_k", strokes: [{ r: 0.05, pts: [[0.3, 0.3]] }] },
        { id: "g3", image: "img_k", target: "b1", strokes: [{ r: 0.05, pts: [[0.7, 0.7]] }] },
      ],
      next: 4,
    });
    controller.reloadFromWidget();
    await new Promise((resolve) => setTimeout(resolve, 25));
    assert.equal(controller.loadedMasks.get("b1")?.hit[70 * 100 + 70], 1, "reloadFromWidget must replay new g3 onto already-cached local b1");

    // 3. removeAddedEntry("b1") must also drop dependent target:"b1" entries (g3) from state.added.
    controller.removeAddedEntry("b1");
    assert.equal(controller.state.added.filter((item) => item.target === "b1").length, 0, "removeAddedEntry must not leave orphaned g* edits");

    // 4. Evicted asset (HTTP 404) triggers one backend /edit refresh and surfaces a status pill notice on session expiry.
    let editRefreshCalls = 0;
    controller.postJson = async (endpoint) => {
      assert.equal(endpoint, "/uc/api/segment_picker/edit");
      editRefreshCalls += 1;
      const err = new Error("Image session expired. Run the node once, then edit again.");
      err.status = 404;
      throw err;
    };
    controller.loadedMasks.clear();
    controller.panelData = {
      ...controller.panelData,
      session: "s_evicted",
      objects: [{ id: "o1", label: "person", source: "auto", entry: null, score: 0.9, remove: false, edits: 0, area: 0.01, box: [0.1, 0.1, 0.1, 0.1], mask_url: "/m/missing" }],
    };
    await controller.ensureMaskAssets();
    assert.equal(editRefreshCalls, 1);
    assert.equal(controller.status.textContent, "Mask session expired. Click Segment to refresh masks.");
  } finally {
    globalThis.fetch = origFetch;
    globalThis.createImageBitmap = origCreateImageBitmap;
    controller.dispose();
  }
});

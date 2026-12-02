import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

class MockElement {
  constructor(tagName) {
    this.tagName = tagName.toUpperCase();
    this.style = {};
    this.children = [];
    this.listeners = new Map();
    this.textContent = "";
    this._innerHTML = "";
    this.value = "";
    this.scrollHeight = 100;
    this.clientHeight = 100;
    this.scrollWidth = 100;
    this.clientWidth = 100;
    this._svgChild = null;
  }

  get innerHTML() {
    return this._innerHTML;
  }

  set innerHTML(html) {
    this._innerHTML = String(html);
    this.children = [];
    const svgMatch = this._innerHTML.match(/<svg\b[^>]*>/i);
    if (svgMatch) {
      const svg = new MockElement("svg");
      const idMatch = svgMatch[0].match(/\bid="([^"]+)"/i);
      if (idMatch) svg.id = idMatch[1];
      svg.parent = this;
      svg.remove = () => {
        this._svgChild = null;
        this._innerHTML = "";
      };
      this._svgChild = svg;
    } else {
      this._svgChild = null;
    }
  }

  setAttribute(name, val) {
    if (name === "id") this.id = val;
    this.attributes = this.attributes || {};
    this.attributes[name] = val;
  }

  remove() {
    this.removed = true;
    if (this.parent) {
      const idx = this.parent.children.indexOf(this);
      if (idx >= 0) this.parent.children.splice(idx, 1);
    }
  }

  appendChild(child) {
    child.parent = this;
    this.children.push(child);
    return child;
  }

  replaceChildren(...nodes) {
    this.children = [...nodes];
    this._innerHTML = "";
    this._svgChild = null;
  }

  querySelector(selector) {
    if (selector === "svg") return this._svgChild;
    return null;
  }

  addEventListener(type, handler, options) {
    const list = this.listeners.get(type) || [];
    list.push({ handler, options });
    this.listeners.set(type, list);
  }

  dispatch(type, event = {}) {
    const list = this.listeners.get(type) || [];
    for (const entry of list) {
      entry.handler(event);
    }
  }

  focus() {
    this.focused = true;
  }
}

async function loadMermaidExtension(mermaidImpl, envOverrides = {}) {
  const source = await readFile(new URL("../web/mermaid_canvas.js", import.meta.url), "utf8");
  let extension = null;
  const canvasListeners = [];
  const strayNodes = new Map();
  const observers = [];

  class MockMutationObserver {
    constructor(cb) {
      this.cb = cb;
      this.observed = [];
      this.disconnected = false;
      observers.push(this);
    }
    observe(target, opts) {
      this.observed.push({ target, opts });
    }
    disconnect() {
      this.disconnected = true;
    }
  }

  const createdElements = [];
  const bodyEl = Object.assign(new MockElement("body"), envOverrides.body || {});
  const docEl = Object.assign(new MockElement("html"), envOverrides.documentElement || {});

  const wheelCalls = [];
  const mouseCalls = [];

  const sandbox = {
    URL,
    Promise,
    Date,
    Math,
    String,
    Array,
    Object,
    Number,
    Set,
    parseInt,
    parseFloat,
    queueMicrotask,
    setTimeout,
    clearTimeout,
    MutationObserver: MockMutationObserver,
    mermaid: mermaidImpl,
    app: {
      canvas: {
        processMouseWheel(ev) {
          wheelCalls.push(ev);
        },
        processMouseDown(ev) {
          mouseCalls.push(["down", ev.button]);
        },
        processMouseMove(ev) {
          mouseCalls.push(["move", ev.buttons]);
        },
        processMouseUp(ev) {
          mouseCalls.push(["up", ev.button]);
        },
        canvas: {
          addEventListener(type) {
            canvasListeners.push(type);
          },
          getBoundingClientRect() {
            throw new Error("getBoundingClientRect should never be called on graph canvas");
          },
        },
      },
      registerExtension(ext) {
        extension = ext;
      },
    },
    document: {
      head: new MockElement("head"),
      documentElement: docEl,
      body: bodyEl,
      createElement(tag) {
        const el = new MockElement(tag);
        createdElements.push(el);
        return el;
      },
      getElementById(id) {
        if (strayNodes.has(id)) return strayNodes.get(id);
        for (const el of createdElements) {
          if (el._svgChild?.id === id) return el._svgChild;
        }
        return null;
      },
    },
    ...(envOverrides.getComputedStyle ? { getComputedStyle: envOverrides.getComputedStyle } : {}),
  };
  sandbox.globalThis = sandbox;

  const moduleUrl = JSON.stringify(new URL("../web/mermaid_canvas.js", import.meta.url).href);
  const instrumented =
    source
      .replace(/^import[\s\S]*?;\r?$/gm, "")
      .replace(/import\.meta\.url/g, moduleUrl) +
    "\nglobalThis.__exports = { isMermaidSyntax, extractMermaidCode, getDiagramTypeLabel, parseCssLuminance, isLightComfyTheme, resolveComfyMermaidTheme, MermaidDOMWidget };";
  vm.runInNewContext(instrumented, sandbox);

  return { extension, canvasListeners, strayNodes, observers, bodyEl, wheelCalls, mouseCalls, exports: sandbox.__exports };
}

function createNodeClass(initialWidgets = []) {
  return class MockNode {
    constructor() {
      this.size = [300, 200];
      this.widgets = initialWidgets.map(w => ({ ...w }));
      this.domWidgets = [];
    }

    setSize(size) {
      this.size = size;
    }

    addDOMWidget(name, type, element, options) {
      const widget = { name, type, element, options };
      this.domWidgets.push(widget);
      return widget;
    }
  };
}

test("extractMermaidCode handles fenced blocks, raw diagrams, and plain Markdown notes", async () => {
  const { exports } = await loadMermaidExtension({ async render() { return { svg: "<svg></svg>" }; } });
  const { extractMermaidCode, isMermaidSyntax, getDiagramTypeLabel } = exports;

  assert.equal(isMermaidSyntax("flowchart TD\nA --> B"), true);
  assert.equal(isMermaidSyntax("## Plain Markdown Heading"), false);
  assert.equal(extractMermaidCode("Notes\n```mermaid\ngraph LR\nA-->B\n```\nFooter"), "graph LR\nA-->B");
  assert.equal(extractMermaidCode("## Plain wiring guide\nA -> B"), "");
  assert.equal(getDiagramTypeLabel("sequenceDiagram\nA->>B: ping"), "Sequence Diagram");
  assert.equal(getDiagramTypeLabel("## Plain wiring guide"), "Text / Markdown");
});

test("UC_MermaidNote mounts static DOM widget with zero graph canvas listeners and syncs edits", async () => {
  const renderedCodes = [];
  const { extension, canvasListeners, wheelCalls, mouseCalls } = await loadMermaidExtension({
    async render(id, code) {
      renderedCodes.push({ id, code });
      return { svg: `<svg data-id="${id}"><g>${code}</g></svg>` };
    },
  });

  const NoteNode = createNodeClass([
    { name: "text", type: "customtext", value: "```mermaid\nflowchart TD\nA-->B\n```", element: new MockElement("textarea") },
  ]);
  await extension.beforeRegisterNodeDef(NoteNode, { name: "UC_MermaidNote" });

  const node = new NoteNode();
  node.onNodeCreated();
  await new Promise(resolve => setImmediate(resolve));

  assert.deepEqual(canvasListeners, []);
  assert.equal(node.domWidgets.length, 1);
  assert.equal(node.domWidgets[0].type, "uc_mermaid_dom");
  assert.equal(node.domWidgets[0].options.serialize, false);
  assert.equal(node.widgets[0].type, "customtext");
  assert.deepEqual(Array.from(node.widgets[0].computeSize()), [0, -4]);
  assert.equal(node.widgets[0].element.style.display, "none");
  assert.equal(renderedCodes.length, 1);
  assert.equal(renderedCodes[0].code, "flowchart TD\nA-->B");
  assert.ok(node.__mermaidEditor.stageEl.innerHTML.includes("<svg"));

  // Preview mode forwards wheel zoom and middle-mouse pan directly to app.canvas
  let prevented = false;
  node.__mermaidEditor.root.dispatch("wheel", { deltaY: -120, preventDefault() { prevented = true; }, stopPropagation() {} });
  assert.equal(prevented, true);
  assert.equal(wheelCalls.length, 1);
  node.__mermaidEditor.root.dispatch("pointerdown", { button: 1, preventDefault() {} });
  node.__mermaidEditor.root.dispatch("pointermove", { buttons: 4 });
  node.__mermaidEditor.root.dispatch("pointerup", { button: 1 });
  assert.deepEqual(mouseCalls, [["down", 1], ["move", 4], ["up", 1]]);

  // Entering Edit mode allows scrollable textarea wheel locally without forwarding to canvas zoom
  node.__mermaidEditor.toggleBtn.dispatch("click", { stopPropagation() {} });
  assert.equal(node.__mermaidEditor.editing, true);
  node.__mermaidEditor.editorEl.scrollHeight = 400;
  node.__mermaidEditor.editorEl.clientHeight = 100;
  node.__mermaidEditor.root.dispatch("wheel", { deltaY: 60, preventDefault() {}, stopPropagation() {} });
  assert.equal(wheelCalls.length, 1);
  node.__mermaidEditor.editorEl.value = "graph LR\nX-->Y";
  node.__mermaidEditor.editorEl.dispatch("input");
  assert.equal(node.widgets[0].value, "graph LR\nX-->Y");
  assert.equal(renderedCodes.length, 1);

  // Returning to Preview mode renders once and resumes wheel forwarding
  node.__mermaidEditor.toggleBtn.dispatch("click", { stopPropagation() {} });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(node.__mermaidEditor.editing, false);
  assert.equal(renderedCodes.length, 2);
  assert.equal(renderedCodes[1].code, "graph LR\nX-->Y");

  // Reloading saved workflow via onConfigure restores text and renders plain Markdown fallback cleanly
  node.widgets[0].value = "## Saved plain note\nStep 1 -> Step 2";
  node.onConfigure({});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(renderedCodes.length, 2);
  assert.equal(node.__mermaidEditor.stageEl.children[0].textContent, "## Saved plain note\nStep 1 -> Step 2");
});

test("UC_MermaidPreview updates on execution and ignores late renders after node removal", async () => {
  let resolveRender;
  const { extension, canvasListeners } = await loadMermaidExtension({
    render(_id, code) {
      return new Promise(resolve => {
        resolveRender = () => resolve({ svg: `<svg>${code}</svg>` });
      });
    },
  });

  const PreviewNode = createNodeClass();
  await extension.beforeRegisterNodeDef(PreviewNode, { name: "UC_MermaidPreview" });

  const node = new PreviewNode();
  node.onNodeCreated();
  assert.deepEqual(canvasListeners, []);
  assert.equal(node.domWidgets[0].options.serialize, true);

  node.onExecuted({ mermaid_text: ["pie title Load\n\"GPU\" : 80"] });
  await new Promise(resolve => setImmediate(resolve));
  node.onRemoved();
  resolveRender();
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(node.__mermaidEditor.disposed, true);
  assert.equal(node.__mermaidEditor.stageEl.innerHTML, "");
});

test("Mermaid theme resolution rejects transparent colors, isolates offscreen sandbox, serializes renders, and keeps rendered SVG", async () => {
  const initCalls = [];
  let failNext = false;
  let removedStrayD = false;
  let inFlight = 0;
  let maxConcurrent = 0;
  const sandboxes = [];
  const { extension, strayNodes, observers, bodyEl, exports } = await loadMermaidExtension(
    {
      initialize(cfg) {
        initCalls.push(cfg);
      },
      async render(id, _code, container) {
        inFlight++;
        maxConcurrent = Math.max(maxConcurrent, inFlight);
        sandboxes.push(container);
        strayNodes.set(`d${id}`, { remove() { removedStrayD = true; strayNodes.delete(`d${id}`); } });
        await new Promise(resolve => setImmediate(resolve));
        inFlight--;
        if (failNext) throw new Error("syntax boom");
        return { svg: `<svg id="${id}"><g>ok</g></svg>` };
      },
    },
    {
      documentElement: { className: "" },
      body: { className: "" },
      getComputedStyle() {
        return {
          backgroundColor: "rgba(0, 0, 0, 0)",
          getPropertyValue(prop) {
            return prop === "--comfy-menu-bg" ? "#f8fafc" : "transparent";
          },
        };
      },
    }
  );

  assert.equal(exports.parseCssLuminance("rgba(0, 0, 0, 0)"), null);
  assert.equal(exports.parseCssLuminance("rgb(0 0 0 / 0%)"), null);
  assert.equal(exports.parseCssLuminance("#00000000"), null);
  assert.equal(exports.parseCssLuminance("transparent"), null);
  assert.ok(exports.parseCssLuminance("#ffffff") > 0.99);
  assert.ok(exports.parseCssLuminance("#0d0f12") < 0.1);
  assert.equal(exports.resolveComfyMermaidTheme().isLight, true);

  const NoteNode = createNodeClass([
    { name: "text", type: "customtext", value: "flowchart TD\nA-->B", element: new MockElement("textarea") },
  ]);
  await extension.beforeRegisterNodeDef(NoteNode, { name: "UC_MermaidNote" });
  const node1 = new NoteNode();
  const node2 = new NoteNode();
  node1.onNodeCreated();
  node2.onNodeCreated();
  await new Promise(resolve => setTimeout(resolve, 25));

  // Rendered SVGs stay intact inside stageEl (never deleted by cleanup), renders are serialized, and body has zero leaked sandboxes
  assert.ok(node1.__mermaidEditor.stageEl.innerHTML.includes("<svg"));
  assert.ok(node2.__mermaidEditor.stageEl.innerHTML.includes("<svg"));
  assert.equal(maxConcurrent, 1);
  assert.equal(initCalls.length, 1);
  assert.ok(sandboxes.length === 2 && sandboxes.every(s => s && s.style.pointerEvents === "none" && s.removed));
  assert.equal(bodyEl.children.length, 0);
  // Single shared observer across multiple notes, never observing body "style"
  assert.equal(observers.length, 1);
  const bodyObs = observers[0].observed.find(entry => entry.target === bodyEl);
  assert.ok(bodyObs && !bodyObs.opts.attributeFilter.includes("style"));

  // Failed render still cleans up both offscreen sandbox and stray #d{id}
  failNext = true;
  removedStrayD = false;
  node1.__mermaidEditor.setText("flowchart TD\nA-->C");
  await new Promise(resolve => setTimeout(resolve, 25));
  assert.equal(initCalls.length, 1);
  assert.equal(removedStrayD, true);
  assert.equal(bodyEl.children.length, 0);

  node1.onRemoved();
  assert.equal(observers[0].disconnected, false);
  node2.onRemoved();
  assert.equal(observers[0].disconnected, true);
});

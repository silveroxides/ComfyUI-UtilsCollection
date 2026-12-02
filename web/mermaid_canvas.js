import { app } from "../../scripts/app.js";

let mermaidPromise = null;
let lastInitializedThemeKey = null;
let mermaidRenderQueue = Promise.resolve();
const themeSubscribers = new Set();
let sharedThemeObserver = null;
let sharedLastIsLight = null;
let themeNotifyTimer = null;

function notifyThemeSubscribers() {
  if (themeNotifyTimer !== null) return;
  const run = () => {
    themeNotifyTimer = null;
    const nowLight = isLightComfyTheme();
    if (nowLight === sharedLastIsLight) return;
    sharedLastIsLight = nowLight;
    for (const widget of themeSubscribers) {
      if (!widget.disposed) {
        widget.onThemeChanged(nowLight);
      }
    }
  };
  if (typeof globalThis.setTimeout === "function") {
    themeNotifyTimer = globalThis.setTimeout(run, 100);
  } else {
    run();
  }
}

function subscribeThemeChanges(widget) {
  themeSubscribers.add(widget);
  if (sharedLastIsLight === null) {
    sharedLastIsLight = isLightComfyTheme();
  }
  if (!sharedThemeObserver && typeof globalThis.MutationObserver === "function") {
    const rootEl = document?.documentElement;
    const bodyEl = document?.body;
    if (rootEl || bodyEl) {
      sharedThemeObserver = new globalThis.MutationObserver(notifyThemeSubscribers);
      if (rootEl) {
        try {
          sharedThemeObserver.observe(rootEl, { attributes: true, attributeFilter: ["class", "style", "data-theme"] });
        } catch {
          // Ignore non-DOM mock targets in unit tests
        }
      }
      if (bodyEl) {
        try {
          // Never watch body "style" because LiteGraph updates body.style.cursor on every mouse move
          sharedThemeObserver.observe(bodyEl, { attributes: true, attributeFilter: ["class", "data-theme"] });
        } catch {
          // Ignore non-DOM mock targets in unit tests
        }
      }
    }
  }
}

function unsubscribeThemeChanges(widget) {
  themeSubscribers.delete(widget);
  if (themeSubscribers.size === 0 && sharedThemeObserver) {
    sharedThemeObserver.disconnect?.();
    sharedThemeObserver = null;
    sharedLastIsLight = null;
    if (themeNotifyTimer !== null && typeof globalThis.clearTimeout === "function") {
      globalThis.clearTimeout(themeNotifyTimer);
      themeNotifyTimer = null;
    }
  }
}

function enqueueMermaidRender(task) {
  const run = mermaidRenderQueue.then(task, task);
  mermaidRenderQueue = run.catch(() => {});
  return run;
}

function createOffscreenSandbox() {
  if (!document?.body?.appendChild || typeof document?.createElement !== "function") {
    return null;
  }
  const host = document.createElement("div");
  host.setAttribute?.("aria-hidden", "true");
  Object.assign(host.style, {
    position: "fixed",
    left: "-99999px",
    top: "-99999px",
    width: "1200px",
    height: "0",
    overflow: "hidden",
    visibility: "hidden",
    pointerEvents: "none",
    zIndex: "-1",
  });
  document.body.appendChild(host);
  return host;
}

function cleanupTempMermaidNodes(id, sandbox) {
  sandbox?.remove?.();
  if (!id || typeof document?.getElementById !== "function") return;
  for (const tempId of [`d${id}`, `i${id}`]) {
    document.getElementById(tempId)?.remove?.();
  }
}

function parseCssLuminance(color) {
  if (!color || typeof color !== "string") return null;
  const trimmed = color.trim().toLowerCase();
  if (!trimmed || trimmed === "transparent" || trimmed.startsWith("var(")) return null;
  let r, g, b, alpha = 1;
  const hex = trimmed.match(/^#([0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})$/i);
  if (hex) {
    const h = hex[1];
    if (h.length === 3 || h.length === 4) {
      r = parseInt(h[0] + h[0], 16);
      g = parseInt(h[1] + h[1], 16);
      b = parseInt(h[2] + h[2], 16);
      if (h.length === 4) alpha = parseInt(h[3] + h[3], 16) / 255;
    } else {
      r = parseInt(h.slice(0, 2), 16);
      g = parseInt(h.slice(2, 4), 16);
      b = parseInt(h.slice(4, 6), 16);
      if (h.length === 8) alpha = parseInt(h.slice(6, 8), 16) / 255;
    }
  } else {
    const rgb = trimmed.match(/^rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/);
    if (!rgb) return null;
    r = Number(rgb[1]);
    g = Number(rgb[2]);
    b = Number(rgb[3]);
    if (rgb[4] !== undefined) {
      alpha = rgb[4].endsWith("%") ? parseFloat(rgb[4]) / 100 : Number(rgb[4]);
    }
  }
  if (!Number.isFinite(alpha) || alpha <= 0.01) return null;
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
}

function isLightComfyTheme() {
  try {
    const rootEl = document?.documentElement;
    const bodyEl = document?.body;
    const classes = `${rootEl?.className || ""} ${bodyEl?.className || ""}`.toLowerCase();
    if (classes.includes("light-theme") || classes.includes("comfy-theme-light")) return true;
    if (classes.includes("dark-theme") || classes.includes("comfy-theme-dark")) return false;
    if (typeof globalThis.getComputedStyle === "function" && rootEl) {
      const cs = globalThis.getComputedStyle(rootEl);
      for (const prop of ["--comfy-menu-bg", "--bg-color", "--comfy-input-bg"]) {
        const lum = parseCssLuminance(cs.getPropertyValue(prop));
        if (lum !== null) return lum > 0.55;
      }
      if (bodyEl) {
        const bodyLum = parseCssLuminance(globalThis.getComputedStyle(bodyEl).backgroundColor);
        if (bodyLum !== null) return bodyLum > 0.55;
      }
    }
  } catch {
    // Default to dark ComfyUI canvas palette
  }
  return false;
}

function resolveComfyMermaidTheme() {
  const light = isLightComfyTheme();
  if (light) {
    return {
      isLight: true,
      rootBg: "var(--comfy-menu-bg, #f8fafc)",
      rootBorder: "var(--border-color, #cbd5e1)",
      rootText: "var(--fg-color, #0f172a)",
      headerBg: "var(--comfy-menu-secondary-bg, #f1f5f9)",
      titleColor: "#475569",
      stageBg: "var(--comfy-input-bg, #ffffff)",
      editorText: "#0f172a",
      plainText: "#1e293b",
      mutedText: "#64748b",
      loadingText: "#0284c7",
      errorText: "#dc2626",
      mermaidConfig: {
        startOnLoad: false,
        theme: "base",
        securityLevel: "strict",
        fontFamily: "sans-serif",
        fontSize: 12,
        flowchart: { nodeSpacing: 28, rankSpacing: 34, padding: 10 },
        themeVariables: {
          darkMode: false,
          background: "#ffffff",
          primaryColor: "#eef2ff",
          primaryTextColor: "#0f172a",
          primaryBorderColor: "#6366f1",
          secondaryColor: "#f0fdfa",
          secondaryTextColor: "#0f172a",
          secondaryBorderColor: "#0d9488",
          tertiaryColor: "#f8fafc",
          tertiaryTextColor: "#1e293b",
          tertiaryBorderColor: "#cbd5e1",
          clusterBkg: "#f8fafc",
          clusterBorder: "#cbd5e1",
          lineColor: "#475569",
          arrowheadColor: "#475569",
          edgeLabelBackground: "#ffffff",
          textColor: "#0f172a",
          titleColor: "#0f172a",
          nodeTextColor: "#0f172a",
        },
      },
    };
  }
  return {
    isLight: false,
    rootBg: "var(--comfy-menu-bg, #131519)",
    rootBorder: "var(--border-color, #2a2e38)",
    rootText: "var(--fg-color, #e2e8f0)",
    headerBg: "var(--comfy-menu-secondary-bg, #1a1d24)",
    titleColor: "#94a3b8",
    stageBg: "var(--comfy-input-bg, #0d0f12)",
    editorText: "#f8fafc",
    plainText: "#e2e8f0",
    mutedText: "#64748b",
    loadingText: "#38bdf8",
    errorText: "#f87171",
    mermaidConfig: {
      startOnLoad: false,
      theme: "base",
      securityLevel: "strict",
      fontFamily: "sans-serif",
      fontSize: 12,
      flowchart: { nodeSpacing: 28, rankSpacing: 34, padding: 10 },
      themeVariables: {
        darkMode: true,
        background: "#0d0f12",
        primaryColor: "#1b2434",
        primaryTextColor: "#f1f5f9",
        primaryBorderColor: "#4f6d9a",
        secondaryColor: "#16262a",
        secondaryTextColor: "#e2e8f0",
        secondaryBorderColor: "#2dd4bf",
        tertiaryColor: "#141820",
        tertiaryTextColor: "#cbd5e1",
        tertiaryBorderColor: "#334155",
        clusterBkg: "#131720",
        clusterBorder: "#334155",
        lineColor: "#94a3b8",
        arrowheadColor: "#94a3b8",
        edgeLabelBackground: "#161b26",
        textColor: "#f1f5f9",
        titleColor: "#e2e8f0",
        nodeTextColor: "#f1f5f9",
      },
    },
  };
}

function getMermaid() {
  if (globalThis.mermaid) return Promise.resolve(globalThis.mermaid);
  if (mermaidPromise) return mermaidPromise;
  mermaidPromise = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = new URL("./vendor/mermaid.min.js", import.meta.url).href;
    script.onload = () => {
      try {
        const theme = resolveComfyMermaidTheme();
        globalThis.mermaid.initialize?.(theme.mermaidConfig);
        lastInitializedThemeKey = theme.isLight ? "light" : "dark";
        resolve(globalThis.mermaid);
      } catch (err) {
        mermaidPromise = null;
        reject(err);
      }
    };
    script.onerror = err => {
      mermaidPromise = null;
      reject(err);
    };
    document.head.appendChild(script);
  });
  return mermaidPromise;
}

const MERMAID_DIAGRAM_KEYWORDS = [
  "flowchart", "graph", "sequencediagram", "classdiagram",
  "erdiagram", "gantt", "statediagram", "pie", "mindmap",
  "journey", "quadrantchart", "requirementdiagram", "gitgraph",
  "c4context", "c4container", "c4component", "c4dynamic", "c4deployment",
  "timeline", "zenuml", "sankey", "xychart", "block", "packet",
  "kanban", "architecture",
];

function isMermaidSyntax(text) {
  if (!text || typeof text !== "string") return false;
  const firstLine = text.trim().split("\n")[0].trim().toLowerCase();
  return MERMAID_DIAGRAM_KEYWORDS.some(kw => firstLine.startsWith(kw));
}

function extractMermaidCode(text) {
  if (!text || typeof text !== "string") return "";
  const trimmed = text.trim();
  const fenceMatch = trimmed.match(/```mermaid\s*([\s\S]*?)```/i);
  if (fenceMatch) {
    return fenceMatch[1].trim();
  }
  const genericFence = trimmed.match(/```(?:[\w-]*)\s*([\s\S]*?)```/);
  if (genericFence) {
    const inside = genericFence[1].trim();
    if (isMermaidSyntax(inside)) return inside;
  }
  if (isMermaidSyntax(trimmed)) {
    return trimmed;
  }
  return "";
}

const DIAGRAM_LABELS = {
  flowchart: "Flowchart",
  graph: "Flowchart",
  sequencediagram: "Sequence Diagram",
  classdiagram: "Class Diagram",
  erdiagram: "ER Diagram",
  gantt: "Gantt Chart",
  statediagram: "State Diagram",
  "statediagram-v2": "State Diagram",
  pie: "Pie Chart",
  mindmap: "Mind Map",
  journey: "User Journey",
  quadrantchart: "Quadrant Chart",
  requirementdiagram: "Requirement Diagram",
  gitgraph: "Git Graph",
  c4context: "C4 Diagram",
  c4container: "C4 Container",
  c4component: "C4 Component",
  timeline: "Timeline Diagram",
  zenuml: "ZenUML Diagram",
  "sankey-beta": "Sankey Diagram",
  "xychart-beta": "XY Chart",
  "block-beta": "Block Diagram",
  "packet-beta": "Packet Diagram",
  kanban: "Kanban Board",
  "architecture-beta": "Architecture Diagram",
};

function getDiagramTypeLabel(text) {
  const code = extractMermaidCode(text);
  if (!code) {
    return text && text.trim() ? "Text / Markdown" : "Mermaid Viewer";
  }
  const firstWord = code.trim().split(/[\s\n(]/)[0].toLowerCase();
  return DIAGRAM_LABELS[firstWord] || "Mermaid Diagram";
}

let renderCounter = 0;

class MermaidDOMWidget {
  constructor(node, name, isNote, textWidget = null, initialText = "") {
    this.node = node;
    this.name = name;
    this.isNote = isNote;
    this.textWidget = textWidget;
    this.text = String(initialText ?? "");
    this.editing = false;
    this.disposed = false;
    this.renderSeq = 0;

    this.buildDOM();
    this.installWidget();
    subscribeThemeChanges(this);
    this._lastIsLight = isLightComfyTheme();
    this.applyThemeChrome(resolveComfyMermaidTheme());
    this.scheduleRender();
  }

  onThemeChanged(nowLight) {
    if (nowLight === this._lastIsLight) return;
    this._lastIsLight = nowLight;
    this.requestRender();
  }

  scheduleRender() {
    if (this.disposed) return;
    const seq = ++this.renderSeq;
    const run = () => {
      if (this.disposed || seq !== this.renderSeq) return;
      this.requestRender(seq);
    };
    if (typeof globalThis.queueMicrotask === "function") {
      globalThis.queueMicrotask(run);
    } else {
      Promise.resolve().then(run);
    }
  }

  applyThemeChrome(theme) {
    if (this.root?.style) {
      this.root.style.background = theme.rootBg;
      this.root.style.borderColor = theme.rootBorder;
      this.root.style.color = theme.rootText;
    }
    if (this.headerEl?.style) {
      this.headerEl.style.background = theme.headerBg;
      this.headerEl.style.borderBottomColor = theme.rootBorder;
    }
    if (this.titleEl?.style) {
      this.titleEl.style.color = theme.titleColor;
    }
    if (this.stageEl?.style) {
      this.stageEl.style.background = theme.stageBg;
    }
    if (this.editorEl?.style) {
      this.editorEl.style.background = theme.stageBg;
      this.editorEl.style.color = theme.editorText;
    }
  }

  buildDOM() {
    const root = document.createElement("div");
    Object.assign(root.style, {
      display: "flex",
      flexDirection: "column",
      width: "100%",
      height: "100%",
      boxSizing: "border-box",
      background: "#131519",
      border: "1px solid #2a2e38",
      borderRadius: "6px",
      overflow: "hidden",
      color: "#e2e8f0",
      fontFamily: "sans-serif",
    });

    const header = document.createElement("div");
    Object.assign(header.style, {
      height: "28px",
      flexShrink: "0",
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      padding: "0 8px",
      background: "#1a1d24",
      borderBottom: "1px solid #2a2e38",
      boxSizing: "border-box",
    });

    const titleEl = document.createElement("span");
    Object.assign(titleEl.style, {
      fontSize: "11px",
      fontWeight: "600",
      color: "#94a3b8",
      overflow: "hidden",
      textOverflow: "ellipsis",
      whiteSpace: "nowrap",
    });
    titleEl.textContent = getDiagramTypeLabel(this.text);
    header.appendChild(titleEl);

    let toggleBtn = null;
    if (this.isNote) {
      toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.textContent = "Edit";
      Object.assign(toggleBtn.style, {
        background: "#2563eb",
        border: "1px solid #3b82f6",
        borderRadius: "3px",
        color: "#ffffff",
        fontSize: "10px",
        fontWeight: "600",
        padding: "2px 8px",
        cursor: "pointer",
        pointerEvents: "auto",
      });
      toggleBtn.addEventListener("pointerdown", event => event.stopPropagation());
      toggleBtn.addEventListener("click", event => {
        event.stopPropagation();
        this.setEditing(!this.editing);
      });
      header.appendChild(toggleBtn);
    }

    const stageEl = document.createElement("div");
    Object.assign(stageEl.style, {
      flex: "1",
      minHeight: "0",
      overflow: "hidden",
      padding: "10px",
      boxSizing: "border-box",
      background: "#0d0f12",
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      justifyContent: "center",
    });

    let editorEl = null;
    if (this.isNote) {
      editorEl = document.createElement("textarea");
      editorEl.value = this.text;
      editorEl.spellcheck = false;
      Object.assign(editorEl.style, {
        display: "none",
        flex: "1",
        width: "100%",
        height: "100%",
        minHeight: "0",
        resize: "none",
        border: "none",
        outline: "none",
        background: "#0d0f12",
        color: "#f8fafc",
        fontFamily: "monospace",
        fontSize: "12px",
        lineHeight: "1.45",
        padding: "10px",
        boxSizing: "border-box",
      });
      editorEl.addEventListener("pointerdown", event => event.stopPropagation());
      editorEl.addEventListener("input", () => {
        this.syncTextValue(editorEl.value);
      });
      editorEl.addEventListener("keydown", event => {
        event.stopPropagation();
        if (event.key === "Escape" || (event.key === "Enter" && (event.ctrlKey || event.metaKey))) {
          event.preventDefault();
          this.setEditing(false);
        }
      });
    }

    root.addEventListener(
      "wheel",
      event => {
        if (this.editing && editorEl && !event.ctrlKey && !event.metaKey) {
          const canScrollY = editorEl.scrollHeight > editorEl.clientHeight;
          const canScrollX = editorEl.scrollWidth > editorEl.clientWidth;
          if (canScrollY || canScrollX) {
            event.stopPropagation();
            return;
          }
        }
        if (typeof app?.canvas?.processMouseWheel === "function") {
          event.preventDefault?.();
          event.stopPropagation?.();
          app.canvas.processMouseWheel(event);
        }
      },
      { passive: false },
    );

    // Forward middle-mouse drag pan to ComfyUI canvas (matches bindMultilineTextareaWidget)
    root.addEventListener("pointerdown", event => {
      if (event.button === 1) {
        event.preventDefault?.();
        app?.canvas?.processMouseDown?.(event);
      }
    });
    root.addEventListener("pointermove", event => {
      if ((event.buttons & 4) !== 0) {
        app?.canvas?.processMouseMove?.(event);
      }
    });
    root.addEventListener("pointerup", event => {
      if (event.button === 1) {
        app?.canvas?.processMouseUp?.(event);
      }
    });

    root.appendChild(header);
    root.appendChild(stageEl);
    if (editorEl) root.appendChild(editorEl);

    this.root = root;
    this.headerEl = header;
    this.titleEl = titleEl;
    this.toggleBtn = toggleBtn;
    this.stageEl = stageEl;
    this.editorEl = editorEl;
  }

  installWidget() {
    if (this.textWidget) {
      this.textWidget.hidden = true;
      this.textWidget.computeSize = () => [0, -4];
      this.textWidget.draw = () => {};
      for (const el of [this.textWidget.element, this.textWidget.inputEl]) {
        if (el?.style) {
          el.style.display = "none";
          el.style.pointerEvents = "none";
        }
      }
    }

    const serializePreview = !this.isNote;
    this.domWidget = this.node.addDOMWidget(this.name, "uc_mermaid_dom", this.root, {
      serialize: serializePreview,
      hideOnZoom: false,
      getMinHeight: () => 220,
      getValue: () => this.text,
      setValue: value => this.setText(String(value ?? "")),
    });
    if (this.domWidget) {
      this.domWidget.serialize = serializePreview;
    }
    if (serializePreview) {
      this.node.serialize_widgets = true;
    }

    const onRemoved = this.node.onRemoved;
    this.node.onRemoved = (...args) => {
      this.dispose();
      return onRemoved?.apply(this.node, args);
    };
  }

  dispose() {
    this.disposed = true;
    this.renderSeq++;
    unsubscribeThemeChanges(this);
  }

  syncTextValue(newText) {
    const normalized = String(newText ?? "");
    this.text = normalized;
    if (this.textWidget && this.textWidget.value !== normalized) {
      this.textWidget.value = normalized;
    }
    if (!this.isNote && this.domWidget) {
      this.domWidget.value = normalized;
    }
    this.titleEl.textContent = getDiagramTypeLabel(normalized);
  }

  setEditing(nextEditing) {
    if (!this.isNote || !this.editorEl || this.editing === nextEditing) return;
    this.editing = nextEditing;
    if (this.editing) {
      this.editorEl.value = this.text;
      this.stageEl.style.display = "none";
      this.editorEl.style.display = "block";
      if (this.toggleBtn) this.toggleBtn.textContent = "Preview";
      this.editorEl.focus?.();
    } else {
      this.syncTextValue(this.editorEl.value);
      this.editorEl.style.display = "none";
      this.stageEl.style.display = "flex";
      if (this.toggleBtn) this.toggleBtn.textContent = "Edit";
      this.requestRender();
    }
  }

  setText(newText, forceRender = false) {
    const normalized = String(newText ?? "");
    const changed = normalized !== this.text;
    this.syncTextValue(normalized);
    if (this.editorEl && this.editorEl.value !== normalized) {
      this.editorEl.value = normalized;
    }
    if ((changed || forceRender) && !this.editing) {
      return this.requestRender();
    }
    return Promise.resolve();
  }

  renderPlainBlock(content, color = "#e2e8f0", centered = false) {
    this.stageEl.replaceChildren();
    const block = document.createElement("pre");
    Object.assign(block.style, {
      margin: centered ? "auto" : "0",
      whiteSpace: "pre-wrap",
      wordBreak: "break-word",
      color,
      fontFamily: centered ? "sans-serif" : "monospace",
      fontSize: centered ? "11px" : "12px",
      lineHeight: "1.45",
      textAlign: centered ? "center" : "left",
    });
    block.textContent = content;
    this.stageEl.appendChild(block);
  }

  async requestRender(existingSeq = null) {
    if (this.disposed) return;
    const seq = existingSeq ?? ++this.renderSeq;
    const theme = resolveComfyMermaidTheme();
    this._lastIsLight = theme.isLight;
    this.applyThemeChrome(theme);
    this.titleEl.textContent = getDiagramTypeLabel(this.text);

    const trimmed = this.text.trim();
    if (!trimmed) {
      const hint = this.isNote
        ? "Click 'Edit' to enter Mermaid diagram code or Markdown notes."
        : "Waiting for incoming diagram text...";
      this.renderPlainBlock(hint, theme.mutedText, true);
      return;
    }

    const code = extractMermaidCode(this.text);
    if (!code) {
      this.renderPlainBlock(this.text, theme.plainText, false);
      return;
    }

    this.renderPlainBlock("Rendering Mermaid diagram...", theme.loadingText, true);
    try {
      const mermaid = await getMermaid();
      if (this.disposed || seq !== this.renderSeq) return;

      const svg = await enqueueMermaidRender(async () => {
        if (this.disposed || seq !== this.renderSeq) return null;
        const themeKey = theme.isLight ? "light" : "dark";
        if (lastInitializedThemeKey !== themeKey) {
          mermaid.initialize?.(theme.mermaidConfig);
          lastInitializedThemeKey = themeKey;
        }
        const id = `uc_mermaid_${Date.now()}_${++renderCounter}`;
        const sandbox = createOffscreenSandbox();
        try {
          const result = sandbox
            ? await mermaid.render(id, code, sandbox)
            : await mermaid.render(id, code);
          return result?.svg ?? "";
        } finally {
          // Clean up temporary sandbox & Mermaid helper wrappers BEFORE injecting SVG into stageEl
          cleanupTempMermaidNodes(id, sandbox);
        }
      });

      if (!svg || this.disposed || seq !== this.renderSeq) return;

      this.stageEl.innerHTML = svg;
      const svgEl = this.stageEl.querySelector?.("svg");
      if (svgEl?.style) {
        svgEl.setAttribute?.("preserveAspectRatio", "xMidYMid meet");
        svgEl.style.width = "100%";
        svgEl.style.height = "100%";
        svgEl.style.maxWidth = "100%";
        svgEl.style.maxHeight = "100%";
        svgEl.style.display = "block";
        svgEl.style.margin = "auto";
      }
    } catch (err) {
      if (this.disposed || seq !== this.renderSeq) return;
      const message = (err?.message || String(err)).replace(/^Error:\s*/, "");
      this.renderPlainBlock(message, theme.errorText, false);
    }
  }
}

app.registerExtension({
  name: "UtilsCollection.MermaidCanvas",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "UC_MermaidNote" && nodeData.name !== "UC_MermaidPreview") return;

    const isNote = nodeData.name === "UC_MermaidNote";

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      const textWidget = isNote ? (this.widgets?.find(w => w.name === "text") ?? null) : null;
      const initialText = textWidget ? (textWidget.value ?? "") : "";

      this.__mermaidEditor = new MermaidDOMWidget(
        this,
        isNote ? "mermaid_note" : "mermaid_preview",
        isNote,
        textWidget,
        initialText,
      );
      this.setSize([
        Math.max(this.size?.[0] || 0, 420),
        Math.max(this.size?.[1] || 0, 320),
      ]);
      return result;
    };

    if (isNote) {
      const onConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function (info) {
        const result = onConfigure?.apply(this, arguments);
        const savedText = this.widgets?.find(w => w.name === "text")?.value;
        if (this.__mermaidEditor && savedText !== undefined) {
          this.__mermaidEditor.setText(String(savedText));
        }
        return result;
      };
    } else {
      const onExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        const result = onExecuted?.apply(this, arguments);
        const mermaidText = message?.mermaid_text;
        const val = Array.isArray(mermaidText) ? mermaidText[0] : mermaidText;
        if (this.__mermaidEditor && val !== undefined) {
          this.__mermaidEditor.setText(String(val));
        }
        return result;
      };
    }
  },
});

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { buildOutputClosure } from "./staged_queue.js";
import {
  STAGED_INPUT_STYLE,
  bindHoldRepeat,
  createStagedAction,
  createStagedControlRow,
  createStagedNumericControl,
} from "./staged_editor_controls.js";
import {
  editorWidgetHeight,
  flexContentWidth,
  growNodeSize,
  inlinePanelLayout,
  naturalEditorWidth,
  previewHeight,
  wrapConnectionRefresh,
} from "./staged_editor_layout.js";
import {
  CUTOUT_COLOR,
  PICKER_PALETTE,
  allocateEntryId,
  findImageEraserEntry,
  hitTestObjects,
  objectDisplayColor,
  parsePickerState,
  partitionPaintStrokes,
  resolveBrushTarget,
  serializePickerState,
} from "./segment_picker_model.js";

import {
  DEFAULT_BRUSH_SETTINGS,
  PaintLayerCanvas,
  interpolatedPoints,
  normalizeBrushSettings,
} from "./paint_brush.js";

const NODE_TYPES = new Set(["UC_SAM3SegmentPicker"]);
const ACTIVE_INSTANCES = new WeakMap();
let activePickerQueueNodeId = null;
let pickerQueueHookInstalled = false;

function ensurePickerQueueHook() {
  if (pickerQueueHookInstalled || typeof api?.queuePrompt !== "function") return;
  pickerQueueHookInstalled = true;
  const originalApiQueuePrompt = api.queuePrompt;
  api.queuePrompt = async function(index, prompt, ...args) {
    const filteredPrompt = activePickerQueueNodeId && prompt?.output
      ? { ...prompt, output: buildOutputClosure(prompt.output, activePickerQueueNodeId) }
      : prompt;
    return originalApiQueuePrompt.call(this, index, filteredPrompt, ...args);
  };
}
const BRUSH_SETTINGS_KEY = "uc_sam3_picker_brush_settings";
const DEFAULT_BRUSH_RADIUS = 0.025;
const MAX_UNDO_STEPS = 20;

const normalizePickerBrushSettings = (raw = {}) => {
  const base = normalizeBrushSettings({
    shape: raw?.shape,
    opacity: raw?.opacity,
    hardness: raw?.hardness,
  });
  const radiusNum = Number(raw?.radius);
  const radius = Number.isFinite(radiusNum)
    ? Math.min(0.08, Math.max(0.005, radiusNum))
    : DEFAULT_BRUSH_RADIUS;
  return {
    shape: base.shape,
    radius,
    opacity: base.opacity,
    hardness: base.hardness,
  };
};

const loadBrushSettings = () => {
  try {
    const raw = JSON.parse(localStorage.getItem(BRUSH_SETTINGS_KEY) || "{}");
    return normalizePickerBrushSettings(raw);
  } catch {
    return normalizePickerBrushSettings();
  }
};

const saveBrushSettings = (settings) => {
  try {
    localStorage.setItem(BRUSH_SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    /* ignore storage errors */
  }
};

const element = (tag, style = {}, attrs = {}) => {
  const node = document.createElement(tag);
  Object.assign(node.style, style);
  Object.assign(node, attrs);
  return node;
};

const rgbaString = (rgb, alpha = 1) => `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`;

async function loadMaskBuffers(maskUrl, color) {
  const response = await fetch(api.apiURL(maskUrl), { cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const blob = await response.blob();
  const bitmap = await createImageBitmap(blob);
  const w = bitmap.width;
  const h = bitmap.height;

  const rawCanvas = document.createElement("canvas");
  rawCanvas.width = w;
  rawCanvas.height = h;
  const rawCtx = rawCanvas.getContext("2d");
  rawCtx.drawImage(bitmap, 0, 0);
  bitmap.close?.();

  const srcData = rawCtx.getImageData(0, 0, w, h).data;
  const hit = new Uint8Array(w * h);
  const fillData = rawCtx.createImageData(w, h);
  const edgeData = rawCtx.createImageData(w, h);
  const [cr, cg, cb] = color;

  for (let i = 0; i < w * h; i += 1) {
    if (srcData[i * 4 + 3] > 127) {
      hit[i] = 1;
      const p = i * 4;
      fillData.data[p] = cr;
      fillData.data[p + 1] = cg;
      fillData.data[p + 2] = cb;
      fillData.data[p + 3] = 255;
    }
  }

  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = y * w + x;
      if (!hit[idx]) continue;
      const isEdge =
        x === 0 || y === 0 || x === w - 1 || y === h - 1 || !hit[idx - 1] || !hit[idx + 1] || !hit[idx - w] || !hit[idx + w];
      if (!isEdge) continue;
      const p = idx * 4;
      edgeData.data[p] = cr;
      edgeData.data[p + 1] = cg;
      edgeData.data[p + 2] = cb;
      edgeData.data[p + 3] = 255;
    }
  }

  const fillCanvas = document.createElement("canvas");
  fillCanvas.width = w;
  fillCanvas.height = h;
  fillCanvas.getContext("2d").putImageData(fillData, 0, 0);

  const edgeCanvas = document.createElement("canvas");
  edgeCanvas.width = w;
  edgeCanvas.height = h;
  edgeCanvas.getContext("2d").putImageData(edgeData, 0, 0);

  return { w, h, hit, canvas: fillCanvas, edge: edgeCanvas };
}

export class SegmentPickerController {
  constructor(node) {
    this.node = node;
    this.stateWidget = node.widgets?.find((widget) => widget.name === "picker_state");
    this.state = parsePickerState(this.stateWidget?.value || "{}");
    this.panelData = null;
    this.frameImage = null;
    this.frameImageSrc = null;
    this.previewImage = null;
    this.previewSource = null;
    this.loadedMasks = new Map();
    this.mode = "select";
    this.hoveredId = null;
    this.draftPoints = [];
    this.draftStrokes = [];
    this.brushSettings = loadBrushSettings();
    this.brushPreview = new PaintLayerCanvas();
    this.history = { undo: [], redo: [] };
    this.painting = false;
    this.pointerCursor = null;
    this.shiftHeld = false;
    this.busyMessage = "";
    this.errorMessage = "";

    this.drawFrame = 0;
    this.layoutFrame = 0;
    this.layoutMinWidth = 0;
    this.layoutPanelWidth = 0;
    this.layoutMinHeight = 360;
    this.manualNodeSize = [...(node.size || [0, 0])];
    this.lastAppliedSize = null;
    this.applyingLayoutSize = false;
    this.baseComputeSize = null;
    this.layoutSignature = "";
    this.disposed = false;
    this.mutationEpoch = 0;

    this.createDom();
    this.installWidget();
    this.wrapNodeLifecycle();
    this.refreshConnectedPreview(true);
    this.syncControls();
    this.requestDraw();
  }

  createDom() {
    this.root = element("div", {
      boxSizing: "border-box",
      display: "flex",
      flexDirection: "column",
      gap: "6px",
      width: "100%",
      height: "100%",
      maxHeight: "100%",
      minHeight: "0",
      overflow: "hidden",
      padding: "4px",
      color: "var(--input-text, #ddd)",
      font: "12px sans-serif",
    });

    this.stageRow = element("div", {
      display: "flex",
      flexDirection: "row",
      gap: "6px",
      flex: "1 1 auto",
      minHeight: "0",
      minWidth: "0",
      overflow: "hidden",
    });

    this.stage = element("div", {
      position: "relative",
      minHeight: "0",
      minWidth: "0",
      flex: "1 1 auto",
      width: "auto",
      aspectRatio: "16 / 9",
      overflow: "hidden",
      border: "1px solid rgba(255,255,255,.18)",
      borderRadius: "5px",
      background: "#17191d",
    });

    this.canvas = element("canvas", {
      position: "absolute",
      inset: "0",
      display: "block",
      width: "100%",
      height: "100%",
      outline: "none",
      touchAction: "none",
      cursor: "pointer",
    });
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("aria-label", "SAM3 segment picker canvas");

    this.status = element("div", {
      position: "absolute",
      left: "8px",
      bottom: "7px",
      padding: "3px 6px",
      borderRadius: "4px",
      color: "#fff",
      background: "rgba(0,0,0,.65)",
      pointerEvents: "none",
      fontSize: "11px",
      maxWidth: "calc(100% - 16px)",
      whiteSpace: "nowrap",
      overflow: "hidden",
      textOverflow: "ellipsis",
    });
    this.stage.append(this.canvas, this.status);

    this.sidePanel = element("div", {
      display: "flex",
      flexDirection: "column",
      gap: "3px",
      width: "220px",
      flex: "0 0 220px",
      padding: "2px",
      boxSizing: "border-box",
      minHeight: "0",
      alignItems: "stretch",
      alignSelf: "flex-start",
    });

    this.toolbar = element("div", {
      display: "grid",
      gridTemplateColumns: "1fr 1fr",
      gap: "4px",
      padding: "4px",
      boxSizing: "border-box",
      width: "100%",
      flex: "0 0 auto",
      border: "1px solid rgba(255,255,255,.16)",
      borderRadius: "4px",
      background: "rgba(0,0,0,.18)",
    });

    this.segmentButton = createStagedAction("Segment", "Run this node to detect concepts and refresh canvas masks.", () => this.queueNodeRun());
    this.modeButtons = new Map();
    const modeDefs = [
      ["select", "Select", "Click objects to toggle selection."],
      ["points", "+ Points", "Left-click keep points, right-click exclude points."],
      ["cutout_points", "- Points", "Define a cutout mask subtracted from selected objects."],
      ["brush", "Brush", "Paint to expand the selected mask or add a freehand mask. Hold Shift to erase."],
      ["eraser", "Cutout", "Paint a cutout hole subtracted from selected masks. Hold Shift to paint back."],
    ];
    for (const [key, label, title] of modeDefs) {
      this.modeButtons.set(key, createStagedAction(label, title, () => this.setMode(key)));
    }
    this.clearButton = createStagedAction("Clear", "Clear active object selection.", () => {
      this.pushUndoSnapshot();
      this.state.selected = [];
      this.saveState();
      this.syncControls();
      this.requestDraw();
    });
    this.clearButton.style.gridColumn = "1 / -1";

    this.toolbar.append(
      this.segmentButton,
      this.modeButtons.get("points"),
      this.modeButtons.get("select"),
      this.modeButtons.get("cutout_points"),
      this.modeButtons.get("brush"),
      this.modeButtons.get("eraser"),
      this.clearButton,
    );

    this.promptBar = element("div", {
      display: "flex",
      flex: "0 0 auto",
      flexDirection: "row",
      flexWrap: "nowrap",
      alignItems: "center",
      gap: "5px",
      padding: "4px 6px",
      border: "1px solid rgba(255,255,255,.16)",
      borderRadius: "4px",
      background: "rgba(0,0,0,.18)",
    });

    this.textInput = element(
      "input",
      {
        ...STAGED_INPUT_STYLE,
        flex: "1 1 160px",
        minWidth: "120px",
        padding: "0 8px",
      },
      {
        type: "text",
        placeholder: "Find text prompt (e.g. hat, backpack)",
      },
    );
    this.textInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        this.submitTextPrompt();
      }
    });

    this.findButton = createStagedAction("Find", "Segment a new text prompt on the current frame.", () => this.submitTextPrompt());
    this.applyPointsButton = createStagedAction("Apply Points", "Segment current points now.", () => this.submitPoints());
    this.undoPointButton = createStagedAction("Undo Pt", "Remove the last unapplied prompt point.", () => {
      this.draftPoints.pop();
      this.syncControls();
      this.requestDraw();
    });

    this.promptBar.append(this.textInput, this.findButton, this.applyPointsButton, this.undoPointButton);

    this.brushToolbar = element("div", {
      display: "flex",
      boxSizing: "border-box",
      width: "100%",
      flex: "0 0 auto",
      flexDirection: "column",
      gap: "3px",
      padding: "4px",
      border: "1px solid rgba(255,255,255,.16)",
      borderRadius: "4px",
      background: "rgba(0,0,0,.18)",
    });

    this.stopRepeat = [];
    const wireNumericControl = (control, key, min, max, step, decimals) => {
      control.caption.style.flex = "1 1 auto";
      control.root.style.width = "100%";
      const applyValue = (nextVal) => {
        const normalized = normalizePickerBrushSettings({ ...this.brushSettings, [key]: nextVal });
        const clamped = Number(Math.min(max, Math.max(min, normalized[key])).toFixed(decimals));
        this.brushSettings[key] = clamped;
        control.input.value = String(clamped);
        saveBrushSettings(this.brushSettings);
        this.requestDraw();
      };
      this.stopRepeat.push(
        bindHoldRepeat(control.decrement, () => applyValue(this.brushSettings[key] - step)),
        bindHoldRepeat(control.increment, () => applyValue(this.brushSettings[key] + step)),
      );
      control.input.addEventListener("change", () => applyValue(control.input.value));
      control.input.addEventListener("keydown", (event) => {
        event.stopPropagation();
        if (event.key === "Enter") {
          event.preventDefault();
          applyValue(control.input.value);
          control.input.blur();
        } else if (event.key === "Escape") {
          event.preventDefault();
          control.input.value = String(this.brushSettings[key]);
          control.input.blur();
        }
      });
      return control;
    };

    this.historyRow = element("div", {
      display: "flex",
      flex: "0 0 auto",
      gap: "3px",
      padding: "2px 3px",
    });
    this.undoButton = createStagedAction("Undo", "Undo last selection, brush, or cutout change (Ctrl/Cmd+Z).", () => this.undoState());
    this.redoButton = createStagedAction("Redo", "Redo last undone change (Ctrl/Cmd+Shift+Z or Ctrl+Y).", () => this.redoState());
    this.undoButton.style.flex = "1 1 0";
    this.redoButton.style.flex = "1 1 0";
    this.historyRow.append(this.undoButton, this.redoButton);

    this.brushCaption = element(
      "div",
      { opacity: ".78", padding: "4px 3px", overflowWrap: "anywhere" },
      { textContent: "Brush" },
    );

    const { root: shapeRow, caption: shapeCaption } = createStagedControlRow("Shape", "Brush shape");
    shapeCaption.style.flex = "1 1 auto";
    shapeRow.style.width = "100%";
    this.brushShapeSelect = document.createElement("select");
    for (const value of ["circle", "square"]) {
      const option = document.createElement("option");
      option.value = option.textContent = value;
      this.brushShapeSelect.append(option);
    }
    Object.assign(this.brushShapeSelect.style, STAGED_INPUT_STYLE, { minWidth: "0", maxWidth: "136px", padding: "1px 3px" });
    this.brushShapeSelect.setAttribute("aria-label", "Brush shape");
    this.brushShapeSelect.value = this.brushSettings.shape;
    this.brushShapeSelect.addEventListener("change", () => {
      this.brushSettings.shape = this.brushShapeSelect.value === "square" ? "square" : "circle";
      saveBrushSettings(this.brushSettings);
      this.requestDraw();
    });
    shapeRow.append(this.brushShapeSelect);

    this.brushRadiusControl = wireNumericControl(
      createStagedNumericControl("Radius", "Brush radius relative to image width", "Brush radius", 0.002),
      "radius",
      0.005,
      0.08,
      0.002,
      3,
    );
    this.brushOpacityControl = wireNumericControl(
      createStagedNumericControl("Opacity", "Brush stroke opacity", "Brush opacity", 0.05),
      "opacity",
      0,
      1,
      0.05,
      2,
    );
    this.brushHardnessControl = wireNumericControl(
      createStagedNumericControl("Hardness", "Brush edge hardness", "Brush hardness", 0.05),
      "hardness",
      0,
      1,
      0.05,
      2,
    );

    const brushShiftHint = element(
      "div",
      { opacity: ".65", fontSize: "11px", padding: "2px 3px", overflowWrap: "anywhere" },
      { textContent: "Hold Shift to invert Brush / Cutout." },
    );

    this.brushToolbar.append(
      this.brushCaption,
      shapeRow,
      this.brushRadiusControl.root,
      this.brushOpacityControl.root,
      this.brushHardnessControl.root,
      brushShiftHint,
    );

    this.objectListGroup = element("div", {
      display: "flex",
      flex: "0 0 auto",
      overflow: "hidden",
      flexDirection: "column",
      gap: "3px",
    });
    this.caption = element(
      "span",
      { opacity: ".78", fontSize: "11px" },
      { textContent: "Segments (click chip or mask to toggle • outputs follow selection on next run)" },
    );
    this.objectList = element("div", {
      display: "flex",
      flex: "0 1 auto",
      flexDirection: "row",
      flexWrap: "wrap",
      gap: "4px",
      overflowY: "auto",
      overflowX: "hidden",
      maxHeight: "96px",
      minHeight: "28px",
      padding: "4px",
      border: "1px solid rgba(255,255,255,.16)",
      borderRadius: "4px",
      background: "rgba(0,0,0,.18)",
    });
    this.objectListGroup.append(this.caption, this.objectList);

    const panelDivider = element("div", {
      flex: "0 0 1px",
      background: "rgba(255,255,255,.14)",
      margin: "2px 0",
    });

    this.sidePanel.append(this.toolbar, this.historyRow, panelDivider, this.brushToolbar);
    this.stageRow.append(this.stage, this.sidePanel);
    this.root.append(this.stageRow, this.promptBar, this.objectListGroup);

    this.onWindowBlur = () => {
      if (this.shiftHeld) {
        this.shiftHeld = false;
        if (this.isBrushMode() && this.pointerCursor) this.requestDraw();
      }
    };
    this.onWindowShiftKey = (event) => {
      if (event.key !== "Shift") return;
      const next = typeof event.shiftKey === "boolean" ? event.shiftKey : event.type === "keydown";
      if (this.shiftHeld !== next) {
        this.shiftHeld = next;
        if (this.isBrushMode() && this.pointerCursor) this.requestDraw();
      }
    };
    window.addEventListener("blur", this.onWindowBlur);
    window.addEventListener("keydown", this.onWindowShiftKey);
    window.addEventListener("keyup", this.onWindowShiftKey);
    this.root.addEventListener("keydown", (event) => this.onKeyDown(event));
    this.root.addEventListener("keyup", (event) => this.onKeyUp(event));
    for (const eventName of ["pointerdown", "pointermove", "pointerup", "click", "dblclick"]) {
      this.root.addEventListener(eventName, (event) => event.stopPropagation());
    }
    this.canvas.addEventListener("contextmenu", (event) => event.preventDefault());
    this.canvas.addEventListener("pointerdown", (event) => this.onPointerDown(event));
    this.canvas.addEventListener("pointermove", (event) => this.onPointerMove(event));
    this.canvas.addEventListener("pointerup", () => this.onPointerEnd());
    this.canvas.addEventListener("pointercancel", () => this.onPointerEnd());
    this.canvas.addEventListener("pointerleave", () => {
      this.pointerCursor = null;
      if (!this.painting) this.shiftHeld = false;
      if (this.hoveredId !== null) this.hoveredId = null;
      this.requestDraw();
    });

    this.resizeObserver = new ResizeObserver(() => {
      this.requestDraw();
      this.scheduleLayout();
    });
    this.resizeObserver.observe(this.stage);
    this.resizeObserver.observe(this.sidePanel);
    this.resizeObserver.observe(this.toolbar);
    this.resizeObserver.observe(this.promptBar);
    this.resizeObserver.observe(this.brushToolbar);
    this.resizeObserver.observe(this.objectListGroup);
  }

  installWidget() {
    if (this.stateWidget) {
      this.stateWidget.computeSize = () => [0, -4];
      this.stateWidget.draw = () => {};
      if (this.stateWidget.element) {
        this.stateWidget.element.style.display = "none";
      }
    }
    this.editorWidget = this.node.addDOMWidget("segment_picker", "uc_segment_picker", this.root, {
      serialize: false,
      hideOnZoom: false,
      getMinHeight: () => this.layoutMinHeight,
    });
    if (this.editorWidget) {
      this.editorWidget.serialize = false;
    }
    this.scheduleLayout();
  }

  wrapNodeLifecycle() {
    const originalComputeSize = this.node.computeSize;
    this.baseComputeSize = (out) => originalComputeSize?.call(this.node, out) || [...(this.node.size || [0, 0])];
    this.node.computeSize = (out) => {
      const size = this.baseComputeSize(out);
      if (this.layoutMinWidth > 0) size[0] = Math.max(size[0], this.layoutMinWidth);
      return size;
    };

    const originalResize = this.node.onResize;
    this.node.onResize = (size) => {
      const resized = size || this.node.size;
      const minimum = this.node.computeSize?.() || [0, 0];
      if (resized) {
        resized[0] = Math.max(resized[0], minimum[0]);
        resized[1] = Math.max(resized[1], minimum[1]);
        const matchesApplied =
          this.lastAppliedSize &&
          Math.abs(resized[0] - this.lastAppliedSize[0]) <= 2 &&
          Math.abs(resized[1] - this.lastAppliedSize[1]) <= 2;
        if (!this.applyingLayoutSize && !matchesApplied) {
          this.manualNodeSize = [resized[0], resized[1]];
        }
      }
      const result = originalResize?.call(this.node, resized);
      this.scheduleLayout();
      return result;
    };

    const originalExecuted = this.node.onExecuted;
    this.node.onExecuted = (output) => {
      const result = originalExecuted?.call(this.node, output);
      this.setOutput(output?.uc_segment_picker?.[0]);
      return result;
    };

    const originalConfigure = this.node.onConfigure;
    this.node.onConfigure = (...args) => {
      const result = originalConfigure?.apply(this.node, args);
      if (this.reloadTimer) clearTimeout(this.reloadTimer);
      this.reloadTimer = setTimeout(() => {
        this.reloadTimer = 0;
        if (!this.disposed) this.reloadFromWidget();
      }, 0);
      return result;
    };

    wrapConnectionRefresh(this.node, (force) => {
      this.refreshConnectedPreview(force);
      this.scheduleLayout();
    });

    this.onExecutionDone = () => {
      if (this.busyMessage === "Segmenting...") {
        this.busyMessage = "";
        this.syncControls();
      }
    };
    api.addEventListener("execution_success", this.onExecutionDone);
    api.addEventListener("execution_error", this.onExecutionDone);

    const originalRemoved = this.node.onRemoved;
    this.node.onRemoved = (...args) => {
      this.dispose();
      return originalRemoved?.apply(this.node, args);
    };
  }

  dispose() {
    this.disposed = true;
    this.mutationEpoch += 1;
    for (const stop of this.stopRepeat || []) stop();
    this.stopRepeat = [];
    if (this.drawFrame) cancelAnimationFrame(this.drawFrame);
    if (this.layoutFrame) cancelAnimationFrame(this.layoutFrame);
    if (this.reloadTimer) {
      clearTimeout(this.reloadTimer);
      this.reloadTimer = 0;
    }
    if (activePickerQueueNodeId === String(this.node.id)) {
      activePickerQueueNodeId = null;
    }
    this.loadedMasks.clear();
    this.brushPreview.resize(1, 1);
    this.resizeObserver?.disconnect();
    window.removeEventListener("blur", this.onWindowBlur);
    window.removeEventListener("keydown", this.onWindowShiftKey);
    window.removeEventListener("keyup", this.onWindowShiftKey);
    api.removeEventListener("execution_success", this.onExecutionDone);
    api.removeEventListener("execution_error", this.onExecutionDone);
  }

  stylePixels(target, names) {
    const computed = getComputedStyle(target);
    return names.reduce((total, name) => total + (Number.parseFloat(computed[name]) || 0), 0);
  }

  measuredFlexWidth(target, fixedOverrides = null) {
    if (!target) return 0;
    const computed = getComputedStyle(target);
    const gap = Number.parseFloat(computed.columnGap || computed.gap) || 0;
    const chrome = this.stylePixels(target, ["paddingLeft", "paddingRight", "borderLeftWidth", "borderRightWidth"]);
    return flexContentWidth(
      [...target.children]
        .filter((child) => child.style.display !== "none")
        .map((child) => fixedOverrides?.get(child) ?? Math.max(child.offsetWidth || 0, child.scrollWidth || 0)),
      gap,
      chrome,
    );
  }

  dimensions() {
    if (this.panelData?.width && this.panelData?.height) {
      return { width: this.panelData.width, height: this.panelData.height };
    }
    const imgW = this.previewImage?.naturalWidth || this.previewImage?.width || 0;
    const imgH = this.previewImage?.naturalHeight || this.previewImage?.height || 0;
    return { width: Math.max(64, imgW || 1024), height: Math.max(64, imgH || 576) };
  }

  scheduleLayout() {
    if (this.layoutFrame || this.disposed) return;
    this.layoutFrame = requestAnimationFrame(() => {
      this.layoutFrame = 0;
      this.updateLayout();
      this.draw();
    });
  }

  updateLayout() {
    if (this.disposed || !this.root.isConnected) return;
    const rootHorizontalChrome = this.stylePixels(this.root, ["paddingLeft", "paddingRight", "borderLeftWidth", "borderRightWidth"]);
    const widgetMargins = (this.editorWidget?.margin || 0) * 2;
    const computed = this.baseComputeSize?.() || this.node.computeSize?.() || this.node.size || [0, 0];
    const promptOverrides = new Map([[this.textInput, 140]]);
    const toolbarWidth = this.measuredFlexWidth(this.promptBar, promptOverrides);
    const rootStyle = getComputedStyle(this.root);
    const gap = Number.parseFloat(rootStyle.rowGap || rootStyle.gap) || 0;
    const stageStyle = getComputedStyle(this.stageRow);
    const stageGap = Number.parseFloat(stageStyle.columnGap || stageStyle.gap || "6") || 6;

    const requiredWidth = naturalEditorWidth({
      coreWidth: Math.max(computed[0], 540),
      toolbarWidth,
      overlayWidths: [340],
      chromeWidth: rootHorizontalChrome + widgetMargins,
    });
    const panelExtra = 220 + stageGap;
    const manualBaseWidth = Math.max(0, (this.manualNodeSize[0] || 0) - panelExtra);
    const panelLayout = inlinePanelLayout(Math.max(requiredWidth, manualBaseWidth), rootHorizontalChrome + widgetMargins, 220, stageGap);
    this.layoutPanelWidth = panelLayout.extraWidth;
    this.layoutMinWidth = requiredWidth + panelLayout.extraWidth;
    const nodeWidth = panelLayout.nodeWidth;
    const stageWidth = panelLayout.previewWidth;
    const dims = this.dimensions();
    const stageHeight = previewHeight(stageWidth, dims.width, dims.height);
    this.stageRow.style.minHeight = "0";
    this.stage.style.minHeight = "0";
    this.stage.style.height = "auto";
    this.stage.style.aspectRatio = "auto";
    this.sidePanel.style.maxHeight = "100%";
    this.sidePanel.style.overflowY = "auto";

    const rootVerticalChrome = this.stylePixels(this.root, ["paddingTop", "paddingBottom", "borderTopWidth", "borderBottomWidth"]);
    const toolbarHeight = this.promptBar.offsetHeight || 36;
    const minimumHeight = editorWidgetHeight({
      stageHeight,
      toolbarHeight,
      layerGroupHeight: this.objectListGroup.offsetHeight || 52,
      chromeHeight: rootVerticalChrome,
      gaps: 2 * gap,
    });
    this.layoutMinHeight = minimumHeight;

    const requiredNode = this.baseComputeSize?.() || this.node.computeSize?.() || [requiredWidth, minimumHeight];
    const next = growNodeSize(this.manualNodeSize, [nodeWidth, requiredNode[1]]);
    const signature = `${next[0]}:${next[1]}:${minimumHeight}:${stageHeight}`;
    if (signature === this.layoutSignature) return;
    this.layoutSignature = signature;
    if (next[0] !== this.node.size?.[0] || next[1] !== this.node.size?.[1]) {
      this.lastAppliedSize = [...next];
      this.applyingLayoutSize = true;
      try {
        this.node.setSize?.(next);
        this.node.setDirtyCanvas?.(true, true);
      } finally {
        this.applyingLayoutSize = false;
      }
    }
    this.node.graph?.setDirtyCanvas?.(true, true);
  }

  objects() {
    return this.panelData?.objects || [];
  }

  isSelected(id) {
    return this.state.selected.includes(id);
  }

  isPointMode() {
    return this.mode === "points" || this.mode === "cutout_points";
  }

  isBrushMode() {
    return this.mode === "brush" || this.mode === "eraser";
  }

  isCutMode() {
    return this.mode === "cutout_points" || this.mode === "eraser";
  }

  saveState() {
    if (this.stateWidget) {
      this.stateWidget.value = serializePickerState(this.state);
    }
    this.node.graph?.setDirtyCanvas?.(true);
  }

  captureHistorySnapshot() {
    return {
      state: parsePickerState(serializePickerState(this.state)),
      objects: Array.isArray(this.panelData?.objects) ? this.panelData.objects.map((obj) => ({ ...obj })) : null,
    };
  }

  restoreHistorySnapshot(snapshot) {
    if (!snapshot) return;
    this.mutationEpoch += 1;
    this.busyMessage = "";
    this.state = snapshot.state ? parsePickerState(serializePickerState(snapshot.state)) : parsePickerState(serializePickerState(snapshot));
    if (this.panelData && Array.isArray(snapshot.objects)) {
      const nextObjects = snapshot.objects.map((obj) => ({ ...obj }));
      const prevById = new Map((this.panelData.objects || []).map((obj) => [obj.id, obj]));
      const nextById = new Map(nextObjects.map((obj) => [obj.id, obj]));
      for (const [id, cached] of [...this.loadedMasks.entries()]) {
        const prev = prevById.get(id);
        const next = nextById.get(id);
        if (!next || cached?.url !== next.mask_url || prev?.mask_url !== next.mask_url || prev?.entry !== next.entry) {
          this.loadedMasks.delete(id);
        }
      }
      this.panelData = { ...this.panelData, objects: nextObjects };
    }
    this.saveState();
    this.syncControls();
    this.requestDraw();
    void this.ensureMaskAssets();
  }

  pushUndoSnapshot() {
    this.history.undo.push(this.captureHistorySnapshot());
    if (this.history.undo.length > MAX_UNDO_STEPS) this.history.undo.shift();
    this.history.redo = [];
  }

  undoState() {
    if (!this.history.undo.length) return;
    this.history.redo.push(this.captureHistorySnapshot());
    if (this.history.redo.length > MAX_UNDO_STEPS) this.history.redo.shift();
    this.restoreHistorySnapshot(this.history.undo.pop());
  }

  redoState() {
    if (!this.history.redo.length) return;
    this.history.undo.push(this.captureHistorySnapshot());
    if (this.history.undo.length > MAX_UNDO_STEPS) this.history.undo.shift();
    this.restoreHistorySnapshot(this.history.redo.pop());
  }

  onKeyDown(event) {
    const target = event.target;
    if (target?.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target?.tagName)) return;
    if (event.key === "Shift") {
      if (!this.shiftHeld) {
        this.shiftHeld = true;
        if (this.isBrushMode() && this.pointerCursor) this.requestDraw();
      }
      return;
    }
    if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
    const key = event.key.toLowerCase();
    if (key === "z" && !event.shiftKey) {
      event.preventDefault();
      event.stopPropagation();
      this.undoState();
    } else if ((key === "z" && event.shiftKey) || (key === "y" && !event.shiftKey)) {
      event.preventDefault();
      event.stopPropagation();
      this.redoState();
    }
  }

  onKeyUp(event) {
    if (event.key === "Shift" && this.shiftHeld) {
      this.shiftHeld = false;
      if (this.isBrushMode() && this.pointerCursor) this.requestDraw();
    }
  }

  setMode(nextMode) {
    if (nextMode !== this.mode) {
      this.draftPoints = [];
      this.draftStrokes = [];
      this.painting = false;
    }
    this.mode = nextMode;
    this.hoveredId = null;
    this.syncControls();
    this.requestDraw();
  }

  inputOrigin(name) {
    const slot = (this.node.inputs || []).findIndex(
      (input) => input.name === name || input.name.endsWith(`.${name}`) || input.label === name,
    );
    const linkId = slot >= 0 ? this.node.inputs?.[slot]?.link : null;
    const link = linkId != null ? this.node.graph?.links?.[linkId] : null;
    return link ? { link, node: this.node.graph?._nodes_by_id?.[link.origin_id] } : null;
  }

  refreshConnectedPreview(force = false) {
    const origin = this.inputOrigin("image");
    const candidate = origin?.node && ![2, 4].includes(origin.node.mode) ? origin.node.imgs?.[0] : null;
    const src = candidate?.complete && (candidate.naturalWidth || candidate.width) ? candidate.currentSrc || candidate.src : null;
    if (!force && src === this.previewSource) return;
    this.previewSource = src;
    this.previewImage = candidate || null;
    this.requestDraw();
    this.scheduleLayout();
  }

  fitRect(canvasW, canvasH) {
    const dims = this.dimensions();
    const scale = Math.min(canvasW / dims.width, canvasH / dims.height);
    const w = Math.max(1, Math.floor(dims.width * scale));
    const h = Math.max(1, Math.floor(dims.height * scale));
    return {
      x: Math.floor((canvasW - w) * 0.5),
      y: Math.floor((canvasH - h) * 0.5),
      w,
      h,
    };
  }

  normalizedPointer(event) {
    const rect = this.canvas.getBoundingClientRect();
    const fit = this.fitRect(rect.width || 1, rect.height || 1);
    return {
      x: Math.min(1, Math.max(0, (event.clientX - rect.left - fit.x) / fit.w)),
      y: Math.min(1, Math.max(0, (event.clientY - rect.top - fit.y) / fit.h)),
    };
  }

  requestDraw() {
    if (this.drawFrame || this.disposed) return;
    this.drawFrame = requestAnimationFrame(() => {
      this.drawFrame = 0;
      this.draw();
    });
  }

  draw() {
    const canvas = this.canvas;
    const width = this.stage.clientWidth;
    const height = this.stage.clientHeight;
    if (width <= 0 || height <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const fit = this.fitRect(width, height);
    ctx.fillStyle = "#111317";
    ctx.fillRect(fit.x, fit.y, fit.w, fit.h);

    const activeImg = this.frameImage || this.previewImage;
    if (activeImg && (activeImg.complete === undefined || activeImg.complete)) {
      ctx.drawImage(activeImg, fit.x, fit.y, fit.w, fit.h);
    } else {
      ctx.strokeStyle = "rgba(255,255,255,0.08)";
      ctx.strokeRect(fit.x + 0.5, fit.y + 0.5, fit.w - 1, fit.h - 1);
    }

    if (this.panelData) {
      const drawOrder = [...this.objects()].sort((a, b) => (b.area ?? 0) - (a.area ?? 0));
      for (const obj of drawOrder) {
        const mask = this.loadedMasks.get(obj.id);
        if (!mask) continue;
        const sel = this.isSelected(obj.id);
        const hov = this.hoveredId === obj.id;
        if (sel || hov) {
          ctx.globalAlpha = sel ? (hov ? 0.6 : 0.45) : 0.3;
          ctx.drawImage(mask.canvas, fit.x, fit.y, fit.w, fit.h);
        }
        if (this.mode !== "select" && !sel && !hov) continue;
        ctx.globalAlpha = sel || hov ? 1 : 0.72;
        ctx.drawImage(mask.edge, fit.x, fit.y, fit.w, fit.h);
      }
      ctx.globalAlpha = 1;
    }

    for (const pt of this.draftPoints) {
      const px = fit.x + pt.x * fit.w;
      const py = fit.y + pt.y * fit.h;
      const r = Math.max(4, fit.w / 140);
      ctx.beginPath();
      ctx.arc(px, py, r, 0, 2 * Math.PI);
      ctx.fillStyle = pt.label ? "#22c55e" : "#ef4444";
      ctx.fill();
      ctx.lineWidth = Math.max(1.5, r / 3);
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    }

    if (this.isBrushMode()) {
      if (this.draftStrokes.length) {
        if (this.brushPreview.strokeCanvas.width !== this.canvas.width || this.brushPreview.strokeCanvas.height !== this.canvas.height) {
          this.brushPreview.resize(this.canvas.width, this.canvas.height);
        }
        const strokeCtx = this.brushPreview.strokeContext;
        for (const stroke of this.draftStrokes) {
          if (!stroke.pts?.length) continue;
          const erasing = this.isCutMode() !== Boolean(stroke.erase);
          const rPx = Math.max(1, stroke.r * fit.w);
          const texRadius = Math.min(250, Math.max(1, Math.round(rPx)));
          const texture = this.brushPreview.texture({
            shape: stroke.shape ?? DEFAULT_BRUSH_SETTINGS.shape,
            color: erasing ? "#141414" : "#ff00ff",
            size: texRadius,
            opacity: 1,
            hardness: stroke.hardness ?? DEFAULT_BRUSH_SETTINGS.hardness,
          });
          const drawSide = texture.width * (rPx / texRadius);
          const spacing = Math.max(1, rPx * 0.2);
          const toCanvasPt = ([nx, ny]) => ({ x: fit.x + nx * fit.w, y: fit.y + ny * fit.h });
          const stampAt = (pt) => strokeCtx.drawImage(texture, pt.x - drawSide / 2, pt.y - drawSide / 2, drawSide, drawSide);

          strokeCtx.setTransform(1, 0, 0, 1, 0, 0);
          strokeCtx.clearRect(0, 0, this.canvas.width, this.canvas.height);
          strokeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
          let prev = toCanvasPt(stroke.pts[0]);
          stampAt(prev);
          for (let i = 1; i < stroke.pts.length; i++) {
            const next = toCanvasPt(stroke.pts[i]);
            for (const pt of interpolatedPoints(prev, next, spacing)) {
              stampAt(pt);
            }
            prev = next;
          }
          ctx.save();
          ctx.beginPath();
          ctx.rect(fit.x, fit.y, fit.w, fit.h);
          ctx.clip();
          ctx.globalAlpha = (stroke.opacity ?? DEFAULT_BRUSH_SETTINGS.opacity) * (erasing ? 0.65 : 0.55);
          ctx.drawImage(this.brushPreview.strokeCanvas, 0, 0, width, height);
          ctx.restore();
        }
      }
      if (this.pointerCursor) {
        const effectiveErase = this.isCutMode() !== Boolean(this.shiftHeld);
        const rPx = Math.max(1, this.brushSettings.radius * fit.w);
        const cx = fit.x + this.pointerCursor.x * fit.w;
        const cy = fit.y + this.pointerCursor.y * fit.h;
        ctx.lineWidth = Math.max(1, fit.w / 500);
        ctx.strokeStyle = effectiveErase ? "#f43f5e" : "#ffffff";
        if (this.brushSettings.shape === "square") {
          ctx.strokeRect(cx - rPx, cy - rPx, rPx * 2, rPx * 2);
        } else {
          ctx.beginPath();
          ctx.arc(cx, cy, rPx, 0, 2 * Math.PI);
          ctx.stroke();
        }
      }
    }
  }

  syncControls() {
    for (const [key, btn] of this.modeButtons.entries()) {
      const active = key === this.mode;
      btn.setAttribute("aria-pressed", String(active));
      const cutAccent = key === "cutout_points" || key === "eraser";
      btn.style.background = active ? (cutAccent ? "rgba(255,165,64,.30)" : "rgba(64,180,255,.30)") : "rgba(0,0,0,.25)";
    }

    const hasData = Boolean(this.panelData);
    this.findButton.disabled = !hasData || Boolean(this.busyMessage);
    const showPoints = this.isPointMode();
    this.applyPointsButton.style.display = showPoints ? "" : "none";
    this.applyPointsButton.disabled = !hasData || !this.draftPoints.some((pt) => pt.label) || Boolean(this.busyMessage);
    this.undoPointButton.style.display = showPoints ? "" : "none";
    this.undoPointButton.disabled = !this.draftPoints.length;

    const showBrush = this.isBrushMode();
    this.brushCaption.textContent = this.mode === "eraser" ? "Cutout Brush" : "Brush";
    this.brushShapeSelect.value = this.brushSettings.shape === "square" ? "square" : "circle";
    this.brushRadiusControl.input.value = String(this.brushSettings.radius);
    this.brushOpacityControl.input.value = String(this.brushSettings.opacity);
    this.brushHardnessControl.input.value = String(this.brushSettings.hardness);
    this.undoButton.disabled = !this.history.undo.length;
    this.undoButton.style.opacity = this.undoButton.disabled ? ".35" : "1";
    this.redoButton.disabled = !this.history.redo.length;
    this.redoButton.style.opacity = this.redoButton.disabled ? ".35" : "1";
    this.clearButton.disabled = !this.state.selected.length;
    this.canvas.style.cursor = showBrush ? "crosshair" : showPoints ? "crosshair" : "pointer";

    if (this.errorMessage) {
      this.status.style.color = "#fca5a5";
      this.status.textContent = this.errorMessage;
    } else if (this.busyMessage) {
      this.status.style.color = "#fff";
      this.status.textContent = this.busyMessage;
    } else if (!hasData) {
      this.status.style.color = "#fff";
      this.status.textContent = this.previewImage
        ? "Preview ready. Click Segment to run SAM3 detection."
        : "Connect model, clip, and image, then click Segment.";
    } else {
      this.status.style.color = "#fff";
      this.status.textContent = `${this.state.selected.length} selected · ${this.objects().length} objects`;
    }

    this.renderObjectChips();
  }

  renderObjectChips() {
    this.objectList.innerHTML = "";
    const objs = this.objects();
    if (!objs.length) {
      const empty = element("span", { opacity: ".65", fontSize: "11px", padding: "2px 4px" }, { textContent: "No segmented objects yet." });
      this.objectList.append(empty);
      return;
    }

    for (const obj of objs) {
      const sel = this.isSelected(obj.id);
      const chip = element("div", {
        display: "inline-flex",
        alignItems: "center",
        gap: "5px",
        padding: "2px 7px",
        borderRadius: "4px",
        border: sel ? "1px solid rgba(244,114,182,.85)" : "1px solid rgba(255,255,255,.18)",
        background: sel ? "rgba(190,24,93,.28)" : "rgba(0,0,0,.25)",
        cursor: "pointer",
        fontSize: "11px",
      });
      chip.addEventListener("click", () => this.toggleSelection(obj.id));

      const swatch = element("span", {
        width: "9px",
        height: "9px",
        borderRadius: "2px",
        display: "inline-block",
        background: rgbaString(objectDisplayColor(objs, obj.id)),
      });
      const label = element("span", {}, { textContent: `${obj.remove ? "- " : ""}${obj.id} ${obj.label}${obj.edits ? " *" : ""}` });
      chip.append(swatch, label);

      if (obj.edits) {
        const resetBtn = element("span", { opacity: ".8", padding: "0 2px", fontWeight: "600" }, { textContent: "↺", title: "Reset brush edits" });
        resetBtn.addEventListener("click", (event) => {
          event.stopPropagation();
          this.resetObjectEdits(obj.id);
        });
        chip.append(resetBtn);
      }

      if (obj.entry) {
        const removeBtn = element("span", { opacity: ".8", padding: "0 2px", fontWeight: "600" }, { textContent: "×", title: "Remove added object" });
        removeBtn.addEventListener("click", (event) => {
          event.stopPropagation();
          this.removeAddedEntry(obj.entry);
        });
        chip.append(removeBtn);
      }

      this.objectList.append(chip);
    }
  }

  toggleSelection(id) {
    this.pushUndoSnapshot();
    this.state.selected = this.isSelected(id) ? this.state.selected.filter((item) => item !== id) : [...this.state.selected, id];
    this.saveState();
    this.syncControls();
    this.requestDraw();
  }

  async ensureMaskAssets() {
    if (this.disposed) return;
    const objs = this.objects();
    await Promise.all(
      objs.map(async (obj, index) => {
        if (this.disposed || this.loadedMasks.get(obj.id)?.url === obj.mask_url) return;
        const color = obj.remove ? CUTOUT_COLOR : PICKER_PALETTE[index % PICKER_PALETTE.length];
        try {
          const buffers = await loadMaskBuffers(obj.mask_url, color);
          if (this.disposed) return;
          this.loadedMasks.set(obj.id, { url: obj.mask_url, ...buffers });
        } catch {
          /* ignore transient asset errors */
        }
      }),
    );
    if (this.disposed) return;
    this.requestDraw();
  }

  async postJson(endpoint, payload) {
    const response = await api.fetchApi(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || response.statusText);
    return body;
  }

  async addEntry(entry, { recordUndo = true } = {}) {
    if (!this.panelData) return false;
    const epoch = this.mutationEpoch;
    this.busyMessage = entry.text ? `Finding "${entry.text}"...` : "Segmenting...";
    this.errorMessage = "";
    this.syncControls();
    let committed = false;
    try {
      const res = await this.postJson("/uc/api/segment_picker/add", { session: this.panelData.session, entry });
      if (this.disposed || epoch !== this.mutationEpoch) return false;
      if (!res.objects?.length) {
        this.errorMessage = entry.text ? `Nothing found for "${entry.text}".` : "Empty mask produced.";
        return false;
      }
      if (recordUndo) this.pushUndoSnapshot();
      this.state.added = [...this.state.added.filter((item) => item.id !== entry.id), entry];
      const numMatch = entry.id.match(/(\d+)$/);
      this.state.next = Math.max(this.state.next, Number(numMatch?.[1] || 0) + 1);
      this.panelData = {
        ...this.panelData,
        objects: [...this.panelData.objects.filter((obj) => obj.entry !== entry.id), ...res.objects],
      };
      for (const obj of res.objects) {
        if (!this.isSelected(obj.id)) this.state.selected.push(obj.id);
      }
      this.saveState();
      await this.ensureMaskAssets();
      committed = true;
    } catch (err) {
      if (!this.disposed && epoch === this.mutationEpoch) {
        this.errorMessage = String(err.message || err);
      }
    } finally {
      if (!this.disposed && epoch === this.mutationEpoch) {
        this.busyMessage = "";
        this.syncControls();
        this.scheduleLayout();
        this.requestDraw();
      }
    }
    return committed;
  }

  async applyTargetEdit(targetId, strokes) {
    if (!this.panelData) return;
    const epoch = this.mutationEpoch;
    const entry = {
      id: allocateEntryId(this.state, "g"),
      image: this.panelData.image_key,
      target: targetId,
      strokes,
    };
    const nextAdded = [...this.state.added, entry];
    const targetEdits = nextAdded.filter(
      (item) => item.target === targetId && (!item.image || item.image === this.panelData.image_key),
    );
    this.busyMessage = "Updating mask...";
    this.errorMessage = "";
    this.syncControls();
    try {
      const res = await this.postJson("/uc/api/segment_picker/edit", {
        session: this.panelData.session,
        target: targetId,
        edits: targetEdits,
      });
      if (this.disposed || epoch !== this.mutationEpoch) return;
      this.pushUndoSnapshot();
      this.state.added = nextAdded;
      this.state.next += 1;
      const updated = res.objects?.[0];
      if (updated) {
        this.panelData = { ...this.panelData, objects: this.panelData.objects.map((obj) => (obj.id === targetId ? updated : obj)) };
      }
      this.saveState();
      await this.ensureMaskAssets();
    } catch (err) {
      if (!this.disposed && epoch === this.mutationEpoch) {
        this.errorMessage = String(err.message || err);
      }
    } finally {
      if (!this.disposed && epoch === this.mutationEpoch) {
        this.busyMessage = "";
        this.syncControls();
        this.requestDraw();
      }
    }
  }

  async resetObjectEdits(targetId) {
    if (!this.panelData) return;
    const epoch = this.mutationEpoch;
    this.pushUndoSnapshot();
    const editIds = new Set(this.state.added.filter((item) => item.target === targetId).map((item) => item.id));
    this.state.added = this.state.added.filter((item) => !editIds.has(item.id));
    this.saveState();
    this.busyMessage = "Restoring mask...";
    this.errorMessage = "";
    this.syncControls();
    try {
      const res = await this.postJson("/uc/api/segment_picker/edit", { session: this.panelData.session, target: targetId, edits: [] });
      if (this.disposed || epoch !== this.mutationEpoch) return;
      const restored = res.objects?.[0];
      if (restored) {
        this.panelData = { ...this.panelData, objects: this.panelData.objects.map((obj) => (obj.id === targetId ? restored : obj)) };
      }
      await this.ensureMaskAssets();
    } catch (err) {
      if (!this.disposed && epoch === this.mutationEpoch) {
        this.errorMessage = String(err.message || err);
      }
    } finally {
      if (!this.disposed && epoch === this.mutationEpoch) {
        this.busyMessage = "";
        this.syncControls();
        this.requestDraw();
      }
    }
  }

  removeAddedEntry(entryId) {
    this.pushUndoSnapshot();
    this.state.added = this.state.added.filter((item) => item.id !== entryId);
    const removedIds = new Set(this.objects().filter((obj) => obj.entry === entryId).map((obj) => obj.id));
    this.state.selected = this.state.selected.filter((id) => !removedIds.has(id));
    if (this.panelData) {
      this.panelData = { ...this.panelData, objects: this.panelData.objects.filter((obj) => obj.entry !== entryId) };
    }
    for (const id of removedIds) this.loadedMasks.delete(id);
    this.saveState();
    this.syncControls();
    this.scheduleLayout();
    this.requestDraw();
  }

  submitTextPrompt() {
    const query = this.textInput.value.trim();
    if (!query || !this.panelData) return;
    this.textInput.value = "";
    this.addEntry({ id: allocateEntryId(this.state, "t"), text: query });
  }

  async submitPoints() {
    if (!this.draftPoints.some((pt) => pt.label)) return;
    const entry = this.isCutMode()
      ? { id: allocateEntryId(this.state, "r"), remove: true, points: this.draftPoints }
      : { id: allocateEntryId(this.state, "p"), points: this.draftPoints };
    await this.addEntry(entry);
    if (!this.errorMessage) this.setMode("select");
  }

  async commitStrokes() {
    if (!this.draftStrokes.length || !this.panelData) return;
    const epoch = this.mutationEpoch;
    const allStrokes = this.draftStrokes;
    this.draftStrokes = [];
    if (this.mode === "eraser") {
      const existingEraser = findImageEraserEntry(this.state, this.panelData.image_key);
      if (existingEraser) {
        const savedMasks = [];
        for (const obj of this.objects()) {
          if (obj.entry === existingEraser.id && this.loadedMasks.has(obj.id)) {
            savedMasks.push([obj.id, this.loadedMasks.get(obj.id)]);
            this.loadedMasks.delete(obj.id);
          }
        }
        const ok = await this.addEntry({
          ...existingEraser,
          strokes: [...(existingEraser.strokes || []), ...allStrokes],
        });
        if (this.disposed || epoch !== this.mutationEpoch) return;
        if (!ok) {
          for (const [id, cached] of savedMasks) this.loadedMasks.set(id, cached);
          this.requestDraw();
        }
        return;
      }
    }
    const targetId = this.mode === "brush" ? resolveBrushTarget(allStrokes[0], this.objects(), this.state.selected, this.loadedMasks) : null;
    if (targetId) {
      await this.applyTargetEdit(targetId, allStrokes);
      return;
    }
    const { keep, cut } = partitionPaintStrokes(allStrokes, this.isCutMode());
    if (keep.length && cut.length) {
      const beforeSplit = this.captureHistorySnapshot();
      const keepOk = await this.addEntry(
        { id: allocateEntryId(this.state, "b"), image: this.panelData.image_key, strokes: keep },
        { recordUndo: false },
      );
      if (this.disposed || epoch !== this.mutationEpoch || !keepOk) return;
      const cutOk = await this.addEntry(
        { id: allocateEntryId(this.state, "e"), remove: true, image: this.panelData.image_key, strokes: cut },
        { recordUndo: false },
      );
      if (this.disposed || epoch !== this.mutationEpoch) return;
      if (!cutOk) {
        this.restoreHistorySnapshot(beforeSplit);
        return;
      }
      this.history.undo.push(beforeSplit);
      if (this.history.undo.length > MAX_UNDO_STEPS) this.history.undo.shift();
      this.history.redo = [];
      this.syncControls();
      return;
    }
    if (keep.length) await this.addEntry({ id: allocateEntryId(this.state, "b"), image: this.panelData.image_key, strokes: keep });
    if (cut.length) await this.addEntry({ id: allocateEntryId(this.state, "e"), remove: true, image: this.panelData.image_key, strokes: cut });
  }

  async queueNodeRun() {
    if (activePickerQueueNodeId) {
      this.errorMessage = "Another segment request is already being queued.";
      this.syncControls();
      return;
    }
    this.errorMessage = "";
    this.busyMessage = "Segmenting...";
    this.syncControls();
    ensurePickerQueueHook();
    activePickerQueueNodeId = String(this.node.id);
    try {
      await app.queuePrompt(0);
    } catch (err) {
      this.busyMessage = "";
      this.errorMessage = String(err.message || err);
      this.syncControls();
    } finally {
      activePickerQueueNodeId = null;
    }
  }

  onPointerDown(event) {
    if (!this.panelData) return;
    this.canvas.focus?.({ preventScroll: true });
    const pt = this.normalizedPointer(event);
    if (this.mode === "select") {
      const hitId = hitTestObjects(this.objects(), pt.x, pt.y, this.loadedMasks);
      if (hitId) this.toggleSelection(hitId);
      return;
    }
    if (this.isPointMode()) {
      this.draftPoints = [...this.draftPoints, { x: pt.x, y: pt.y, label: event.button === 2 ? 0 : 1 }];
      this.syncControls();
      this.requestDraw();
      return;
    }
    if (this.isBrushMode()) {
      this.painting = true;
      this.shiftHeld = event.shiftKey;
      this.canvas.setPointerCapture?.(event.pointerId);
      const isErasing = Boolean(event.shiftKey);
      this.draftStrokes.push({
        r: this.brushSettings.radius,
        shape: this.brushSettings.shape,
        opacity: this.brushSettings.opacity,
        hardness: this.brushSettings.hardness,
        pts: [[pt.x, pt.y]],
        ...(isErasing ? { erase: true } : {}),
      });
      this.requestDraw();
    }
  }

  onPointerMove(event) {
    if (!this.panelData) return;
    const pt = this.normalizedPointer(event);
    this.pointerCursor = pt;
    this.shiftHeld = event.shiftKey;
    if (this.painting && this.draftStrokes.length) {
      this.draftStrokes[this.draftStrokes.length - 1].pts.push([pt.x, pt.y]);
      this.requestDraw();
      return;
    }
    if (this.mode === "select") {
      const nextHover = hitTestObjects(this.objects(), pt.x, pt.y, this.loadedMasks);
      if (nextHover !== this.hoveredId) {
        this.hoveredId = nextHover;
        this.requestDraw();
      }
    } else if (this.isBrushMode()) {
      this.requestDraw();
    }
  }

  onPointerEnd() {
    if (!this.painting) return;
    this.painting = false;
    this.commitStrokes();
  }

  setOutput(payload) {
    this.busyMessage = "";
    if (!payload) {
      this.syncControls();
      return;
    }
    const sessionChanged = this.panelData?.session !== payload.session;
    const imageChanged = this.panelData && this.panelData.image_key !== payload.image_key;
    if (sessionChanged) {
      this.loadedMasks.clear();
    }
    if (imageChanged) {
      this.draftStrokes = [];
    }
    if (sessionChanged || imageChanged) {
      this.history = { undo: [], redo: [] };
    }
    this.panelData = payload;
    const nextUrl = api.apiURL(payload.image_url);
    const nextKey = payload.image_key ? `${nextUrl}${nextUrl.includes("?") ? "&" : "?"}k=${encodeURIComponent(payload.image_key)}` : nextUrl;
    if (nextKey !== this.frameImageSrc || !this.frameImage) {
      this.frameImageSrc = nextKey;
      const img = new Image();
      img.onload = () => {
        if (this.disposed || this.frameImageSrc !== nextKey) return;
        this.frameImage = img;
        this.scheduleLayout();
        this.requestDraw();
      };
      img.onerror = () => {
        if (this.disposed || this.frameImageSrc !== nextKey) return;
        this.frameImage = null;
        this.frameImageSrc = "";
        this.errorMessage = "Failed to load segmented frame.";
        this.syncControls();
        this.requestDraw();
      };
      img.src = nextKey;
    }
    this.ensureMaskAssets().then(() => {
      this.syncControls();
      this.scheduleLayout();
      this.requestDraw();
    });
  }

  reloadFromWidget() {
    this.mutationEpoch += 1;
    this.busyMessage = "";
    this.state = parsePickerState(this.stateWidget?.value || "{}");
    this.syncControls();
    this.requestDraw();
  }
}

app.registerExtension({
  name: "UC.SegmentPicker",
  setup() {
    ensurePickerQueueHook();
  },
  nodeCreated(node) {
    if (!NODE_TYPES.has(node.comfyClass) || ACTIVE_INSTANCES.has(node)) return;
    ACTIVE_INSTANCES.set(node, new SegmentPickerController(node));
  },
});

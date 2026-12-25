import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { buildOutputClosure, updatePromptNodeInputs } from "./staged_queue.js";
import {
  STAGED_INPUT_STYLE,
  bindHoldRepeat,
  createStagedAction,
  createStagedControlRow,
  createStagedNumericControl,
} from "./staged_editor_controls.js";
import {
  VISIBLE_LAYER_ROWS,
  editorWidgetHeight,
  flexContentWidth,
  growNodeSize,
  inlinePanelLayout,
  naturalEditorWidth,
  previewHeight,
  visibleLayerListHeight,
  wrapConnectionRefresh,
} from "./staged_editor_layout.js";
import {
  CUTOUT_COLOR,
  PICKER_PALETTE,
  PREVIEW_MAX_SIDE,
  allocateEntryId,
  applyBrushStrokeToState,
  boundPreviewDimensions,
  collectObjectStrokesForReplay,
  computeAlphaBoundsAndArea,
  findImageEraserEntry,
  getLocalObjectsFromState,
  hitTestObjects,
  normalizePickerStroke,
  objectDisplayColor,
  parsePickerState,
  resolveBrushTarget,
  serializePickerState,
} from "./segment_picker_model.js";

import {
  DEFAULT_BRUSH_SETTINGS,
  PaintLayerCanvas,
  normalizeBrushSettings,
} from "./paint_brush.js";

const NODE_TYPES = new Set(["UC_SAM3SegmentPicker"]);
const ACTIVE_INSTANCES = new WeakMap();
const ACTIVE_CONTROLLERS = new Set();
let latestOutputs = {};
let activePickerQueueNodeId = null;
let pickerQueueHookInstalled = false;
let hookedApiQueuePrompt = null;

function ensurePickerQueueHook() {
  if (typeof api?.queuePrompt !== "function") return;
  if (pickerQueueHookInstalled && api.queuePrompt === hookedApiQueuePrompt) return;
  pickerQueueHookInstalled = true;
  const originalApiQueuePrompt = api.queuePrompt;
  const wrapped = async function(index, prompt, ...args) {
    const relevant = prompt?.output
      ? [...ACTIVE_CONTROLLERS].filter((controller) => !controller.disposed && prompt.output[String(controller.node?.id)])
      : [...ACTIVE_CONTROLLERS].filter((controller) => !controller.disposed);
    await Promise.all(relevant.map((controller) => controller.flushPendingEdits()));
    const updates = relevant
      .filter((controller) => controller.stateWidget && !Array.isArray(prompt?.output?.[String(controller.node?.id)]?.inputs?.picker_state))
      .map((controller) => ({
        nodeId: controller.node.id,
        inputs: { picker_state: controller.stateWidget.value },
        serializedNode: controller.node.serialize?.(),
      }));
    const currentPrompt = updatePromptNodeInputs(prompt, updates);
    const queuedPrompt = activePickerQueueNodeId && currentPrompt?.output
      ? { ...currentPrompt, output: buildOutputClosure(currentPrompt.output, activePickerQueueNodeId) }
      : currentPrompt;
    return originalApiQueuePrompt.call(this, index, queuedPrompt, ...args);
  };
  api.queuePrompt = wrapped;
  hookedApiQueuePrompt = wrapped;
}

function descriptorUrl(descriptor) {
  if (!descriptor?.filename) return null;
  const query = new URLSearchParams({
    filename: descriptor.filename,
    subfolder: descriptor.subfolder || "",
    type: descriptor.type || "temp",
  });
  return api.apiURL(`/view?${query}`);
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

const rgbToHex = (rgb) => `#${rgb.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("")}`;

function extractAlphaFromPaintLayer(paintLayer) {
  const w = paintLayer?.canvas?.width || 0;
  const h = paintLayer?.canvas?.height || 0;
  if (w <= 0 || h <= 0) return new Uint8Array(0);
  const rgba = paintLayer.context.getImageData(0, 0, w, h).data;
  const alpha = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i += 1) {
    alpha[i] = rgba[i * 4 + 3];
  }
  return alpha;
}

function writeAlphaToPaintLayer(paintLayer, alpha, w, h, color) {
  if (!paintLayer || w <= 0 || h <= 0) return;
  paintLayer.resize(w, h);
  const ctx = paintLayer.context;
  const imgData = ctx.createImageData(w, h);
  const [cr, cg, cb] = color;
  const total = w * h;
  for (let i = 0; i < total; i += 1) {
    const a = alpha[i] || 0;
    if (!a) continue;
    const p = i * 4;
    imgData.data[p] = cr;
    imgData.data[p + 1] = cg;
    imgData.data[p + 2] = cb;
    imgData.data[p + 3] = a;
  }
  ctx.putImageData(imgData, 0, 0);
  paintLayer.history?.clear?.();
}

function buildMaskDerivedFromAlpha(alpha, w, h, color, targetEdgeCanvas = null) {
  const total = w * h;
  const hit = new Uint8Array(total);
  for (let i = 0; i < total; i += 1) {
    if ((alpha[i] || 0) > 127) hit[i] = 1;
  }
  const edgeCanvas = targetEdgeCanvas || document.createElement("canvas");
  if (edgeCanvas.width !== w || edgeCanvas.height !== h) {
    edgeCanvas.width = w;
    edgeCanvas.height = h;
  }
  const edgeCtx = edgeCanvas.getContext("2d");
  const edgeData = edgeCtx.createImageData(w, h);
  const [cr, cg, cb] = color;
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
  edgeCtx.putImageData(edgeData, 0, 0);
  return { hit, edge: edgeCanvas };
}

function createBlankMaskEntry(w, h, color, url = null, baseAlpha = null) {
  const paintLayer = new PaintLayerCanvas();
  paintLayer.resize(w, h);
  const edge = document.createElement("canvas");
  edge.width = w;
  edge.height = h;
  return {
    url,
    w,
    h,
    color,
    paintLayer,
    baseAlpha,
    hit: new Uint8Array(w * h),
    edge,
  };
}

function replayStrokesOntoPaintLayer(paintLayer, strokes, color) {
  if (!paintLayer || !Array.isArray(strokes) || !strokes.length) return;
  const pw = paintLayer.canvas.width;
  const ph = paintLayer.canvas.height;
  if (pw <= 0 || ph <= 0) return;
  const hex = rgbToHex(color);
  for (const raw of strokes) {
    const stroke = normalizePickerStroke(raw);
    if (!stroke || !stroke.pts.length) continue;
    const [x0, y0] = stroke.pts[0];
    paintLayer.begin(
      { x: x0 * pw, y: y0 * ph },
      {
        shape: stroke.shape ?? DEFAULT_BRUSH_SETTINGS.shape,
        color: hex,
        size: Math.max(1, stroke.r * pw),
        opacity: stroke.opacity ?? DEFAULT_BRUSH_SETTINGS.opacity,
        hardness: stroke.hardness ?? DEFAULT_BRUSH_SETTINGS.hardness,
        erasing: Boolean(stroke.erase),
      },
      { x: 1, y: 1 },
    );
    if (stroke.pts.length > 1) {
      paintLayer.move(stroke.pts.slice(1).map(([x, y]) => ({ x: x * pw, y: y * ph })));
    }
    paintLayer.end(false);
  }
  paintLayer.history?.clear?.();
}

function getUnbakedObjectEditStrokes(state, imageKey, targetId, bakedEdits = 0) {
  const baked = Math.max(0, Number(bakedEdits || 0));
  if (baked === 0) {
    return collectObjectStrokesForReplay(state, imageKey, targetId).editStrokes;
  }
  const added = Array.isArray(state?.added) ? state.added : [];
  const normalizedImageKey = String(imageKey || "");
  const targetKey = String(targetId || "");
  const matchingEntries = [];
  for (const entry of added) {
    if (!entry || String(entry.target || "") !== targetKey || !Array.isArray(entry.strokes) || !entry.strokes.length) continue;
    if (entry.image && normalizedImageKey && String(entry.image) !== normalizedImageKey) continue;
    matchingEntries.push(entry);
  }
  const unbaked = [];
  for (const entry of matchingEntries.slice(baked)) {
    for (const stroke of entry.strokes) {
      const normalized = normalizePickerStroke(stroke);
      if (normalized) unbaked.push(normalized);
    }
  }
  return unbaked;
}

async function loadMaskBuffers(maskUrl, color) {
  const response = await fetch(api.apiURL(maskUrl), { cache: "no-store" });
  if (!response.ok) {
    const err = new Error(`HTTP ${response.status}`);
    err.status = response.status;
    throw err;
  }
  const blob = await response.blob();
  const bitmap = await createImageBitmap(blob);
  const { width: w, height: h } = boundPreviewDimensions(bitmap.width, bitmap.height, PREVIEW_MAX_SIDE);

  const rawCanvas = document.createElement("canvas");
  rawCanvas.width = w;
  rawCanvas.height = h;
  const rawCtx = rawCanvas.getContext("2d");
  rawCtx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close?.();

  const srcData = rawCtx.getImageData(0, 0, w, h).data;
  const alpha = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i += 1) {
    alpha[i] = srcData[i * 4 + 3];
  }
  const paintLayer = new PaintLayerCanvas();
  writeAlphaToPaintLayer(paintLayer, alpha, w, h, color);
  const { hit, edge } = buildMaskDerivedFromAlpha(alpha, w, h, color);

  return { w, h, color, paintLayer, alpha, hit, edge };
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
    this.previewDimensions = null;
    this.previewGeneration = 0;
    this.loadedMasks = new Map();
    this.mode = "select";
    this.hoveredId = null;
    this.draftPoints = [];
    this.activePaint = null;
    this.brushSettings = loadBrushSettings();
    this.brushPreview = new PaintLayerCanvas();
    this.history = { undo: [], redo: [] };
    this.painting = false;
    this.pointerCursor = null;
    this.shiftHeld = false;
    this.busyMessage = "";
    this.errorMessage = "";
    this.pendingAsyncPromise = null;
    this.evictedSession = null;
    this.retriedAssetUrls = new Set();

    this.drawFrame = 0;
    this.layoutFrame = 0;
    this.layoutMinWidth = 0;
    this.layoutPanelWidth = 226;
    this.layoutMinHeight = 240;
    this.manualNodeSize = [Math.max(0, (node.size?.[0] || 0) - this.layoutPanelWidth), node.size?.[1] || 0];
    this.lastAppliedSize = null;
    this.applyingLayoutSize = false;
    this.baseComputeSize = null;
    this.layoutSignature = "";
    this.disposed = false;
    this.mutationEpoch = 0;

    ACTIVE_CONTROLLERS.add(this);
    ensurePickerQueueHook();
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
      maxWidth: "100%",
      height: "100%",
      maxHeight: "100%",
      minWidth: "0",
      minHeight: "0",
      overflow: "hidden",
      padding: "4px",
      color: "var(--input-text, #ddd)",
      font: "12px sans-serif",
    });

    this.stageRow = element("div", {
      display: "flex",
      flexDirection: "row",
      alignItems: "stretch",
      gap: "6px",
      flex: "1 1 auto",
      maxHeight: "100%",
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
      maxWidth: "100%",
      maxHeight: "100%",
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
      maxHeight: "100%",
      overflowY: "auto",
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
      minWidth: "0",
      maxWidth: "100%",
      overflow: "hidden",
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
      minWidth: "0",
      maxWidth: "100%",
      overflow: "hidden",
      flexDirection: "column",
      gap: "3px",
    });
    this.caption = element(
      "span",
      { opacity: ".78", fontSize: "11px", overflowWrap: "anywhere" },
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
    this.canvas.addEventListener("pointerup", (event) => this.onPointerEnd(event, false));
    this.canvas.addEventListener("pointercancel", (event) => this.onPointerEnd(event, true));
    this.canvas.addEventListener("lostpointercapture", (event) => this.onPointerEnd(event, true));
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
      this.stateWidget.hidden = true;
      this.stateWidget.type = "hidden";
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
          this.manualNodeSize = [Math.max(0, resized[0] - this.layoutPanelWidth), resized[1]];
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
    api.addEventListener("execution_interrupted", this.onExecutionDone);

    const originalRemoved = this.node.onRemoved;
    this.node.onRemoved = (...args) => {
      this.dispose();
      return originalRemoved?.apply(this.node, args);
    };
  }

  dispose() {
    this.disposed = true;
    this.mutationEpoch += 1;
    this.previewGeneration += 1;
    if (this.activePaint) {
      this.activePaint.paintLayer.end(true);
      this.activePaint = null;
    }
    this.painting = false;
    ACTIVE_CONTROLLERS.delete(this);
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
    api.removeEventListener("execution_interrupted", this.onExecutionDone);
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
    if (this.previewDimensions?.width && this.previewDimensions?.height) {
      return { width: this.previewDimensions.width, height: this.previewDimensions.height };
    }
    const imgW = this.previewImage?.naturalWidth || this.previewImage?.width || 0;
    const imgH = this.previewImage?.naturalHeight || this.previewImage?.height || 0;
    return { width: Math.max(64, imgW || 1024), height: Math.max(64, imgH || 576) };
  }

  previewDims() {
    const dims = this.dimensions();
    return boundPreviewDimensions(dims.width, dims.height, PREVIEW_MAX_SIDE);
  }

  updateObjectListHeight() {
    if (!this.objectList) return;
    const chips = [...this.objectList.children];
    const style = getComputedStyle(this.objectList);
    const gap = Number.parseFloat(style.rowGap || style.gap) || 0;
    const chrome = this.stylePixels(this.objectList, ["paddingTop", "paddingBottom", "borderTopWidth", "borderBottomWidth"]);
    let rowHeights = [];
    if (chips.length && chips.every((chip) => Number.isFinite(chip.offsetTop))) {
      const byTop = new Map();
      for (const chip of chips) {
        const top = chip.offsetTop;
        const h = Number.isFinite(chip.offsetHeight) && chip.offsetHeight > 0 ? chip.offsetHeight : 24;
        byTop.set(top, Math.max(byTop.get(top) || 0, h));
      }
      rowHeights = [...byTop.values()].slice(0, VISIBLE_LAYER_ROWS);
    } else if (chips.length) {
      rowHeights = [Math.max(24, ...chips.map((chip) => Number(chip.offsetHeight) || 0))];
    } else {
      rowHeights = [24];
    }
    this.objectList.style.maxHeight = `${Math.max(28, visibleLayerListHeight(rowHeights, gap, chrome))}px`;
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
    this.updateObjectListHeight();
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
    const panelLayout = inlinePanelLayout(Math.max(requiredWidth, this.manualNodeSize[0] || 0), rootHorizontalChrome + widgetMargins, 220, stageGap);
    this.layoutPanelWidth = panelLayout.extraWidth;
    this.layoutMinWidth = requiredWidth + panelLayout.extraWidth;
    const nodeWidth = panelLayout.nodeWidth;
    const stageWidth = panelLayout.previewWidth;
    const dims = this.dimensions();
    const stageHeight = previewHeight(stageWidth, dims.width, dims.height);
    this.stageRow.style.minHeight = `${stageHeight}px`;
    this.stage.style.minHeight = "0";
    this.stage.style.height = "auto";
    this.stage.style.aspectRatio = "auto";
    this.sidePanel.style.height = `${stageHeight}px`;
    this.sidePanel.style.maxHeight = "100%";
    this.sidePanel.style.overflowY = "auto";

    const rootVerticalChrome = this.stylePixels(this.root, ["paddingTop", "paddingBottom", "borderTopWidth", "borderBottomWidth"]);
    const toolbarHeight = this.promptBar.offsetHeight || 36;
    const measureMinimumHeight = () => editorWidgetHeight({
      stageHeight,
      toolbarHeight,
      layerGroupHeight: this.objectListGroup.offsetHeight || 52,
      chromeHeight: rootVerticalChrome,
      gaps: 2 * gap,
    });
    let minimumHeight = Math.max(120, measureMinimumHeight());
    this.layoutMinHeight = minimumHeight;

    const requiredNode = this.baseComputeSize?.() || this.node.computeSize?.() || [requiredWidth, minimumHeight];
    let next = growNodeSize(this.manualNodeSize, [nodeWidth, requiredNode[1]]);
    let signature = `${next[0]}:${next[1]}:${minimumHeight}:${stageHeight}`;
    if (signature === this.layoutSignature) return;
    const widthChanged = next[0] !== this.node.size?.[0];
    if (widthChanged || next[1] !== this.node.size?.[1]) {
      this.lastAppliedSize = [...next];
      this.applyingLayoutSize = true;
      try {
        this.node.setSize?.(next);
        if (widthChanged) {
          this.updateObjectListHeight();
          minimumHeight = Math.max(120, measureMinimumHeight());
          this.layoutMinHeight = minimumHeight;
          const refreshedNode = this.baseComputeSize?.() || this.node.computeSize?.() || [requiredWidth, minimumHeight];
          next = growNodeSize(this.manualNodeSize, [nodeWidth, refreshedNode[1]]);
          if (next[0] !== this.node.size?.[0] || next[1] !== this.node.size?.[1]) {
            this.lastAppliedSize = [...next];
            this.node.setSize?.(next);
          }
          signature = `${next[0]}:${next[1]}:${minimumHeight}:${stageHeight}`;
        }
        this.node.setDirtyCanvas?.(true, true);
      } finally {
        this.applyingLayoutSize = false;
      }
    }
    this.layoutSignature = signature;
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

  captureHistorySnapshot(maskIds = [], preAlphas = null) {
    const ids = [...new Set((maskIds || []).map(String))];
    const maskAlphas = new Map();
    const baseAlphas = new Map();
    for (const id of ids) {
      const entry = this.loadedMasks.get(id);
      if (preAlphas?.has(id)) {
        const pre = preAlphas.get(id);
        maskAlphas.set(id, pre ? new Uint8Array(pre) : null);
      } else {
        maskAlphas.set(id, entry?.paintLayer ? extractAlphaFromPaintLayer(entry.paintLayer) : null);
      }
      baseAlphas.set(id, entry?.baseAlpha ? new Uint8Array(entry.baseAlpha) : null);
    }
    return {
      state: parsePickerState(serializePickerState(this.state)),
      objects: Array.isArray(this.panelData?.objects) ? this.panelData.objects.map((obj) => ({ ...obj })) : null,
      maskAlphas,
      baseAlphas,
    };
  }

  restoreHistorySnapshot(snapshot) {
    if (!snapshot) return;
    this.mutationEpoch += 1;
    this.busyMessage = "";
    this.activePaint = null;
    this.painting = false;
    this.state = snapshot.state ? parsePickerState(serializePickerState(snapshot.state)) : parsePickerState(serializePickerState(snapshot));
    if (this.panelData && Array.isArray(snapshot.objects)) {
      const nextObjects = snapshot.objects.map((obj) => ({ ...obj }));
      const prevById = new Map((this.panelData.objects || []).map((obj) => [obj.id, obj]));
      const nextById = new Map(nextObjects.map((obj) => [obj.id, obj]));
      for (const [id, cached] of [...this.loadedMasks.entries()]) {
        const prev = prevById.get(id);
        const next = nextById.get(id);
        if (!next || (!snapshot.maskAlphas?.has(id) && (cached?.url !== next.mask_url || prev?.mask_url !== next.mask_url || prev?.entry !== next.entry))) {
          this.loadedMasks.delete(id);
        }
      }
      this.panelData = { ...this.panelData, objects: nextObjects };
      if (snapshot.maskAlphas instanceof Map) {
        const { width: pw, height: ph } = this.previewDims();
        for (const [id, alpha] of snapshot.maskAlphas.entries()) {
          const nextObj = nextById.get(id);
          if (!nextObj || alpha === null) {
            this.loadedMasks.delete(id);
            continue;
          }
          const color = objectDisplayColor(nextObjects, id);
          let entry = this.loadedMasks.get(id);
          if (!entry || entry.url !== (nextObj.mask_url ?? null)) {
            entry = createBlankMaskEntry(pw, ph, color, nextObj.mask_url ?? null, null);
            this.loadedMasks.set(id, entry);
          } else {
            entry.color = color;
          }
          writeAlphaToPaintLayer(entry.paintLayer, alpha, entry.w, entry.h, color);
          const { hit, edge } = buildMaskDerivedFromAlpha(alpha, entry.w, entry.h, color, entry.edge);
          entry.hit = hit;
          entry.edge = edge;
          if (snapshot.baseAlphas?.has(id)) {
            const capturedBase = snapshot.baseAlphas.get(id);
            entry.baseAlpha = capturedBase ? new Uint8Array(capturedBase) : null;
          }
          const imageKey = this.panelData?.image_key || "";
          if (!nextObj.mask_url) {
            const { allStrokes } = collectObjectStrokesForReplay(this.state, imageKey, id);
            entry.strokeSignature = JSON.stringify(allStrokes);
          } else {
            const bakedEdits = Number(nextObj._bakedEdits || 0);
            const unbaked = getUnbakedObjectEditStrokes(this.state, imageKey, id, bakedEdits);
            entry.editSignature = `${bakedEdits}:${JSON.stringify(unbaked)}`;
          }
        }
      }
    }
    this.saveState();
    this.syncControls();
    this.scheduleLayout();
    this.requestDraw();
    const needsAssets = this.objects().some((obj) => {
      const cached = this.loadedMasks.get(obj.id);
      return obj.mask_url ? cached?.url !== obj.mask_url : !cached;
    });
    if (needsAssets) void this.ensureMaskAssets();
  }

  pushUndoSnapshot(maskIds = [], preAlphas = null) {
    this.history.undo.push(this.captureHistorySnapshot(maskIds, preAlphas));
    if (this.history.undo.length > MAX_UNDO_STEPS) this.history.undo.shift();
    this.history.redo = [];
  }

  undoState() {
    if (!this.history.undo.length) return;
    const nextSnapshot = this.history.undo.pop();
    const maskIds = nextSnapshot?.maskAlphas ? [...nextSnapshot.maskAlphas.keys()] : [];
    this.history.redo.push(this.captureHistorySnapshot(maskIds));
    if (this.history.redo.length > MAX_UNDO_STEPS) this.history.redo.shift();
    this.restoreHistorySnapshot(nextSnapshot);
  }

  redoState() {
    if (!this.history.redo.length) return;
    const nextSnapshot = this.history.redo.pop();
    const maskIds = nextSnapshot?.maskAlphas ? [...nextSnapshot.maskAlphas.keys()] : [];
    this.history.undo.push(this.captureHistorySnapshot(maskIds));
    if (this.history.undo.length > MAX_UNDO_STEPS) this.history.undo.shift();
    this.restoreHistorySnapshot(nextSnapshot);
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
      if (this.activePaint) this.onPointerEnd(null, true);
      this.draftPoints = [];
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

  upstreamUpdated(nodeId) {
    const origin = this.inputOrigin("image");
    if (String(origin?.link?.origin_id) !== String(nodeId)) return;
    this.refreshConnectedPreview(true);
  }

  _applyPreviewImage(img, generation) {
    if (this.disposed || generation !== this.previewGeneration) return;
    const natW = Number(img?.naturalWidth || img?.width || 0);
    const natH = Number(img?.naturalHeight || img?.height || 0);
    if (natW <= 0 || natH <= 0) {
      this.previewImage = null;
      this.previewDimensions = null;
      this.syncControls();
      this.scheduleLayout();
      this.requestDraw();
      return;
    }
    this.previewDimensions = { width: natW, height: natH };
    if (Math.max(natW, natH) > PREVIEW_MAX_SIDE) {
      const bounded = boundPreviewDimensions(natW, natH, PREVIEW_MAX_SIDE);
      const offscreen = document.createElement("canvas");
      offscreen.width = bounded.width;
      offscreen.height = bounded.height;
      const offCtx = offscreen.getContext("2d");
      offCtx.drawImage(img, 0, 0, bounded.width, bounded.height);
      this.previewImage = offscreen;
    } else {
      this.previewImage = img;
    }
    this.syncControls();
    this.scheduleLayout();
    this.requestDraw();
  }

  refreshConnectedPreview(force = false) {
    const origin = this.inputOrigin("image");
    let source = null;
    let candidate = null;
    if (origin?.node && ![2, 4].includes(origin.node.mode)) {
      const img = origin.node.imgs?.[0];
      if (img?.complete && (img.naturalWidth || img.width)) {
        const nw = img.naturalWidth || img.width;
        const nh = img.naturalHeight || img.height;
        source = `element:${origin.link.origin_id}:${img.currentSrc || img.src || `${nw}x${nh}`}`;
        candidate = img;
      } else if (img && (img.currentSrc || img.src)) {
        source = img.currentSrc || img.src;
      } else {
        const descriptor = latestOutputs[String(origin.link.origin_id)]?.images?.[0];
        const url = descriptorUrl(descriptor);
        if (url) source = url;
      }
    }
    if (!force && source === this.previewSource) return;
    this.previewSource = source;
    const generation = ++this.previewGeneration;

    if (candidate) {
      this._applyPreviewImage(candidate, generation);
      return;
    }
    if (source) {
      const img = new Image();
      img.onload = () => {
        if (this.disposed || generation !== this.previewGeneration) return;
        this._applyPreviewImage(img, generation);
      };
      img.onerror = () => {
        if (this.disposed || generation !== this.previewGeneration) return;
        this.previewImage = null;
        this.previewDimensions = null;
        this.syncControls();
        this.scheduleLayout();
        this.requestDraw();
      };
      img.src = source;
      return;
    }
    this.previewImage = null;
    this.previewDimensions = null;
    this.syncControls();
    this.scheduleLayout();
    this.requestDraw();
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
      const activeTargetId = this.activePaint?.targetId ?? null;
      const drawOrder = [...this.objects()].sort((a, b) => (b.area ?? 0) - (a.area ?? 0));
      for (const obj of drawOrder) {
        const mask = this.loadedMasks.get(obj.id);
        if (!mask) continue;
        const sel = this.isSelected(obj.id);
        const hov = this.hoveredId === obj.id;
        const isActiveTarget = obj.id === activeTargetId;
        if (sel || hov || isActiveTarget) {
          ctx.globalAlpha = (sel || isActiveTarget) ? (hov ? 0.6 : 0.45) : 0.3;
          if (mask.paintLayer?.stroke != null) {
            if (this.brushPreview.canvas.width !== mask.w || this.brushPreview.canvas.height !== mask.h) {
              this.brushPreview.resize(mask.w, mask.h);
            }
            const scratchCtx = this.brushPreview.context;
            scratchCtx.setTransform(1, 0, 0, 1, 0, 0);
            scratchCtx.clearRect(0, 0, mask.w, mask.h);
            mask.paintLayer.draw(scratchCtx, 0, 0, mask.w, mask.h);
            ctx.save();
            ctx.beginPath();
            ctx.rect(fit.x, fit.y, fit.w, fit.h);
            ctx.clip();
            ctx.drawImage(this.brushPreview.canvas, fit.x, fit.y, fit.w, fit.h);
            ctx.restore();
          } else if (mask.paintLayer?.canvas) {
            ctx.drawImage(mask.paintLayer.canvas, fit.x, fit.y, fit.w, fit.h);
          } else if (mask.canvas) {
            ctx.drawImage(mask.canvas, fit.x, fit.y, fit.w, fit.h);
          }
        }
        if (this.mode !== "select" && !sel && !hov && !isActiveTarget) continue;
        ctx.globalAlpha = sel || hov || isActiveTarget ? 1 : 0.72;
        if (mask.edge) ctx.drawImage(mask.edge, fit.x, fit.y, fit.w, fit.h);
      }
      if (this.activePaint?.isNew) {
        const { paintLayer, pw, ph } = this.activePaint;
        if (this.brushPreview.canvas.width !== pw || this.brushPreview.canvas.height !== ph) {
          this.brushPreview.resize(pw, ph);
        }
        const scratchCtx = this.brushPreview.context;
        scratchCtx.setTransform(1, 0, 0, 1, 0, 0);
        scratchCtx.clearRect(0, 0, pw, ph);
        paintLayer.draw(scratchCtx, 0, 0, pw, ph);
        ctx.save();
        ctx.globalAlpha = 0.45;
        ctx.beginPath();
        ctx.rect(fit.x, fit.y, fit.w, fit.h);
        ctx.clip();
        ctx.drawImage(this.brushPreview.canvas, fit.x, fit.y, fit.w, fit.h);
        ctx.restore();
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

    if (this.isBrushMode() && this.pointerCursor) {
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

  reconcileLocalObjectsFromState() {
    if (!this.panelData) return;
    const imageKey = this.panelData.image_key || "";
    const { objects: localObjects, editCounts } = getLocalObjectsFromState(this.state, imageKey);
    const localIds = new Set(localObjects.map((obj) => obj.id));
    const kept = [];
    for (const obj of this.panelData.objects || []) {
      if (!obj.mask_url && !localIds.has(obj.id)) {
        this.loadedMasks.delete(obj.id);
        continue;
      }
      if (!obj.mask_url) {
        kept.push({ ...obj, edits: editCounts[obj.id] || 0 });
      } else {
        const bakedEdits = Number(obj._bakedEdits ?? 0);
        kept.push({ ...obj, _bakedEdits: bakedEdits, edits: editCounts[obj.id] || 0 });
      }
    }
    const existingIds = new Set(kept.map((obj) => obj.id));
    for (const localObj of localObjects) {
      if (!existingIds.has(localObj.id)) {
        kept.push(localObj);
      }
    }
    this.panelData = { ...this.panelData, objects: kept };
  }

  async refreshEvictedMask(obj, epoch) {
    const session = this.panelData?.session;
    const maskUrl = obj?.mask_url;
    if (!session || !maskUrl || this.evictedSession === session || this.retriedAssetUrls.has(maskUrl)) {
      return false;
    }
    this.retriedAssetUrls.add(maskUrl);
    const imageKey = this.panelData.image_key || "";
    const edits = this.state.added.filter(
      (item) => item.target === obj.id && (!item.image || !imageKey || item.image === imageKey),
    );
    try {
      const res = await this.postJson("/uc/api/segment_picker/edit", { session, target: obj.id, edits });
      if (this.disposed || epoch !== this.mutationEpoch || this.panelData?.session !== session) return false;
      const refreshed = res?.objects?.[0];
      if (!refreshed?.mask_url) return false;
      const normalized = { ...refreshed, _bakedEdits: edits.length };
      this.panelData = {
        ...this.panelData,
        objects: this.panelData.objects.map((item) => (item.id === obj.id ? normalized : item)),
      };
      const color = objectDisplayColor(this.objects(), obj.id);
      const buffers = await loadMaskBuffers(normalized.mask_url, color);
      if (this.disposed || epoch !== this.mutationEpoch || this.panelData?.session !== session) return false;
      const baseAlpha = edits.length === 0 ? new Uint8Array(buffers.alpha) : null;
      this.loadedMasks.set(obj.id, {
        url: normalized.mask_url,
        w: buffers.w,
        h: buffers.h,
        color,
        paintLayer: buffers.paintLayer,
        baseAlpha,
        hit: buffers.hit,
        edge: buffers.edge,
        editSignature: `${edits.length}:[]`,
      });
      return true;
    } catch (err) {
      if (this.disposed || epoch !== this.mutationEpoch) return false;
      const errStatus = Number(err?.status || 0);
      const errMsg = String(err?.message || err || "");
      if (/session expired|session not found/i.test(errMsg) || errStatus === 410) {
        this.evictedSession = session;
        this.errorMessage = "Mask session expired. Click Segment to refresh masks.";
      } else if (errStatus === 404 || /asset_evicted/i.test(errMsg)) {
        this.errorMessage = "Mask asset unavailable. Click Segment to refresh masks.";
      } else if (!this.errorMessage) {
        this.errorMessage = `Could not refresh mask: ${errMsg || "request failed"}`;
      }
      return false;
    }
  }

  async ensureMaskAssets() {
    if (this.disposed || !this.panelData) return;
    const epoch = this.mutationEpoch;
    const objs = this.objects();
    const imageKey = this.panelData.image_key || "";
    const { width: pw, height: ph } = this.previewDims();
    let needsSync = false;
    await Promise.all(
      objs.map(async (obj) => {
        if (this.disposed || epoch !== this.mutationEpoch) return;
        const color = objectDisplayColor(objs, obj.id);
        if (!obj.mask_url) {
          const { baseStrokes, editStrokes, allStrokes } = collectObjectStrokesForReplay(this.state, imageKey, obj.id);
          const nextStrokeSig = JSON.stringify(allStrokes);
          const existing = this.loadedMasks.get(obj.id);
          if (existing && existing.url === null && existing.w === pw && existing.h === ph && existing.strokeSignature === nextStrokeSig) {
            return;
          }
          if (!allStrokes.length) return;
          const paintLayer = new PaintLayerCanvas();
          paintLayer.resize(pw, ph);
          replayStrokesOntoPaintLayer(paintLayer, baseStrokes, color);
          const baseAlpha = extractAlphaFromPaintLayer(paintLayer);
          replayStrokesOntoPaintLayer(paintLayer, editStrokes, color);
          const alpha = extractAlphaFromPaintLayer(paintLayer);
          const { hit, edge } = buildMaskDerivedFromAlpha(alpha, pw, ph, color);
          const stats = computeAlphaBoundsAndArea(alpha, pw, ph);
          if (stats.nonZeroCount > 0) {
            obj.area = stats.area;
            obj.box = stats.box;
          }
          this.loadedMasks.set(obj.id, {
            url: null,
            w: pw,
            h: ph,
            color,
            paintLayer,
            baseAlpha,
            hit,
            edge,
            strokeSignature: nextStrokeSig,
          });
          return;
        }
        const bakedEdits = Number(obj._bakedEdits || 0);
        const unbakedStrokes = getUnbakedObjectEditStrokes(this.state, imageKey, obj.id, bakedEdits);
        const nextEditSig = `${bakedEdits}:${JSON.stringify(unbakedStrokes)}`;
        const existing = this.loadedMasks.get(obj.id);
        if (existing && existing.url === obj.mask_url) {
          if (existing.editSignature === nextEditSig) return;
          if (existing.baseAlpha && bakedEdits === 0) {
            writeAlphaToPaintLayer(existing.paintLayer, existing.baseAlpha, existing.w, existing.h, color);
            replayStrokesOntoPaintLayer(existing.paintLayer, unbakedStrokes, color);
            const alpha = extractAlphaFromPaintLayer(existing.paintLayer);
            const { hit, edge } = buildMaskDerivedFromAlpha(alpha, existing.w, existing.h, color, existing.edge);
            existing.hit = hit;
            existing.edge = edge;
            existing.color = color;
            existing.editSignature = nextEditSig;
            const stats = computeAlphaBoundsAndArea(alpha, existing.w, existing.h);
            if (stats.nonZeroCount > 0) {
              obj.area = stats.area;
              obj.box = stats.box;
            }
            return;
          }
        }
        try {
          const buffers = await loadMaskBuffers(obj.mask_url, color);
          if (this.disposed || epoch !== this.mutationEpoch) return;
          const currentObj = this.objects().find((o) => o.id === obj.id);
          if (!currentObj || currentObj.mask_url !== obj.mask_url) return;
          const currentBakedEdits = Number(currentObj._bakedEdits || 0);
          const currentUnbaked = getUnbakedObjectEditStrokes(this.state, imageKey, currentObj.id, currentBakedEdits);
          const currentEditSig = `${currentBakedEdits}:${JSON.stringify(currentUnbaked)}`;
          const baseAlpha = currentBakedEdits === 0 ? new Uint8Array(buffers.alpha) : null;
          let hit = buffers.hit;
          let edge = buffers.edge;
          if (currentUnbaked.length > 0) {
            replayStrokesOntoPaintLayer(buffers.paintLayer, currentUnbaked, color);
            const alpha = extractAlphaFromPaintLayer(buffers.paintLayer);
            const derived = buildMaskDerivedFromAlpha(alpha, buffers.w, buffers.h, color, buffers.edge);
            hit = derived.hit;
            edge = derived.edge;
            const stats = computeAlphaBoundsAndArea(alpha, buffers.w, buffers.h);
            if (stats.nonZeroCount > 0) {
              currentObj.area = stats.area;
              currentObj.box = stats.box;
            }
          }
          this.loadedMasks.set(obj.id, {
            url: obj.mask_url,
            w: buffers.w,
            h: buffers.h,
            color,
            paintLayer: buffers.paintLayer,
            baseAlpha,
            hit,
            edge,
            editSignature: currentEditSig,
          });
        } catch (err) {
          if (this.disposed || epoch !== this.mutationEpoch) return;
          const status = Number(err?.status || 0);
          const message = String(err?.message || err || "");
          const isEvicted = status === 404 || status === 410 || err?.code === "asset_evicted" || /\b(?:404|410|asset_evicted)\b/i.test(message);
          if (isEvicted) {
            const refreshed = await this.refreshEvictedMask(obj, epoch);
            if (!refreshed && !this.disposed && epoch === this.mutationEpoch && !this.errorMessage) {
              this.errorMessage = this.evictedSession === this.panelData?.session
                ? "Mask session expired. Click Segment to refresh masks."
                : "Mask asset unavailable. Click Segment to refresh masks.";
            }
          } else if (!this.errorMessage) {
            this.errorMessage = `Could not load mask preview: ${message || "asset error"}`;
          }
          needsSync = true;
        }
      }),
    );
    if (this.disposed || epoch !== this.mutationEpoch) return;
    if (needsSync) this.syncControls();
    this.requestDraw();
  }

  async postJson(endpoint, payload) {
    const response = await api.fetchApi(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json();
    if (!response.ok) {
      const err = new Error(body.error || response.statusText);
      err.status = response.status;
      throw err;
    }
    return body;
  }

  async addEntry(entry, { recordUndo = true } = {}) {
    if (!this.panelData) return false;
    const epoch = this.mutationEpoch;
    this.busyMessage = entry.text ? `Finding "${entry.text}"...` : "Segmenting...";
    this.errorMessage = "";
    this.syncControls();
    const run = (async () => {
      let committed = false;
      try {
        const res = await this.postJson("/uc/api/segment_picker/add", { session: this.panelData.session, entry });
        if (this.disposed || epoch !== this.mutationEpoch) return false;
        if (!res.objects?.length) {
          this.errorMessage = entry.text ? `Nothing found for "${entry.text}".` : "Empty mask produced.";
          return false;
        }
        if (recordUndo) this.pushUndoSnapshot(res.objects.map((obj) => obj.id));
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
        if (this.disposed || epoch !== this.mutationEpoch) return false;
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
    })();
    this.pendingAsyncPromise = run;
    try {
      return await run;
    } finally {
      if (this.pendingAsyncPromise === run) this.pendingAsyncPromise = null;
    }
  }

  async resetObjectEdits(targetId) {
    if (!this.panelData) return;
    const epoch = this.mutationEpoch;
    const obj = this.objects().find((item) => item.id === targetId);
    this.pushUndoSnapshot([targetId]);
    const imageKey = this.panelData.image_key || "";
    const editIds = new Set(
      this.state.added
        .filter((item) => item.target === targetId && (!item.image || !imageKey || item.image === imageKey))
        .map((item) => item.id),
    );
    this.state.added = this.state.added.filter((item) => !editIds.has(item.id));
    this.saveState();

    const maskEntry = this.loadedMasks.get(targetId);
    if (maskEntry?.baseAlpha) {
      writeAlphaToPaintLayer(maskEntry.paintLayer, maskEntry.baseAlpha, maskEntry.w, maskEntry.h, maskEntry.color);
      const { hit, edge } = buildMaskDerivedFromAlpha(maskEntry.baseAlpha, maskEntry.w, maskEntry.h, maskEntry.color, maskEntry.edge);
      maskEntry.hit = hit;
      maskEntry.edge = edge;
      const stats = computeAlphaBoundsAndArea(maskEntry.baseAlpha, maskEntry.w, maskEntry.h);
      if (!maskEntry.url) {
        const { allStrokes } = collectObjectStrokesForReplay(this.state, imageKey, targetId);
        maskEntry.strokeSignature = JSON.stringify(allStrokes);
      } else {
        const bakedEdits = Number(obj?._bakedEdits || 0);
        maskEntry.editSignature = `${bakedEdits}:[]`;
      }
      this.panelData = {
        ...this.panelData,
        objects: this.panelData.objects.map((item) =>
          item.id === targetId ? { ...item, edits: 0, area: stats.area, box: stats.box } : item,
        ),
      };
      this.syncControls();
      this.requestDraw();
      return;
    }

    if (!obj?.mask_url) {
      this.panelData = {
        ...this.panelData,
        objects: this.panelData.objects.map((item) => (item.id === targetId ? { ...item, edits: 0 } : item)),
      };
      this.syncControls();
      this.requestDraw();
      return;
    }

    this.busyMessage = "Restoring mask...";
    this.errorMessage = "";
    this.syncControls();
    const run = (async () => {
      try {
        const res = await this.postJson("/uc/api/segment_picker/edit", { session: this.panelData.session, target: targetId, edits: [] });
        if (this.disposed || epoch !== this.mutationEpoch) return;
        const restored = res.objects?.[0];
        if (restored) {
          const normalizedRestored = { ...restored, _bakedEdits: 0 };
          this.panelData = { ...this.panelData, objects: this.panelData.objects.map((item) => (item.id === targetId ? normalizedRestored : item)) };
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
    })();
    this.pendingAsyncPromise = run;
    try {
      await run;
    } finally {
      if (this.pendingAsyncPromise === run) this.pendingAsyncPromise = null;
    }
  }

  removeAddedEntry(entryId) {
    const removedIds = this.objects().filter((obj) => obj.entry === entryId).map((obj) => obj.id);
    this.pushUndoSnapshot(removedIds);
    const removedSet = new Set(removedIds);
    this.state.added = this.state.added.filter((item) => item.id !== entryId && !removedSet.has(item.target));
    this.state.selected = this.state.selected.filter((id) => !removedSet.has(id));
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

  async flushPendingEdits() {
    if (this.disposed) return;
    if (this.activePaint) {
      this.onPointerEnd(null, false);
    }
    this.saveState();
    while (this.pendingAsyncPromise) {
      const pending = this.pendingAsyncPromise;
      try {
        await pending;
      } catch {
        /* ignore surfaced errors during queue flush */
      }
      if (this.pendingAsyncPromise === pending) break;
    }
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
      if (event.button !== undefined && event.button !== 0) return;
      if (this.activePaint) this.onPointerEnd(null, true);
      const pointerId = event.pointerId ?? 1;
      const shiftKey = Boolean(event.shiftKey);
      this.painting = true;
      this.shiftHeld = shiftKey;
      this.canvas.setPointerCapture?.(pointerId);

      const objs = this.objects();
      const imageKey = this.panelData.image_key || "";
      let targetId = null;
      let isNew = false;
      let remove = false;
      let erasing = false;

      if (this.mode === "eraser") {
        const existingEraser = findImageEraserEntry(this.state, imageKey);
        erasing = shiftKey;
        if (existingEraser) {
          targetId = existingEraser.id;
        } else {
          targetId = allocateEntryId(this.state, "e");
          isNew = true;
        }
        remove = true;
      } else {
        const resolvedId = resolveBrushTarget({ pts: [[pt.x, pt.y]] }, objs, this.state.selected, this.loadedMasks);
        if (resolvedId) {
          targetId = resolvedId;
          const targetObj = objs.find((item) => item.id === targetId);
          remove = Boolean(targetObj?.remove);
          erasing = shiftKey;
        } else if (shiftKey) {
          const existingEraser = findImageEraserEntry(this.state, imageKey);
          if (existingEraser) {
            targetId = existingEraser.id;
          } else {
            targetId = allocateEntryId(this.state, "e");
            isNew = true;
          }
          remove = true;
          erasing = false;
        } else {
          targetId = allocateEntryId(this.state, "b");
          isNew = true;
          remove = false;
          erasing = false;
        }
      }

      const color = remove
        ? CUTOUT_COLOR
        : isNew
          ? PICKER_PALETTE[objs.length % PICKER_PALETTE.length]
          : objectDisplayColor(objs, targetId);

      let pw;
      let ph;
      let paintLayer;
      if (isNew) {
        ({ width: pw, height: ph } = this.previewDims());
        paintLayer = new PaintLayerCanvas();
        paintLayer.resize(pw, ph);
      } else {
        let maskEntry = this.loadedMasks.get(targetId);
        if (!maskEntry) {
          ({ width: pw, height: ph } = this.previewDims());
          const targetObj = objs.find((item) => item.id === targetId);
          maskEntry = createBlankMaskEntry(pw, ph, color, targetObj?.mask_url ?? null, targetObj?.mask_url ? null : new Uint8Array(pw * ph));
          if (!targetObj?.mask_url) {
            const { baseStrokes, editStrokes } = collectObjectStrokesForReplay(this.state, imageKey, targetId);
            replayStrokesOntoPaintLayer(maskEntry.paintLayer, baseStrokes, color);
            maskEntry.baseAlpha = extractAlphaFromPaintLayer(maskEntry.paintLayer);
            replayStrokesOntoPaintLayer(maskEntry.paintLayer, editStrokes, color);
            const alpha = extractAlphaFromPaintLayer(maskEntry.paintLayer);
            const derived = buildMaskDerivedFromAlpha(alpha, pw, ph, color, maskEntry.edge);
            maskEntry.hit = derived.hit;
            maskEntry.edge = derived.edge;
          }
          this.loadedMasks.set(targetId, maskEntry);
        } else {
          pw = maskEntry.w;
          ph = maskEntry.h;
        }
        paintLayer = maskEntry.paintLayer;
      }

      paintLayer.begin(
        { x: pt.x * pw, y: pt.y * ph },
        {
          shape: this.brushSettings.shape,
          color: rgbToHex(color),
          size: Math.max(1, this.brushSettings.radius * pw),
          opacity: this.brushSettings.opacity,
          hardness: this.brushSettings.hardness,
          erasing,
        },
        { x: 1, y: 1 },
      );

      this.activePaint = {
        pointerId,
        targetId,
        isNew,
        remove,
        erasing,
        color,
        pw,
        ph,
        paintLayer,
        strokeSettings: { ...this.brushSettings },
        strokePoints: [[pt.x, pt.y]],
      };
      this.requestDraw();
    }
  }

  onPointerMove(event) {
    if (!this.panelData) return;
    const pt = this.normalizedPointer(event);
    this.pointerCursor = pt;
    this.shiftHeld = Boolean(event.shiftKey);
    if (this.activePaint && (event.pointerId == null || event.pointerId === this.activePaint.pointerId)) {
      const coalesced = event.getCoalescedEvents?.();
      const events = coalesced && coalesced.length ? coalesced : [event];
      const moved = [];
      for (const item of events) {
        const p = this.normalizedPointer(item);
        this.activePaint.strokePoints.push([p.x, p.y]);
        moved.push({ x: p.x * this.activePaint.pw, y: p.y * this.activePaint.ph });
      }
      this.activePaint.paintLayer.move(moved);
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

  onPointerEnd(event = null, cancelled = false) {
    const active = this.activePaint;
    if (!active) {
      this.painting = false;
      return;
    }
    if (event?.pointerId != null && event.pointerId !== active.pointerId) return;
    this.painting = false;
    this.activePaint = null;
    if (active.pointerId != null && (!this.canvas.hasPointerCapture || this.canvas.hasPointerCapture(active.pointerId))) {
      this.canvas.releasePointerCapture?.(active.pointerId);
    }

    const preStrokeAlpha = active.isNew ? null : extractAlphaFromPaintLayer(active.paintLayer);
    const changed = active.paintLayer.end(Boolean(cancelled));
    if (cancelled || !changed) {
      this.requestDraw();
      return;
    }

    const alpha = extractAlphaFromPaintLayer(active.paintLayer);
    const stats = computeAlphaBoundsAndArea(alpha, active.pw, active.ph);
    if (active.isNew && stats.nonZeroCount === 0) {
      this.requestDraw();
      return;
    }

    const stroke = normalizePickerStroke({
      r: active.strokeSettings.radius,
      shape: active.strokeSettings.shape,
      opacity: active.strokeSettings.opacity,
      hardness: active.strokeSettings.hardness,
      pts: active.strokePoints,
      ...(active.erasing ? { erase: true } : {}),
    });
    if (!stroke) {
      this.requestDraw();
      return;
    }

    const preAlphas = new Map([[active.targetId, preStrokeAlpha]]);
    this.pushUndoSnapshot([active.targetId], preAlphas);

    const prevObjects = this.objects();
    const prevObj = prevObjects.find((item) => item.id === active.targetId);
    const prevEdits = Number(prevObj?.edits || 0);
    const applied = applyBrushStrokeToState({
      state: this.state,
      objects: prevObjects,
      imageKey: this.panelData.image_key || "",
      targetId: active.targetId,
      isNew: active.isNew,
      remove: active.remove,
      stroke,
      area: stats.area,
      box: stats.box,
    });
    this.state = applied.state;
    this.panelData = { ...this.panelData, objects: applied.objects };

    const imageKey = this.panelData.image_key || "";
    if (active.isNew) {
      const { hit, edge } = buildMaskDerivedFromAlpha(alpha, active.pw, active.ph, active.color);
      const { allStrokes } = collectObjectStrokesForReplay(this.state, imageKey, applied.targetId);
      this.loadedMasks.set(applied.targetId, {
        url: null,
        w: active.pw,
        h: active.ph,
        color: active.color,
        paintLayer: active.paintLayer,
        baseAlpha: new Uint8Array(alpha),
        hit,
        edge,
        strokeSignature: JSON.stringify(allStrokes),
      });
    } else {
      const maskEntry = this.loadedMasks.get(applied.targetId);
      if (maskEntry) {
        if (!maskEntry.baseAlpha && prevEdits === 0 && preStrokeAlpha) {
          maskEntry.baseAlpha = preStrokeAlpha;
        }
        const derived = buildMaskDerivedFromAlpha(alpha, maskEntry.w, maskEntry.h, maskEntry.color, maskEntry.edge);
        maskEntry.hit = derived.hit;
        maskEntry.edge = derived.edge;
        if (!maskEntry.url) {
          const { allStrokes } = collectObjectStrokesForReplay(this.state, imageKey, applied.targetId);
          maskEntry.strokeSignature = JSON.stringify(allStrokes);
        } else {
          const targetObj = this.objects().find((item) => item.id === applied.targetId);
          const bakedEdits = Number(targetObj?._bakedEdits || 0);
          const unbaked = getUnbakedObjectEditStrokes(this.state, imageKey, applied.targetId, bakedEdits);
          maskEntry.editSignature = `${bakedEdits}:${JSON.stringify(unbaked)}`;
        }
      }
    }

    this.saveState();
    this.syncControls();
    if (applied.objects.length !== prevObjects.length) {
      this.scheduleLayout();
    }
    this.requestDraw();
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
      this.evictedSession = null;
      this.retriedAssetUrls.clear();
    }
    if (imageChanged && this.activePaint) {
      this.onPointerEnd(null, true);
    }
    if (sessionChanged || imageChanged) {
      this.history = { undo: [], redo: [] };
    }
    const normalizedObjects = Array.isArray(payload.objects)
      ? payload.objects.map((obj) => ({
          ...obj,
          _bakedEdits: obj.mask_url ? Number(obj._bakedEdits ?? obj.edits ?? 0) : 0,
        }))
      : [];
    this.panelData = { ...payload, objects: normalizedObjects };
    this.reconcileLocalObjectsFromState();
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
      if (this.disposed) return;
      this.syncControls();
      this.scheduleLayout();
      this.requestDraw();
    });
  }

  reloadFromWidget() {
    this.mutationEpoch += 1;
    this.busyMessage = "";
    if (this.activePaint) this.onPointerEnd(null, true);
    this.state = parsePickerState(this.stateWidget?.value || "{}");
    if (this.panelData) {
      this.reconcileLocalObjectsFromState();
    }
    this.syncControls();
    this.scheduleLayout();
    this.requestDraw();
    if (this.panelData) {
      void this.ensureMaskAssets();
    }
  }
}

function install(node) {
  if (ACTIVE_INSTANCES.has(node)) return ACTIVE_INSTANCES.get(node);
  const controller = new SegmentPickerController(node);
  ACTIVE_INSTANCES.set(node, controller);
  const output = latestOutputs[String(node.id)];
  if (output?.uc_segment_picker?.[0]) controller.setOutput(output.uc_segment_picker[0]);
  return controller;
}

app.registerExtension({
  name: "UC.SegmentPicker",
  setup() {
    ensurePickerQueueHook();
  },
  nodeCreated(node) {
    if (!NODE_TYPES.has(node.comfyClass) && !NODE_TYPES.has(node.type)) return;
    install(node);
  },
  loadedGraphNode(node) {
    if (!NODE_TYPES.has(node.comfyClass) && !NODE_TYPES.has(node.type)) return;
    const controller = install(node);
    controller.reloadFromWidget();
    controller.refreshConnectedPreview(true);
    controller.scheduleLayout();
  },
  onNodeOutputsUpdated(outputs) {
    latestOutputs = { ...latestOutputs, ...outputs };
    for (const [nodeId] of Object.entries(outputs || {})) {
      for (const controller of ACTIVE_CONTROLLERS) {
        if (!controller.disposed) controller.upstreamUpdated(nodeId);
      }
    }
    for (const [nodeId, output] of Object.entries(outputs || {})) {
      for (const controller of ACTIVE_CONTROLLERS) {
        if (!controller.disposed && String(controller.node?.id) === String(nodeId)) {
          controller.setOutput(output?.uc_segment_picker?.[0]);
        }
      }
    }
  },
});

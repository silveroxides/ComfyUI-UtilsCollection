export const PICKER_PALETTE = Object.freeze([
  [230, 70, 60],
  [45, 125, 225],
  [50, 180, 90],
  [235, 205, 35],
  [205, 55, 180],
  [30, 200, 205],
  [240, 130, 35],
  [135, 75, 210],
  [120, 200, 60],
  [225, 95, 150],
  [80, 160, 230],
  [190, 150, 90],
]);

export const CUTOUT_COLOR = Object.freeze([25, 25, 25]);
export const PREVIEW_MAX_SIDE = 1024;

export function boundPreviewDimensions(width, height, maxSide = PREVIEW_MAX_SIDE) {
  const w = Number(width);
  const h = Number(height);
  const rawLimit = Number(maxSide);
  const limit = Number.isFinite(rawLimit) && rawLimit > 0 ? rawLimit : PREVIEW_MAX_SIDE;
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { width: 1, height: 1 };
  }
  const scale = Math.min(1, limit / Math.max(w, h));
  return {
    width: Math.max(1, Math.round(w * scale)),
    height: Math.max(1, Math.round(h * scale)),
  };
}

export function parsePickerState(rawText) {
  let parsed = {};
  try {
    parsed = JSON.parse(rawText || "{}") || {};
  } catch {
    parsed = {};
  }
  const selected = Array.isArray(parsed.selected) ? [...new Set(parsed.selected.map(String))] : [];
  const added = Array.isArray(parsed.added) ? parsed.added.filter((entry) => entry && typeof entry === "object" && entry.id) : [];
  const next = Number(parsed.next) > 0 ? Number(parsed.next) : added.length + 1;
  return { selected, added, next };
}

export function serializePickerState(state) {
  return JSON.stringify({
    selected: Array.isArray(state?.selected) ? state.selected : [],
    added: Array.isArray(state?.added) ? state.added : [],
    next: Number(state?.next) > 0 ? Number(state.next) : 1,
  });
}

export function allocateEntryId(state, prefix) {
  const nextId = Number(state?.next) > 0 ? Number(state.next) : 1;
  return `${prefix}${nextId}`;
}

export function objectDisplayColor(objects, objectId) {
  const idx = objects.findIndex((obj) => obj.id === objectId);
  if (idx < 0) return PICKER_PALETTE[0];
  if (objects[idx]?.remove) return CUTOUT_COLOR;
  return PICKER_PALETTE[idx % PICKER_PALETTE.length];
}

export function hitTestObjects(objects, normX, normY, loadedMasks) {
  const sorted = [...objects].sort((a, b) => (a.area ?? 1) - (b.area ?? 1));
  for (const obj of sorted) {
    const mask = loadedMasks.get(obj.id);
    if (!mask || !mask.hit || !mask.w || !mask.h) continue;
    const px = Math.min(mask.w - 1, Math.max(0, Math.floor(normX * mask.w)));
    const py = Math.min(mask.h - 1, Math.max(0, Math.floor(normY * mask.h)));
    if (mask.hit[py * mask.w + px]) return obj.id;
  }
  return null;
}

export function resolveBrushTarget(firstStroke, objects, selectedIds, loadedMasks) {
  if (!firstStroke?.pts?.length) return null;
  const [x, y] = firstStroke.pts[0];
  const selectedSet = new Set(selectedIds);
  const candidates = objects.filter((obj) => selectedSet.has(obj.id) && !obj.remove && loadedMasks.has(obj.id));
  if (!candidates.length) return null;

  const underPointer = candidates.filter((obj) => {
    const mask = loadedMasks.get(obj.id);
    const px = Math.min(mask.w - 1, Math.max(0, Math.floor(x * mask.w)));
    const py = Math.min(mask.h - 1, Math.max(0, Math.floor(y * mask.h)));
    return Boolean(mask.hit[py * mask.w + px]);
  });
  if (underPointer.length) {
    return [...underPointer].sort((a, b) => (a.area ?? 1) - (b.area ?? 1))[0].id;
  }

  const boxDistance = (obj) => {
    const [bx, by, bw, bh] = obj.box || [0, 0, 1, 1];
    const dx = Math.max(bx - x, 0, x - (bx + bw));
    const dy = Math.max(by - y, 0, y - (by + bh));
    return Math.hypot(dx, dy);
  };
  return [...candidates].sort((a, b) => boxDistance(a) - boxDistance(b))[0].id;
}

export function findImageEraserEntry(state, imageKey) {
  if (!Array.isArray(state?.added)) return null;
  return state.added.find((entry) => entry && entry.remove && entry.image === imageKey && String(entry.id || "").startsWith("e")) || null;
}

export function partitionPaintStrokes(strokes, baseCutMode) {
  if (!strokes.length) return { keep: [], cut: [] };
  const isCut = (stroke) => Boolean(baseCutMode) !== Boolean(stroke.erase);
  const copyStroke = (stroke, erase) => ({
    r: stroke.r,
    pts: stroke.pts,
    ...(stroke.shape ? { shape: stroke.shape } : {}),
    ...(stroke.opacity !== undefined ? { opacity: stroke.opacity } : {}),
    ...(stroke.hardness !== undefined ? { hardness: stroke.hardness } : {}),
    ...(erase ? { erase: true } : {}),
  });
  const buildBranch = (targetCut) => {
    const startIdx = strokes.findIndex((stroke) => isCut(stroke) === targetCut);
    if (startIdx < 0) return [];
    return strokes.slice(startIdx).map((stroke) => copyStroke(stroke, isCut(stroke) !== targetCut));
  };
  return { keep: buildBranch(false), cut: buildBranch(true) };
}

function entryMatchesImage(entry, imageKey) {
  if (!entry || typeof entry !== "object") return false;
  if (!entry.image || !imageKey) return true;
  return entry.image === imageKey;
}

export function normalizePickerStroke(stroke) {
  if (!stroke || typeof stroke !== "object" || !Array.isArray(stroke.pts)) return null;
  const r = Number(stroke.r);
  if (!Number.isFinite(r) || r <= 0) return null;
  const pts = [];
  for (const pair of stroke.pts) {
    if (!Array.isArray(pair) || pair.length !== 2) continue;
    const x = Number(pair[0]);
    const y = Number(pair[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    pts.push([x, y]);
  }
  if (!pts.length) return null;
  const out = { r, pts };
  if (stroke.erase) out.erase = true;
  if (stroke.opacity !== undefined) {
    const opacity = Number(stroke.opacity);
    if (Number.isFinite(opacity)) out.opacity = Math.max(0, Math.min(1, opacity));
  }
  if (stroke.hardness !== undefined) {
    const hardness = Number(stroke.hardness);
    if (Number.isFinite(hardness)) out.hardness = Math.max(0, Math.min(1, hardness));
  }
  if (stroke.shape !== undefined) {
    out.shape = String(stroke.shape).toLowerCase() === "square" ? "square" : "circle";
  }
  return out;
}

export function computeAlphaBoundsAndArea(alpha, width, height) {
  const w = Math.floor(Number(width));
  const h = Math.floor(Number(height));
  const totalPixels = w * h;
  if (!alpha || !Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0 || alpha.length < totalPixels) {
    return { area: 0, box: [0, 0, 0, 0], pixelBounds: null, nonZeroCount: 0, hitCount: 0 };
  }
  const stride = alpha.length >= totalPixels * 4 ? 4 : 1;
  const offset = stride === 4 ? 3 : 0;
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  let nonZeroCount = 0;
  let hitCount = 0;
  let sumAlpha = 0;

  for (let y = 0; y < h; y += 1) {
    const rowBase = y * w;
    for (let x = 0; x < w; x += 1) {
      const a = alpha[(rowBase + x) * stride + offset] || 0;
      if (a > 0) {
        sumAlpha += a / 255;
        nonZeroCount += 1;
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
        if (a > 127) hitCount += 1;
      }
    }
  }

  if (nonZeroCount === 0) {
    return { area: 0, box: [0, 0, 0, 0], pixelBounds: null, nonZeroCount: 0, hitCount: 0 };
  }

  return {
    area: Number((sumAlpha / totalPixels).toFixed(5)),
    box: [
      Number((minX / w).toFixed(4)),
      Number((minY / h).toFixed(4)),
      Number(((maxX - minX + 1) / w).toFixed(4)),
      Number(((maxY - minY + 1) / h).toFixed(4)),
    ],
    pixelBounds: { left: minX, top: minY, right: maxX + 1, bottom: maxY + 1 },
    nonZeroCount,
    hitCount,
  };
}

export function applyBrushStrokeToState({
  state,
  objects = [],
  imageKey = "",
  targetId = null,
  isNew = false,
  remove = false,
  stroke,
  area,
  box,
  nextLabel = null,
}) {
  const prevSelected = Array.isArray(state?.selected) ? [...state.selected] : [];
  const prevAdded = Array.isArray(state?.added) ? [...state.added] : [];
  const baseNext = Number(state?.next) > 0 ? Number(state.next) : prevAdded.length + 1;
  const prevObjects = Array.isArray(objects) ? [...objects] : [];
  const normalizedImageKey = String(imageKey || "");
  const normalizedStroke = normalizePickerStroke(stroke);

  if (!normalizedStroke) {
    return {
      state: { selected: prevSelected, added: prevAdded, next: baseNext },
      objects: prevObjects,
      targetId: targetId ?? null,
      entryId: null,
      createdObject: null,
    };
  }

  const hasArea = Number.isFinite(Number(area));
  const hasBox = Array.isArray(box) && box.length === 4;

  if (!isNew && targetId) {
    const targetKey = String(targetId);
    const existingEraserIndex = prevAdded.findIndex(
      (entry) => entry && entry.id === targetKey && entry.remove && String(entry.id || "").startsWith("e") && entryMatchesImage(entry, normalizedImageKey),
    );
    if (existingEraserIndex >= 0) {
      const existingEraser = prevAdded[existingEraserIndex];
      const nextAdded = prevAdded.map((entry, idx) =>
        idx === existingEraserIndex
          ? { ...entry, strokes: [...(Array.isArray(entry.strokes) ? entry.strokes : []), normalizedStroke] }
          : entry,
      );
      const nextSelected = prevSelected.includes(targetKey) ? prevSelected : [...prevSelected, targetKey];
      const nextObjects = prevObjects.map((obj) =>
        obj.id === targetKey
          ? {
              ...obj,
              ...(hasArea ? { area: Number(area) } : {}),
              ...(hasBox ? { box: [...box] } : {}),
            }
          : obj,
      );
      return {
        state: { selected: nextSelected, added: nextAdded, next: baseNext },
        objects: nextObjects,
        targetId: targetKey,
        entryId: existingEraser.id,
        createdObject: null,
      };
    }

    const entryId = allocateEntryId({ next: baseNext }, "g");
    const editEntry = {
      id: entryId,
      image: normalizedImageKey,
      target: targetKey,
      strokes: [normalizedStroke],
    };
    const nextAdded = [...prevAdded, editEntry];
    const nextObjects = prevObjects.map((obj) =>
      obj.id === targetKey
        ? {
            ...obj,
            edits: Number(obj.edits || 0) + 1,
            ...(hasArea ? { area: Number(area) } : {}),
            ...(hasBox ? { box: [...box] } : {}),
          }
        : obj,
    );
    return {
      state: { selected: prevSelected, added: nextAdded, next: baseNext + 1 },
      objects: nextObjects,
      targetId: targetKey,
      entryId,
      createdObject: null,
    };
  }

  const isRemove = Boolean(remove);
  const prefix = isRemove ? "e" : "b";
  const entryId = targetId && String(targetId).startsWith(prefix) ? String(targetId) : allocateEntryId({ next: baseNext }, prefix);
  const numMatch = entryId.match(/(\d+)$/);
  const nextCounter = Math.max(baseNext + 1, Number(numMatch?.[1] || 0) + 1);
  const newEntry = {
    id: entryId,
    image: normalizedImageKey,
    strokes: [normalizedStroke],
    ...(isRemove ? { remove: true } : {}),
  };
  const createdObject = {
    id: entryId,
    label: nextLabel ? String(nextLabel) : isRemove ? "eraser" : "brush",
    source: "brush",
    entry: entryId,
    score: null,
    remove: isRemove,
    edits: 0,
    area: hasArea ? Number(area) : 0,
    box: hasBox ? [...box] : [0, 0, 0, 0],
    mask_url: null,
  };
  const nextAdded = [...prevAdded.filter((entry) => entry.id !== entryId), newEntry];
  const nextObjects = [...prevObjects.filter((obj) => obj.id !== entryId), createdObject];
  const nextSelected = prevSelected.includes(entryId) ? prevSelected : [...prevSelected, entryId];
  return {
    state: { selected: nextSelected, added: nextAdded, next: nextCounter },
    objects: nextObjects,
    targetId: entryId,
    entryId,
    createdObject,
  };
}

export function getLocalObjectsFromState(state, imageKey = "") {
  const added = Array.isArray(state?.added) ? state.added : [];
  const normalizedImageKey = String(imageKey || "");
  const editCounts = {};
  for (const entry of added) {
    if (!entry || !entry.target || !Array.isArray(entry.strokes) || !entry.strokes.length) continue;
    if (!entryMatchesImage(entry, normalizedImageKey)) continue;
    const targetId = String(entry.target);
    editCounts[targetId] = (editCounts[targetId] || 0) + 1;
  }

  const objects = [];
  for (const entry of added) {
    if (!entry || entry.target || !Array.isArray(entry.strokes) || !entry.strokes.length) continue;
    if (!entryMatchesImage(entry, normalizedImageKey)) continue;
    const entryId = String(entry.id);
    const isRemove = Boolean(entry.remove);
    objects.push({
      id: entryId,
      label: isRemove ? "eraser" : "brush",
      source: "brush",
      entry: entryId,
      score: null,
      remove: isRemove,
      edits: editCounts[entryId] || 0,
      area: 0,
      box: [0, 0, 0, 0],
      mask_url: null,
    });
  }
  return { objects, editCounts };
}

export function collectObjectStrokesForReplay(state, imageKey = "", targetId) {
  if (!targetId) {
    return { baseStrokes: [], editStrokes: [], allStrokes: [], editCount: 0 };
  }
  const added = Array.isArray(state?.added) ? state.added : [];
  const normalizedImageKey = String(imageKey || "");
  const targetKey = String(targetId);
  const baseStrokes = [];
  const editStrokes = [];
  let editCount = 0;

  for (const entry of added) {
    if (!entry || !Array.isArray(entry.strokes) || !entry.strokes.length) continue;
    if (!entryMatchesImage(entry, normalizedImageKey)) continue;
    if (!entry.target && String(entry.id) === targetKey) {
      for (const stroke of entry.strokes) {
        const normalized = normalizePickerStroke(stroke);
        if (normalized) baseStrokes.push(normalized);
      }
    } else if (String(entry.target || "") === targetKey) {
      let validInEntry = 0;
      for (const stroke of entry.strokes) {
        const normalized = normalizePickerStroke(stroke);
        if (normalized) {
          editStrokes.push(normalized);
          validInEntry += 1;
        }
      }
      if (validInEntry > 0) editCount += 1;
    }
  }

  return {
    baseStrokes,
    editStrokes,
    allStrokes: [...baseStrokes, ...editStrokes],
    editCount,
  };
}

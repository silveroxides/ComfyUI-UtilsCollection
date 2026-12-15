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

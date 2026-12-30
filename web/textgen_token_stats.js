import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODE = "UC_TextGenerate";
const EVENT_NAME = "uc.textgen.token_stats";
const PANEL_HEIGHT = 48;
const PANEL_MIN_WIDTH = 240;
const PANEL_PAD_X = 10;
const FONT_BADGE = "600 10px monospace";
const FONT_TEXT = "11px monospace";

const KV_WARN_RATIO = 0.8;
const KV_CRIT_RATIO = 0.95;

const PHASE_STYLES = {
  prefill: { label: "PREFILL", bg: "rgba(90, 155, 230, 0.22)", fg: "#8fc2ff" },
  generating: { label: "GEN", bg: "rgba(90, 181, 122, 0.22)", fg: "#8fe0a8" },
  done: { label: "DONE", bg: "rgba(180, 180, 180, 0.16)", fg: "#cfd6dd" },
  idle: { label: "IDLE", bg: "rgba(180, 180, 180, 0.12)", fg: "#9aa2aa" },
};

let listenerRegistered = false;
let redrawScheduled = false;

function scheduleCanvasRedraw() {
  if (redrawScheduled) return;
  redrawScheduled = true;
  const flush = () => {
    redrawScheduled = false;
    app.graph?.setDirtyCanvas(true, false);
  };
  if (typeof requestAnimationFrame === "function") {
    requestAnimationFrame(flush);
  } else {
    setTimeout(flush, 16);
  }
}

function toFiniteNumber(value, fallback = 0) {
  const num = Number(value);
  return Number.isFinite(num) ? num : fallback;
}

function normalizeStats(raw) {
  if (!raw || typeof raw !== "object") return null;
  const phaseRaw = String(raw.phase ?? "idle").toLowerCase();
  const phase = PHASE_STYLES[phaseRaw]
    ? phaseRaw
    : phaseRaw.startsWith("gen") || phaseRaw === "decode"
      ? "generating"
      : "idle";
  const turnIndex = Math.max(0, Math.floor(toFiniteNumber(raw.turn_index, 0)));
  const turnCount = Math.max(0, Math.floor(toFiniteNumber(raw.turn_count, 0)));
  const prefillTokens = Math.max(0, Math.floor(toFiniteNumber(raw.prefill_tokens, 0)));
  const textTokens = Math.max(0, Math.floor(toFiniteNumber(raw.text_tokens, 0)));
  const visualTokens = Math.max(0, Math.floor(toFiniteNumber(raw.visual_tokens, 0)));
  const generatedTokens = Math.max(0, Math.floor(toFiniteNumber(raw.generated_tokens, 0)));
  const maxLength = Math.max(0, Math.floor(toFiniteNumber(raw.max_length, 0)));
  const kvUsed = Math.max(0, Math.floor(toFiniteNumber(raw.kv_used, 0)));
  const kvCapacity = Math.max(0, Math.floor(toFiniteNumber(raw.kv_capacity, 0)));
  const tokensPerSec = Math.max(0, toFiniteNumber(raw.tokens_per_sec, 0));
  const elapsedS = Math.max(0, toFiniteNumber(raw.elapsed_s, 0));
  const kvRatio = kvCapacity > 0 ? Math.max(0, Math.min(1, kvUsed / kvCapacity)) : 0;

  return {
    phase,
    turnIndex,
    turnCount,
    prefillTokens,
    textTokens,
    visualTokens,
    generatedTokens,
    maxLength,
    kvUsed,
    kvCapacity,
    kvRatio,
    tokensPerSec,
    elapsedS,
  };
}

function isTargetNode(node) {
  return Boolean(node && (node.comfyClass === TARGET_NODE || node.type === TARGET_NODE));
}

function resolveTargetNode(nodeId) {
  const graph = app.graph;
  if (!graph || nodeId == null) return null;

  const direct = graph.getNodeById?.(nodeId);
  if (isTargetNode(direct)) return direct;

  const rawStr = String(nodeId).trim();
  if (!rawStr) return null;

  const asNumber = Number(rawStr);
  if (Number.isFinite(asNumber)) {
    const byNum = graph.getNodeById?.(asNumber);
    if (isTargetNode(byNum)) return byNum;
  }

  const byStr = graph.getNodeById?.(rawStr);
  if (isTargetNode(byStr)) return byStr;

  const nodes = graph._nodes;
  if (!Array.isArray(nodes)) return null;

  const tailStr = rawStr.includes(":") ? rawStr.split(":").pop() : rawStr;
  for (const node of nodes) {
    if (!isTargetNode(node)) continue;
    const idStr = String(node.id);
    if (idStr === rawStr || idStr === tailStr) return node;
  }
  return null;
}

function applyStatsToNode(node, rawStats) {
  if (!node) return;
  const stats = normalizeStats(rawStats);
  if (!stats) return;
  node.__ucTextGenTokenStats = stats;
  scheduleCanvasRedraw();
}

function minimumSizeWithPanel(baseSize) {
  return [
    Math.max(Number(baseSize?.[0]) || 0, PANEL_MIN_WIDTH),
    (Number(baseSize?.[1]) || 0) + PANEL_HEIGHT,
  ];
}

function clampSize(size, minimum, collapsed = false) {
  if (!size || collapsed) return size;
  size[0] = Math.max(size[0], minimum[0]);
  size[1] = Math.max(size[1], minimum[1]);
  return size;
}

function kvBarColor(ratio) {
  if (ratio >= KV_CRIT_RATIO) return "#e05252";
  if (ratio >= KV_WARN_RATIO) return "#e6a23c";
  return "#5ab57a";
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function drawStatsPanel(node, ctx) {
  if (node.flags?.collapsed) return;
  const stats = node.__ucTextGenTokenStats;
  if (!stats) return;

  const width = node.size[0];
  const height = node.size[1];
  const yTop = height - PANEL_HEIGHT;
  const innerW = Math.max(40, width - PANEL_PAD_X * 2);

  ctx.save();

  // Subtle top hairline separator
  ctx.fillStyle = "rgba(255, 255, 255, 0.08)";
  ctx.fillRect(PANEL_PAD_X, yTop, innerW, 1);

  // Row 1: Phase + turn badge (left) and generated tokens + tok/s (right)
  const style = PHASE_STYLES[stats.phase] ?? PHASE_STYLES.idle;
  const turnSuffix = stats.turnIndex > 0
    ? (stats.turnCount > 0 ? ` T${stats.turnIndex}/${stats.turnCount}` : ` T${stats.turnIndex}`)
    : "";
  const badgeText = `${style.label}${turnSuffix}`;

  ctx.font = FONT_BADGE;
  const badgeTextW = ctx.measureText(badgeText).width;
  const badgeW = badgeTextW + 10;
  const badgeH = 14;
  const badgeY = yTop + 5;

  drawRoundedRect(ctx, PANEL_PAD_X, badgeY, badgeW, badgeH, 3);
  ctx.fillStyle = style.bg;
  ctx.fill();

  ctx.fillStyle = style.fg;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(badgeText, PANEL_PAD_X + 5, badgeY + badgeH / 2 + 0.5);

  const tokCountStr = width >= 290 && stats.maxLength > 0
    ? `${stats.generatedTokens}/${stats.maxLength} tok`
    : `${stats.generatedTokens} tok`;
  let genText = tokCountStr;
  if (stats.tokensPerSec > 0) {
    genText = `${tokCountStr} · ${stats.tokensPerSec.toFixed(1)} t/s`;
  } else if (stats.phase === "done" && stats.elapsedS > 0) {
    genText = `${tokCountStr} · ${stats.elapsedS.toFixed(1)}s`;
  }
  ctx.font = FONT_TEXT;
  ctx.fillStyle = "#d0d6dc";
  ctx.textAlign = "right";
  ctx.fillText(genText, width - PANEL_PAD_X, badgeY + badgeH / 2 + 0.5);

  // Row 2: Prefill text vs visual tokens (left) and KV cache ratio (right)
  const row2Y = yTop + 29;
  const prefillText = stats.visualTokens > 0
    ? `In: ${stats.textTokens} txt + ${stats.visualTokens} vis`
    : stats.textTokens > 0
      ? `In: ${stats.textTokens} txt`
      : stats.prefillTokens > 0
        ? `In: ${stats.prefillTokens} tok`
        : "In: 0 txt";
  ctx.fillStyle = "#aeb6be";
  ctx.textAlign = "left";
  ctx.fillText(prefillText, PANEL_PAD_X, row2Y);

  const kvPct = Math.round(stats.kvRatio * 100);
  const kvText = stats.kvCapacity > 0
    ? (width >= 290 ? `KV ${stats.kvUsed}/${stats.kvCapacity} (${kvPct}%)` : `KV ${kvPct}%`)
    : "KV —";
  ctx.fillStyle = stats.kvRatio >= KV_CRIT_RATIO ? "#e05252" : stats.kvRatio >= KV_WARN_RATIO ? "#e6a23c" : "#aeb6be";
  ctx.textAlign = "right";
  ctx.fillText(kvText, width - PANEL_PAD_X, row2Y);

  // Row 3: KV cache progress bar
  const barY = height - 10;
  const barH = 5;
  drawRoundedRect(ctx, PANEL_PAD_X, barY, innerW, barH, 2.5);
  ctx.fillStyle = "rgba(255, 255, 255, 0.12)";
  ctx.fill();

  if (stats.kvRatio > 0) {
    const fillW = Math.max(barH, Math.round(innerW * stats.kvRatio));
    drawRoundedRect(ctx, PANEL_PAD_X, barY, Math.min(innerW, fillW), barH, 2.5);
    ctx.fillStyle = kvBarColor(stats.kvRatio);
    ctx.fill();
  }

  ctx.restore();
}

app.registerExtension({
  name: "UtilsCollection.TextGenTokenStats",
  setup() {
    if (listenerRegistered) return;
    listenerRegistered = true;
    api.addEventListener(EVENT_NAME, (event) => {
      const detail = event?.detail;
      if (!detail || typeof detail !== "object") return;
      const node = resolveTargetNode(detail.node_id);
      if (!node) return;
      applyStatsToNode(node, detail);
    });
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== TARGET_NODE) return;

    const computeSize = nodeType.prototype.computeSize;
    nodeType.prototype.computeSize = function () {
      const base = computeSize?.apply(this, arguments) ?? [PANEL_MIN_WIDTH, 0];
      return minimumSizeWithPanel(base);
    };

    const onResize = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function (size) {
      const result = onResize?.apply(this, arguments);
      clampSize(size ?? this.size, this.computeSize(), Boolean(this.flags?.collapsed));
      return result;
    };

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      this.__ucTextGenTokenStats = null;
      const minimum = this.computeSize();
      this.setSize([
        Math.max(this.size[0], minimum[0]),
        Math.max(this.size[1], minimum[1]),
      ]);
      return result;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const stats = message?.uc_textgen_token_stats?.[0];
      if (stats) applyStatsToNode(this, stats);
    };

    const onDrawForeground = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (ctx) {
      onDrawForeground?.apply(this, arguments);
      drawStatsPanel(this, ctx);
    };

    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      this.__ucTextGenTokenStats = null;
      return onRemoved?.apply(this, arguments);
    };
  },
});

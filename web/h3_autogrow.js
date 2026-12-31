import { app } from "../../scripts/app.js";

const NODE_IDS = new Set([
  "UC_AdvancedMiniMaxH3ImageToVideo",
  "UC_AdvancedMiniMaxH3RefMediaImageToVideo",
  "UC_MiniMaxH3ReferenceMedia",
  "UC_MiniMaxH3ClipContinuationEncoder",
  "UC_AdvMiniMaxH3ImageToVideoTokenFusion",
  "UC_AdvMiniMaxH3ImageToVideoTemporalFusion",
  "UC_AdvMiniMaxH3ImageToVideoTemporalTokenFusion",
  "UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion",
  "UC_VisualFusionImages",
]);

const TEXTGEN_NODE_ID = "UC_TextGenerate";

const GROUPS = [
  ["reference_images", "reference_image_"],
  ["fusion_images", "fusion_image_"],
  ["reference_videos", "reference_video_"],
  ["reference_video_audios", "reference_video_audio_"],
  ["reference_audios", "reference_audio_"],
];

const TEXTGEN_GROUPS = [
  ["videos", "video_"],
  ["audios", "audio_"],
  ["image_inputs", "image_"],
];

function isDynamicTextGenInputName(name) {
  return TEXTGEN_GROUPS.some(([group]) => name === group || name.startsWith(`${group}.`));
}

export function stripGhostConfigureTailInputs(node, info) {
  if (!Array.isArray(info?.inputs) || !Array.isArray(node?.inputs)) return false;
  if (node.inputs.length <= info.inputs.length) return false;
  const infoNames = new Set(info.inputs.map((input) => input?.name).filter((name) => typeof name === "string"));
  let removed = false;
  for (let index = node.inputs.length - 1; index >= info.inputs.length; index -= 1) {
    const name = node.inputs[index]?.name;
    if (typeof name === "string" && (infoNames.has(name) || isDynamicTextGenInputName(name))) {
      node.inputs.splice(index, 1);
      removed = true;
    }
  }
  return removed;
}

function deduplicateAutogrowSlots(node, groups) {
  const byName = new Map();
  node.inputs.forEach((input, index) => {
    const name = input?.name;
    if (typeof name !== "string") return;
    if (!groups.some(([group]) => name === group || name.startsWith(`${group}.`))) return;
    const connected = input.link != null || Boolean(node.isInputConnected?.(index));
    const list = byName.get(name) ?? [];
    list.push({ index, connected });
    byName.set(name, list);
  });
  const toRemove = [];
  for (const entries of byName.values()) {
    if (entries.length <= 1) continue;
    if (entries.some((entry) => entry.connected)) {
      for (const entry of entries) {
        if (!entry.connected) toRemove.push(entry.index);
      }
    } else {
      for (let i = 1; i < entries.length; i += 1) {
        toRemove.push(entries[i].index);
      }
    }
  }
  toRemove.sort((a, b) => b - a);
  for (const index of toRemove) {
    node.removeInput(index);
  }
  return toRemove.length > 0;
}

function trimAutogrowInputs(node, groups, { requireComfyDynamic = true, deduplicate = false } = {}) {
  if (!Array.isArray(node?.inputs)) return false;
  let removed = deduplicate ? deduplicateAutogrowSlots(node, groups) : false;
  for (const [group, prefix] of groups) {
    if (requireComfyDynamic && !node.comfyDynamic?.autogrow?.[group]) continue;
    const start = `${group}.${prefix}`;
    const slots = node.inputs.flatMap((input, index) => {
      if (typeof input?.name !== "string" || !input.name.startsWith(start)) return [];
      const suffix = input.name.slice(start.length);
      if (!/^[1-9]\d*$/.test(suffix)) return [];
      const connected = input.link != null || Boolean(node.isInputConnected?.(index));
      return [{ index, ordinal: Number(suffix), connected }];
    });
    if (slots.length === 0) continue;
    const next = 1 + Math.max(0, ...slots.filter((slot) => slot.connected).map((slot) => slot.ordinal));
    let keptPlaceholder = false;
    for (const slot of slots.reverse()) {
      if (slot.connected) continue;
      if (slot.ordinal === next && !keptPlaceholder) {
        keptPlaceholder = true;
        continue;
      }
      node.removeInput(slot.index);
      removed = true;
    }
  }
  if (removed) {
    const [width, height] = node.computeSize();
    node.setSize([Math.max(node.size[0], width), height]);
    node.graph?.setDirtyCanvas?.(true, true);
  }
  return removed;
}

export function trimH3AutogrowInputs(node) {
  return trimAutogrowInputs(node, GROUPS, { requireComfyDynamic: true, deduplicate: false });
}

export function trimTextGenerateAutogrowInputs(node) {
  return trimAutogrowInputs(node, TEXTGEN_GROUPS, { requireComfyDynamic: false, deduplicate: true });
}

app.registerExtension({
  name: "ComfyUI.UtilsCollection.H3Autogrow",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== TEXTGEN_NODE_ID && nodeType?.comfyClass !== TEXTGEN_NODE_ID) return;
    const origConfigure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (info) {
      stripGhostConfigureTailInputs(this, info);
      return origConfigure?.apply(this, arguments);
    };
  },
  loadedGraphNode(node) {
    if (NODE_IDS.has(node.comfyClass) || NODE_IDS.has(node.type)) {
      trimH3AutogrowInputs(node);
    } else if (node.comfyClass === TEXTGEN_NODE_ID || node.type === TEXTGEN_NODE_ID) {
      trimTextGenerateAutogrowInputs(node);
    }
  },
});

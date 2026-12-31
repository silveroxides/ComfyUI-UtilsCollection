export const DEFAULT_BACKGROUND_MODEL = "birefnet_hr";

const BACKGROUND_MODEL_ORDER = ["birefnet_hr", "birefnet", "birefnet_fast", "birefnet_camo", "lucida"];

export function normalizeBackgroundModel(value) {
  return BACKGROUND_MODEL_ORDER.includes(value) ? value : DEFAULT_BACKGROUND_MODEL;
}

export function toggleBackgroundModel(value) {
  const current = normalizeBackgroundModel(value);
  const index = BACKGROUND_MODEL_ORDER.indexOf(current);
  return BACKGROUND_MODEL_ORDER[(index + 1) % BACKGROUND_MODEL_ORDER.length];
}

export function backgroundModelAppearance(value) {
  const normalized = normalizeBackgroundModel(value);
  if (normalized === "lucida") {
    return {
      text: "Lucida",
      border: "rgba(255,120,205,.85)",
      background: "rgba(158,38,119,.90)",
    };
  }
  if (normalized === "birefnet_camo") {
    return {
      text: "BiRefNet Camo",
      border: "rgba(235,195,92,.85)",
      background: "rgba(138,104,28,.90)",
    };
  }
  if (normalized === "birefnet_fast") {
    return {
      text: "BiRefNet Fast",
      border: "rgba(92,230,115,.85)",
      background: "rgba(32,122,48,.90)",
    };
  }
  if (normalized === "birefnet") {
    return {
      text: "BiRefNet v2",
      border: "rgba(101,201,255,.8)",
      background: "rgba(25,105,145,.88)",
    };
  }
  return {
    text: "BiRefNet HR",
    border: "rgba(115,245,195,.85)",
    background: "rgba(20,128,96,.90)",
  };
}

import assert from "node:assert/strict";
import test from "node:test";

import {
  backgroundModelAppearance,
  normalizeBackgroundModel,
  toggleBackgroundModel,
} from "../web/background_model_selection.js";

test("background-removal selection defaults to BiRefNet HR and toggles 3-way", () => {
  assert.equal(normalizeBackgroundModel(undefined), "birefnet_hr");
  assert.equal(normalizeBackgroundModel("unknown"), "birefnet_hr");
  assert.equal(toggleBackgroundModel("birefnet_hr"), "birefnet");
  assert.equal(toggleBackgroundModel("birefnet"), "lucida");
  assert.equal(toggleBackgroundModel("lucida"), "birefnet_hr");
});

test("background-removal selection exposes HR, BiRefNet, and Lucida button states", () => {
  const birefnetHr = backgroundModelAppearance("birefnet_hr");
  const birefnet = backgroundModelAppearance("birefnet");
  const lucida = backgroundModelAppearance("lucida");
  assert.equal(birefnetHr.text, "BiRefNet HR");
  assert.match(birefnetHr.border, /115,245,195/);
  assert.equal(birefnet.text, "BiRefNet");
  assert.match(birefnet.border, /101,201,255/);
  assert.equal(lucida.text, "Lucida");
  assert.match(lucida.border, /255,120,205/);
});

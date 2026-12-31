import assert from "node:assert/strict";
import test from "node:test";

import {
  backgroundModelAppearance,
  normalizeBackgroundModel,
  toggleBackgroundModel,
} from "../web/background_model_selection.js";

test("background-removal selection defaults to BiRefNet HR and toggles 5-way", () => {
  assert.equal(normalizeBackgroundModel(undefined), "birefnet_hr");
  assert.equal(normalizeBackgroundModel("unknown"), "birefnet_hr");
  assert.equal(normalizeBackgroundModel("birefnet_fast"), "birefnet_fast");
  assert.equal(normalizeBackgroundModel("birefnet_camo"), "birefnet_camo");
  assert.equal(toggleBackgroundModel("birefnet_hr"), "birefnet");
  assert.equal(toggleBackgroundModel("birefnet"), "birefnet_fast");
  assert.equal(toggleBackgroundModel("birefnet_fast"), "birefnet_camo");
  assert.equal(toggleBackgroundModel("birefnet_camo"), "lucida");
  assert.equal(toggleBackgroundModel("lucida"), "birefnet_hr");
});

test("background-removal selection exposes HR, BiRefNet v2, Fast, Camo, and Lucida button states", () => {
  const birefnetHr = backgroundModelAppearance("birefnet_hr");
  const birefnet = backgroundModelAppearance("birefnet");
  const birefnetFast = backgroundModelAppearance("birefnet_fast");
  const birefnetCamo = backgroundModelAppearance("birefnet_camo");
  const lucida = backgroundModelAppearance("lucida");
  assert.equal(birefnetHr.text, "BiRefNet HR");
  assert.match(birefnetHr.border, /115,245,195/);
  assert.equal(birefnet.text, "BiRefNet v2");
  assert.match(birefnet.border, /101,201,255/);
  assert.equal(birefnetFast.text, "BiRefNet Fast");
  assert.match(birefnetFast.border, /92,230,115/);
  assert.equal(birefnetCamo.text, "BiRefNet Camo");
  assert.match(birefnetCamo.border, /235,195,92/);
  assert.equal(lucida.text, "Lucida");
  assert.match(lucida.border, /255,120,205/);
});

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/h3_autogrow.js", import.meta.url), "utf8")
  .replace('import { app } from "../../scripts/app.js";',
    "const app = { registerExtension(extension) { globalThis.h3AutogrowExtension = extension; } };");
const { stripGhostConfigureTailInputs, trimH3AutogrowInputs, trimTextGenerateAutogrowInputs } = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

function nodeWithInputs(inputs) {
  return {
    inputs: inputs.map(([name, connected]) => ({ name, link: connected ? 1 : null })),
    comfyDynamic: { autogrow: { reference_images: {}, fusion_images: {} } },
    size: [220, 400],
    removeInput(index) { this.inputs.splice(index, 1); },
    computeSize() { return [180, 30 + this.inputs.length * 20]; },
    setSize(size) { this.size = size; },
  };
}

test("workflow load keeps connections and one empty H3 socket per group", () => {
  const node = nodeWithInputs([
    ["clip", true],
    ["reference_images.reference_image_1", false],
    ["fusion_images.fusion_image_1", true],
    ["fusion_images.fusion_image_2", true],
    ["fusion_images.fusion_image_2", false],
    ["fusion_images.fusion_image_3", false],
    ["fusion_images.fusion_image_3", false],
    ["fusion_images.fusion_image_4", false],
  ]);
  node.type = "UC_AdvancedMiniMaxH3ImageToVideo";

  globalThis.h3AutogrowExtension.loadedGraphNode(node);
  assert.deepEqual(node.inputs.map((input) => [input.name, input.link != null]), [
    ["clip", true],
    ["reference_images.reference_image_1", false],
    ["fusion_images.fusion_image_1", true],
    ["fusion_images.fusion_image_2", true],
    ["fusion_images.fusion_image_3", false],
  ]);
  assert.equal(trimH3AutogrowInputs(node), false);
});

test("UC_TextGenerate configure splices ghost dynamic and duplicate tail inputs without removeInput", () => {
  class FakeTextGenNode {
    constructor(inputs) {
      this.inputs = inputs;
      this.removeCalls = 0;
    }

    removeInput(index) {
      this.removeCalls += 1;
      this.inputs.splice(index, 1);
    }

    configure(info) {
      this.configuredCount = info.inputs.length;
    }
  }

  globalThis.h3AutogrowExtension.beforeRegisterNodeDef(FakeTextGenNode, { name: "UC_TextGenerate" });

  const info = {
    inputs: [
      { name: "clip", link: 1 },
      { name: "image_inputs.image_1", link: 2 },
    ],
  };
  const node = new FakeTextGenNode([
    { name: "clip", link: 1 },
    { name: "image_inputs.image_1", link: 2 },
    { name: "kv_cache_capacity", link: null },
    { name: "clip", link: null },
    { name: "videos.video_1", link: null },
    { name: "audios.audio_1", link: null },
    { name: "image_inputs.image_2", link: null },
    { name: "image_inputs", link: null },
  ]);

  node.configure(info);
  assert.equal(node.removeCalls, 0);
  assert.equal(node.configuredCount, 2);
  assert.deepEqual(node.inputs, [
    { name: "clip", link: 1 },
    { name: "image_inputs.image_1", link: 2 },
    { name: "kv_cache_capacity", link: null },
  ]);
  assert.equal(stripGhostConfigureTailInputs(node, info), false);
});

test("UC_TextGenerate workflow load deduplicates ghost Autogrow slots and trims trailing placeholders", () => {
  const node = nodeWithInputs([
    ["clip", true],
    ["image_inputs", false],
    ["image_inputs", false],
    ["image_inputs.image_1", true],
    ["image_inputs.image_1", false],
    ["image_inputs.image_2", false],
    ["image_inputs.image_2", false],
    ["image_inputs.image_3", false],
    ["videos.video_1", false],
    ["videos.video_2", false],
  ]);
  node.comfyDynamic = undefined;
  node.type = "UC_TextGenerate";

  globalThis.h3AutogrowExtension.loadedGraphNode(node);
  assert.deepEqual(node.inputs.map((input) => [input.name, input.link != null]), [
    ["clip", true],
    ["image_inputs", false],
    ["image_inputs.image_1", true],
    ["image_inputs.image_2", false],
    ["videos.video_1", false],
  ]);
  assert.equal(trimTextGenerateAutogrowInputs(node), false);
});

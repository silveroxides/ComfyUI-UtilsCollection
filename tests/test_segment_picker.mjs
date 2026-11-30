import test from "node:test";
import assert from "node:assert/strict";

import {
  hitTestObjects,
  parsePickerState,
  partitionPaintStrokes,
  resolveBrushTarget,
  serializePickerState,
} from "../web/segment_picker_model.js";

test("segment picker model handles state, hit testing, brush targeting, and stroke splitting", () => {
  const parsed = parsePickerState('{"selected":["a1","a1"],"added":[{"id":"t1","text":"hat"}],"next":4}');
  assert.deepEqual(parsed.selected, ["a1"]);
  assert.equal(parsed.next, 4);
  assert.equal(serializePickerState(parsed), '{"selected":["a1"],"added":[{"id":"t1","text":"hat"}],"next":4}');

  const hitLarge = new Uint8Array(100).fill(1);
  const hitSmall = new Uint8Array(100).fill(0);
  hitSmall[22] = 1;
  const loadedMasks = new Map([
    ["a1", { w: 10, h: 10, hit: hitLarge }],
    ["a2", { w: 10, h: 10, hit: hitSmall }],
  ]);
  const objects = [
    { id: "a1", area: 0.9, box: [0, 0, 1, 1], remove: false },
    { id: "a2", area: 0.01, box: [0.2, 0.2, 0.1, 0.1], remove: false },
  ];

  assert.equal(hitTestObjects(objects, 0.25, 0.25, loadedMasks), "a2");
  assert.equal(resolveBrushTarget({ r: 0.02, pts: [[0.25, 0.25]] }, objects, ["a1", "a2"], loadedMasks), "a2");
  assert.equal(resolveBrushTarget({ r: 0.02, pts: [[0.8, 0.8]] }, objects, ["a2"], loadedMasks), "a2");

  const split = partitionPaintStrokes(
    [
      { r: 0.02, pts: [[0.1, 0.1]] },
      { r: 0.02, pts: [[0.2, 0.2]], erase: true },
    ],
    false,
  );
  assert.equal(split.keep.length, 2);
  assert.equal(split.keep[1].erase, true);
  assert.equal(split.cut.length, 1);
  assert.equal(split.cut[0].erase, undefined);
});

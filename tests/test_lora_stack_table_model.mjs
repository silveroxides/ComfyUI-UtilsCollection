import test from "node:test";
import assert from "node:assert/strict";
import {
  parseFlatState,
  serializeFlatState,
  parseLegacyStackRows,
  addRow,
  moveRow,
  patchRow,
  removeRow,
  DEFAULT_STRENGTH,
  STRENGTH_MIN,
  STRENGTH_MAX,
} from "../web/lora_stack_table_model.js";

// Contract test for the pure LoRA-stack table model. The flat JSON shape it
// parses/serializes is what the lora_stack_state widget holds and what the
// backend's parse_lora_stack_config walks, so the round-trip and the strength
// clamping are the external contract the DOM view (and the backend) rely on.
test("lora stack model round-trips flat JSON state and clamps strength edits", () => {
  const state = JSON.stringify([
    { lora_name: "h3/a.safetensors", strength: 0.7, enabled: true },
    { lora_name: "h3/b.safetensors", strength: 999, enabled: "false" },
    { lora_name: "   ", strength: 0.5 },
  ]);

  const rows = parseFlatState(state);
  assert.equal(rows.length, 2);
  assert.deepEqual(rows[0], { lora_name: "h3/a.safetensors", strength: 0.7, enabled: true });
  assert.equal(rows[1].lora_name, "h3/b.safetensors");
  assert.equal(rows[1].strength, STRENGTH_MAX);
  assert.equal(rows[1].enabled, false);

  // Round-trip back to the widget string and re-parse identically.
  const back = serializeFlatState(rows);
  assert.deepEqual(parseFlatState(back), rows);

  // Empty stack serializes to an empty JSON array; garbage parses to none.
  assert.equal(serializeFlatState([]), "[]");
  assert.deepEqual(parseFlatState("not json"), []);
  assert.deepEqual(parseFlatState(""), []);

  // Strength edits clamp to the schema bounds and fall back on garbage.
  assert.equal(patchRow(rows, 0, { strength: -500 })[0].strength, STRENGTH_MIN);
  assert.equal(patchRow(rows, 0, { strength: 500 })[0].strength, STRENGTH_MAX);
  assert.equal(patchRow(rows, 0, { strength: Number.NaN })[0].strength, DEFAULT_STRENGTH);

  // Structural edits respect bounds and the max-row cap.
  assert.equal(removeRow(rows, 99).length, 2);
  assert.equal(moveRow(rows, 0, 1)[0].lora_name, "h3/b.safetensors");
  const full = Array.from({ length: 15 }, (_, i) => ({ lora_name: `x${i}`, strength: 1, enabled: true }));
  assert.equal(addRow(full, "y").length, 15);
});

// The legacy nested DynamicCombo shape is what existing users' saved workflows
// carry (dotted add_lora.* keys in widgets_values_named). The onConfigure
// migration relies on this to recover their stacks across the schema change.
test("legacy nested add_lora.* widgets_values_named migrates to flat rows", () => {
  // Shape lifted from a real pre-migration workflow (Two-Stage Turbo.json).
  const named = {
    add_lora: "True",
    "add_lora.lora_name": "h3/combat/Bunny_weapon_combatV1.safetensors",
    "add_lora.strength_model": 0.5,
    "add_lora.enabled": true,
    "add_lora.add_lora_2": "True",
    "add_lora.add_lora_2.lora_name": "h3/combat/Motion_Repair_V2.safetensors",
    "add_lora.add_lora_2.strength_model": 0.2,
    "add_lora.add_lora_2.enabled": true,
    "add_lora.add_lora_2.add_lora_3": "False",
  };

  const rows = parseLegacyStackRows(named);
  assert.equal(rows.length, 2);
  assert.deepEqual(rows[0], { lora_name: "h3/combat/Bunny_weapon_combatV1.safetensors", strength: 0.5, enabled: true });
  assert.deepEqual(rows[1], { lora_name: "h3/combat/Motion_Repair_V2.safetensors", strength: 0.2, enabled: true });

  // Migrated rows feed straight into the flat serializer the widget holds.
  assert.deepEqual(parseFlatState(serializeFlatState(rows)), rows);

  // A disabled row is still recovered, flagged enabled=false; the walk only
  // stops on a False combo, not on a disabled row.
  const disabledSecond = { ...named, "add_lora.add_lora_2.enabled": "false" };
  const withDisabled = parseLegacyStackRows(disabledSecond);
  assert.equal(withDisabled.length, 2);
  assert.equal(withDisabled[1].enabled, false);

  // Top level off, non-legacy data, and empty input all yield null.
  assert.equal(parseLegacyStackRows({ ...named, add_lora: "False" }), null);
  assert.equal(parseLegacyStackRows({ lora_stack_state: "[]" }), null);
  assert.equal(parseLegacyStackRows(null), null);
  assert.equal(parseLegacyStackRows({}), null);

  // Strength clamps through the same bounds as flat edits.
  const clamped = parseLegacyStackRows({ ...named, "add_lora.strength_model": 999 });
  assert.equal(clamped[0].strength, STRENGTH_MAX);
});
// @ts-check
/**
 * Pure model for the UC_LoraStackLoaderModelOnly table UI.
 *
 * The node's source of truth is the "lora_stack_state" STRING widget, which
 * holds a JSON array of {lora_name, strength, enabled} rows. This module
 * converts between that serialized form and a flat row list for the DOM
 * table, and back. Mirrors helpers/loader_helpers.py::parse_lora_stack_config
 * on the backend. No DOM access here — see lora_stack_table.js.
 */

/**
 * @typedef {Object} LoraStackRow
 * @property {string} lora_name
 * @property {number} strength
 * @property {boolean} enabled
 */

const DEFAULT_STRENGTH = 1.0;
const STRENGTH_MIN = -100.0;
const STRENGTH_MAX = 100.0;
const STRENGTH_STEP = 0.01;
// Matches the backend's LORA_STACK_MAX_ROWS.
const MAX_ROWS = 15;

/** @param {any} value */
const truthy = (value) => {
  if (typeof value === "boolean") return value;
  if (typeof value === "string") return value.trim().toLowerCase() !== "false" && value.trim() !== "";
  return Boolean(value);
};

/** @param {any} value */
const clampStrength = (value) => {
  const num = Number(value);
  if (!Number.isFinite(num)) return DEFAULT_STRENGTH;
  return Math.min(STRENGTH_MAX, Math.max(STRENGTH_MIN, num));
};

/**
 * Parse the serialized lora_stack_state value into a flat row list. Tolerates
 * a JSON string, a bare array, or a single object; skips entries without a
 * LoRA name, clamps strength, and coerces enabled. Mirrors the backend's
 * parse_lora_stack_config so both sides accept the same text.
 *
 * @param {any} value Value of the "lora_stack_state" widget.
 * @returns {LoraStackRow[]}
 */
export function parseFlatState(value) {
  /** @type {any[]} */
  let rows = [];
  if (typeof value === "string") {
    const text = value.trim();
    if (!text) return [];
    try {
      const parsed = JSON.parse(text);
      rows = Array.isArray(parsed) ? parsed : parsed && typeof parsed === "object" ? [parsed] : [];
    } catch {
      return [];
    }
  } else if (Array.isArray(value)) {
    rows = value;
  } else if (value && typeof value === "object") {
    rows = [value];
  }

  /** @type {LoraStackRow[]} */
  const out = [];
  for (const raw of rows.slice(0, MAX_ROWS)) {
    if (!raw || typeof raw !== "object") continue;
    const loraName = raw.lora_name;
    if (!loraName || !String(loraName).trim()) continue;
    const strengthRaw = raw.strength ?? raw.strength_model ?? DEFAULT_STRENGTH;
    out.push({
      lora_name: String(loraName).trim(),
      strength: clampStrength(strengthRaw),
      enabled: raw.enabled === undefined ? true : truthy(raw.enabled),
    });
  }
  return out;
}

/**
 * Serialize a flat row list into the lora_stack_state JSON string. Entries
 * without a LoRA name are dropped; strength is clamped.
 *
 * @param {LoraStackRow[]} rows
 * @returns {string}
 */
export function serializeFlatState(rows) {
  const clean = (Array.isArray(rows) ? rows : [])
    .filter((row) => row && row.lora_name && String(row.lora_name).trim())
    .slice(0, MAX_ROWS)
    .map((row) => ({
      lora_name: String(row.lora_name).trim(),
      strength: clampStrength(row.strength),
      enabled: Boolean(row.enabled),
    }));
  return JSON.stringify(clean);
}

/**
 * Migrate a legacy nested DynamicCombo stack. Workflows saved before the flat
 * format serialized the stack as dotted "add_lora.*" keys in widgets_values_named
 * (add_lora, add_lora.lora_name, add_lora.add_lora_2.lora_name, ...). Walk that
 * structure and return flat rows, or null when the data is not in the legacy
 * format. Used by the view's onConfigure migration so existing users keep their
 * stacks across the schema change.
 *
 * @param {any} widgetsValuesNamed Value of the node's widgets_values_named.
 * @returns {LoraStackRow[]|null}
 */
export function parseLegacyStackRows(widgetsValuesNamed) {
  if (!widgetsValuesNamed || typeof widgetsValuesNamed !== "object") return null;
  const keys = Object.keys(widgetsValuesNamed);
  if (!keys.some((k) => k === "add_lora" || k.startsWith("add_lora."))) return null;

  /** @type {LoraStackRow[]} */
  const rows = [];
  let comboKey = "add_lora";
  for (let level = 1; level <= MAX_ROWS; level += 1) {
    const comboValue = widgetsValuesNamed[comboKey];
    if (comboValue === undefined || String(comboValue).trim().toLowerCase() !== "true") break;

    const loraName = widgetsValuesNamed[`${comboKey}.lora_name`];
    if (loraName !== undefined && String(loraName).trim()) {
      const strengthRaw = widgetsValuesNamed[`${comboKey}.strength_model`] ?? widgetsValuesNamed[`${comboKey}.strength`];
      const enabledRaw = widgetsValuesNamed[`${comboKey}.enabled`];
      rows.push({
        lora_name: String(loraName).trim(),
        strength: clampStrength(strengthRaw ?? DEFAULT_STRENGTH),
        enabled: enabledRaw === undefined ? true : truthy(enabledRaw),
      });
    }

    comboKey = `${comboKey}.add_lora_${level + 1}`;
  }
  return rows.length > 0 ? rows : null;
}

/**
 * Add a blank row at the end of the stack, respecting MAX_ROWS.
 * @param {LoraStackRow[]} rows
 * @param {string} [defaultLoraName]
 * @returns {LoraStackRow[]} New array; unchanged when the stack is full.
 */
export function addRow(rows, defaultLoraName = "") {
  if (rows.length >= MAX_ROWS) return [...rows];
  return [...rows, { lora_name: defaultLoraName, strength: DEFAULT_STRENGTH, enabled: true }];
}

/**
 * Remove the row at the given index. Remove is never enable-gated.
 * @param {LoraStackRow[]} rows
 * @param {number} index
 * @returns {LoraStackRow[]}
 */
export function removeRow(rows, index) {
  if (index < 0 || index >= rows.length) return [...rows];
  return rows.filter((_, i) => i !== index);
}

/**
 * Move the row at `fromIndex` to `toIndex`.
 * @param {LoraStackRow[]} rows
 * @param {number} fromIndex
 * @param {number} toIndex
 * @returns {LoraStackRow[]}
 */
export function moveRow(rows, fromIndex, toIndex) {
  if (fromIndex === toIndex) return [...rows];
  if (fromIndex < 0 || fromIndex >= rows.length) return [...rows];
  const target = Math.min(rows.length - 1, Math.max(0, toIndex));
  const next = [...rows];
  const [moved] = next.splice(fromIndex, 1);
  next.splice(target, 0, moved);
  return next;
}

/**
 * Update one field of one row.
 * @param {LoraStackRow[]} rows
 * @param {number} index
 * @param {Partial<LoraStackRow>} patch
 * @returns {LoraStackRow[]}
 */
export function patchRow(rows, index, patch) {
  if (index < 0 || index >= rows.length) return [...rows];
  const next = [...rows];
  next[index] = { ...next[index], ...patch };
  if ("strength" in patch) next[index].strength = clampStrength(next[index].strength);
  if ("enabled" in patch) next[index].enabled = truthy(next[index].enabled);
  return next;
}

export { DEFAULT_STRENGTH, STRENGTH_MIN, STRENGTH_MAX, STRENGTH_STEP, MAX_ROWS };
// @ts-check
/**
 * DOM table UI for UC_LoraStackLoaderModelOnly.
 *
 * Renders the LoRA stack as a compact table:
 *   [grip | enable | LoRA name | strength | stepper | remove]
 * The node's source of truth is the flat "lora_stack_state" STRING widget,
 * which holds a JSON array of {lora_name, strength, enabled} rows. This view
 * reads and writes that widget through lora_stack_table_model.js. The widget
 * is a hidden state holder (repo pattern: computeSize [0,-4], draw noop,
 * element hidden); the DOM table is the only visible control.
 */
import { app } from "../../scripts/app.js";
import { STAGED_INPUT_STYLE, bindHoldRepeat } from "./staged_editor_controls.js";
import {
  DEFAULT_STRENGTH,
  STRENGTH_MIN,
  STRENGTH_MAX,
  STRENGTH_STEP,
  addRow,
  moveRow,
  patchRow,
  removeRow,
  parseFlatState,
  parseLegacyStackRows,
  serializeFlatState,
} from "./lora_stack_table_model.js";

const NODE_TYPE = "UC_LoraStackLoaderModelOnly";
const ACTIVE_INSTANCES = new WeakMap();

const ROW_HEIGHT = 34;
const ROW_GAP = 2;
// Matches the button height so the bar adds no vertical slack; the only
// bottom margin is the root's 4px padding, equal to the left edge.
const ADD_BAR_HEIGHT = 24;
// Title bar + body padding above the DOM widget. Measured from the DOM on
// first layout; this is only the fallback when measurement is unavailable.
const NODE_CHROME_FALLBACK = 64;

const GRIP_GLYPH = "⋮⋮";
const REMOVE_GLYPH = "✕";

// The flat JSON state widget that owns the stack rows.
const STATE_WIDGET_NAME = "lora_stack_state";

/**
 * Decimal places for strength rendering, mirroring the native float widget:
 * the "Float widget rounding decimal places" setting when set, otherwise the
 * native auto derivation from the step (0.01 -> 2). Read per render because
 * the setting requires a page reload to take effect.
 * @returns {number}
 */
const floatPrecision = () => {
  const setting = app.ui?.settings?.getSettingValue?.("Comfy.FloatRoundingPrecision");
  if (Number.isFinite(setting) && setting > 0) return setting;
  return Math.max(0, -Math.floor(Math.log10(STRENGTH_STEP)));
};

/** @param {number} value */
const formatStrength = (value) => Number(value).toFixed(floatPrecision());

const el = (/** @type {string} */ tag, /** @type {any} */ style = {}, /** @type {any} */ attrs = {}) => {
  const node = document.createElement(tag);
  Object.assign(node.style, style);
  Object.assign(node, attrs);
  return node;
};

/**
 * Find the flat JSON state widget on the node.
 * @param {any} node
 * @returns {any|undefined}
 */
function findStateWidget(node) {
  return (node.widgets ?? []).find((/** @type {any} */ w) => w?.name === STATE_WIDGET_NAME);
}

/**
 * Remove the phantom lora_stack_state input slot. The frontend creates a
 * connectable slot for every widget-backed input regardless of socketless,
 * and the drop hit-test walks node.inputs in index order, so the slot sits
 * between model and stack_config and steals drops aimed at stack_config.
 * The widget stays the serialized source of truth; only the slot is removed.
 * @param {any} node
 * @returns {boolean} whether a slot was removed
 */
function removeStateSlot(node) {
  const index = (node.inputs ?? []).findIndex((/** @type {any} */ s) => s?.name === STATE_WIDGET_NAME);
  if (index < 0) return false;
  node.removeInput(index);
  return true;
}

/** @type {Promise<string[]> | null} */
let loraOptionsPromise = null;

/**
 * Fetch the available LoRA file list from ComfyUI core's /models/loras
 * endpoint (the same folder listing the old DynamicCombo options came
 * from). The backend rescans the loras folder on every request, so the
 * list is never cached across picker opens: every focus re-fetches, and
 * LoRAs added or removed since the last fetch appear without a page
 * reload. Concurrent callers share one in-flight request; a failed fetch
 * degrades to an empty list and is not cached, so a later focus retries.
 * @returns {Promise<string[]>}
 */
function loadLoraOptions() {
  if (!loraOptionsPromise) {
    loraOptionsPromise = fetch("/models/loras")
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error("loras list unavailable"))))
      .then((data) => (Array.isArray(data) ? data.filter((opt) => typeof opt === "string") : []))
      .catch(() => [])
      .finally(() => {
        // Settle-and-clear: the next picker open re-fetches the current
        // backend list instead of reusing a stale session cache.
        loraOptionsPromise = null;
      });
  }
  return loraOptionsPromise;
}

class LoraStackTableController {
  /** @param {any} node */
  constructor(node) {
    this.node = node;
    /** @type {import("./lora_stack_table_model.js").LoraStackRow[]} */
    this.rows = [];
    /** @type {string[]} */
    this.loraOptions = [];
    this.layoutMinHeight = 0;
    this.lastAppliedSize = null;
    this.applyingLayoutSize = false;
    this.disposed = false;
    this.chromeHeight = 0;

    this.root = el("div", {
      boxSizing: "border-box",
      display: "flex",
      flexDirection: "column",
      gap: `${ROW_GAP}px`,
      padding: "4px",
      width: "100%",
      pointerEvents: "none",
    });

    this.listEl = el("div", {
      display: "flex",
      flexDirection: "column",
      gap: `${ROW_GAP}px`,
      pointerEvents: "auto",
    });

    this.addBar = el("div", {
      display: "flex",
      alignItems: "center",
      height: `${ADD_BAR_HEIGHT}px`,
      pointerEvents: "auto",
    });
    this.addButton = el("button", {
      ...STAGED_INPUT_STYLE,
      height: "24px",
      padding: "0 10px",
      cursor: "pointer",
      fontSize: "12px",
      width: "100%",
    }, { type: "button", textContent: "+ Add", title: "Add a LoRA to the stack" });
    this.addButton.addEventListener("click", (event) => {
      event.stopPropagation();
      this.onAdd();
    });
    this.addBar.append(this.addButton);

    this.root.append(this.listEl, this.addBar);

    for (const eventName of ["pointerdown", "pointermove", "pointerup", "click", "dblclick"]) {
      this.root.addEventListener(eventName, (event) => event.stopPropagation());
    }

    this.installWidget();
    this.reloadFromWidgets();
    this.wrapNodeLifecycle();
    // The frontend builds a connectable slot for the widget-backed state
    // input regardless of socketless; remove it so it cannot steal drops.
    removeStateSlot(this.node);
  }

  installWidget() {
    this.hideStackWidgets();

    this.editorWidget = this.node.addDOMWidget("lora_stack_table", "uc_lora_stack_table", this.root, {
      serialize: false,
      hideOnZoom: false,
      getMinHeight: () => this.layoutMinHeight,
    });
    if (this.editorWidget) this.editorWidget.serialize = false;

    this.scheduleLayout();
  }

  /**
   * Hide the native lora_stack_state widget. The table is the only visible
   * control; the widget stays the serialized source of truth. Re-applied
   * after every value change because the frontend may recreate the widget
   * element on workflow deserialize.
   */
  hideStackWidgets() {
    const widget = findStateWidget(this.node);
    if (!widget) return;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    if (widget.element) widget.element.style.display = "none";
    widget.hidden = true;
  }

  /** Read the flat row list from the lora_stack_state widget. */
  reloadFromWidgets() {
    const widget = findStateWidget(this.node);
    this.rows = parseFlatState(widget?.value);
    this.refreshLoraOptions();
    this.hideStackWidgets();
    this.renderRows();
    this.scheduleLayout();
  }

  /**
   * Populate the typeahead options from the server. Resolves once the list
   * is available so callers can re-render an open dropdown.
   * @returns {Promise<void>}
   */
  refreshLoraOptions() {
    return loadLoraOptions().then((options) => {
      if (this.disposed) return;
      this.loraOptions = options;
    });
  }

  /** Write the flat row list back into the lora_stack_state widget. */
  syncWidgets() {
    const widget = findStateWidget(this.node);
    if (widget) {
      const next = serializeFlatState(this.rows);
      if (widget.value !== next) widget.value = next;
    }
    this.hideStackWidgets();
    this.applyLayout();
    this.node.setDirtyCanvas(true, true);
  }

  onAdd() {
    this.rows = addRow(this.rows, this.loraOptions[0] ?? "");
    this.syncWidgets();
    this.renderRows();
  }

  /** @param {number} index */
  onRemove(index) {
    this.rows = removeRow(this.rows, index);
    this.syncWidgets();
    this.renderRows();
  }

  /** @param {number} index @param {Partial<import("./lora_stack_table_model.js").LoraStackRow>} patch */
  onPatch(index, patch) {
    this.rows = patchRow(this.rows, index, patch);
    this.syncWidgets();
  }

  renderRows() {
    this.listEl.replaceChildren();
    this.rows.forEach((row, index) => {
      this.listEl.append(this.buildRow(row, index));
    });
    this.scheduleLayout();
  }

  /**
   * @param {import("./lora_stack_table_model.js").LoraStackRow} row
   * @param {number} index
   */
  buildRow(row, index) {
    const rowEl = el("div", {
      boxSizing: "border-box",
      display: "flex",
      alignItems: "center",
      gap: "4px",
      height: `${ROW_HEIGHT}px`,
      padding: "0 4px",
      border: "1px solid var(--border-color, rgba(255,255,255,.22))",
      borderRadius: "6px",
      background: "var(--node, var(--comfy-menu-bg, rgba(0,0,0,.16)))",
      pointerEvents: "auto",
    });

    // Grip (drag handle)
    const grip = el("span", {
      flex: "0 0 12px",
      textAlign: "center",
      cursor: "grab",
      opacity: ".5",
      fontSize: "13px",
      lineHeight: "1",
      userSelect: "none",
      touchAction: "none",
    }, { textContent: GRIP_GLYPH, title: "Drag to reorder" });
    grip.addEventListener("pointerdown", (event) => this.onDragStart(event, index, rowEl));

    // Enable checkbox
    const checkbox = /** @type {HTMLInputElement} */ (el("input", {
      flex: "0 0 16px",
      width: "16px",
      height: "16px",
      cursor: "pointer",
      accentColor: "var(--primary-color, #7c5cbf)",
    }, {
      type: "checkbox",
      checked: row.enabled,
      title: "Enable or disable this LoRA without removing it",
      "aria-label": `Enable ${row.lora_name || "LoRA"}`,
    }));
    checkbox.addEventListener("change", () => this.onPatch(index, { enabled: checkbox.checked }));

    // LoRA name typeahead (filter-as-you-type; see buildNameField)
    const nameField = this.buildNameField(row, index);

    // Strength: a click opens the native Value prompt, the same dialog the
    // standard numeric widgets use (app.canvas.prompt). The input opens
    // pre-highlighted; Enter or OK commits through the callback, Escape
    // cancels. The dialog anchors at the click point.
    const strengthCell = el("div", {
      ...STAGED_INPUT_STYLE,
      flex: "0 0 42px",
      width: "42px",
      height: "26px",
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      textAlign: "center",
      fontSize: "12px",
      cursor: "pointer",
      userSelect: "none",
    }, {
      textContent: formatStrength(row.strength),
      title: `How strongly this LoRA affects the image (${STRENGTH_MIN} to ${STRENGTH_MAX}). 0 turns it off; negative numbers push away from its style. Click to edit.`,
      "aria-label": `Strength for row ${index + 1}`,
    });
    strengthCell.addEventListener("click", (event) => {
      event.stopPropagation();
      app.canvas?.prompt?.("Value", String(this.rows[index]?.strength ?? row.strength), (/** @type {string} */ text) => {
        const num = parseFloat(text);
        this.onPatch(index, { strength: Number.isFinite(num) ? num : DEFAULT_STRENGTH });
        strengthCell.textContent = formatStrength(this.rows[index]?.strength ?? DEFAULT_STRENGTH);
      }, event);
    });

    // Stepper: vertical up/down pair between the strength cell and remove.
    // Steps by STRENGTH_STEP with hold-repeat (repo helper bindHoldRepeat);
    // returns false at the clamp boundary so the repeat stops there.
    const stepStrength = (/** @type {number} */ direction) => {
      const current = this.rows[index]?.strength ?? row.strength;
      const stepped = Number((current + direction * STRENGTH_STEP).toFixed(floatPrecision()));
      const clamped = Math.min(STRENGTH_MAX, Math.max(STRENGTH_MIN, stepped));
      if (clamped === current) return false;
      this.onPatch(index, { strength: clamped });
      strengthCell.textContent = formatStrength(this.rows[index]?.strength ?? clamped);
      return true;
    };
    const stepper = el("div", {
      flex: "0 0 14px",
      width: "14px",
      height: "26px",
      display: "flex",
      flexDirection: "column",
      gap: "2px",
    });
    /**
     * @param {string} glyph
     * @param {string} title
     * @param {number} direction
     */
    const stepButton = (glyph, title, direction) => {
      const button = /** @type {HTMLButtonElement} */ (el("button", {
        ...STAGED_INPUT_STYLE,
        flex: "1 1 0",
        width: "14px",
        height: "12px",
        padding: "0",
        cursor: "pointer",
        fontSize: "8px",
        lineHeight: "1",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
      }, {
        type: "button",
        textContent: glyph,
        title,
        "aria-label": title,
      }));
      bindHoldRepeat(button, () => stepStrength(direction));
      return button;
    };
    stepper.append(
      stepButton("▲", `Increase strength by ${STRENGTH_STEP}`, 1),
      stepButton("▼", `Decrease strength by ${STRENGTH_STEP}`, -1),
    );

    // Remove (never enable-gated)
    const removeBtn = el("button", {
      ...STAGED_INPUT_STYLE,
      flex: "0 0 24px",
      width: "24px",
      height: "24px",
      padding: "0",
      cursor: "pointer",
      fontSize: "13px",
      lineHeight: "1",
      color: "var(--error-color, #e05555)",
    }, {
      type: "button",
      textContent: REMOVE_GLYPH,
      title: "Remove this LoRA from the stack",
      "aria-label": `Remove row ${index + 1}`,
    });
    removeBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      this.onRemove(index);
    });

    rowEl.append(grip, checkbox, nameField, strengthCell, stepper, removeBtn);
    return rowEl;
  }

  /**
   * Typeahead LoRA name field. Shows the current selection; on focus it
   * selects all text and lists every option, then filters by case-insensitive
   * substring as the user types (handles dozens/hundreds of LoRAs). The match
   * list is portal'd to document.body (like the native WidgetSelect popover)
   * so it escapes node clipping, and only exists while open, so renderRows
   * rebuilds never leak it.
   * @param {import("./lora_stack_table_model.js").LoraStackRow} row
   * @param {number} index
   * @returns {HTMLElement}
   */
  buildNameField(row, index) {
    const input = /** @type {HTMLInputElement} */ (el("input", {
      ...STAGED_INPUT_STYLE,
      width: "100%",
      height: "26px",
      fontSize: "12px",
      textOverflow: "ellipsis",
      paddingLeft: "5px",
      paddingRight: "10px",
      cursor: "text",
    }, {
      type: "text",
      value: row.lora_name,
      placeholder: "Select LoRA…",
      title: "Type to filter, click or press Enter to select",
      "aria-label": `LoRA file for row ${index + 1}`,
      autocomplete: "off",
      spellcheck: "false",
    }));

    /** @type {HTMLElement | null} */
    let dropdown = null;
    /** @type {string[]} */
    let matches = [];
    let highlighted = -1;

    const closeDropdown = () => {
      dropdown?.remove();
      dropdown = null;
      matches = [];
      highlighted = -1;
    };

    /** @param {string} value */
    const commit = (value) => {
      input.value = value;
      this.onPatch(index, { lora_name: value });
      closeDropdown();
    };

    const positionDropdown = () => {
      if (!dropdown) return;
      const rect = input.getBoundingClientRect();
      dropdown.style.top = `${rect.bottom + 2}px`;
      dropdown.style.left = `${rect.left}px`;
      dropdown.style.width = `${Math.max(rect.width, 160)}px`;
    };

    const paintHighlight = () => {
      if (!dropdown) return;
      [...dropdown.children].forEach((child, i) => {
        /** @type {HTMLElement} */ (child).style.background =
          i === highlighted ? "var(--accent, rgba(124,92,191,.4))" : "transparent";
      });
      dropdown.children[highlighted]?.scrollIntoView?.({ block: "nearest" });
    };

    /** @param {string} query */
    const renderList = (query) => {
      const q = query.trim().toLowerCase();
      matches = this.loraOptions.filter((opt) => !q || opt.toLowerCase().includes(q));
      highlighted = matches.length ? 0 : -1;

      if (!dropdown) {
        dropdown = el("div", {
          position: "fixed",
          maxHeight: "220px",
          overflowY: "auto",
          background: "var(--node, var(--comfy-menu-bg, #2a2a2a))",
          border: "1px solid var(--border-color, rgba(255,255,255,.22))",
          borderRadius: "6px",
          zIndex: "10000",
          boxShadow: "0 4px 12px rgba(0,0,0,.4)",
        });
        document.body.append(dropdown);
      }
      const list = dropdown;
      list.replaceChildren();

      if (!matches.length) {
        list.append(el("div", {
          padding: "6px 8px",
          opacity: ".6",
          fontSize: "11px",
        }, { textContent: "No matching LoRAs" }));
        positionDropdown();
        return;
      }

      matches.forEach((opt, i) => {
        const item = el("div", {
          padding: "5px 8px",
          fontSize: "12px",
          cursor: "pointer",
          whiteSpace: "nowrap",
          overflow: "hidden",
          textOverflow: "ellipsis",
        }, { textContent: opt, title: opt });
        // preventDefault keeps input focus, avoiding the blur-before-click race.
        item.addEventListener("mousedown", (e) => {
          e.preventDefault();
          commit(opt);
        });
        item.addEventListener("mousemove", () => {
          highlighted = i;
          paintHighlight();
        });
        list.append(item);
      });
      positionDropdown();
      paintHighlight();
    };

    input.addEventListener("focus", () => {
      input.select();
      renderList("");
      // Re-fetch /models/loras on every open: the backend list changes as
      // LoRA files are added or removed, and a cached list would hide them
      // until a page reload. The cached list renders instantly; when the
      // fresh list arrives, re-render the open dropdown: the full list,
      // unless the user has already typed a filter.
      const valueAtFocus = input.value;
      this.refreshLoraOptions().then(() => {
        if (!dropdown) return;
        renderList(input.value === valueAtFocus ? "" : input.value);
      });
    });
    input.addEventListener("input", () => renderList(input.value));
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        highlighted = Math.min(matches.length - 1, highlighted + 1);
        paintHighlight();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        highlighted = Math.max(0, highlighted - 1);
        paintHighlight();
      } else if (e.key === "Enter") {
        e.preventDefault();
        if (highlighted >= 0 && matches[highlighted]) commit(matches[highlighted]);
        else if (matches.length === 1) commit(matches[0]);
      } else if (e.key === "Escape") {
        e.preventDefault();
        input.value = this.rows[index]?.lora_name ?? "";
        closeDropdown();
        input.blur();
      }
    });
    input.addEventListener("blur", () => {
      // Defer so a mousedown on a list item isn't treated as blur-before-click.
      setTimeout(() => {
        const open = dropdown;
        if (open && !open.contains(document.activeElement)) {
          closeDropdown();
          input.value = this.rows[index]?.lora_name ?? "";
        }
      }, 0);
    });

    const container = el("div", { flex: "1 1 auto", minWidth: "0", display: "flex" });
    container.append(input);
    return container;
  }

  // --- Drag reorder (pointer-based, drop indicator) ---

  /**
   * @param {PointerEvent} event
   * @param {number} index
   * @param {HTMLElement} rowEl
   */
  onDragStart(event, index, rowEl) {
    if (event.button !== 0 || this.disposed) return;
    event.preventDefault();
    event.stopPropagation();

    // Clean up any indicators left behind by drags whose pointerup was
    // swallowed before this one started.
    for (const stale of this.listEl.querySelectorAll("[data-lora-drop-indicator]")) stale.remove();

    const grip = /** @type {HTMLElement} */ (event.currentTarget);
    try {
      grip.setPointerCapture(event.pointerId);
    } catch { /* capture unsupported for this pointer */ }

    const startY = event.clientY;
    const pointerId = event.pointerId;
    const rowHeight = ROW_HEIGHT + ROW_GAP;
    let currentIndex = index;

    const indicator = el("div", {
      height: "2px",
      background: "var(--primary-color, #7c5cbf)",
      borderRadius: "1px",
      margin: `${ROW_GAP / 2}px 0`,
      pointerEvents: "none",
    });
    indicator.setAttribute("data-lora-drop-indicator", "1");

    // Capture-phase window listeners: the root's stopPropagation() blocks
    // bubble-phase delivery, so capture is the only reliable channel.
    /**
     * @param {PointerEvent} moveEvent
     */
    const onMove = (moveEvent) => {
      if (moveEvent.pointerId !== pointerId) return;
      const deltaY = moveEvent.clientY - startY;
      const slots = Math.round(deltaY / rowHeight);
      const targetIndex = Math.min(
        this.rows.length - 1,
        Math.max(0, index + slots),
      );
      if (targetIndex === currentIndex) return;
      currentIndex = targetIndex;

      // Show drop indicator. Exclude the indicator itself from the child
      // snapshot so positions stay stable across repeated moves.
      const children = [...this.listEl.children].filter((child) => child !== indicator);
      const insertAt = Math.min(children.length, targetIndex + (slots > 0 ? 1 : 0));
      this.listEl.insertBefore(indicator, children[insertAt] ?? null);
    };

    /**
     * @param {PointerEvent} upEvent
     */
    const onUp = (upEvent) => {
      if (upEvent.pointerId !== pointerId) return;
      window.removeEventListener("pointermove", onMove, true);
      window.removeEventListener("pointerup", onUp, true);
      window.removeEventListener("pointercancel", onUp, true);
      try {
        grip.releasePointerCapture(pointerId);
      } catch { /* already released */ }
      indicator.remove();
      if (currentIndex !== index) {
        this.rows = moveRow(this.rows, index, currentIndex);
        this.syncWidgets();
        this.renderRows();
      }
    };

    window.addEventListener("pointermove", onMove, true);
    window.addEventListener("pointerup", onUp, true);
    window.addEventListener("pointercancel", onUp, true);
  }

  // --- Layout ---

  scheduleLayout() {
    if (this.disposed) return;
    requestAnimationFrame(() => this.applyLayout());
  }

  applyLayout() {
    if (this.disposed) return;
    // Safety net: the frontend may recreate the widget element outside our
    // mutation paths (workflow deserialize). Re-hiding is cheap and
    // idempotent.
    this.hideStackWidgets();
    const targetHeight = this.contentFitHeight();
    this.layoutMinHeight = targetHeight;

    const current = this.node.size || [0, 0];
    // Content-fit both directions: the frontend recomputes node size
    // synchronously while the value setter recreates child widgets. The
    // computeSize override keeps its own computation at our height; this
    // setSize corrects any drift the frontend still forces.
    if (Math.abs(current[1] - targetHeight) > 2) {
      this.applyingLayoutSize = true;
      this.node.setSize([current[0], targetHeight]);
      this.applyingLayoutSize = false;
      this.lastAppliedSize = [current[0], targetHeight];
    }
    this.node.setDirtyCanvas(true, true);
  }

  /**
   * Title bar + body padding above the DOM widget, measured once from the
   * live DOM so the content-fit height never clips the table or leaves the
   * node shorter than the frontend's own minimum.
   * @returns {number}
   */
  measureChromeHeight() {
    if (this.chromeHeight > 0) return this.chromeHeight;
    if (!this.root.isConnected) return NODE_CHROME_FALLBACK;
    const nodeEl = this.root.closest("[data-node-id]");
    if (!nodeEl) return NODE_CHROME_FALLBACK;
    const nodeRect = nodeEl.getBoundingClientRect();
    const rootRect = this.root.getBoundingClientRect();
    if (nodeRect.height <= 0 || rootRect.height <= 0) return NODE_CHROME_FALLBACK;
    this.chromeHeight = Math.max(24, rootRect.top - nodeRect.top);
    return this.chromeHeight;
  }

  // --- Node lifecycle ---

  wrapNodeLifecycle() {
    const originalConfigure = this.node.onConfigure;
    /** @param {...any} args */
    this.node.onConfigure = (...args) => {
      const result = originalConfigure?.apply(this.node, args);
      // Migrate legacy nested DynamicCombo stacks (dotted add_lora.* keys) into
      // the flat lora_stack_state format. Only when the workflow predates the
      // flat format (no lora_stack_state key), so existing users keep their
      // stacks across the schema change instead of loading an empty table.
      const named = args[0]?.widgets_values_named;
      const legacyRows = named && !("lora_stack_state" in named) ? parseLegacyStackRows(named) : null;
      setTimeout(() => {
        if (legacyRows) {
          const widget = findStateWidget(this.node);
          if (widget && !parseFlatState(widget.value).length) {
            widget.value = serializeFlatState(legacyRows);
          }
        }
        // Deserialization rebuilds the widget-backed slots; drop the phantom
        // state slot again so it cannot steal drops after a workflow load.
        removeStateSlot(this.node);
        this.reloadFromWidgets();
      }, 0);
      return result;
    };

    // The frontend's refitHeight calls node.computeSize(), which sums every
    // visible widget row. Override the height so the frontend sizes to our
    // table, not to the native widgets, and the inflate/shrink oscillation
    // never starts. House pattern: segment_picker.js wraps computeSize the
    // same way.
    const originalComputeSize = this.node.computeSize;
    /** @param {any} [out] */
    this.node.computeSize = (out) => {
      const size = originalComputeSize?.call(this.node, out) || [...(this.node.size || [0, 0])];
      size[1] = this.contentFitHeight();
      return size;
    };

    const originalResize = this.node.onResize;
    /** @param {any} size */
    this.node.onResize = (size) => {
      const resized = size || this.node.size;
      if (resized && !this.applyingLayoutSize) {
        resized[1] = Math.max(resized[1], this.layoutMinHeight);
      }
      const result = originalResize?.call(this.node, resized);
      this.scheduleLayout();
      return result;
    };

    const originalRemoved = this.node.onRemoved;
    /** @param {...any} args */
    this.node.onRemoved = (...args) => {
      this.dispose();
      return originalRemoved?.apply(this.node, args);
    };
  }

  /**
   * The height the node should be. Preferred path measures the live DOM so
   * the space below the add bar equals the left margin (node edge to control
   * edge), matching the user's symmetry requirement exactly. Content is
   * top-aligned, so these measurements are stable regardless of the current
   * node height. Falls back to constants when the DOM is unavailable.
   * @returns {number}
   */
  contentFitHeight() {
    if (this.root.isConnected) {
      const nodeEl = this.root.closest("[data-node-id]");
      if (nodeEl) {
        const nodeRect = nodeEl.getBoundingClientRect();
        const addBarRect = this.addBar.getBoundingClientRect();
        if (nodeRect.height > 0 && addBarRect.height > 0) {
          // Left margin: node edge to the control column (add bar and rows
          // share the same left edge inside the root's padding).
          const leftMargin = addBarRect.left - nodeRect.left;
          // Node bottom must sit leftMargin below the add bar's bottom.
          return addBarRect.bottom - nodeRect.top + leftMargin;
        }
      }
    }
    const rowCount = this.rows.length;
    return rowCount * (ROW_HEIGHT + ROW_GAP) + ADD_BAR_HEIGHT + this.measureChromeHeight();
  }

  dispose() {
    this.disposed = true;
    this.root.remove();
  }
}

app.registerExtension({
  name: "UC.LoraStackTable",
  /** @param {any} node */
  nodeCreated(node) {
    if (node.comfyClass !== NODE_TYPE || ACTIVE_INSTANCES.has(node)) return;
    const controller = new LoraStackTableController(node);
    ACTIVE_INSTANCES.set(node, controller);
    // Debug helper: run `window.ucLoraDebug(node)` in the browser console
    // to dump the widget tree, state widget value, and table rows.
    if (typeof window !== "undefined") {
      /** @param {any} [n] */
      const debugFn = (n) => {
        // With no argument, dump every Load LoRA Stack node in the graph so a
        // single `window.ucLoraDebug()` is enough.
        const targets = n
          ? [n]
          : (app.graph?._nodes ?? []).filter((/** @type {any} */ x) => x.comfyClass === NODE_TYPE);
        for (const target of targets) {
          console.log(`[ucLoraDebug] node ${target.id} (${target.title || NODE_TYPE})`);
          // The node definition may be V1 (["STRING", {opts}]) or V2 ({type, opts}).
          // Read socketless from whichever level actually carries it, and dump the
          // raw spec so the format is unambiguous.
          const nodeData = target.constructor?.nodeData;
          const rawSpec = nodeData?.input?.required?.lora_stack_state ?? nodeData?.input?.optional?.lora_stack_state;
          const opts = Array.isArray(rawSpec) ? rawSpec[1] : rawSpec;
          console.log("[ucLoraDebug] raw lora_stack_state spec:", JSON.stringify(rawSpec));
          console.log("[ucLoraDebug] spec socketless:", opts?.socketless, "(format:", Array.isArray(rawSpec) ? "V1-array" : rawSpec ? "V2-object" : "missing", ")");
          const stateWidget = findStateWidget(target);
          console.log("[ucLoraDebug] state widget options:", JSON.stringify(stateWidget?.options));
          console.log("[ucLoraDebug] widgets:", target.widgets?.map((/** @type {any} */ w) => ({ name: w.name, type: w.type, value: w.value, y: w.y, hidden: w.hidden, options: w.options })));
          console.log(
            "[ucLoraDebug] inputs:",
            target.inputs?.map((/** @type {any} */ s, /** @type {number} */ i) => ({
              index: i,
              name: s.name,
              type: s.type,
              isWidgetSlot: !!s.widget,
              widgetName: s.widget?.name ?? s._widget?.name ?? null,
              pos: s.pos ?? null,
            })),
          );
          console.log("[ucLoraDebug] state widget:", findStateWidget(target)?.value);
        }
        if (targets.length && !n) console.log(`[ucLoraDebug] rows (last node):`, controller.rows);
      };
      /** @type {any} */ (window).ucLoraDebug = debugFn;
    }
  },
});
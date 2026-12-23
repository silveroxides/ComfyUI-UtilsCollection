import json
import logging
import re
from typing import Any, Sequence

import comfy.lora
import comfy.lora_convert
import comfy.patcher_extension
import comfy.sd
import comfy.utils
import comfy.weight_adapter
import folder_paths
import torch
from comfy_api.latest import io

_TEXT_PROJECTION_KEY = ("detector.backbone.language_backbone.encoder.text_projection")

TRANSFORMER_BLOCK_REGEX = re.compile(r"\b(transformer_blocks|single_transformer_blocks|joint_transformer_blocks|double_blocks|single_blocks|joint_blocks|blocks|layers)[._](\d+)(?=[._]|$)")


def extract_transformer_block_index(key: str) -> int | None:
    match = TRANSFORMER_BLOCK_REGEX.search(key)
    if match:
        return int(match.group(2))
    return None


def parse_block_ranges(spec: str) -> set[int]:
    if not spec or not spec.strip():
        return set()
    result = set()
    tokens = [t.strip() for t in spec.split(",") if t.strip()]
    for token in tokens:
        if "-" in token:
            parts = token.split("-")
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                try:
                    start = int(parts[0].strip())
                    end = int(parts[1].strip())
                except ValueError as exc:
                    raise ValueError(f"Invalid block range '{token}' in '{spec}': expected integers") from exc
                if start <= end:
                    result.update(range(start, end + 1))
                else:
                    result.update(range(end, start + 1))
            else:
                raise ValueError(f"Invalid block range syntax '{token}' in '{spec}'")
        else:
            try:
                result.add(int(token))
            except ValueError as exc:
                raise ValueError(f"Invalid block number '{token}' in '{spec}': expected integer") from exc
    return result


def parse_layer_patterns(spec: str) -> list[re.Pattern]:
    if not spec or not spec.strip():
        return []
    patterns = []
    for line in spec.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            patterns.append(re.compile(line))
        except re.error as exc:
            raise ValueError(f"Invalid layer regex pattern '{line}': {exc}") from exc
    return patterns


def filter_lora_patches(
    loaded: dict[str, Any],
    layer_filter: str,
    block_filter: str,
    whitelist: bool = True,
) -> dict[str, Any]:
    patterns = parse_layer_patterns(layer_filter)
    block_set = parse_block_ranges(block_filter)

    has_layer_filter = len(patterns) > 0
    has_block_filter = len(block_set) > 0

    if not has_layer_filter and not has_block_filter:
        return dict(loaded)

    filtered = {}
    for key, patch in loaded.items():
        block_idx = extract_transformer_block_index(key)
        is_block = block_idx is not None

        if has_layer_filter:
            stripped = (key[len("diffusion_model."):] if key.startswith("diffusion_model.") else key)
            no_weight = (stripped[:-len(".weight")] if stripped.endswith(".weight") else stripped)
            layer_match = any(p.search(key) or p.search(stripped) or p.search(no_weight) for p in patterns)
        else:
            layer_match = True

        if is_block:
            block_match = (block_idx in block_set) if has_block_filter else True
            matched = block_match and layer_match
        else:
            if has_layer_filter:
                matched = layer_match
            else:
                matched = False

        if whitelist:
            if matched:
                filtered[key] = patch
        else:
            if not matched:
                filtered[key] = patch

    return filtered


def _maybe_apply_minimax_h3_ref_row_lora(
    model: Any,
    lora_path: str,
    strength: float,
    block_filter: str = "",
    whitelist: bool = True,
) -> Any | None:
    """If model is MiniMax H3 and lora_path is a reference-row-only LoRA, apply it via native ref-row patching."""
    if model is None or not str(lora_path).lower().endswith(".safetensors"):
        return None
    diffusion_model = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else getattr(getattr(model, "model", None), "diffusion_model", None)
    if diffusion_model is None or not hasattr(diffusion_model, "blocks"):
        return None
    try:
        from comfy.ldm.minimax import model as minimax_model
    except Exception as exc:
        logging.warning("[UtilsCollection LoRA] Failed to import MiniMaxH3Model for ref-row probe: %s", exc)
        return None
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        return None
    from .patcher_helpers import apply_minimax_h3_ref_row_lora, is_minimax_h3_ref_row_lora

    if not is_minimax_h3_ref_row_lora(lora_path, len(diffusion_model.blocks)):
        return None
    parsed_blocks = parse_block_ranges(block_filter) if block_filter else None
    return apply_minimax_h3_ref_row_lora(model, lora_path, strength, block_filter=parsed_blocks, whitelist=whitelist)


def _is_minimax_h3_model_patcher(model: Any) -> bool:
    if model is None:
        return False
    diffusion_model = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else getattr(getattr(model, "model", None), "diffusion_model", None)
    if diffusion_model is None:
        return False
    try:
        from comfy.ldm.minimax import model as minimax_model
    except Exception as exc:
        logging.warning("[UtilsCollection LoRA] Failed to import MiniMaxH3Model for model probe: %s", exc)
        return False
    return isinstance(diffusion_model, minimax_model.MiniMaxH3Model)


def _maybe_apply_minimax_h3_step_interval_lora(
    model: Any,
    lora_path: str,
    strength: float,
    *,
    layer_filter: str = "",
    block_filter: str = "",
    whitelist: bool = True,
    cached_data: tuple[dict[str, torch.Tensor], dict[str, str] | None] | None = None,
) -> tuple[Any | None, tuple[dict[str, torch.Tensor], dict[str, str]] | None]:
    """If model is MiniMax H3 and lora_path carries step-interval output heads, apply trunk + final-layer object patch."""
    if not str(lora_path).lower().endswith(".safetensors") or not _is_minimax_h3_model_patcher(model):
        return None, None
    from .patcher_helpers import apply_minimax_h3_step_interval_lora, has_minimax_h3_step_interval_keys, is_minimax_h3_step_interval_lora

    if cached_data is not None:
        if not has_minimax_h3_step_interval_keys(cached_data[0]):
            return None, None
        return apply_minimax_h3_step_interval_lora(
            model,
            lora_path,
            strength,
            layer_filter=layer_filter,
            block_filter=block_filter,
            whitelist=whitelist,
            cached_data=cached_data,
        )
    if not is_minimax_h3_step_interval_lora(lora_path):
        return None, None
    return apply_minimax_h3_step_interval_lora(
        model,
        lora_path,
        strength,
        layer_filter=layer_filter,
        block_filter=block_filter,
        whitelist=whitelist,
    )


def apply_lora_patches_to_model(
    model: Any,
    loaded_patches: dict[str, Any],
    strength_model: float,
    *,
    bypass: bool = False,
    lora_metadata: Any = None,
) -> Any:
    """Apply converted LoRA patches to a cloned ModelPatcher in standard or bypass mode."""
    new_modelpatcher = model.clone()
    if not bypass:
        applied = set(new_modelpatcher.add_patches(loaded_patches, strength_model))
        skipped = [key for key in loaded_patches if key not in applied]
        if skipped:
            logging.warning("[UtilsCollection LoRA] NOT LOADED %d/%d patch key(s): %s", len(skipped), len(loaded_patches), ", ".join(skipped[:5]) + (" ..." if len(skipped) > 5 else ""))
    else:
        bypass_patches = {}
        regular_patches = {}
        for key, patch_data in loaded_patches.items():
            if isinstance(patch_data, comfy.weight_adapter.WeightAdapterBase):
                bypass_patches[key] = patch_data
            else:
                regular_patches[key] = patch_data

        if regular_patches:
            applied_regular = set(new_modelpatcher.add_patches(regular_patches, strength_model))
            skipped_regular = [key for key in regular_patches if key not in applied_regular]
            if skipped_regular:
                logging.warning("[BypassLoRA] NOT LOADED %d/%d regular patch key(s): %s", len(skipped_regular), len(regular_patches), ", ".join(skipped_regular[:5]) + (" ..." if len(skipped_regular) > 5 else ""))

        if bypass_patches:
            manager = comfy.weight_adapter.BypassInjectionManager()
            model_sd_keys = set(new_modelpatcher.model.state_dict().keys())
            not_loaded: list[tuple[str, str]] = []
            for key, adapter in bypass_patches.items():
                if key in model_sd_keys:
                    manager.add_adapter(key, adapter, strength=strength_model)
                else:
                    patch_type = type(adapter).__name__
                    not_loaded.append((key, patch_type))
                    logging.warning("NOT LOADED: %s (type=%s)", key, patch_type)

            if not_loaded:
                logging.warning("[BypassLoRA] NOT LOADED count: %d adapter key(s) not in model state_dict", len(not_loaded))

            injections = manager.create_injections(new_modelpatcher.model)
            if manager.get_hook_count() > 0:
                existing_items: list[Any] = []
                idx = 0
                while True:
                    layer = new_modelpatcher.get_attachment(f"uc_bypass_lora_{idx}")
                    if layer is None:
                        break
                    existing_items.extend(layer)
                    idx += 1
                if idx == 0:
                    prior_core = new_modelpatcher.get_injections("bypass_lora")
                    if prior_core:
                        prior_list = list(prior_core)
                        new_modelpatcher.set_attachments("uc_bypass_lora_0", prior_list)
                        existing_items.extend(prior_list)
                        idx = 1
                new_modelpatcher.set_attachments(f"uc_bypass_lora_{idx}", list(injections))
                all_items = tuple(existing_items + list(injections))

                def _inject_chain(mp, _items=all_items):
                    for inj in _items:
                        inj.inject(mp)

                def _eject_chain(mp, _items=all_items):
                    for inj in reversed(_items):
                        inj.eject(mp)

                chained = comfy.patcher_extension.PatcherInjection(inject=_inject_chain, eject=_eject_chain)
                new_modelpatcher.set_injections("bypass_lora", [chained])

    if lora_metadata:
        existing_metadata = new_modelpatcher.get_attachment("lora_metadata")
        if not existing_metadata:
            new_modelpatcher.set_attachments("lora_metadata", lora_metadata)
        elif isinstance(existing_metadata, list):
            new_modelpatcher.set_attachments("lora_metadata", [*existing_metadata, lora_metadata])
        else:
            new_modelpatcher.set_attachments("lora_metadata", [existing_metadata, lora_metadata])

    return new_modelpatcher


def load_filtered_lora_for_model(
    model,
    lora_name: str,
    strength_model: float,
    layer_filter: str = "",
    block_filter: str = "",
    whitelist: bool = True,
    cache: tuple | None = None,
    bypass: bool = False,
):
    if strength_model == 0:
        return model, cache

    lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
    ref_row_patched = _maybe_apply_minimax_h3_ref_row_lora(model, lora_path, strength_model, block_filter=block_filter, whitelist=whitelist)
    if ref_row_patched is not None:
        if bypass:
            logging.warning("[BypassLoRA] bypass=True is not supported for MiniMax H3 ref-row LoRA '%s'; applying standard patch.", lora_name)
        return ref_row_patched, cache
    lora = None
    lora_metadata = None

    if cache is not None and cache[0] == lora_path:
        lora = cache[1]
        lora_metadata = cache[2] if len(cache) > 2 else None

    cached_pair = (lora, lora_metadata) if lora is not None else None
    si_patched, si_loaded = _maybe_apply_minimax_h3_step_interval_lora(
        model,
        lora_path,
        strength_model,
        layer_filter=layer_filter,
        block_filter=block_filter,
        whitelist=whitelist,
        cached_data=cached_pair,
    )
    if si_patched is not None and si_loaded is not None:
        if bypass:
            logging.warning("[BypassLoRA] bypass=True is not supported for MiniMax H3 step-interval LoRA '%s'; applying standard patch.", lora_name)
        if lora is None:
            cache = (lora_path, si_loaded[0], si_loaded[1])
        return si_patched, cache

    if lora is None:
        lora, lora_metadata = comfy.utils.load_torch_file(lora_path, safe_load=True, return_metadata=True)
        cache = (lora_path, lora, lora_metadata)

    key_map = {}
    if model is not None:
        key_map = comfy.lora.model_lora_keys_unet(model.model, key_map)

    lora_converted = comfy.lora_convert.convert_lora(lora)
    loaded = comfy.lora.load_lora(lora_converted, key_map)

    filtered_loaded = filter_lora_patches(loaded, layer_filter, block_filter, whitelist=whitelist)
    new_modelpatcher = apply_lora_patches_to_model(model, filtered_loaded, strength_model, bypass=bypass, lora_metadata=lora_metadata)

    return new_modelpatcher, cache


def load_sam31_checkpoint(
    checkpoint_path,
    precision="fp32",
    output_vae=True,
    output_clip=True,
    output_model=True,
    embedding_directory=None,
    disable_dynamic=False,
):
    state_dict, metadata = comfy.utils.load_torch_file(checkpoint_path, safe_load=True, return_metadata=True)
    state_dict.pop(_TEXT_PROJECTION_KEY, None)
    dtype_options = {"dtype": torch.float32} if precision == "fp32" else {}
    output = comfy.sd.load_state_dict_guess_config(
        state_dict,
        output_vae=output_vae,
        output_clip=output_clip,
        output_clipvision=False,
        embedding_directory=embedding_directory,
        output_model=output_model,
        model_options=dtype_options,
        te_model_options=dtype_options,
        metadata=metadata,
        disable_dynamic=disable_dynamic,
    )
    if output is None:
        raise RuntimeError(f"Could not detect a SAM 3.1 model in {checkpoint_path}.")
    if output[0] is not None:
        output[0].cached_patcher_init = (
            load_sam31_checkpoint,
            (
                checkpoint_path,
                precision,
                False,
                False,
                True,
                embedding_directory,
            ),
            0,
        )
    if output[1] is not None and getattr(output[1], "patcher", None) is not None:
        output[1].patcher.cached_patcher_init = (
            load_sam31_clip_patcher,
            (checkpoint_path, precision, embedding_directory),
        )
    return output


def load_sam31_clip_patcher(
    checkpoint_path,
    precision="fp32",
    embedding_directory=None,
    disable_dynamic=False,
):
    _, clip, _, _ = load_sam31_checkpoint(
        checkpoint_path,
        precision,
        output_vae=False,
        output_clip=True,
        output_model=False,
        embedding_directory=embedding_directory,
        disable_dynamic=disable_dynamic,
    )
    return clip.patcher


def build_lora_stack_dynamic_combo(depth: int = 1, max_depth: int = 15, strength_key: str = "strength_model") -> io.DynamicCombo.Input:
    sub_inputs: list[io.Input] = [
        io.Combo.Input(
            "lora_name",
            options=folder_paths.get_filename_list("loras"),
            tooltip="The name of the LoRA file to apply.",
        ),
        io.Float.Input(
            strength_key,
            default=1.0,
            min=-100.0,
            max=100.0,
            step=0.01,
            tooltip="How strongly to apply this LoRA. 0 = off, negative inverts the effect.",
        ),
        io.Boolean.Input(
            "enabled",
            default=True,
            tooltip="Turn off to skip this LoRA without removing its settings.",
        ),
    ]
    if depth < max_depth:
        sub_inputs.append(build_lora_stack_dynamic_combo(depth + 1, max_depth=max_depth, strength_key=strength_key))

    input_id = "add_lora" if depth == 1 else f"add_lora_{depth}"
    return io.DynamicCombo.Input(
        input_id,
        options=[
            io.DynamicCombo.Option("False", inputs=[]),
            io.DynamicCombo.Option("True", inputs=sub_inputs),
        ],
        display_name="add_lora",
        tooltip="Enable to configure and add a LoRA to the stack.",
    )


def extract_lora_stack_entries(add_lora_data: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    # 1. Walk nested dictionary structure
    curr = add_lora_data
    depth = 1
    while isinstance(curr, dict):
        key = f"add_lora_{depth}" if depth > 1 else "add_lora"
        combo_val = curr.get(key, curr.get("add_lora"))
        is_active = False
        if combo_val is not None:
            if isinstance(combo_val, bool):
                is_active = combo_val
            elif isinstance(combo_val, str):
                is_active = combo_val.strip().lower() in ("true", "1", "yes")

        if not is_active:
            break

        lora_name = curr.get("lora_name")
        strength_val = curr.get("strength", curr.get("strength_model", 1.0))
        enabled = curr.get("enabled", True)
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() in ("true", "1", "yes")

        if lora_name:
            try:
                strength_float = float(strength_val)
            except (ValueError, TypeError):
                logging.warning("[UtilsCollection LoraStack] Invalid strength %r for '%s'; defaulting to 1.0.", strength_val, lora_name)
                strength_float = 1.0

            entries.append({
                "lora_name": str(lora_name),
                "strength": strength_float,
                "strength_model": strength_float,
                "enabled": bool(enabled),
            })

        depth += 1
        next_key = f"add_lora_{depth}"
        next_child = curr.get(next_key)
        if not isinstance(next_child, dict):
            for k, v in curr.items():
                if k.startswith("add_lora") and k != key and isinstance(v, dict):
                    next_child = v
                    break
        curr = next_child

    # 2. Fallback: inspect kwargs if add_lora was not a dict
    if not entries and kwargs:
        single_active = False
        raw_add = kwargs.get("add_lora", add_lora_data)
        if raw_add is not None:
            if isinstance(raw_add, bool):
                single_active = raw_add
            elif isinstance(raw_add, str):
                single_active = raw_add.strip().lower() in ("true", "1", "yes")
        if single_active and "lora_name" in kwargs:
            lora_name = kwargs["lora_name"]
            if lora_name:
                strength_val = kwargs.get("strength", kwargs.get("strength_model", 1.0))
                enabled = kwargs.get("enabled", True)
                if isinstance(enabled, str):
                    enabled = enabled.strip().lower() in ("true", "1", "yes")
                try:
                    strength_float = float(strength_val)
                except (ValueError, TypeError):
                    logging.warning("[UtilsCollection LoraStack] Invalid strength %r for '%s'; defaulting to 1.0.", strength_val, lora_name)
                    strength_float = 1.0
                entries.append({
                    "lora_name": str(lora_name),
                    "strength": strength_float,
                    "strength_model": strength_float,
                    "enabled": bool(enabled),
                })

    return entries


# Strength bounds shared by the flat JSON stack state and the DOM table UI.
LORA_STACK_STRENGTH_MIN = -100.0
LORA_STACK_STRENGTH_MAX = 100.0
LORA_STACK_STRENGTH_DEFAULT = 1.0
LORA_STACK_MAX_ROWS = 15

# Fillable template emitted on the stack_config output when no stack is set,
# so a user can copy it, fill in LoRA names, and paste it back into the input.
LORA_STACK_CONFIG_TEMPLATE = json.dumps(
    [
        {
            "lora_name": "",
            "strength": LORA_STACK_STRENGTH_DEFAULT,
            "enabled": True
        },
    ],
    indent=2,
)


def _coerce_lora_stack_row(raw: Any) -> dict[str, Any] | None:
    """Normalize one raw stack entry to {lora_name, strength, strength_model, enabled} (plus optional bypass), or None."""
    if not isinstance(raw, dict):
        return None
    lora_name = raw.get("lora_name")
    if not lora_name or not str(lora_name).strip():
        return None
    strength = raw.get("strength", raw.get("strength_model", LORA_STACK_STRENGTH_DEFAULT))
    try:
        strength = float(strength)
    except (ValueError, TypeError):
        logging.warning("[UtilsCollection LoraStack] Invalid strength %r for '%s'; defaulting to %.2f.", strength, str(lora_name).strip(), LORA_STACK_STRENGTH_DEFAULT)
        strength = LORA_STACK_STRENGTH_DEFAULT
    clamped_strength = min(LORA_STACK_STRENGTH_MAX, max(LORA_STACK_STRENGTH_MIN, strength))
    if clamped_strength != strength:
        logging.warning("[UtilsCollection LoraStack] Clamped strength %r for '%s' to %.2f.", strength, str(lora_name).strip(), clamped_strength)
        strength = clamped_strength
    enabled = raw.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() in ("true", "1", "yes")
    entry: dict[str, Any] = {
        "lora_name": str(lora_name).strip(),
        "strength": strength,
        "strength_model": strength,
        "enabled": bool(enabled),
    }
    if "bypass" in raw:
        bypass = raw.get("bypass", False)
        if isinstance(bypass, str):
            bypass = bypass.strip().lower() in ("true", "1", "yes")
        entry["bypass"] = bool(bypass)
    return entry


def parse_lora_stack_config(lora_stack_state: Any = "[]", stack_config: Any = None) -> tuple[list[dict[str, Any]], str]:
    """Parse the flat JSON stack state (and optional stack_config override) into entries.

    ``stack_config`` (an optional connected input) wins when non-empty, so a
    workflow can drive the stack from a string or JSON link instead of the
    table. ``lora_stack_state`` is the serialized table state owned by the DOM
    UI. Returns ``(entries, serialized_config)`` where ``serialized_config`` is
    the canonical JSON written to the stack_config output (a fillable template
    when the stack is empty).
    """
    source = lora_stack_state
    if isinstance(stack_config, str) and stack_config.strip():
        source = stack_config

    rows: Any = None
    if isinstance(source, str):
        text = source.strip()
        if text:
            try:
                rows = json.loads(text)
            except json.JSONDecodeError as exc:
                logging.warning("[UtilsCollection LoraStack] Malformed JSON in stack configuration; treating stack as empty: %s", exc)
                rows = None
    elif isinstance(source, (list, dict)):
        rows = source

    entries: list[dict[str, Any]] = []
    if isinstance(rows, dict):
        rows = [rows]
    if isinstance(rows, list):
        for raw in rows[:LORA_STACK_MAX_ROWS]:
            entry = _coerce_lora_stack_row(raw)
            if entry is not None:
                entries.append(entry)

    serialized = json.dumps(entries, indent=2) if entries else LORA_STACK_CONFIG_TEMPLATE
    return entries, serialized


def apply_lora_stack_to_model(
    model: Any,
    lora_entries: Sequence[dict[str, Any]],
    cache: dict[str, tuple[Any, Any]] | None = None,
) -> tuple[Any, dict[str, tuple[Any, Any]]]:
    if cache is None:
        cache = {}

    has_active_bypass = any(bool(entry.get("bypass", False)) and entry.get("lora_name") and entry.get("enabled", True) and entry.get("strength_model", entry.get("strength", 1.0)) != 0 for entry in lora_entries)
    bypass_key_map: dict[str, Any] | None = None
    if has_active_bypass:
        if model is None:
            raise ValueError("apply_lora_stack_to_model requires a non-None model when bypass=True is enabled.")
        bypass_key_map = comfy.lora.model_lora_keys_unet(model.model, {})

    for entry in lora_entries:
        lora_name = entry.get("lora_name")
        strength = entry.get("strength_model", entry.get("strength", 1.0))
        enabled = entry.get("enabled", True)
        bypass = bool(entry.get("bypass", False))

        if not lora_name:
            if enabled and strength != 0:
                logging.warning("[UtilsCollection LoraStack] Skipping enabled stack entry with blank lora_name (strength=%r).", strength)
            continue
        if not enabled or strength == 0:
            continue

        logging.info("[UtilsCollection LoraStack] Applying '%s' @ %.2f", lora_name, strength)
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        cached_entry = cache.get(lora_path)
        si_patched, si_loaded = _maybe_apply_minimax_h3_step_interval_lora(
            model,
            lora_path,
            strength,
            cached_data=cached_entry,
        )
        if si_patched is not None and si_loaded is not None:
            if bypass:
                logging.warning("[BypassLoRA] bypass=True is not supported for MiniMax H3 step-interval LoRA '%s'; applying standard patch.", lora_name)
            if cached_entry is None:
                if len(cache) >= 32:
                    cache.clear()
                cache[lora_path] = si_loaded
            model = si_patched
            continue
        if cached_entry is not None:
            lora, metadata = cached_entry
        else:
            lora, metadata = comfy.utils.load_torch_file(lora_path, safe_load=True, return_metadata=True)
            if len(cache) >= 32:
                cache.clear()
            cache[lora_path] = (lora, metadata)

        if bypass:
            if model is None:
                raise ValueError("apply_lora_stack_to_model requires a non-None model when bypass=True is enabled.")
            if bypass_key_map is None:
                bypass_key_map = comfy.lora.model_lora_keys_unet(model.model, {})
            lora_converted = comfy.lora_convert.convert_lora(lora)
            loaded = comfy.lora.load_lora(lora_converted, bypass_key_map)
            if not loaded:
                logging.warning("[BypassLoRA] Zero LoRA keys matched model for '%s'.", lora_name)
            model = apply_lora_patches_to_model(model, loaded, strength, bypass=True, lora_metadata=metadata)
        else:
            model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0, lora_metadata=metadata)

    return model, cache


def enable_dynamic_group_link_support() -> bool:
    """Enables ComfyUI Core _DynamicGroup inputs (e.g. 'loras' in LoadLoraModel) to accept link sockets.

    In ComfyUI Core, _DynamicGroup only checks for in-node widget keys like 'loras.0.lora_name'
    and fails validation with DynamicInputError ('0 rows; expected between 1 and 20') when
    connected to another node via a socket link. This patch detects when the dynamic group
    input is connected to an upstream link and preserves it as a valid link input.
    """
    try:
        from comfy_api.latest._io import DYNAMIC_INPUT_LOOKUP, _DynamicGroup, finalize_prefix, register_dynamic_input_func
        from execution import is_link

        orig_func = DYNAMIC_INPUT_LOOKUP.get(_DynamicGroup.io_type)
        if orig_func is None or getattr(orig_func, "_supports_links", False):
            return True

        def _expand_dynamic_group_with_links(out_dict, live_inputs, value, input_type, curr_prefix):
            finalized_prefix = finalize_prefix(curr_prefix)
            val = live_inputs.get(finalized_prefix)
            if is_link(val):
                out_dict[input_type][finalized_prefix] = value
                return
            return orig_func(out_dict, live_inputs, value, input_type, curr_prefix)

        _expand_dynamic_group_with_links._supports_links = True
        register_dynamic_input_func(_DynamicGroup.io_type, _expand_dynamic_group_with_links)
        return True
    except Exception as exc:
        logging.warning("[UtilsCollection] Failed to enable dynamic group link support: %s", exc)
        return False


enable_dynamic_group_link_support()

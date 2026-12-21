from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable

IMAGE_LAYOUT_INPUT_COORD_SPACES = (
    "auto_from_config_or_json",
    "gemini_0_to_1000",
    "qwen_0_to_1000",
    "moss_centered_pixels",
)
IMAGE_LAYOUT_TARGET_FORMATS = (
    "moss_image_layout_json",
    "moss_image_prose",
    "normalized_layout_json",
    "plain_caption_tags",
)
IMAGE_LAYOUT_COORD_FORMAT_OPTIONS = (
    "auto_from_preset",
    "yxyx_gemini",
    "xyxy_qwen",
)
IMAGE_LAYOUT_PALETTE_OPTIONS = (
    "preset_default",
    "required",
    "omit",
)
IMAGE_LAYOUT_TEXT_FIELD_OPTIONS = (
    "preset_default",
    "include",
    "omit",
)
IMAGE_LAYOUT_VALIDATION_POLICIES = (
    "sanitize_and_warn",
    "raise_error",
    "ignore",
)
IMAGE_LAYOUT_ROLES = (
    "spatial_anchor",
    "subject_identity",
    "style_reference",
    "object_reference",
    "background_reference",
    "composition_reference",
)
IMAGE_LAYOUT_ITEM_LABELS = ("character", "object", "text")

_ROLE_ALIASES: dict[str, str] = {
    "anchor": "spatial_anchor",
    "spatial": "spatial_anchor",
    "spatial_anchor": "spatial_anchor",
    "spatial anchor": "spatial_anchor",
    "subject": "subject_identity",
    "identity": "subject_identity",
    "character": "subject_identity",
    "subject_identity": "subject_identity",
    "subject identity": "subject_identity",
    "style": "style_reference",
    "style_ref": "style_reference",
    "style_reference": "style_reference",
    "style reference": "style_reference",
    "object": "object_reference",
    "prop": "object_reference",
    "object_ref": "object_reference",
    "object_reference": "object_reference",
    "object reference": "object_reference",
    "bg": "background_reference",
    "background": "background_reference",
    "env": "background_reference",
    "environment": "background_reference",
    "background_ref": "background_reference",
    "background_reference": "background_reference",
    "background reference": "background_reference",
    "comp": "composition_reference",
    "composition": "composition_reference",
    "layout": "composition_reference",
    "pose": "composition_reference",
    "composition_ref": "composition_reference",
    "composition_reference": "composition_reference",
    "composition reference": "composition_reference",
}

_HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
_SHORT_HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{3}$")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_LEGACY_TEMPLATE_TOKEN_RE = re.compile(r"(?:\\\{|\{)\s*(?:user_query|system_query)\s*(?:\\\}|\})")
_ROLE_LINE_RE = re.compile(
    r"^\s*(?:image[_\s]*)?(\d+)\s*[:=]\s*([^-\n:;]+?)(?:\s*[-–—:;]\s*(.*))?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MossPresetSpec:
    """Typed capability specification for a migrated MOSS layout JSON preset."""

    mode: str = "layout_json"
    detail_level: str = "full"
    default_coord_format: str = "yxyx"
    default_include_palette: bool = False
    supports_multi_image: bool = True
    supports_text_items: bool = True
    requires_min_items: int = 0
    summary_palette_default: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _moss_spec(
    *,
    mode: str = "layout_json",
    detail_level: str,
    default_coord_format: str = "yxyx",
    default_include_palette: bool = False,
    supports_multi_image: bool = True,
    supports_text_items: bool = True,
    requires_min_items: int = 0,
    summary_palette_default: bool = False,
) -> MossPresetSpec:
    return MossPresetSpec(
        mode=mode,
        detail_level=detail_level,
        default_coord_format=default_coord_format,
        default_include_palette=default_include_palette,
        supports_multi_image=supports_multi_image,
        supports_text_items=supports_text_items,
        requires_min_items=requires_min_items,
        summary_palette_default=summary_palette_default,
    )


MOSS_VLM_PRESET_SPECS: dict[str, MossPresetSpec] = {
    "moss_image_json_instruction": _moss_spec(detail_level="full", default_coord_format="yxyx", default_include_palette=True),
    "moss_image_json_instruction_short": _moss_spec(detail_level="short", default_coord_format="yxyx", default_include_palette=False),
    "moss_image_json_instruction_color": _moss_spec(detail_level="color", default_coord_format="yxyx", default_include_palette=True, summary_palette_default=True),
    "moss_image_json_instruction_neutral": _moss_spec(detail_level="neutral", default_coord_format="yxyx", default_include_palette=False),
    "moss_image_json_instruction_action": _moss_spec(detail_level="action", default_coord_format="yxyx", default_include_palette=False),
    "moss_image_json_instruction_qwen": _moss_spec(detail_level="full", default_coord_format="xyxy", default_include_palette=True),
    "moss_image_json_instruction_short_qwen": _moss_spec(detail_level="short", default_coord_format="xyxy", default_include_palette=False),
    "moss_image_json_instruction_color_qwen": _moss_spec(detail_level="color", default_coord_format="xyxy", default_include_palette=True, summary_palette_default=True),
    "moss_image_json_instruction_neutral_qwen": _moss_spec(detail_level="neutral", default_coord_format="xyxy", default_include_palette=False),
    "moss_image_json_instruction_action_qwen": _moss_spec(detail_level="action", default_coord_format="xyxy", default_include_palette=False),
    "moss_image": _moss_spec(detail_level="full", default_coord_format="yxyx", default_include_palette=True),
    "moss_image_request_wrapper": _moss_spec(detail_level="full", default_coord_format="yxyx", default_include_palette=True),
}

LEGACY_MOSS_PRESET_KEYS: tuple[str, ...] = tuple(MOSS_VLM_PRESET_SPECS.keys())


def get_moss_preset_spec(preset_key: str | None) -> MossPresetSpec:
    """Return the typed MossPresetSpec for a preset key, falling back to full yxyx layout."""
    key = str(preset_key or "").strip()
    if key in MOSS_VLM_PRESET_SPECS:
        return MOSS_VLM_PRESET_SPECS[key]
    return MOSS_VLM_PRESET_SPECS["moss_image_json_instruction"]


def _normalize_role(raw_role: str, image_index: int, spatial_anchor_image: int) -> str:
    cleaned = re.sub(r"[\s\-]+", "_", str(raw_role or "").strip().lower()).strip("_")
    if cleaned in IMAGE_LAYOUT_ROLES:
        return cleaned
    if cleaned in _ROLE_ALIASES:
        return _ROLE_ALIASES[cleaned]
    spaced = cleaned.replace("_", " ")
    if spaced in _ROLE_ALIASES:
        return _ROLE_ALIASES[spaced]
    for token, canonical in _ROLE_ALIASES.items():
        if token in cleaned:
            return canonical
    if image_index == spatial_anchor_image:
        return "spatial_anchor"
    return "object_reference"


def parse_image_roles(image_roles_text: str, input_images: int = -1, spatial_anchor_image: int = 1) -> list[dict[str, Any]]:
    """Parse one-per-line image role declarations into normalized descriptors.

    Accepted line forms include:
    - ``1: spatial_anchor - living room background``
    - ``image_2: subject_identity - red jacket character``
    - ``Image 3 = style reference: painterly brush strokes``
    """
    text = str(image_roles_text or "").strip()
    if not text:
        return []
    anchor = max(1, int(spatial_anchor_image or 1))
    by_index: dict[int, dict[str, Any]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ROLE_LINE_RE.match(line)
        if not match:
            continue
        idx = int(match.group(1))
        if idx < 1:
            continue
        if input_images > 0 and idx > input_images:
            # Preserve entry with its declared index so downstream validation can warn if needed.
            pass
        role_raw = (match.group(2) or "").strip()
        desc = (match.group(3) or "").strip()
        entry: dict[str, Any] = {
            "image_index": idx,
            "role": _normalize_role(role_raw, idx, anchor),
        }
        if desc:
            entry["description"] = desc
        by_index[idx] = entry
    return [by_index[k] for k in sorted(by_index)]


def _resolve_coord_format(spec: MossPresetSpec, coord_format: str) -> str:
    mode = str(coord_format or "auto_from_preset").strip().lower()
    if mode in ("yxyx_gemini", "yxyx", "gemini_0_to_1000"):
        return "yxyx"
    if mode in ("xyxy_qwen", "xyxy", "qwen_0_to_1000"):
        return "xyxy"
    return spec.default_coord_format if spec.default_coord_format in ("yxyx", "xyxy") else "yxyx"


def _resolve_palette_mode(spec: MossPresetSpec, include_palette: str) -> tuple[bool, bool, bool]:
    """Return ``(include_item_palette, require_item_palette, include_summary_palette)``."""
    mode = str(include_palette or "preset_default").strip().lower()
    if mode == "omit":
        return False, False, False
    if mode == "required":
        return True, True, True
    return spec.default_include_palette, False, spec.summary_palette_default


def _resolve_text_field_enabled(spec: MossPresetSpec, include_text_field: str) -> bool:
    mode = str(include_text_field or "preset_default").strip().lower()
    if mode == "omit":
        return False
    if mode == "include":
        return True
    return spec.supports_text_items


def _is_multi_image_grounding_active(input_images: int, parsed_roles: list[dict[str, Any]]) -> bool:
    return int(input_images or -1) >= 2 or bool(parsed_roles)


def build_moss_vlm_response_schema(
    preset_key: str | None,
    *,
    coord_format: str = "auto_from_preset",
    include_palette: str = "preset_default",
    include_text_field: str = "preset_default",
    input_images: int = -1,
    spatial_anchor_image: int = 1,
    image_roles: str = "",
    min_items: int = 0,
    max_items: int = 0,
) -> dict[str, Any]:
    """Build a Gemini-safe and Qwen-safe Draft-7 JSON Schema for MOSS layout generation.

    Invariants:
    - Never emits ``minItems`` or ``maxItems`` on any array (keeps Gemini CFG safe).
    - Never emits ``additionalProperties`` (matches H3 schema conventions).
    - Prunes ``source_images``, ``items[].source_image``, and ``items[].role`` completely
      when single-image mode is active and ``image_roles`` is empty.
    """
    spec = get_moss_preset_spec(preset_key)
    resolved_coord_format = _resolve_coord_format(spec, coord_format)
    include_item_palette, require_item_palette, include_summary_palette = _resolve_palette_mode(spec, include_palette)
    include_text = _resolve_text_field_enabled(spec, include_text_field)
    parsed_roles = parse_image_roles(image_roles, input_images=input_images, spatial_anchor_image=spatial_anchor_image)
    multi_image = spec.supports_multi_image and _is_multi_image_grounding_active(input_images, parsed_roles)
    eff_min_items = max(spec.requires_min_items, int(min_items or 0))
    eff_max_items = max(0, int(max_items or 0))
    max_img = max(1, int(input_images)) if int(input_images or -1) > 0 else 16

    coord_order_desc = "[ymin, xmin, ymax, xmax] normalized 0 to 1000" if resolved_coord_format == "yxyx" else "[xmin, ymin, xmax, ymax] normalized 0 to 1000"

    summary_props: dict[str, Any] = {
        "caption": {
            "type": "string",
            "minLength": 1,
            "description": "Cohesive full-scene description covering setting, lighting, composition, mood, and style.",
        },
        "meta": {
            "type": "array",
            "items": {
                "type": "string"
            },
            "description": "Concise style, medium, camera, and lighting tags.",
        },
        "canvas": {
            "type": "string",
            "description": "Optional framing or aspect-ratio description.",
        },
    }
    summary_required = ["caption"]
    if include_summary_palette:
        summary_props["palette"] = {
            "type": "array",
            "items": {
                "type": "string"
            },
            "description": "Dominant #RRGGBB hex colors across the overall scene.",
        }
        if include_palette == "required":
            summary_required.append("palette")

    item_props: dict[str, Any] = {
        "id": {
            "type": "integer",
            "minimum": 1,
            "description": "1-based unique identifier for this layout item.",
        },
        "label": {
            "type": "string",
            "enum": list(IMAGE_LAYOUT_ITEM_LABELS),
            "description": "Item category: 'character', 'object', or 'text'.",
        },
        "caption": {
            "type": "string",
            "minLength": 1,
            "description": "Detailed visual appearance, pose, material, and placement for this item.",
        },
        "bbox": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {
                "type": "number"
            },
            "description": f"Exactly 4 numbers in {coord_order_desc}, anchored to the {'first input image' if int(spatial_anchor_image or 1) <= 1 else f'input image {int(spatial_anchor_image)}'}.",
        },
    }
    item_required = ["id", "label", "caption", "bbox"]
    if include_item_palette:
        item_props["palette"] = {
            "type": "array",
            "items": {
                "type": "string"
            },
            "description": "Key #RRGGBB hex colors belonging to this item.",
        }
        if require_item_palette:
            item_required.append("palette")
    if include_text:
        item_props["text"] = {
            "type": "string",
            "description": "Exact visible text content when label is 'text'; empty string otherwise.",
        }
    if multi_image:
        item_props["source_image"] = {
            "type": "integer",
            "minimum": 1,
            "maximum": max_img,
            "description": "1-based index of the input image this item primarily comes from.",
        }
        item_props["role"] = {
            "type": "string",
            "enum": list(IMAGE_LAYOUT_ROLES),
            "description": "Functional role of the referenced source image for this item.",
        }

    items_desc = "Ordered list of localized visual elements, characters, objects, and visible text."
    if eff_min_items > 0 and eff_max_items > 0:
        items_desc += f" Target between {eff_min_items} and {eff_max_items} items."
    elif eff_min_items > 0:
        items_desc += f" Include at least {eff_min_items} items when visible."
    elif eff_max_items > 0:
        items_desc += f" Include at most {eff_max_items} most important items."

    root_props: dict[str, Any] = {
        "bbox_coord_space": {
            "type": "string",
            "enum": ["normalized_0_to_1000", "abs_centralized"],
            "description": "Coordinate space used by every items[].bbox array.",
        },
        "bbox_format": {
            "type": "string",
            "enum": [resolved_coord_format],
            "description": f"Exact axis ordering for every items[].bbox array: '{resolved_coord_format}'.",
        },
    }
    root_required = ["summary", "items", "bbox_coord_space", "bbox_format"]
    if multi_image:
        root_props["source_images"] = {
            "type": "array",
            "description": "Manifest of all input reference images and their assigned roles.",
            "items": {
                "type": "object",
                "properties": {
                    "image_index": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": max_img,
                        "description": "1-based input image index.",
                    },
                    "role": {
                        "type": "string",
                        "enum": list(IMAGE_LAYOUT_ROLES),
                        "description": "Assigned role for this input image.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Brief description of what to take from this image.",
                    },
                },
                "required": ["image_index", "role"],
            },
        }
        root_required.append("source_images")

    root_props["summary"] = {
        "type": "object",
        "properties": summary_props,
        "required": summary_required,
    }
    items_schema: dict[str, Any] = {
        "type": "array",
        "minItems": max(1, eff_min_items),
        "description": items_desc,
        "items": {
            "type": "object",
            "properties": item_props,
            "required": item_required,
        },
    }
    if eff_max_items > 0:
        items_schema["maxItems"] = eff_max_items
    root_props["items"] = items_schema

    return {
        "type": "object",
        "properties": root_props,
        "required": root_required,
    }


def _strip_legacy_template_markers(text: str) -> str:
    cleaned = _LEGACY_TEMPLATE_TOKEN_RE.sub("", str(text or ""))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _build_minified_moss_skeleton(schema: dict[str, Any]) -> str:
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    skeleton: dict[str, Any] = {}
    if "bbox_coord_space" in props:
        skeleton["bbox_coord_space"] = "normalized_0_to_1000"
    if "bbox_format" in props:
        fmt_enum = props["bbox_format"].get("enum") or ["yxyx"]
        skeleton["bbox_format"] = fmt_enum[0]
    if "source_images" in props:
        skeleton["source_images"] = [{
            "image_index": 1,
            "role": IMAGE_LAYOUT_ROLES[0],
            "description": "...",
        }]
    if "summary" in props:
        sum_props = props["summary"].get("properties", {})
        sum_ex: dict[str, Any] = {"caption": "..."}
        if "meta" in sum_props:
            sum_ex["meta"] = ["..."]
        if "palette" in sum_props:
            sum_ex["palette"] = ["#RRGGBB"]
        skeleton["summary"] = sum_ex
    if "items" in props:
        item_props = props["items"].get("items", {}).get("properties", {})
        fmt_enum = props.get("bbox_format", {}).get("enum") or ["yxyx"]
        item_ex: dict[str, Any] = {
            "id": 1,
            "label": "object",
            "caption": "...",
            "bbox": [0, 0, 500, 500] if fmt_enum[0] in ("yxyx", "xyxy") else [0, 0, 0, 0],
        }
        if "text" in item_props:
            item_ex["text"] = ""
        if "palette" in item_props:
            item_ex["palette"] = ["#RRGGBB"]
        if "source_image" in item_props:
            item_ex["source_image"] = 1
        if "role" in item_props:
            item_ex["role"] = IMAGE_LAYOUT_ROLES[0]
        skeleton["items"] = [item_ex]
    return json.dumps(skeleton, ensure_ascii=False, separators=(",", ":"))


def _build_image_inputs_manifest(input_images: int, spatial_anchor_image: int, parsed_roles: list[dict[str, Any]]) -> str:
    if not _is_multi_image_grounding_active(input_images, parsed_roles):
        return ""
    role_map = {entry["image_index"]: entry for entry in parsed_roles}
    count = max(int(input_images or 0), max(role_map.keys(), default=0))
    anchor = max(1, int(spatial_anchor_image or 1))
    lines = ["## Image Inputs Manifest"]
    for idx in range(1, count + 1):
        info = role_map.get(idx)
        role = info["role"] if info else ("spatial_anchor" if idx == anchor else "object_reference")
        anchor_tag = " [SPATIAL ANCHOR]" if idx == anchor else ""
        desc = f" — {info['description']}" if info and info.get("description") else ""
        lines.append(f"- Image {idx}{anchor_tag}: {role}{desc}")
    lines.append("Map every referenced image into `source_images` using exact 1-based `image_index` values.")
    return "\n".join(lines)


def project_moss_instruction_for_json_schema(
    base_instruction: str,
    schema: dict[str, Any],
    *,
    system_query: str = "",
    user_query: str = "",
    input_images: int = -1,
    spatial_anchor_image: int = 1,
    image_roles: str = "",
    min_items: int = 0,
    max_items: int = 0,
    jailbreak: bool = False,
    jailbreak_prefix: str = "",
    jailbreak_suffix: str = "",
) -> str:
    """Project a MOSS preset instruction onto the active JSON schema contract.

    Strips legacy literal template markers, appends a compact multi-image manifest
    when applicable, embeds a minified JSON skeleton mirroring the exact active
    schema, appends system/user query guidance, and optionally wraps with jailbreak
    prefix/suffix strings.
    """
    sections: list[str] = []
    if jailbreak and str(jailbreak_prefix or "").strip():
        sections.append(str(jailbreak_prefix).strip())

    cleaned_base = _strip_legacy_template_markers(base_instruction)
    if cleaned_base:
        sections.append(cleaned_base)

    parsed_roles = parse_image_roles(image_roles, input_images=input_images, spatial_anchor_image=spatial_anchor_image)
    manifest = _build_image_inputs_manifest(input_images, spatial_anchor_image, parsed_roles)
    if manifest:
        sections.append(manifest)

    fmt_enum = schema.get("properties", {}).get("bbox_format", {}).get("enum") or ["yxyx"]
    bbox_fmt = fmt_enum[0]
    coord_hint = "[ymin, xmin, ymax, xmax]" if bbox_fmt == "yxyx" else "[xmin, ymin, xmax, ymax]"
    skeleton = _build_minified_moss_skeleton(schema)
    contract_lines = [
        "## Output JSON Contract",
        f"Return exactly one JSON object matching the active response schema (`bbox_coord_space`: `\"normalized_0_to_1000\"`, `bbox_format`: `\"{bbox_fmt}\"` with {coord_hint} integer/float bounds in 0..1000).",
        f"Skeleton: {skeleton}",
    ]
    sections.append("\n".join(contract_lines))

    query_lines: list[str] = []
    if str(system_query or "").strip():
        query_lines.append(f"System guidance: {str(system_query).strip()}")
    if str(user_query or "").strip():
        query_lines.append(f"User request: {str(user_query).strip()}")
    eff_min = max(0, int(min_items or 0))
    eff_max = max(0, int(max_items or 0))
    if eff_min > 0 and eff_max > 0:
        query_lines.append(f"Item count target: return between {eff_min} and {eff_max} localized items.")
    elif eff_min > 0:
        query_lines.append(f"Item count target: return at least {eff_min} localized items.")
    elif eff_max > 0:
        query_lines.append(f"Item count target: return at most {eff_max} localized items.")
    if query_lines:
        sections.append("## Active Request\n" + "\n".join(query_lines))

    if jailbreak and str(jailbreak_suffix or "").strip():
        sections.append(str(jailbreak_suffix).strip())

    return "\n\n".join(sections).strip()


def build_moss_layout_config(
    preset_key: str,
    *,
    coord_format: str = "auto_from_preset",
    include_palette: str = "preset_default",
    include_text_field: str = "preset_default",
    input_images: int = -1,
    spatial_anchor_image: int = 1,
    image_roles: str = "",
    min_items: int = 0,
    max_items: int = 0,
    jailbreak: bool = False,
) -> dict[str, Any]:
    """Build the serializable configuration dict emitted on the ``IMAGE_LAYOUT_CONFIG`` socket."""
    spec = get_moss_preset_spec(preset_key)
    resolved_coord_format = _resolve_coord_format(spec, coord_format)
    include_item_palette, require_item_palette, include_summary_palette = _resolve_palette_mode(spec, include_palette)
    include_text = _resolve_text_field_enabled(spec, include_text_field)
    parsed_roles = parse_image_roles(image_roles, input_images=input_images, spatial_anchor_image=spatial_anchor_image)
    return {
        "preset_key": str(preset_key or "").strip(),
        "mode": spec.mode,
        "detail_level": spec.detail_level,
        "coord_format": resolved_coord_format,
        "bbox_coord_space": "normalized_0_to_1000",
        "include_palette": include_item_palette,
        "require_palette": require_item_palette,
        "include_summary_palette": include_summary_palette,
        "include_text_field": include_text,
        "input_images": int(input_images if input_images is not None else -1),
        "spatial_anchor_image": max(1, int(spatial_anchor_image or 1)),
        "image_roles": parsed_roles,
        "multi_image_grounding": spec.supports_multi_image and _is_multi_image_grounding_active(input_images, parsed_roles),
        "min_items": max(spec.requires_min_items, int(min_items or 0)),
        "max_items": max(0, int(max_items or 0)),
        "jailbreak": bool(jailbreak),
    }


def _find_balanced_json_span(text: str) -> tuple[int, int] | None:
    """Return ``(start, end)`` of the first balanced ``{...}`` or ``[...]`` span."""
    start = -1
    open_ch = ""
    close_ch = ""
    for i, ch in enumerate(text):
        if ch == "{":
            start, open_ch, close_ch = i, "{", "}"
            break
        if ch == "[":
            start, open_ch, close_ch = i, "[", "]"
            break
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return start, i + 1
    return None


def extract_image_layout_json(text: str) -> tuple[Any, list[str]]:
    """Extract and parse the first balanced JSON object/array from raw VLM output.

    Strips ``<think>...</think>`` reasoning blocks and markdown code fences before
    scanning for balanced braces/brackets while respecting string escapes.
    """
    diagnostics: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return None, ["Input text is empty."]
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if cleaned != text:
        diagnostics.append("Stripped <think> block.")
    fence_match = _CODE_FENCE_RE.search(cleaned)
    candidate = fence_match.group(1).strip() if fence_match else cleaned.strip()
    if fence_match:
        diagnostics.append("Stripped markdown code fence.")

    try:
        return json.loads(candidate), diagnostics
    except (ValueError, TypeError):
        pass

    span = _find_balanced_json_span(candidate)
    if span is None and fence_match:
        span = _find_balanced_json_span(cleaned)
        if span is not None:
            candidate = cleaned
    if span is None:
        diagnostics.append("No balanced JSON object or array found.")
        return None, diagnostics

    snippet = candidate[span[0]:span[1]]
    try:
        return json.loads(snippet), diagnostics
    except (ValueError, TypeError) as exc:
        diagnostics.append(f"JSON decode failed: {exc}")
        return None, diagnostics


def _normalize_hex_palette(raw_palette: Any, *, item_label: str, diagnostics: list[str]) -> list[str]:
    if not isinstance(raw_palette, list):
        return []
    out: list[str] = []
    for entry in raw_palette:
        token = str(entry or "").strip()
        if not token:
            continue
        if _HEX_COLOR_RE.match(token):
            hex_val = token if token.startswith("#") else f"#{token}"
            out.append(hex_val.upper())
        elif _SHORT_HEX_COLOR_RE.match(token):
            raw = token.lstrip("#").upper()
            out.append(f"#{raw[0]}{raw[0]}{raw[1]}{raw[1]}{raw[2]}{raw[2]}")
        else:
            diagnostics.append(f"Dropped invalid palette color {token!r} on {item_label}.")
    return out


def _resolve_input_coord_space(
    payload: dict[str, Any],
    layout_config: dict[str, Any] | None,
    input_coord_space: str,
) -> str:
    explicit = str(input_coord_space or "auto_from_config_or_json").strip().lower()
    if explicit and explicit != "auto_from_config_or_json":
        if explicit in ("moss_centered_pixels", "abs_centralized"):
            return "moss_centered_pixels"
        if explicit in ("qwen_0_to_1000", "qwen_xyxy", "xyxy_qwen", "xyxy"):
            return "qwen_0_to_1000"
        return "gemini_0_to_1000"

    cfg_fmt = str((layout_config or {}).get("coord_format") or "").strip().lower()
    if cfg_fmt in ("abs_centralized", "moss_centered_pixels"):
        return "moss_centered_pixels"
    if cfg_fmt in ("xyxy", "xyxy_qwen", "qwen_0_to_1000"):
        return "qwen_0_to_1000"
    if cfg_fmt in ("yxyx", "yxyx_gemini", "gemini_0_to_1000"):
        return "gemini_0_to_1000"

    raw_space = str(payload.get("bbox_coord_space") or "").strip().lower()
    if raw_space in ("abs_centralized", "moss_centered_pixels"):
        return "moss_centered_pixels"
    raw_fmt = str(payload.get("bbox_format") or "").strip().lower()
    if raw_fmt == "xyxy":
        return "qwen_0_to_1000"
    return "gemini_0_to_1000"


def _convert_bbox_to_norm_yxyx(
    raw_bbox: Any,
    coord_space: str,
    width: int,
    height: int,
    *,
    item_idx: int,
    diagnostics: list[str],
    raise_on_error: bool,
) -> list[int] | None:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        msg = f"Item {item_idx}: invalid bbox length/type {raw_bbox!r}."
        if raise_on_error:
            raise ValueError(msg)
        diagnostics.append(msg)
        return None
    try:
        b0, b1, b2, b3 = (float(v) for v in raw_bbox)
    except (TypeError, ValueError) as exc:
        msg = f"Item {item_idx}: non-numeric bbox {raw_bbox!r}."
        if raise_on_error:
            raise ValueError(msg) from exc
        diagnostics.append(msg)
        return None
    if any(not math.isfinite(v) for v in (b0, b1, b2, b3)):
        msg = f"Item {item_idx}: non-finite bbox {raw_bbox!r}."
        if raise_on_error:
            raise ValueError(msg)
        diagnostics.append(msg)
        return None

    w = max(1, int(width or 1024))
    h = max(1, int(height or 1024))
    if coord_space == "moss_centered_pixels":
        y0 = (b0 + (h // 2)) * 1000.0 / h
        x0 = (b1 + (w // 2)) * 1000.0 / w
        y1 = (b2 + (h // 2)) * 1000.0 / h
        x1 = (b3 + (w // 2)) * 1000.0 / w
    elif coord_space == "qwen_0_to_1000":
        x0, y0, x1, y1 = b0, b1, b2, b3
    else:
        y0, x0, y1, x1 = b0, b1, b2, b3

    if y0 > y1:
        if raise_on_error:
            raise ValueError(f"Item {item_idx}: inverted y bounds ({y0} > {y1}).")
        diagnostics.append(f"Item {item_idx}: swapped inverted y bounds ({y0} > {y1}).")
        y0, y1 = y1, y0
    if x0 > x1:
        if raise_on_error:
            raise ValueError(f"Item {item_idx}: inverted x bounds ({x0} > {x1}).")
        diagnostics.append(f"Item {item_idx}: swapped inverted x bounds ({x0} > {x1}).")
        x0, x1 = x1, x0

    clamped: list[int] = []
    for axis, val in (("ymin", y0), ("xmin", x0), ("ymax", y1), ("xmax", x1)):
        if val < 0.0 or val > 1000.0:
            diagnostics.append(f"Item {item_idx}: clamped {axis}={val:.2f} into [0, 1000].")
        clamped.append(int(max(0, min(1000, round(val)))))
    return clamped


def _normalize_policy(validation_policy: str) -> str:
    policy = str(validation_policy or "sanitize_and_warn").strip().lower()
    if policy in IMAGE_LAYOUT_VALIDATION_POLICIES:
        return policy
    return "sanitize_and_warn"


def normalize_image_layout_payload(
    parsed_or_text: Any,
    *,
    layout_config: dict[str, Any] | None = None,
    width: int = 0,
    height: int = 0,
    input_coord_space: str = "auto_from_config_or_json",
    validation_policy: str = "sanitize_and_warn",
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Normalize a raw VLM string or parsed JSON payload into canonical 0..1000 ``yxyx`` form.

    Never flips normalized coordinates into centered pixels via negative-value sniffing;
    always resolves coordinate space explicitly from ``input_coord_space``, ``layout_config``,
    payload metadata, or the ``gemini_0_to_1000`` default.
    """
    policy = _normalize_policy(validation_policy)
    raise_on_error = policy == "raise_error"
    diagnostics: list[str] = []

    parsed = parsed_or_text
    if isinstance(parsed_or_text, str):
        parsed, extract_diags = extract_image_layout_json(parsed_or_text)
        diagnostics.extend(extract_diags)

    if isinstance(parsed, list):
        payload: dict[str, Any] = {"items": parsed}
        diagnostics.append("Wrapped top-level JSON list into {'items': ...}.")
    elif isinstance(parsed, dict):
        payload = parsed
    else:
        msg = "Payload is not a valid JSON object or array."
        if raise_on_error:
            raise ValueError(msg)
        diagnostics.append(msg)
        fallback_caption = parsed_or_text.strip() if isinstance(parsed_or_text, str) else ""
        canonical = {
            "bbox_coord_space": "normalized_0_to_1000",
            "bbox_format": "yxyx",
            "summary": {
                "caption": fallback_caption
            },
            "items": [],
        }
        return canonical, [], ([] if policy == "ignore" else diagnostics)

    coord_space = _resolve_input_coord_space(payload, layout_config, input_coord_space)
    cfg = layout_config or {}
    declared_input_images = int(cfg.get("input_images") if cfg.get("input_images") is not None else -1)
    min_items = max(0, int(cfg.get("min_items") or 0))
    max_items = max(0, int(cfg.get("max_items") or 0))

    raw_summary = payload.get("summary")
    summary_obj: dict[str, Any] = {}
    if isinstance(raw_summary, dict):
        summary_obj["caption"] = str(raw_summary.get("caption") or "").strip()
        if isinstance(raw_summary.get("meta"), list):
            meta_tags = [str(t).strip() for t in raw_summary["meta"] if str(t).strip()]
            if meta_tags:
                summary_obj["meta"] = meta_tags
        if raw_summary.get("canvas"):
            summary_obj["canvas"] = str(raw_summary["canvas"]).strip()
        if isinstance(raw_summary.get("palette"), list):
            pal = _normalize_hex_palette(raw_summary["palette"], item_label="summary", diagnostics=diagnostics)
            if pal:
                summary_obj["palette"] = pal
    elif isinstance(raw_summary, str):
        summary_obj["caption"] = raw_summary.strip()
    else:
        summary_obj["caption"] = str(payload.get("caption") or "").strip()

    raw_source_images = payload.get("source_images")
    norm_source_images: list[dict[str, Any]] = []
    if isinstance(raw_source_images, list):
        for s_idx, entry in enumerate(raw_source_images, start=1):
            if not isinstance(entry, dict):
                continue
            try:
                img_idx = int(entry.get("image_index", s_idx))
            except (TypeError, ValueError):
                msg = f"source_images[{s_idx - 1}]: invalid image_index {entry.get('image_index')!r}."
                if raise_on_error:
                    raise ValueError(msg)
                diagnostics.append(msg)
                continue
            if img_idx < 1 or (declared_input_images > 0 and img_idx > declared_input_images):
                msg = f"source_images[{s_idx - 1}]: image_index {img_idx} out of range (1..{declared_input_images})."
                if raise_on_error:
                    raise ValueError(msg)
                diagnostics.append(msg)
            norm_entry: dict[str, Any] = {
                "image_index": img_idx,
                "role": _normalize_role(str(entry.get("role") or ""), img_idx, int(cfg.get("spatial_anchor_image") or 1)),
            }
            if entry.get("description"):
                norm_entry["description"] = str(entry["description"]).strip()
            norm_source_images.append(norm_entry)

    raw_items = payload.get("items")
    if raw_items is None and isinstance(payload.get("elements"), list):
        raw_items = payload["elements"]
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list):
        msg = "Field 'items' must be a list."
        if raise_on_error:
            raise ValueError(msg)
        diagnostics.append(msg)
        raw_items = []

    norm_items: list[dict[str, Any]] = []
    elements: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(raw_items, start=1):
        if not isinstance(raw_item, dict):
            msg = f"Item {idx}: expected object, got {type(raw_item).__name__}."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)
            continue
        norm_bbox = _convert_bbox_to_norm_yxyx(
            raw_item.get("bbox"),
            coord_space,
            width=width,
            height=height,
            item_idx=idx,
            diagnostics=diagnostics,
            raise_on_error=raise_on_error,
        )
        if norm_bbox is None:
            continue

        raw_label = str(raw_item.get("label", raw_item.get("type", "object")) or "object").strip().lower()
        if raw_label not in IMAGE_LAYOUT_ITEM_LABELS:
            raw_label = "text" if raw_label == "text" else ("character" if raw_label in ("person", "subject", "human") else "object")
        desc = next((str(raw_item.get(k) or "").strip() for k in ("caption", "description", "desc") if str(raw_item.get(k) or "").strip()), "")
        try:
            item_id = int(raw_item.get("id", idx))
        except (TypeError, ValueError):
            item_id = idx

        norm_item: dict[str, Any] = {
            "id": item_id,
            "label": raw_label,
            "description": desc,
            "bbox": norm_bbox,
        }
        element: dict[str, Any] = {
            "id": item_id,
            "type": "text" if raw_label == "text" else "obj",
            "label": raw_label,
            "bbox": list(norm_bbox),
            "box": list(norm_bbox),
            "desc": desc,
        }
        if raw_label == "text" or "text" in raw_item:
            text_val = str(raw_item.get("text") or "").strip()
            norm_item["text"] = text_val
            if raw_label == "text":
                element["text"] = text_val

        raw_pal = raw_item.get("palette") if raw_item.get("palette") is not None else raw_item.get("color_palette")
        if isinstance(raw_pal, list):
            pal = _normalize_hex_palette(raw_pal, item_label=f"item {idx}", diagnostics=diagnostics)
            if pal:
                norm_item["palette"] = pal
                element["color_palette"] = list(pal)

        if isinstance(raw_item.get("tags"), list):
            tags = [str(t).strip() for t in raw_item["tags"] if str(t).strip()]
            if tags:
                norm_item["tags"] = tags
                element["tags"] = list(tags)

        if "source_image" in raw_item and raw_item["source_image"] is not None:
            src_idx: int | None = None
            try:
                src_idx = int(raw_item["source_image"])
            except (TypeError, ValueError) as exc:
                msg = f"Item {idx}: invalid source_image {raw_item['source_image']!r}."
                if raise_on_error:
                    raise ValueError(msg) from exc
                diagnostics.append(msg)
            if src_idx is not None:
                if src_idx < 1 or (declared_input_images > 0 and src_idx > declared_input_images):
                    msg = f"Item {idx}: source_image {src_idx} out of range (1..{declared_input_images})."
                    if raise_on_error:
                        raise ValueError(msg)
                    diagnostics.append(msg)
                norm_item["source_image"] = src_idx
                element["source_image"] = src_idx

        if raw_item.get("role"):
            role = _normalize_role(str(raw_item["role"]), norm_item.get("source_image", 1), int(cfg.get("spatial_anchor_image") or 1))
            norm_item["role"] = role
            element["role"] = role

        norm_items.append(norm_item)
        elements.append(element)

    if min_items > 0 and len(norm_items) < min_items:
        msg = f"Item count {len(norm_items)} is below min_items={min_items}."
        if raise_on_error:
            raise ValueError(msg)
        diagnostics.append(msg)
    if max_items > 0 and len(norm_items) > max_items:
        msg = f"Item count {len(norm_items)} exceeds max_items={max_items}."
        if raise_on_error:
            raise ValueError(msg)
        diagnostics.append(msg)

    canonical_payload: dict[str, Any] = {
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "yxyx",
        "summary": summary_obj,
        "items": norm_items,
    }
    if norm_source_images:
        canonical_payload["source_images"] = norm_source_images

    return canonical_payload, elements, ([] if policy == "ignore" else diagnostics)


def _format_moss_image_layout_json(canonical: dict[str, Any], width: int, height: int) -> str:
    w_px = max(16, int(width or 0) if int(width or 0) > 0 else 1024)
    h_px = max(16, int(height or 0) if int(height or 0) > 0 else 1024)
    items_out: list[dict[str, Any]] = []
    for item in canonical.get("items", []):
        y0, x0, y1, x1 = (float(v) for v in item["bbox"])
        out_item: dict[str, Any] = {
            "label": item.get("label", "object"),
            "caption": item.get("description", ""),
        }
        if item.get("label") == "text":
            out_item["text"] = item.get("text", "")
        if item.get("tags"):
            out_item["tags"] = list(item["tags"])
        if item.get("palette"):
            out_item["palette"] = list(item["palette"])
        out_item["bbox"] = [
            math.floor(round(y0 * h_px / 1000, 9)) - h_px // 2,
            math.floor(round(x0 * w_px / 1000, 9)) - w_px // 2,
            math.ceil(round(y1 * h_px / 1000, 9)) - h_px // 2,
            math.ceil(round(x1 * w_px / 1000, 9)) - w_px // 2,
        ]
        items_out.append(out_item)
    if not items_out:
        return str((canonical.get("summary") or {}).get("caption") or "").strip()
    summary_in = canonical.get("summary") or {}
    summary_out: dict[str, Any] = {}
    if summary_in.get("meta"):
        summary_out["meta"] = list(summary_in["meta"])
    if summary_in.get("canvas"):
        summary_out["canvas"] = summary_in["canvas"]
    summary_out["caption"] = summary_in.get("caption", "")
    if summary_in.get("palette"):
        summary_out["palette"] = list(summary_in["palette"])
    layout = {
        "summary": summary_out,
        "items": items_out,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


def _format_moss_image_prose(canonical: dict[str, Any], _width: int, _height: int) -> str:
    parts: list[str] = []
    summary_caption = str((canonical.get("summary") or {}).get("caption") or "").strip()
    if summary_caption:
        parts.append(summary_caption)
    for item in canonical.get("items", []):
        desc = str(item.get("description") or "").strip()
        if not desc:
            continue
        if item.get("label") == "text" and item.get("text"):
            parts.append(f'{desc} Text reads "{item["text"]}".')
        else:
            parts.append(desc)
    return " ".join(parts).strip()


def _format_normalized_layout_json(canonical: dict[str, Any], _width: int, _height: int) -> str:
    return json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))


def _format_plain_caption_tags(canonical: dict[str, Any], _width: int, _height: int) -> str:
    summary = canonical.get("summary") or {}
    caption = str(summary.get("caption") or "").strip()
    meta = [str(t).strip() for t in (summary.get("meta") or []) if str(t).strip()]
    if caption and meta:
        return f"{caption}, {', '.join(meta)}"
    return caption or ", ".join(meta)


_IMAGE_LAYOUT_FORMATTERS: dict[str, Callable[[dict[str, Any], int, int], str]] = {
    "moss_image_layout_json": _format_moss_image_layout_json,
    "moss_image_prose": _format_moss_image_prose,
    "normalized_layout_json": _format_normalized_layout_json,
    "plain_caption_tags": _format_plain_caption_tags,
}


def compile_image_layout_json_to_format(
    vlm_json: str | dict[str, Any] | list[Any],
    *,
    target_format: str = "moss_image_layout_json",
    layout_config: dict[str, Any] | None = None,
    width: int = 0,
    height: int = 0,
    input_coord_space: str = "auto_from_config_or_json",
    validation_policy: str = "sanitize_and_warn",
) -> tuple[str, str, list[dict[str, Any]], str]:
    """Normalize VLM layout JSON and compile it using the selected target formatter.

    Returns ``(formatted_prompt, canonical_json_str, elements, validation_report)``.
    """
    canonical, elements, diagnostics = normalize_image_layout_payload(
        vlm_json,
        layout_config=layout_config,
        width=width,
        height=height,
        input_coord_space=input_coord_space,
        validation_policy=validation_policy,
    )
    fmt_key = str(target_format or "moss_image_layout_json").strip()
    formatter = _IMAGE_LAYOUT_FORMATTERS.get(fmt_key)
    if formatter is None:
        raise ValueError(f"Unsupported target_format {fmt_key!r}. Expected one of {IMAGE_LAYOUT_TARGET_FORMATS}.")
    formatted_prompt = formatter(canonical, width, height)
    canonical_json_str = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
    validation_report = "\n".join(diagnostics) if diagnostics else "OK"
    return formatted_prompt, canonical_json_str, elements, validation_report

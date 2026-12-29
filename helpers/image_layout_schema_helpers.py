from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .json_helpers import parse_llm_json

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
IMAGE_LAYOUT_SCHEMA_TARGETS = (
    "gemini_safe",
    "strict_local",
)
IMAGE_LAYOUT_GENERATION_STAGES = (
    "single_pass",
    "stage1_boxes_only",
    "stage2_describe_boxes",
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


def _compute_expected_image_count(input_images: int, parsed_roles: list[dict[str, Any]]) -> int:
    max_role_idx = max((int(entry.get("image_index") or 0) for entry in parsed_roles if isinstance(entry, dict)), default=0)
    return max(1, int(input_images or 0), len(parsed_roles), max_role_idx)


def _resolve_schema_target(schema_target: str) -> str:
    mode = str(schema_target or "gemini_safe").strip().lower()
    if mode == "strict_local":
        return "strict_local"
    return "gemini_safe"


def _resolve_generation_stage(generation_stage: str) -> str:
    stage = str(generation_stage or "single_pass").strip().lower()
    if stage in IMAGE_LAYOUT_GENERATION_STAGES:
        return stage
    return "single_pass"


def _normalize_anchor_label(raw_item: dict[str, Any]) -> str:
    raw_label = str(raw_item.get("label", raw_item.get("type", "object")) or "object").strip().lower()
    if raw_label in IMAGE_LAYOUT_ITEM_LABELS:
        return raw_label
    if raw_label == "text":
        return "text"
    if raw_label in ("person", "subject", "human"):
        return "character"
    return "object"


def _parse_stage1_anchors(
    stage1_json: str,
    *,
    target_coord_format: str | None = None,
    spatial_anchor_image: int = 1,
) -> list[dict[str, Any]]:
    """Extract Stage 1 anchor items (id, label, optional source_image/role, bbox) from JSON text."""
    text = str(stage1_json or "").strip()
    if not text:
        return []
    parsed, _ = extract_image_layout_json(text)
    if isinstance(parsed, list):
        raw_items = parsed
        src_fmt = ""
    elif isinstance(parsed, dict):
        raw_items = parsed.get("items")
        if raw_items is None and isinstance(parsed.get("elements"), list):
            raw_items = parsed["elements"]
        src_fmt = str(parsed.get("bbox_format") or "").strip().lower()
    else:
        return []
    if not isinstance(raw_items, list):
        return []

    tgt_fmt = str(target_coord_format or "").strip().lower()
    swap_axes = src_fmt in ("yxyx", "xyxy") and tgt_fmt in ("yxyx", "xyxy") and src_fmt != tgt_fmt
    anchors: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(raw_items, start=1):
        if not isinstance(raw_item, dict):
            continue
        raw_bbox = raw_item.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            continue
        try:
            vals = [float(v) for v in raw_bbox]
        except (TypeError, ValueError):
            continue
        if any(not math.isfinite(v) for v in vals):
            continue
        if swap_axes:
            vals = [vals[1], vals[0], vals[3], vals[2]]
        clean_bbox = [int(v) if float(v).is_integer() else round(v, 4) for v in vals]
        try:
            item_id = int(raw_item.get("id", idx))
        except (TypeError, ValueError):
            item_id = idx
        anchor: dict[str, Any] = {
            "id": item_id,
            "label": _normalize_anchor_label(raw_item),
        }
        if raw_item.get("source_image") is not None:
            try:
                anchor["source_image"] = int(raw_item["source_image"])
            except (TypeError, ValueError):
                pass
        if raw_item.get("role"):
            anchor["role"] = _normalize_role(
                str(raw_item["role"]),
                anchor.get("source_image", 1),
                max(1, int(spatial_anchor_image or 1)),
            )
        anchor["bbox"] = clean_bbox
        anchors.append(anchor)
    return anchors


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
    schema_target: str = "gemini_safe",
    generation_stage: str = "single_pass",
    stage1_json: str = "",
    legacy_compat: bool = False,
) -> dict[str, Any]:
    """Build a Draft-7 JSON Schema for MOSS layout generation.

    Invariants:
    - ``schema_target="gemini_safe"`` (default) emits zero ``minLength``, ``minItems``,
      or ``maxItems`` constraints anywhere (keeps Gemini CFG safe).
    - ``schema_target="strict_local"`` adds length and array-size bounds for
      ``UC_TextGenerate`` schema validation and repair retries.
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
    eff_target = _resolve_schema_target(schema_target)
    strict_local = eff_target == "strict_local"
    eff_stage = "single_pass" if legacy_compat else _resolve_generation_stage(generation_stage)
    stage1_anchors = (_parse_stage1_anchors(
        stage1_json,
        target_coord_format=resolved_coord_format,
        spatial_anchor_image=spatial_anchor_image,
    ) if eff_stage == "stage2_describe_boxes" else [])

    eff_min_items = max(spec.requires_min_items, int(min_items or 0))
    eff_max_items = max(0, int(max_items or 0))
    max_img = max(1, int(input_images)) if int(input_images or -1) > 0 else 16
    expected_image_count = _compute_expected_image_count(input_images, parsed_roles)

    coord_order_desc = "[ymin, xmin, ymax, xmax] normalized 0 to 1000" if resolved_coord_format == "yxyx" else "[xmin, ymin, xmax, ymax] normalized 0 to 1000"
    anchor_phrase = "the first input image" if int(spatial_anchor_image or 1) <= 1 else f"input image {int(spatial_anchor_image)}"

    meta_item_schema: dict[str, Any] = {"type": "string"}
    if strict_local:
        meta_item_schema["minLength"] = 1
    meta_schema: dict[str, Any] = {
        "type": "array",
        "items": meta_item_schema,
        "description": "1 to 3 short style, medium, camera, or lighting tags.",
    }
    if strict_local:
        meta_schema["minItems"] = 1
        meta_schema["maxItems"] = 4

    canvas_schema: dict[str, Any] = {
        "type": "string",
        "enum": ["single", "multi_panel", "collage"],
        "description": "Canvas layout type: 'single', 'multi_panel', or 'collage'.",
    }

    summary_caption_schema: dict[str, Any] = {
        "type": "string",
        "description": "Direct visual summary of the complete target scene (setting, framing, lighting, style, and primary subjects).",
    }
    if strict_local:
        summary_caption_schema["minLength"] = 1

    if legacy_compat:
        summary_props: dict[str, Any] = {
            "caption": summary_caption_schema,
            "meta": meta_schema,
            "canvas": canvas_schema,
        }
        summary_required = ["caption"]
    else:
        summary_props = {
            "meta": meta_schema,
            "canvas": canvas_schema,
            "caption": summary_caption_schema,
        }
        summary_required = ["meta", "canvas", "caption"]
    if include_summary_palette:
        summary_palette_schema: dict[str, Any] = {
            "type": "array",
            "items": {
                "type": "string"
            },
            "description": "2 to 5 dominant uppercase #RRGGBB hex colors across the overall scene.",
        }
        if strict_local:
            summary_palette_schema["maxItems"] = 5
        summary_props["palette"] = summary_palette_schema
        if include_palette == "required":
            summary_required.append("palette")

    bbox_schema: dict[str, Any] = {
        "type": "array",
        "items": {
            "type": "number"
        },
        "description": f"Exactly 4 numbers in {coord_order_desc}, anchored to {anchor_phrase}.",
    }
    if strict_local:
        bbox_schema["minItems"] = 4
        bbox_schema["maxItems"] = 4

    item_caption_desc = "Concise visual description of this item's appearance, pose, material, and placement in the target image." if spec.detail_level == "short" else "Visual description of this item in the target image. Give primary, replaced, or edited subjects full concrete visual detail (identity, attire, materials, accessories, pose, lighting), and keep minor props and background regions brief."
    item_caption_schema: dict[str, Any] = {
        "type": "string",
        "description": item_caption_desc,
    }
    if strict_local:
        item_caption_schema["minLength"] = 1

    source_image_schema = {
        "type": "integer",
        "minimum": 1,
        "maximum": max_img,
        "description": "1-based index of the input image supplying this item's primary visual appearance (for a replaced subject, use the identity-supplying image while bbox and pose follow the spatial anchor).",
    }
    role_schema = {
        "type": "string",
        "enum": list(IMAGE_LAYOUT_ROLES),
        "description": "Functional role of the referenced source image for this item.",
    }

    if legacy_compat:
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
            "caption": item_caption_schema,
            "bbox": bbox_schema,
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
                "description": "Exact visible text content when label is 'text'. Leave empty otherwise.",
            }
        if multi_image:
            item_props["source_image"] = source_image_schema
            item_props["role"] = role_schema
            item_required.extend(["source_image", "role"])
    else:
        include_item_id = eff_stage in ("stage1_boxes_only", "stage2_describe_boxes")
        item_props = {}
        item_required = []
        if include_item_id:
            item_props["id"] = {
                "type": "integer",
                "minimum": 1,
                "description": "1-based unique identifier for this layout item.",
            }
            item_required.append("id")
        item_props["label"] = {
            "type": "string",
            "enum": list(IMAGE_LAYOUT_ITEM_LABELS),
            "description": "Item category: 'character', 'object', or 'text'.",
        }
        item_required.append("label")
        if multi_image:
            item_props["source_image"] = source_image_schema
            item_props["role"] = role_schema
            item_required.extend(["source_image", "role"])
        item_props["bbox"] = bbox_schema
        item_required.append("bbox")
        if eff_stage != "stage1_boxes_only":
            item_props["caption"] = item_caption_schema
            item_required.append("caption")
            if include_item_palette:
                item_palette_schema: dict[str, Any] = {
                    "type": "array",
                    "items": {
                        "type": "string"
                    },
                    "description": "2 to 4 uppercase #RRGGBB hex colors belonging to this item.",
                }
                if strict_local:
                    item_palette_schema["maxItems"] = 4
                item_props["palette"] = item_palette_schema
                if require_item_palette:
                    item_required.append("palette")
            if include_text:
                item_props["text"] = {
                    "type": "string",
                    "description": "Exact visible text content when label is 'text'. Leave empty otherwise.",
                }

    items_desc = "Ordered list of distinct primary characters, major objects, and visible text regions. Do not split minor clothing or body parts into separate items."
    if eff_stage == "stage1_boxes_only":
        items_desc = "Ordered list of localized spatial anchor items (id, label, and bbox only)."
    elif eff_stage == "stage2_describe_boxes" and stage1_anchors:
        items_desc += f" Describe all {len(stage1_anchors)} locked Stage 1 anchor items while keeping their exact id, label, and bbox."
    if eff_min_items > 0 and eff_max_items > 0:
        items_desc += f" Target between {eff_min_items} and {eff_max_items} items."
    elif eff_min_items > 0:
        items_desc += f" Include at least {eff_min_items} items when visible."
    elif eff_max_items > 0:
        items_desc += f" Include at most {eff_max_items} most important items."

    if legacy_compat:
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
    else:
        root_props = {
            "bbox_coord_space": {
                "type": "string",
                "enum": ["normalized_0_to_1000"],
                "description": "Coordinate space used by every items[].bbox array: normalized 0 to 1000 top-left grid.",
            },
            "bbox_format": {
                "type": "string",
                "enum": [resolved_coord_format],
                "description": f"Exact axis ordering for every items[].bbox array: '{resolved_coord_format}'.",
            },
        }
        root_required = ["bbox_coord_space", "bbox_format"]

    if multi_image:
        source_image_item_props: dict[str, Any] = {
            "image_index": {
                "type": "integer",
                "minimum": 1,
                "maximum": max_img,
                "description": "1-based input image index matching Image N / Picture N.",
            },
            "role": {
                "type": "string",
                "enum": list(IMAGE_LAYOUT_ROLES),
                "description": "Assigned role for this input image.",
            },
            "description": {
                "type": "string",
                "description": "Concrete visual elements to take or preserve from this image.",
            },
        }
        if not legacy_compat:
            source_image_item_props["discard"] = {
                "type": "string",
                "description": "Optional elements from this image to exclude from the target scene when replacing or filtering content.",
            }
        source_images_schema: dict[str, Any] = {
            "type": "array",
            "description": f"Manifest of all {expected_image_count} input reference image(s) and their assigned roles.",
            "items": {
                "type": "object",
                "properties": source_image_item_props,
                "required": ["image_index", "role"],
            },
        }
        if strict_local:
            source_images_schema["minItems"] = expected_image_count
            if int(input_images or 0) > 0:
                source_images_schema["maxItems"] = expected_image_count
        root_props["source_images"] = source_images_schema
        if not legacy_compat:
            root_required.append("source_images")

    items_schema: dict[str, Any] = {
        "type": "array",
        "description": items_desc,
        "items": {
            "type": "object",
            "properties": item_props,
            "required": item_required,
        },
    }
    if strict_local:
        if eff_stage == "stage2_describe_boxes" and stage1_anchors:
            items_schema["minItems"] = len(stage1_anchors)
            items_schema["maxItems"] = len(stage1_anchors)
        else:
            items_schema["minItems"] = max(1, eff_min_items)
            if eff_max_items > 0:
                items_schema["maxItems"] = eff_max_items

    summary_obj_schema = {
        "type": "object",
        "properties": summary_props,
        "required": summary_required,
    }

    if legacy_compat:
        root_props["summary"] = summary_obj_schema
        root_props["items"] = items_schema
        if multi_image:
            root_required.append("source_images")
    else:
        root_props["items"] = items_schema
        root_required.append("items")
        if eff_stage != "stage1_boxes_only":
            root_props["summary"] = summary_obj_schema
            root_required.append("summary")

    return {
        "type": "object",
        "properties": root_props,
        "required": root_required,
    }


_STRIPPED_SCHEMA_HEADINGS = frozenset({
    "output format",
    "json schema and structure reiteration",
})
_STRIPPED_NON_JAILBREAK_HEADINGS = frozenset({
    "core identity and operational environment directives",
})


def _strip_legacy_template_markers(text: str) -> str:
    cleaned = _LEGACY_TEMPLATE_TOKEN_RE.sub("", str(text or ""))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _strip_legacy_moss_schema_sections(text: str, *, strip_identity_preamble: bool = True) -> str:
    """Remove hardcoded legacy JSON skeleton/format sections that conflict with the active dynamic response_schema."""
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"(?m)(?=^## )", normalized)
    kept: list[str] = []
    for block in blocks:
        stripped = block.strip()
        if not stripped:
            continue
        first_line = stripped.splitlines()[0].strip()
        if first_line.startswith("## "):
            heading = first_line[3:].strip().lower()
            if heading in _STRIPPED_SCHEMA_HEADINGS:
                continue
            if strip_identity_preamble and heading in _STRIPPED_NON_JAILBREAK_HEADINGS:
                continue
        kept.append(stripped)
    return "\n\n".join(kept).strip()


def _build_minified_moss_skeleton(
    schema: dict[str, Any],
    *,
    expected_image_count: int = 1,
    parsed_roles: list[dict[str, Any]] | None = None,
    spatial_anchor_image: int = 1,
) -> str:
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    fmt_enum = props.get("bbox_format", {}).get("enum") or ["yxyx"]
    bbox_fmt = fmt_enum[0]
    role_map = {entry["image_index"]: entry for entry in (parsed_roles or [])}
    anchor = max(1, int(spatial_anchor_image or 1))
    skeleton: dict[str, Any] = {}
    for key in props:
        if key == "bbox_coord_space":
            coord_enum = props["bbox_coord_space"].get("enum") or ["normalized_0_to_1000"]
            skeleton["bbox_coord_space"] = coord_enum[0]
        elif key == "bbox_format":
            skeleton["bbox_format"] = bbox_fmt
        elif key == "source_images":
            target_count = 2 if (int(expected_image_count or 1) >= 2 or len(role_map) >= 2) else 1
            src_entries: list[dict[str, Any]] = []
            for img_idx in range(1, target_count + 1):
                info = role_map.get(img_idx)
                role = info["role"] if info else ("spatial_anchor" if img_idx == anchor else "subject_identity")
                src_entries.append({
                    "image_index": img_idx,
                    "role": role,
                    "description": "...",
                })
            skeleton["source_images"] = src_entries
        elif key == "items":
            item_props = props["items"].get("items", {}).get("properties", {})
            item_ex: dict[str, Any] = {}
            for ik in item_props:
                if ik == "id":
                    item_ex["id"] = 1
                elif ik == "label":
                    item_ex["label"] = "object"
                elif ik == "source_image":
                    item_ex["source_image"] = 1
                elif ik == "role":
                    item_ex["role"] = IMAGE_LAYOUT_ROLES[0]
                elif ik == "bbox":
                    item_ex["bbox"] = [0, 0, 500, 500] if bbox_fmt in ("yxyx", "xyxy") else [0, 0, 0, 0]
                elif ik == "caption":
                    item_ex["caption"] = "..."
                elif ik == "palette":
                    item_ex["palette"] = ["#RRGGBB"]
                elif ik == "text":
                    item_ex["text"] = ""
            skeleton["items"] = [item_ex]
        elif key == "summary":
            sum_props = props["summary"].get("properties", {})
            sum_ex: dict[str, Any] = {}
            for sk in sum_props:
                if sk == "meta":
                    sum_ex["meta"] = ["..."]
                elif sk == "canvas":
                    sum_ex["canvas"] = "..."
                elif sk == "caption":
                    sum_ex["caption"] = "..."
                elif sk == "palette":
                    sum_ex["palette"] = ["#RRGGBB"]
            skeleton["summary"] = sum_ex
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
        if info:
            role_text = info["role"]
        elif idx == anchor:
            role_text = "spatial_anchor"
        else:
            role_text = "infer role from user request"
        anchor_tag = " [SPATIAL ANCHOR]" if idx == anchor else ""
        desc = f" - {info['description']}" if info and info.get("description") else ""
        lines.append(f"- Image {idx} (Picture {idx}){anchor_tag}: {role_text}{desc}")
    lines.append("Map every input image into `source_images` using exact 1-based `image_index` values (`Image N` = `Picture N`), assigning unspecified roles from the user request.")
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
    generation_stage: str = "single_pass",
    stage1_json: str = "",
) -> str:
    """Project a MOSS preset instruction onto the active JSON schema contract.

    Strips legacy literal template markers, appends a compact multi-image manifest
    when applicable, embeds a minified JSON skeleton mirroring the exact active
    schema, appends stage directives (for two-stage grounding), appends
    system/user query guidance, and optionally wraps with jailbreak strings.
    """
    sections: list[str] = []
    if jailbreak and str(jailbreak_prefix or "").strip():
        sections.append(str(jailbreak_prefix).strip())

    cleaned_base = _strip_legacy_moss_schema_sections(_strip_legacy_template_markers(base_instruction), strip_identity_preamble=not jailbreak)
    if cleaned_base:
        sections.append(cleaned_base)

    parsed_roles = parse_image_roles(image_roles, input_images=input_images, spatial_anchor_image=spatial_anchor_image)
    manifest = _build_image_inputs_manifest(input_images, spatial_anchor_image, parsed_roles)
    if manifest:
        sections.append(manifest)

    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    req_keys = list(schema.get("required", [])) if isinstance(schema, dict) else []
    opt_keys = [k for k in props if k not in req_keys]
    fmt_enum = props.get("bbox_format", {}).get("enum") or ["yxyx"]
    bbox_fmt = fmt_enum[0]
    coord_hint = "[ymin, xmin, ymax, xmax]" if bbox_fmt == "yxyx" else "[xmin, ymin, xmax, ymax]"
    expected_image_count = _compute_expected_image_count(input_images, parsed_roles)
    skeleton = _build_minified_moss_skeleton(
        schema,
        expected_image_count=expected_image_count,
        parsed_roles=parsed_roles,
        spatial_anchor_image=spatial_anchor_image,
    )
    contract_lines = [
        "## Structured JSON Output Contract (Highest Priority - Overrides Legacy Formatting Only)",
        f"Emit exactly one valid minified JSON object matching the active response schema (`bbox_coord_space`: `\"normalized_0_to_1000\"`, `bbox_format`: `\"{bbox_fmt}\"` with 4 integer {coord_hint} bounds in 0..1000). Do not emit markdown fences or prose outside the JSON.",
        f"Active JSON shape (required keys {json.dumps(req_keys)}, optional keys {json.dumps(opt_keys)}):",
        skeleton,
        "Detail scaling: match each item `caption` to its visual importance and complexity rather than a fixed sentence quota. Give primary, replaced, or edited subjects full concrete visual detail, keep minor props and background regions brief, and write `summary.caption` as a direct visual summary of the complete target scene.",
        "Target synthesis: describe the target image requested by the user across all connected images (`Image N` = `Picture N`), following keep, replace, edit, and omit instructions instead of passively captioning one source image. Omit replaced elements and non-target reference framing unless requested in the target layout.",
        "Downstream mode: default to self-contained text-to-image descriptions without source-image tags or replacement meta-language because connected images are VLM visual evidence only. Only when the user explicitly requests downstream `Picture N` or MOSS-Image Edit conditioning, ground unchanged anchor details to `Picture N` and concentrate visual detail on edited or added regions.",
        "Item scoping: localize distinct main characters, key foreground or midground objects, and readable text regions. Do not fragment clothing, limbs, or minor background details into separate items unless requested.",
    ]
    sections.append("\n".join(contract_lines))

    eff_stage = _resolve_generation_stage(generation_stage)
    if eff_stage == "stage1_boxes_only":
        sections.append("\n".join([
            "## Stage 1: Spatial Grounding Only",
            "Locate the main visual anchor items (`character`, `object`, `text`) and emit only their `id`, `label`, (`source_image` and `role` when multi-image), and `bbox` coordinates.",
            "Do NOT write `caption`, `palette`, `text`, or `summary` fields in this Stage 1 pass.",
        ]))
    elif eff_stage == "stage2_describe_boxes":
        stage1_anchors = _parse_stage1_anchors(
            stage1_json,
            target_coord_format=bbox_fmt,
            spatial_anchor_image=spatial_anchor_image,
        )
        stage2_lines = [
            "## Stage 2: Locked Anchor Description",
            "Stage 1 spatial grounding is locked. Keep every Stage 1 anchor item's exact `id`, `label`, `bbox`" + (" (and `source_image`, `role`)" if "source_images" in schema.get("properties", {}) else "") + " without adding, dropping, reordering, or shifting any box.",
            "Write rich visual `caption` descriptions (plus `palette`/`text` when present in the schema) for every locked item and synthesize the full scene `summary`.",
        ]
        if stage1_anchors:
            stage2_lines.append("Locked Stage 1 anchors: " + json.dumps(stage1_anchors, ensure_ascii=False, separators=(",", ":")))
        sections.append("\n".join(stage2_lines))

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

    footer_lines = [
        "## Output Guardrails",
        "Follow the Active JSON shape above as authoritative for all keys, coordinate order, palette inclusion, and stage rules.",
        "Keep `summary.canvas` strictly one of `single`, `multi_panel`, or `collage`, and stop immediately after closing the root JSON object.",
    ]
    sections.append("\n".join(footer_lines))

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
    schema_target: str = "gemini_safe",
    generation_stage: str = "single_pass",
) -> dict[str, Any]:
    """Build the serializable configuration dict emitted on the ``IMAGE_LAYOUT_CONFIG`` socket."""
    spec = get_moss_preset_spec(preset_key)
    resolved_coord_format = _resolve_coord_format(spec, coord_format)
    include_item_palette, require_item_palette, include_summary_palette = _resolve_palette_mode(spec, include_palette)
    include_text = _resolve_text_field_enabled(spec, include_text_field)
    parsed_roles = parse_image_roles(image_roles, input_images=input_images, spatial_anchor_image=spatial_anchor_image)
    multi_image = spec.supports_multi_image and _is_multi_image_grounding_active(input_images, parsed_roles)
    expected_image_count = _compute_expected_image_count(input_images, parsed_roles) if multi_image else 1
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
        "multi_image_grounding": multi_image,
        "expected_image_count": expected_image_count,
        "schema_target": _resolve_schema_target(schema_target),
        "generation_stage": _resolve_generation_stage(generation_stage),
        "min_items": max(spec.requires_min_items, int(min_items or 0)),
        "max_items": max(0, int(max_items or 0)),
        "jailbreak": bool(jailbreak),
    }


def extract_image_layout_json(text: str) -> tuple[Any, list[str]]:
    """Extract and parse the first balanced JSON object/array from raw VLM output.

    Delegates wrapper stripping, balanced span extraction, and conservative syntax
    repair (escaped parentheses, missing commas, trailing commas) to
    ``parse_llm_json`` while rejecting truncated containers.
    """
    parsed, ok, _error_detail, diagnostics = parse_llm_json(text, expect_array=False, allow_alt_root=True, repair=True, allow_truncated=False)
    if not ok:
        return None, diagnostics
    return parsed, diagnostics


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


def _normalize_stage1_anchors(
    stage1_json: str,
    *,
    layout_config: dict[str, Any] | None,
    width: int,
    height: int,
    input_coord_space: str,
    diagnostics: list[str],
    raise_on_error: bool,
) -> list[dict[str, Any]]:
    text = str(stage1_json or "").strip()
    if not text:
        return []
    parsed, extract_diags = extract_image_layout_json(text)
    if parsed is None:
        msg = "stage1_json is not a valid JSON object or array."
        if raise_on_error:
            raise ValueError(msg)
        diagnostics.extend(extract_diags)
        diagnostics.append(msg)
        return []
    if isinstance(parsed, list):
        s1_payload: dict[str, Any] = {"items": parsed}
    elif isinstance(parsed, dict):
        s1_payload = parsed
    else:
        msg = "stage1_json must decode to a JSON object or array."
        if raise_on_error:
            raise ValueError(msg)
        diagnostics.append(msg)
        return []

    explicit = str(input_coord_space or "auto_from_config_or_json").strip().lower()
    if explicit and explicit != "auto_from_config_or_json":
        s1_coord_space = _resolve_input_coord_space(s1_payload, layout_config, input_coord_space)
    else:
        raw_space = str(s1_payload.get("bbox_coord_space") or "").strip().lower()
        raw_fmt = str(s1_payload.get("bbox_format") or "").strip().lower()
        if raw_space in ("abs_centralized", "moss_centered_pixels"):
            s1_coord_space = "moss_centered_pixels"
        elif raw_space == "normalized_0_to_1000" and raw_fmt in ("xyxy", "yxyx"):
            s1_coord_space = "qwen_0_to_1000" if raw_fmt == "xyxy" else "gemini_0_to_1000"
        elif raw_fmt in ("xyxy", "yxyx"):
            s1_coord_space = "qwen_0_to_1000" if raw_fmt == "xyxy" else "gemini_0_to_1000"
        else:
            s1_coord_space = _resolve_input_coord_space(s1_payload, layout_config, "auto_from_config_or_json")

    raw_items = s1_payload.get("items")
    if raw_items is None and isinstance(s1_payload.get("elements"), list):
        raw_items = s1_payload["elements"]
    if not isinstance(raw_items, list):
        return []

    anchor_idx = int((layout_config or {}).get("spatial_anchor_image") or 1)
    anchors: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(raw_items, start=1):
        if not isinstance(raw_item, dict):
            continue
        norm_bbox = _convert_bbox_to_norm_yxyx(
            raw_item.get("bbox"),
            s1_coord_space,
            width=width,
            height=height,
            item_idx=idx,
            diagnostics=diagnostics,
            raise_on_error=raise_on_error,
        )
        if norm_bbox is None:
            continue
        try:
            item_id = int(raw_item.get("id", idx))
        except (TypeError, ValueError):
            item_id = idx
        anchor: dict[str, Any] = {
            "id": item_id,
            "label": _normalize_anchor_label(raw_item),
            "bbox": norm_bbox,
        }
        if raw_item.get("source_image") is not None:
            try:
                anchor["source_image"] = int(raw_item["source_image"])
            except (TypeError, ValueError):
                pass
        if raw_item.get("role"):
            anchor["role"] = _normalize_role(str(raw_item["role"]), anchor.get("source_image", 1), anchor_idx)
        anchors.append(anchor)
    return anchors


def _lock_items_to_stage1_anchors(
    norm_items: list[dict[str, Any]],
    elements: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    *,
    diagnostics: list[str],
    raise_on_error: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    for item, elem in zip(norm_items, elements):
        item_id = int(item["id"])
        if item_id in by_id:
            msg = f"Stage 2 output contains duplicate item id={item_id}."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)
            continue
        by_id[item_id] = (item, elem)

    anchor_ids = {int(a["id"]) for a in anchors}
    seen_anchor_ids: set[int] = set()
    locked_items: list[dict[str, Any]] = []
    locked_elements: list[dict[str, Any]] = []
    for anchor in anchors:
        aid = int(anchor["id"])
        if aid in seen_anchor_ids:
            msg = f"Stage 1 anchors contain duplicate item id={aid}."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)
        else:
            seen_anchor_ids.add(aid)

        pair = by_id.get(aid)
        if pair is None:
            msg = f"Stage 2 output is missing Stage 1 anchor id={aid}."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)
            item_copy: dict[str, Any] = {
                "id": aid,
                "label": anchor["label"],
                "description": "",
                "bbox": list(anchor["bbox"]),
            }
            elem_copy: dict[str, Any] = {
                "id": aid,
                "type": "text" if anchor["label"] == "text" else "obj",
                "label": anchor["label"],
                "bbox": list(anchor["bbox"]),
                "box": list(anchor["bbox"]),
                "desc": "",
            }
            if anchor["label"] == "text":
                item_copy["text"] = ""
                elem_copy["text"] = ""
            if "source_image" in anchor:
                item_copy["source_image"] = anchor["source_image"]
                elem_copy["source_image"] = anchor["source_image"]
            if "role" in anchor:
                item_copy["role"] = anchor["role"]
                elem_copy["role"] = anchor["role"]
            locked_items.append(item_copy)
            locked_elements.append(elem_copy)
            continue

        src_item, src_elem = pair
        s2_item = copy.deepcopy(src_item)
        s2_elem = copy.deepcopy(src_elem)
        if s2_item.get("label") != anchor["label"]:
            msg = f"Item id={aid}: Stage 2 altered label {s2_item.get('label')!r} != Stage 1 {anchor['label']!r}; locked to Stage 1."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)
        if s2_item.get("bbox") != anchor["bbox"]:
            msg = f"Item id={aid}: Stage 2 altered bbox {s2_item.get('bbox')} != Stage 1 {anchor['bbox']}; locked to Stage 1."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)
        if "source_image" in anchor and s2_item.get("source_image") != anchor["source_image"]:
            msg = f"Item id={aid}: Stage 2 altered source_image {s2_item.get('source_image')!r} != Stage 1 {anchor['source_image']!r}; locked to Stage 1."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)
        if "role" in anchor and s2_item.get("role") != anchor["role"]:
            msg = f"Item id={aid}: Stage 2 altered role {s2_item.get('role')!r} != Stage 1 {anchor['role']!r}; locked to Stage 1."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)

        s2_item["id"] = aid
        s2_item["label"] = anchor["label"]
        s2_item["bbox"] = list(anchor["bbox"])
        s2_elem["id"] = aid
        s2_elem["label"] = anchor["label"]
        s2_elem["type"] = "text" if anchor["label"] == "text" else "obj"
        s2_elem["bbox"] = list(anchor["bbox"])
        s2_elem["box"] = list(anchor["bbox"])
        if "source_image" in anchor:
            s2_item["source_image"] = anchor["source_image"]
            s2_elem["source_image"] = anchor["source_image"]
        if "role" in anchor:
            s2_item["role"] = anchor["role"]
            s2_elem["role"] = anchor["role"]
        locked_items.append(s2_item)
        locked_elements.append(s2_elem)

    for item in norm_items:
        extra_id = int(item["id"])
        if extra_id not in anchor_ids:
            msg = f"Stage 2 output included unexpected item id={extra_id} not present in Stage 1 anchors."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)

    return locked_items, locked_elements


def normalize_image_layout_payload(
    parsed_or_text: Any,
    *,
    layout_config: dict[str, Any] | None = None,
    width: int = 0,
    height: int = 0,
    input_coord_space: str = "auto_from_config_or_json",
    validation_policy: str = "sanitize_and_warn",
    stage1_json: str = "",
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
            "items": [],
            "summary": {
                "caption": fallback_caption
            },
        }
        return canonical, [], ([] if policy == "ignore" else diagnostics)

    coord_space = _resolve_input_coord_space(payload, layout_config, input_coord_space)
    cfg = layout_config or {}
    declared_input_images = int(cfg.get("input_images") if cfg.get("input_images") is not None else -1)
    multi_image_active = bool(cfg.get("multi_image_grounding") or cfg.get("multi_image"))
    generation_stage = str(cfg.get("generation_stage") or "single_pass").strip().lower()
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
            discard_text = str(entry.get("discard") or "").strip()
            if discard_text:
                norm_entry["discard"] = discard_text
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

        raw_label = _normalize_anchor_label(raw_item)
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
        elif multi_image_active:
            msg = f"Item {idx}: missing required 'source_image' in multi-image mode."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)

        if str(raw_item.get("role") or "").strip():
            role = _normalize_role(str(raw_item["role"]), norm_item.get("source_image", 1), int(cfg.get("spatial_anchor_image") or 1))
            norm_item["role"] = role
            element["role"] = role
        elif multi_image_active:
            msg = f"Item {idx}: missing required 'role' in multi-image mode."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)

        norm_items.append(norm_item)
        elements.append(element)

    if str(stage1_json or "").strip():
        stage1_anchors = _normalize_stage1_anchors(
            stage1_json,
            layout_config=layout_config,
            width=width,
            height=height,
            input_coord_space=input_coord_space,
            diagnostics=diagnostics,
            raise_on_error=raise_on_error,
        )
        if stage1_anchors:
            norm_items, elements = _lock_items_to_stage1_anchors(
                norm_items,
                elements,
                stage1_anchors,
                diagnostics=diagnostics,
                raise_on_error=raise_on_error,
            )

    if multi_image_active:
        cfg_roles = cfg.get("image_roles") or []
        max_cfg_role_idx = max((int(entry.get("image_index") or 0) for entry in cfg_roles if isinstance(entry, dict)), default=0)
        expected_image_count = max(
            1,
            int(cfg.get("expected_image_count") or 0),
            declared_input_images if declared_input_images > 0 else 0,
            len(cfg_roles),
            max_cfg_role_idx,
        )
        if len(norm_source_images) < expected_image_count:
            msg = f"source_images count {len(norm_source_images)} is below expected_image_count={expected_image_count}."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)

    if generation_stage != "stage1_boxes_only":
        if not summary_obj.get("caption"):
            msg = "Summary 'caption' is missing or empty."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)
        if not summary_obj.get("meta"):
            msg = "Summary 'meta' is missing or empty."
            if raise_on_error:
                raise ValueError(msg)
            diagnostics.append(msg)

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
    }
    if norm_source_images:
        canonical_payload["source_images"] = norm_source_images
    canonical_payload["items"] = norm_items
    canonical_payload["summary"] = summary_obj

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
    stage1_json: str = "",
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
        stage1_json=stage1_json,
    )
    fmt_key = str(target_format or "moss_image_layout_json").strip()
    formatter = _IMAGE_LAYOUT_FORMATTERS.get(fmt_key)
    if formatter is None:
        raise ValueError(f"Unsupported target_format {fmt_key!r}. Expected one of {IMAGE_LAYOUT_TARGET_FORMATS}.")
    formatted_prompt = formatter(canonical, width, height)
    canonical_json_str = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
    validation_report = "\n".join(diagnostics) if diagnostics else "OK"
    return formatted_prompt, canonical_json_str, elements, validation_report

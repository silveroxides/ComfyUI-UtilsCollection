import json
import pathlib
import sys
import types

import pytest
import torch

CUSTOM_NODE_ROOT = pathlib.Path(__file__).parents[1]
PACKAGE_NAME = "utils_collection_moss_schema_test"
package = types.ModuleType(PACKAGE_NAME)
package.__path__ = [str(CUSTOM_NODE_ROOT)]
sys.modules.setdefault(PACKAGE_NAME, package)

from utils_collection_moss_schema_test.helpers import image_layout_schema_helpers as moss_helpers  # noqa: E402
from utils_collection_moss_schema_test.helpers import text_helpers  # noqa: E402
from utils_collection_moss_schema_test.nodes import vlm_nodes  # noqa: E402


def _assert_gemini_draft7_safe(node, path="$"):
    if isinstance(node, dict):
        for forbidden in ("minItems", "maxItems", "additionalProperties"):
            assert forbidden not in node, f"Forbidden key {forbidden!r} found at {path}"
        for k, v in node.items():
            _assert_gemini_draft7_safe(v, f"{path}.{k}")
    elif isinstance(node, list):
        for idx, v in enumerate(node):
            _assert_gemini_draft7_safe(v, f"{path}[{idx}]")


def test_moss_vlm_response_schema_presets_contract():
    node = vlm_nodes.UC_MOSSVLMSchemaPresets
    schema = node.define_schema()

    assert schema.node_id == "UC_MOSSVLMSchemaPresets"
    assert schema.display_name == "MOSS VLM Schema Presets"
    assert schema.inputs and all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert schema.outputs and all(getattr(out, "tooltip", None) for out in schema.outputs)

    preset_keys = list(moss_helpers.MOSS_VLM_PRESET_SPECS.keys())
    assert len(preset_keys) == 12
    assert "moss_image" in preset_keys
    assert "moss_image_request_wrapper" in preset_keys
    qwen_keys = [k for k in preset_keys if k.endswith("_qwen")]
    assert len(qwen_keys) == 5

    for key in preset_keys:
        out = node.execute(preset=key, input_images=1, image_roles="")
        system_instruction, response_schema, layout_config = out
        assert isinstance(system_instruction, str) and system_instruction.strip()
        assert isinstance(response_schema, dict)
        assert isinstance(layout_config, dict)
        _assert_gemini_draft7_safe(response_schema)

        fmt_enum = response_schema["properties"]["bbox_format"]["enum"]
        if key.endswith("_qwen"):
            assert fmt_enum == ["xyxy"], f"{key} should emit xyxy"
        else:
            assert fmt_enum == ["yxyx"], f"{key} should emit yxyx"

        # Single-image grounding prunes source_images and per-item source_image/role.
        assert "source_images" not in response_schema["properties"]
        item_props = response_schema["properties"]["items"]["items"]["properties"]
        assert "source_image" not in item_props
        assert "role" not in item_props

    # Verify coord_format override works in both directions.
    _, overridden_xyxy, cfg_xyxy = node.execute(preset="moss_image", coord_format="xyxy")
    assert overridden_xyxy["properties"]["bbox_format"]["enum"] == ["xyxy"]
    assert cfg_xyxy["coord_format"] == "xyxy"
    _, overridden_yxyx, cfg_yxyx = node.execute(preset="moss_image_json_instruction_qwen", coord_format="yxyx")
    assert overridden_yxyx["properties"]["bbox_format"]["enum"] == ["yxyx"]
    assert cfg_yxyx["coord_format"] == "yxyx"

    # Multi-image grounding includes source_images, items[].source_image, items[].role, and manifest.
    multi_instr, multi_schema, _ = node.execute(
        preset="moss_image",
        input_images=3,
        spatial_anchor_image=2,
        image_roles="1: subject_identity\n2: spatial_anchor\n3: style_reference",
    )
    _assert_gemini_draft7_safe(multi_schema)
    assert "source_images" in multi_schema["properties"]
    assert "source_images" in multi_schema["required"]
    multi_item_props = multi_schema["properties"]["items"]["items"]["properties"]
    assert "source_image" in multi_item_props
    assert "role" in multi_item_props
    assert "Image Inputs Manifest" in multi_instr

    # Palette control: omit drops palette, required adds palette to items required list.
    _, omit_schema, _ = node.execute(preset="moss_image", include_palette="omit")
    assert "palette" not in omit_schema["properties"]["items"]["items"]["properties"]
    _, req_schema, _ = node.execute(preset="moss_image_json_instruction_short", include_palette="required")
    req_items_schema = req_schema["properties"]["items"]["items"]
    assert "palette" in req_items_schema["properties"]
    assert "palette" in req_items_schema.get("required", [])

    # Legacy get_vlm_preset_response_schema delegates all MOSS entries (incl. moss_image & *_qwen).
    for key in preset_keys:
        legacy_schema = text_helpers.get_vlm_preset_response_schema(key)
        assert isinstance(legacy_schema, dict), f"Missing legacy schema for {key}"
        _assert_gemini_draft7_safe(legacy_schema)
        expected_enum = ["xyxy"] if key.endswith("_qwen") else ["yxyx"]
        assert legacy_schema["properties"]["bbox_format"]["enum"] == expected_enum


def test_image_layout_json_to_format_contract():
    node = vlm_nodes.UC_ImageLayoutJSONToFormat
    schema = node.define_schema()

    assert schema.node_id == "UC_ImageLayoutJSONToFormat"
    assert schema.display_name == "Image Layout JSON to Format"
    assert schema.inputs and all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert schema.outputs and all(getattr(out, "tooltip", None) for out in schema.outputs)

    # Think-tag + markdown fence + surrounding prose extraction, Gemini yxyx.
    raw_gemini = ("<think>plan layout carefully</think>\n"
                  "Here is the requested JSON:\n"
                  "```json\n" + json.dumps({
                      "bbox_coord_space": "normalized_0_to_1000",
                      "bbox_format": "yxyx",
                      "summary": {
                          "caption": "A bright cafe scene.",
                          "meta": ["photo", "daylight"]
                      },
                      "items": [
                          {
                              "label": "object",
                              "description": "A wooden table",
                              "bbox": [100, 200, 600, 800],
                          },
                          {
                              "label": "text",
                              "description": "A neon sign",
                              "text": "OPEN",
                              "bbox": [50, 50, 150, 300],
                          },
                      ],
                  }) + "\n```\nDone!")
    formatted, canonical_str, elements, report = node.execute(
        vlm_json=raw_gemini,
        target_format="normalized_layout_json",
    )
    canonical = json.loads(canonical_str)
    assert canonical["bbox_coord_space"] == "normalized_0_to_1000"
    assert canonical["bbox_format"] == "yxyx"
    assert canonical["items"][0]["bbox"] == [100, 200, 600, 800]
    assert len(elements) == 2
    assert isinstance(report, str)
    assert json.loads(formatted) == canonical

    # All 4 target_format modes produce expected structure.
    moss_json_out, _, _, _ = node.execute(
        vlm_json=raw_gemini,
        target_format="moss_image_layout_json",
        width=1024,
        height=512,
    )
    moss_layout = json.loads(moss_json_out)
    assert moss_layout["bbox_coord_space"] == "abs_centralized"
    assert moss_layout["bbox_format"] == "yxyx"
    assert len(moss_layout["items"]) == 2

    prose_out, _, _, _ = node.execute(vlm_json=raw_gemini, target_format="moss_image_prose")
    assert "A bright cafe scene." in prose_out
    assert 'Text reads "OPEN".' in prose_out

    plain_out, _, _, _ = node.execute(vlm_json=raw_gemini, target_format="plain_caption_tags")
    assert "A bright cafe scene." in plain_out
    assert "photo" in plain_out and "daylight" in plain_out

    # Qwen xyxy conversion to canonical yxyx.
    qwen_json = json.dumps({
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "xyxy",
        "summary": {
            "caption": "Qwen box test"
        },
        "items": [{
            "label": "object",
            "description": "Chair",
            "bbox": [200, 100, 800, 600]
        }],
    })
    _, qwen_canonical_str, qwen_elements, _ = node.execute(vlm_json=qwen_json, target_format="normalized_layout_json")
    assert json.loads(qwen_canonical_str)["items"][0]["bbox"] == [100, 200, 600, 800]
    assert len(qwen_elements) == 1

    # moss_centered_pixels (abs_centralized) conversion with image BHWC width/height inference (width=0, height=0).
    dummy_img = torch.zeros((1, 512, 1024, 3), dtype=torch.float32)
    centered_json = json.dumps({
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
        "summary": {
            "caption": "Centered box test"
        },
        "items": [{
            "label": "object",
            "description": "Center box",
            "bbox": [-128, -256, 128, 256]
        }],
    })
    _, centered_canonical_str, centered_elements, _ = node.execute(
        vlm_json=centered_json,
        target_format="normalized_layout_json",
        image=dummy_img,
        width=0,
        height=0,
    )
    assert json.loads(centered_canonical_str)["items"][0]["bbox"] == [250, 250, 750, 750]
    assert len(centered_elements) == 1

    # Top-level JSON array coercion ([{...}]), negative clamp without mode flip, inverted min/max swap warning.
    edge_array = json.dumps([{"label": "object", "description": "Weird box", "bbox": [500, -25, 100, 1200]}])
    _, edge_canonical_str, _, edge_report = node.execute(
        vlm_json=edge_array,
        target_format="normalized_layout_json",
        validation_policy="sanitize_and_warn",
    )
    edge_canonical = json.loads(edge_canonical_str)
    assert edge_canonical["bbox_coord_space"] == "normalized_0_to_1000"
    assert edge_canonical["items"][0]["bbox"] == [100, 0, 500, 1000]
    assert "swapped" in edge_report.lower()
    assert "clamped" in edge_report.lower()

    # Out-of-range source_image index: sanitize_and_warn warns, raise_error raises ValueError.
    _, _, cfg_2img = vlm_nodes.UC_MOSSVLMSchemaPresets.execute(preset="moss_image", input_images=2)
    bad_src_json = json.dumps({
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "yxyx",
        "summary": {
            "caption": "Bad source index"
        },
        "items": [{
            "label": "object",
            "description": "Ghost item",
            "bbox": [0, 0, 100, 100],
            "source_image": 5
        }],
    })
    _, _, _, warn_report = node.execute(
        vlm_json=bad_src_json,
        layout_config=cfg_2img,
        validation_policy="sanitize_and_warn",
    )
    assert "out of range" in warn_report.lower()

    with pytest.raises(ValueError, match="out of range"):
        node.execute(
            vlm_json=bad_src_json,
            layout_config=cfg_2img,
            validation_policy="raise_error",
        )

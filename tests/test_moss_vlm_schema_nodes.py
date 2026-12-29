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

from utils_collection_moss_schema_test import moss_vlm_presets  # noqa: E402
from utils_collection_moss_schema_test.helpers import image_layout_schema_helpers as moss_helpers  # noqa: E402
from utils_collection_moss_schema_test.helpers import text_helpers  # noqa: E402
from utils_collection_moss_schema_test.nodes import vlm_nodes  # noqa: E402


def _assert_gemini_draft7_safe(node, path="$", *, forbid_bounds=True):
    if isinstance(node, dict):
        assert "additionalProperties" not in node, f"Forbidden key 'additionalProperties' found at {path}"
        if forbid_bounds:
            for forbidden in ("minLength", "minItems", "maxItems"):
                assert forbidden not in node, f"Forbidden Gemini bound '{forbidden}' found at {path}"
        for k, v in node.items():
            _assert_gemini_draft7_safe(v, f"{path}.{k}", forbid_bounds=forbid_bounds)
    elif isinstance(node, list):
        for idx, v in enumerate(node):
            _assert_gemini_draft7_safe(v, f"{path}[{idx}]", forbid_bounds=forbid_bounds)


def test_moss_vlm_response_schema_presets_contract():
    node = vlm_nodes.UC_MOSSVLMSchemaPresets
    schema = node.define_schema()

    assert schema.node_id == "UC_MOSSVLMSchemaPresets"
    assert schema.display_name == "MOSS VLM Schema Presets"
    assert schema.inputs and all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert schema.outputs and all(getattr(out, "tooltip", None) for out in schema.outputs)
    assert [inp.id for inp in schema.inputs[-3:]] == ["schema_target", "generation_stage", "stage1_json"]

    preset_keys = list(moss_helpers.MOSS_VLM_PRESET_SPECS.keys())
    assert len(preset_keys) == 12
    assert "moss_image" in preset_keys
    assert "moss_image_request_wrapper" in preset_keys
    qwen_keys = [k for k in preset_keys if k.endswith("_qwen")]
    assert len(qwen_keys) == 5

    # Verify moss_vlm_presets authority uses normalized_0_to_1000 and grounded key order.
    for key in preset_keys:
        preset_text = moss_vlm_presets.moss_system_instructions_vlm[key]
        assert "normalized_0_to_1000" in preset_text
        assert "abs_centralized" not in preset_text
        tpl_start = preset_text.find('{"bbox_coord_space":')
        if tpl_start != -1:
            assert '"bbox_coord_space":"normalized_0_to_1000"' in preset_text
            tpl_end = preset_text.find("}}", tpl_start)
            depth = 0
            for idx in range(tpl_start, len(preset_text)):
                if preset_text[idx] == "{":
                    depth += 1
                elif preset_text[idx] == "}":
                    depth -= 1
                    if depth == 0:
                        tpl_end = idx + 1
                        break
            tpl_obj = json.loads(preset_text[tpl_start:tpl_end])
            assert list(tpl_obj.keys()) == ["bbox_coord_space", "bbox_format", "items", "summary"]
            item_tpl_keys = list(tpl_obj["items"][0].keys())
            assert item_tpl_keys.index("bbox") < item_tpl_keys.index("caption")
            assert list(tpl_obj["summary"].keys()) == ["meta", "canvas", "caption"]

    for key in preset_keys:
        out = node.execute(preset=key, input_images=1, image_roles="")
        system_instruction, response_schema, layout_config = out
        assert isinstance(system_instruction, str) and system_instruction.strip()
        assert isinstance(response_schema, dict)
        assert isinstance(layout_config, dict)
        _assert_gemini_draft7_safe(response_schema, forbid_bounds=True)

        assert response_schema["properties"]["bbox_coord_space"]["enum"] == ["normalized_0_to_1000"]
        assert list(response_schema["properties"].keys()) == ["bbox_coord_space", "bbox_format", "items", "summary"]
        assert response_schema["required"] == ["bbox_coord_space", "bbox_format", "items", "summary"]
        summary_props = response_schema["properties"]["summary"]["properties"]
        assert list(summary_props.keys())[:3] == ["meta", "canvas", "caption"]
        assert response_schema["properties"]["summary"]["required"][:3] == ["meta", "canvas", "caption"]

        fmt_enum = response_schema["properties"]["bbox_format"]["enum"]
        if key.endswith("_qwen"):
            assert fmt_enum == ["xyxy"], f"{key} should emit xyxy"
        else:
            assert fmt_enum == ["yxyx"], f"{key} should emit yxyx"

        # Single-image grounding prunes source_images and per-item source_image/role.
        assert "source_images" not in response_schema["properties"]
        item_schema = response_schema["properties"]["items"]["items"]
        item_props = item_schema["properties"]
        assert "id" not in item_props
        assert "id" not in item_schema["required"]
        assert "source_image" not in item_props
        assert "role" not in item_props
        item_keys = list(item_props.keys())
        assert item_keys.index("bbox") < item_keys.index("caption")
        assert item_schema["required"].index("bbox") < item_schema["required"].index("caption")
        assert "## JSON Schema and Structure Reiteration" not in system_instruction
        assert "## Structured JSON Output Contract" in system_instruction

    # Verify coord_format override works in both directions.
    _, overridden_xyxy, cfg_xyxy = node.execute(preset="moss_image", coord_format="xyxy")
    assert overridden_xyxy["properties"]["bbox_format"]["enum"] == ["xyxy"]
    assert cfg_xyxy["coord_format"] == "xyxy"
    _, overridden_yxyx, cfg_yxyx = node.execute(preset="moss_image_json_instruction_qwen", coord_format="yxyx")
    assert overridden_yxyx["properties"]["bbox_format"]["enum"] == ["yxyx"]
    assert cfg_yxyx["coord_format"] == "yxyx"

    # Multi-image grounding includes source_images, required items[].source_image/role, anchor phrasing, and manifest.
    multi_instr, multi_schema, _ = node.execute(
        preset="moss_image",
        input_images=3,
        spatial_anchor_image=2,
        image_roles="1: subject_identity - hero figure\n2: spatial_anchor - room layout\n3: style_reference - lighting",
    )
    _assert_gemini_draft7_safe(multi_schema, forbid_bounds=True)
    assert list(multi_schema["properties"].keys()) == ["bbox_coord_space", "bbox_format", "source_images", "items", "summary"]
    assert "source_images" in multi_schema["required"]
    multi_src_item = multi_schema["properties"]["source_images"]["items"]
    assert "discard" in multi_src_item["properties"]
    assert "discard" not in multi_src_item["required"]
    multi_item_schema = multi_schema["properties"]["items"]["items"]
    multi_item_props = multi_item_schema["properties"]
    assert "source_image" in multi_item_props
    assert "role" in multi_item_props
    assert "source_image" in multi_item_schema["required"]
    assert "role" in multi_item_schema["required"]
    assert "anchored to input image 2." in multi_item_props["bbox"]["description"]
    assert "Image Inputs Manifest" in multi_instr
    assert " - " in multi_instr
    assert "\u2014" not in multi_instr

    # strict_local enforces non-empty strings, bbox bounds, item counts, and multi-image source_images minItems.
    _, strict_schema, _ = node.execute(
        preset="moss_image",
        input_images=1,
        min_items=2,
        max_items=5,
        schema_target="strict_local",
    )
    _assert_gemini_draft7_safe(strict_schema, forbid_bounds=False)
    strict_items = strict_schema["properties"]["items"]
    assert strict_items["minItems"] == 2
    assert strict_items["maxItems"] == 5
    strict_item_props = strict_items["items"]["properties"]
    assert strict_item_props["bbox"]["minItems"] == 4
    assert strict_item_props["bbox"]["maxItems"] == 4
    assert strict_item_props["caption"]["minLength"] == 1
    assert strict_item_props["palette"]["maxItems"] == 4
    strict_summary_props = strict_schema["properties"]["summary"]["properties"]
    assert strict_summary_props["caption"]["minLength"] == 1
    assert strict_summary_props["canvas"]["enum"] == ["single", "multi_panel", "collage"]
    assert strict_summary_props["meta"]["minItems"] == 1
    assert strict_summary_props["meta"]["maxItems"] == 4
    assert strict_summary_props["meta"]["items"]["minLength"] == 1

    _, strict_multi_schema, _ = node.execute(
        preset="moss_image",
        input_images=3,
        image_roles="1: spatial_anchor\n2: subject_identity\n3: style_reference",
        schema_target="strict_local",
    )
    assert strict_multi_schema["properties"]["source_images"]["minItems"] == 3
    assert strict_multi_schema["properties"]["source_images"]["maxItems"] == 3
    _, strict_unfixed_schema, _ = node.execute(
        preset="moss_image",
        input_images=-1,
        image_roles="1: spatial_anchor",
        schema_target="strict_local",
    )
    assert strict_unfixed_schema["properties"]["source_images"]["minItems"] >= 1

    sparse_instr, sparse_schema, sparse_cfg = node.execute(
        preset="moss_image",
        input_images=-1,
        image_roles="2:object_reference",
        schema_target="strict_local",
    )
    assert sparse_cfg["expected_image_count"] == 2
    assert sparse_schema["properties"]["source_images"]["minItems"] == 2
    assert "- Image 2 (Picture 2): object_reference" in sparse_instr
    assert '"image_index":2' in sparse_instr

    _, default_auto_schema, _ = node.execute(preset="moss_image", input_images=-1, image_roles="")
    assert "source_images" not in default_auto_schema["properties"]

    legacy_multi_schema = moss_helpers.build_moss_vlm_response_schema("moss_image", input_images=2, legacy_compat=True)
    assert "discard" not in legacy_multi_schema["properties"]["source_images"]["items"]["properties"]

    _, short_schema, _ = node.execute(preset="moss_image_json_instruction_short", input_images=1)
    assert "Concise visual description" in short_schema["properties"]["items"]["items"]["properties"]["caption"]["description"]

    auto_2img_instr, _, _ = node.execute(preset="moss_image", input_images=2, image_roles="")
    assert "(Picture 1)" in auto_2img_instr
    assert "(Picture 2)" in auto_2img_instr
    assert "Detail scaling:" in auto_2img_instr
    assert "Target synthesis:" in auto_2img_instr
    assert "Downstream mode:" in auto_2img_instr
    assert "Image 2 (Picture 2): object_reference" not in auto_2img_instr

    # Two-stage generation: stage1_boxes_only omits captions/summary; stage2_describe_boxes locks item count under strict_local.
    _, s1_safe_schema, _ = node.execute(
        preset="moss_image",
        schema_target="gemini_safe",
        generation_stage="stage1_boxes_only",
    )
    _assert_gemini_draft7_safe(s1_safe_schema, forbid_bounds=True)
    assert "summary" not in s1_safe_schema["properties"]
    assert "summary" not in s1_safe_schema["required"]
    assert "id" in s1_safe_schema["properties"]["items"]["items"]["required"]
    assert "caption" not in s1_safe_schema["properties"]["items"]["items"]["properties"]
    assert "caption" not in s1_safe_schema["properties"]["items"]["items"]["required"]

    stage1_sample = json.dumps({
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "yxyx",
        "items": [
            {
                "id": 1,
                "label": "character",
                "bbox": [100, 200, 700, 500]
            },
            {
                "id": 2,
                "label": "text",
                "bbox": [50, 50, 120, 300]
            },
        ],
    })
    s2_instr, s2_safe_schema, _ = node.execute(
        preset="moss_image",
        schema_target="gemini_safe",
        generation_stage="stage2_describe_boxes",
        stage1_json=stage1_sample,
    )
    _assert_gemini_draft7_safe(s2_safe_schema, forbid_bounds=True)
    assert "summary" in s2_safe_schema["properties"]
    assert "id" in s2_safe_schema["properties"]["items"]["items"]["required"]
    assert "caption" in s2_safe_schema["properties"]["items"]["items"]["properties"]
    assert "Stage 1" in s2_instr

    _, s2_strict_schema, _ = node.execute(
        preset="moss_image",
        schema_target="strict_local",
        generation_stage="stage2_describe_boxes",
        stage1_json=stage1_sample,
    )
    assert s2_strict_schema["properties"]["items"]["minItems"] == 2
    assert s2_strict_schema["properties"]["items"]["maxItems"] == 2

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
    assert schema.inputs[-1].id == "stage1_json"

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
    multi_discard_payload = json.dumps({
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "yxyx",
        "source_images": [
            {
                "image_index": 1,
                "role": "spatial_anchor",
                "description": "street background and pose",
                "discard": "original person",
            },
            {
                "image_index": 2,
                "role": "subject_identity",
                "description": "replacement character appearance",
                "discard": "studio backdrop",
            },
        ],
        "items": [{
            "id": 1,
            "label": "character",
            "source_image": 2,
            "role": "subject_identity",
            "bbox": [100, 200, 800, 600],
            "caption": "Replacement character standing on the street.",
        }],
        "summary": {
            "meta": ["street portrait"],
            "canvas": "single",
            "caption": "Replacement character standing in the street scene.",
        },
    })
    formatted_moss_str, multi_canonical_str, _, _ = node.execute(
        vlm_json=multi_discard_payload,
        layout_config=cfg_2img,
        validation_policy="sanitize_and_warn",
    )
    canonical_json = json.loads(multi_canonical_str)
    formatted_moss = json.loads(formatted_moss_str)
    assert canonical_json["source_images"][0]["discard"] == "original person"
    assert canonical_json["source_images"][1]["discard"] == "studio backdrop"
    assert "source_images" not in formatted_moss
    assert "source_image" not in formatted_moss["items"][0]
    assert "role" not in formatted_moss["items"][0]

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

    # Stage 1 -> Stage 2 box locking preserves id, label, bbox, source_image, and role and flags mismatches.
    stage1_anchors = json.dumps({
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "yxyx",
        "items": [
            {
                "id": 1,
                "label": "character",
                "source_image": 1,
                "role": "subject_identity",
                "bbox": [100, 150, 700, 450]
            },
            {
                "id": 2,
                "label": "text",
                "source_image": 2,
                "role": "spatial_anchor",
                "bbox": [40, 60, 120, 320]
            },
        ],
    })
    stage2_drifted = json.dumps({
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "yxyx",
        "items": [
            {
                "id": 1,
                "label": "object",
                "source_image": 2,
                "role": "style_reference",
                "bbox": [10, 10, 900, 900],
                "caption": "Red coat figure"
            },
            {
                "id": 3,
                "label": "object",
                "source_image": 1,
                "role": "subject_identity",
                "bbox": [500, 500, 600, 600],
                "caption": "Extra drifted box"
            },
        ],
        "summary": {
            "meta": ["photo"],
            "canvas": "single",
            "caption": "Locked scene"
        },
    })
    _, locked_canonical_str, locked_elements, locked_report = node.execute(
        vlm_json=stage2_drifted,
        target_format="normalized_layout_json",
        layout_config=cfg_2img,
        validation_policy="sanitize_and_warn",
        stage1_json=stage1_anchors,
    )
    locked_canonical = json.loads(locked_canonical_str)
    assert len(locked_canonical["items"]) == 2
    assert locked_canonical["items"][0]["label"] == "character"
    assert locked_canonical["items"][0]["bbox"] == [100, 150, 700, 450]
    assert locked_canonical["items"][0]["source_image"] == 1
    assert locked_canonical["items"][0]["role"] == "subject_identity"
    assert locked_canonical["items"][0]["description"] == "Red coat figure"
    assert locked_canonical["items"][1]["id"] == 2
    assert locked_canonical["items"][1]["bbox"] == [40, 60, 120, 320]
    assert len(locked_elements) == 2
    assert "altered" in locked_report.lower()
    assert "missing" in locked_report.lower()
    assert "unexpected" in locked_report.lower()

    with pytest.raises(ValueError, match="Stage 2"):
        node.execute(
            vlm_json=stage2_drifted,
            layout_config=cfg_2img,
            validation_policy="raise_error",
            stage1_json=stage1_anchors,
        )

    dup_stage1_anchors = json.dumps({
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "yxyx",
        "items": [
            {
                "id": 1,
                "label": "character",
                "bbox": [100, 150, 700, 450]
            },
            {
                "id": 1,
                "label": "object",
                "bbox": [200, 250, 400, 450]
            },
        ],
    })
    dup_stage2 = json.dumps({
        "bbox_coord_space": "normalized_0_to_1000",
        "bbox_format": "yxyx",
        "items": [
            {
                "id": 1,
                "label": "character",
                "bbox": [100, 150, 700, 450],
                "caption": "Matched item"
            },
        ],
        "summary": {
            "meta": ["photo"],
            "canvas": "single",
            "caption": "Dup anchor scene"
        },
    })
    _, _, dup_cfg = vlm_nodes.UC_MOSSVLMSchemaPresets.execute(preset="moss_image")
    _, dup_canonical_str, dup_elements, dup_report = node.execute(
        vlm_json=dup_stage2,
        target_format="normalized_layout_json",
        layout_config=dup_cfg,
        validation_policy="sanitize_and_warn",
        stage1_json=dup_stage1_anchors,
    )
    dup_canonical = json.loads(dup_canonical_str)
    assert len(dup_canonical["items"]) == 2
    assert dup_canonical["items"][0]["label"] == "character"
    assert dup_canonical["items"][0]["bbox"] == [100, 150, 700, 450]
    assert dup_canonical["items"][1]["label"] == "object"
    assert dup_canonical["items"][1]["bbox"] == [200, 250, 400, 450]
    assert len(dup_elements) == 2 and dup_elements[0] is not dup_elements[1]
    assert dup_elements[0]["label"] == "character" and dup_elements[1]["label"] == "object"
    assert "duplicate item id=1" in dup_report.lower()

    with pytest.raises(ValueError, match="duplicate item id=1"):
        node.execute(
            vlm_json=dup_stage2,
            layout_config=dup_cfg,
            validation_policy="raise_error",
            stage1_json=dup_stage1_anchors,
        )

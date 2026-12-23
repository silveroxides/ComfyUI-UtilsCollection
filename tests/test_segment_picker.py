import asyncio
import json
import math
from types import SimpleNamespace

import comfy.model_management
import pytest
import torch

from ..helpers import segment_picker_helpers as picker_helpers
from ..nodes.model_nodes import UC_SAM3SegmentPicker


class _DummyDiffusionModel:

    def __init__(self):
        self.calls = 0

    def __call__(self, frame, text_embeddings=None, text_mask=None, boxes=None, threshold=0.5, orig_size=None):
        self.calls += 1
        oh, ow = orig_size if orig_size is not None else (1008, 1008)
        b_boxes = torch.tensor([[[ow * 0.2, oh * 0.2, ow * 0.6, oh * 0.6]]], dtype=torch.float32)
        scores = torch.tensor([[2.5]], dtype=torch.float32)
        mask = torch.zeros((1, 1, oh, ow), dtype=torch.float32)
        mask[:, :, int(oh * 0.2):int(oh * 0.6), int(ow * 0.2):int(ow * 0.6)] = 1.0
        return {"boxes": b_boxes, "scores": scores, "masks": mask}

    def forward_segment(self, frame, mask_inputs=None, point_inputs=None, box_inputs=None):
        self.calls += 1
        if mask_inputs is not None:
            return mask_inputs
        out = torch.full((1, 1, 1008, 1008), -5.0, dtype=torch.float32)
        out[:, :, 200:500, 200:500] = 5.0
        return out


class _DummyInnerModel:

    def __init__(self):
        self.diffusion_model = _DummyDiffusionModel()

    def get_dtype(self):
        return torch.float32


class _DummyModelWrapper:

    def __init__(self):
        self.model = _DummyInnerModel()

    def model_patches_models(self):
        return []


class _DummyClip:

    def tokenize(self, text):
        return [text]

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.ones((1, 4, 16), dtype=torch.float32), {"attention_mask": torch.ones((1, 4), dtype=torch.int64)}]]


class _FakeRequest:

    def __init__(self, payload=None, match_info=None):
        self._payload = payload or {}
        self.match_info = match_info or {}

    async def json(self):
        return self._payload


class _FakeDynprompt:

    def __init__(self, nodes):
        self.nodes = nodes

    def has_node(self, node_id):
        return node_id in self.nodes

    def get_node(self, node_id):
        return self.nodes[node_id]


def test_uc_sam3_segment_picker_contract(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))
    picker_helpers._PICKER_SESSIONS.clear()

    schema = UC_SAM3SegmentPicker.define_schema()
    assert schema.node_id == "UC_SAM3SegmentPicker"
    assert schema.is_output_node is True
    assert schema.has_intermediate_output is True
    input_by_id = {inp.id: inp for inp in schema.inputs}
    assert input_by_id["model"].lazy is True and input_by_id["clip"].lazy is True
    widget_ids = [inp.id for inp in schema.inputs if inp.id not in ("model", "clip", "image")]
    assert widget_ids[9:12] == ["picker_state", "expand", "feather"]
    assert input_by_id["expand"].optional is True and input_by_id["feather"].optional is True
    assert [out.id for out in schema.outputs] == ["mask", "masks", "bboxes", "tinted_image", "overlay_image", "selection_json"]
    for inp in schema.inputs:
        assert inp.tooltip
    for out in schema.outputs:
        assert out.tooltip

    image = torch.zeros((2, 120, 160, 3), dtype=torch.float32)
    model = _DummyModelWrapper()
    clip = _DummyClip()
    dynprompt = _FakeDynprompt({"1": {"class_type": "UC_SAM31CheckpointLoader", "inputs": {"ckpt_name": "sam3.1.safetensors"}}, "10": {"class_type": "UC_SAM3SegmentPicker", "inputs": {"model": ["1", 0], "clip": ["1", 1]}}})
    monkeypatch.setattr(UC_SAM3SegmentPicker, "hidden", SimpleNamespace(unique_id="10", dynprompt=dynprompt), raising=False)

    image_key = picker_helpers.compute_image_key(image[1:2])
    initial_state = json.dumps({"selected": ["a1", "p1", "e1"], "added": [{"id": "p1", "points": [{"x": 0.3, "y": 0.3, "label": 1}]}, {"id": "e1", "remove": True, "image": image_key, "strokes": [{"r": 0.05, "pts": [[0.3, 0.3], [0.35, 0.35]]}]}], "next": 3})
    run_kwargs = {"image": image, "frame_index": 99, "concepts": "person", "threshold": 0.4, "tiling": False, "refine_iterations": 1}
    assert UC_SAM3SegmentPicker.check_lazy_status(picker_state=initial_state, **run_kwargs) == ["model", "clip"]

    output = UC_SAM3SegmentPicker.execute(
        model=model,
        clip=clip,
        picker_state=initial_state,
        **run_kwargs,
    )
    initial_calls = model.model.diffusion_model.calls
    assert initial_calls > 0
    mask, masks, bboxes, tinted, overlay, summary_raw = output.args
    assert mask.shape == (1, 120, 160)
    assert masks.shape == (2, 120, 160)
    assert len(bboxes) == 2 and all(k in bboxes[0] for k in ("x", "y", "width", "height"))
    assert tinted.shape == (1, 120, 160, 3)
    assert overlay.shape == (1, 120, 160, 3)

    summary = json.loads(summary_raw)
    assert summary["frame_index"] == 1
    assert summary["selected"] == ["a1", "p1", "e1"]
    payload = output.ui["uc_segment_picker"][0]
    session_id = payload["session"]
    assert payload["image_url"].startswith(f"/uc/api/segment_picker/asset/{session_id}/")

    # Verify warm lazy status, zero extra SAM3 calls on None or recreated model wrapper, and expand/feather mask refinement
    touching_state = json.dumps({"selected": ["b1", "b2"], "added": [{"id": "b1", "image": image_key, "strokes": [{"r": 0.10, "pts": [[0.0, 0.5], [0.21, 0.5]]}]}, {"id": "b2", "image": image_key, "strokes": [{"r": 0.10, "pts": [[0.39, 0.5], [0.55, 0.5]]}]}], "next": 5})
    assert UC_SAM3SegmentPicker.check_lazy_status(picker_state=touching_state, expand=4, feather=6, **run_kwargs) == []
    base_mask = UC_SAM3SegmentPicker.execute(model=None, clip=None, picker_state=touching_state, **run_kwargs).args[0]
    grown_mask = UC_SAM3SegmentPicker.execute(model=None, clip=None, picker_state=touching_state, expand=4, **run_kwargs).args[0]
    shrunk_mask = UC_SAM3SegmentPicker.execute(model=None, clip=None, picker_state=touching_state, expand=-4, **run_kwargs).args[0]
    fresh_wrapper = _DummyModelWrapper()
    feathered_mask, feathered_stack = UC_SAM3SegmentPicker.execute(model=fresh_wrapper, clip=None, picker_state=touching_state, feather=6, **run_kwargs).args[:2]
    assert model.model.diffusion_model.calls == initial_calls and fresh_wrapper.model.diffusion_model.calls == 0
    assert float(grown_mask.sum()) > float(base_mask.sum()) > float(shrunk_mask.sum()) > 0.0
    assert float(shrunk_mask[0, 60, 0]) == 1.0  # negative expand preserves frame-border contact
    assert bool(((feathered_mask > 0.05) & (feathered_mask < 0.95)).any())
    assert float(feathered_mask[0, 60, 48]) > 0.99 and float(feathered_stack[:, 60, 48].amax()) < 0.9

    # Client-created b*, e*, and g* target edits execute directly from picker_state without prior /add or /edit HTTP calls
    client_only_state = json.dumps({
        "selected": ["a1", "b1", "e1"],
        "added": [
            {
                "id": "b1",
                "image": image_key,
                "strokes": [{
                    "r": 0.10,
                    "pts": [[0.15, 0.2]]
                }]
            },
            {
                "id": "e1",
                "remove": True,
                "image": image_key,
                "strokes": [{
                    "r": 0.08,
                    "pts": [[0.4, 0.4]]
                }]
            },
            {
                "id": "g9",
                "target": "a1",
                "image": image_key,
                "strokes": [{
                    "r": 0.08,
                    "pts": [[0.08, 0.08]]
                }]
            },
        ],
        "next": 10,
    })
    assert UC_SAM3SegmentPicker.check_lazy_status(picker_state=client_only_state, **run_kwargs) == []
    client_out = UC_SAM3SegmentPicker.execute(model=None, clip=None, picker_state=client_only_state, **run_kwargs)
    client_mask = client_out.args[0]
    assert float(client_mask[0, 10, 13]) > 0.5  # g9 brush edit applied onto a1
    assert float(client_mask[0, 48, 64]) == 0.0  # e1 cutout applied over a1
    assert next(o for o in client_out.ui["uc_segment_picker"][0]["objects"] if o["id"] == "a1")["edits"] == 1

    # Verify live /add (after model=None lazy runs), /edit, and /asset route handlers, plus upstream ckpt_name invalidation
    add_res = asyncio.run(picker_helpers.handle_segment_picker_add(_FakeRequest({"session": session_id, "entry": {"id": "t3", "text": "hat"}})))
    assert add_res.status == 200
    add_body = json.loads(add_res.text)
    assert len(add_body["objects"]) == 1

    edit_res = asyncio.run(picker_helpers.handle_segment_picker_edit(_FakeRequest({"session": session_id, "target": "a1", "edits": [{"id": "g4", "target": "a1", "image": payload["image_key"], "strokes": [{"r": 0.05, "pts": [[0.1, 0.1]]}]}]})))
    assert edit_res.status == 200
    edited_obj = json.loads(edit_res.text)["objects"][0]
    assert edited_obj["edits"] == 1

    asset_id = edited_obj["mask_url"].rsplit("/", 1)[-1]
    asset_res = asyncio.run(picker_helpers.handle_segment_picker_asset(_FakeRequest(match_info={"session_id": session_id, "asset_id": asset_id})))
    assert asset_res.status == 200
    assert asset_res.content_type == "image/png"
    assert asset_res.body.startswith(b"\x89PNG")

    dynprompt.nodes["1"]["inputs"]["ckpt_name"] = "sam3.1_alt.safetensors"
    assert UC_SAM3SegmentPicker.check_lazy_status(picker_state=touching_state, **run_kwargs) == ["model", "clip"]


def test_segment_picker_eraser_and_brush_refinements():
    square_soft = picker_helpers.rasterize_strokes(
        [{
            "r": 0.25,
            "pts": [[0.5, 0.5]],
            "shape": "square",
            "opacity": 0.8,
            "hardness": 0.2
        }],
        height=40,
        width=40,
    )
    assert square_soft.dtype == torch.float32 and square_soft.shape == (40, 40)
    assert abs(float(square_soft[20, 20]) - 0.8) < 1e-5
    assert 0.0 < float(square_soft[20, 28]) < 0.8
    assert float(square_soft[20, 32]) == 0.0

    erased_partial = picker_helpers.rasterize_strokes(
        [{
            "r": 0.25,
            "pts": [[0.5, 0.5]],
            "shape": "square",
            "opacity": 0.5,
            "hardness": 1.0,
            "erase": True
        }],
        height=40,
        width=40,
        base=torch.ones((40, 40), dtype=torch.float32),
    )
    assert abs(float(erased_partial[20, 20]) - 0.5) < 1e-5
    assert float(erased_partial[0, 0]) == 1.0

    kept = torch.zeros((40, 40), dtype=torch.bool)
    kept[10:30, 10:30] = True
    eraser = torch.zeros((40, 40), dtype=torch.float32)
    eraser[15:25, 15:25] = 1.0
    union_mask, stack, _ = picker_helpers.compose_selected_masks([kept], 40, 40, expand=3, feather=0, cutout_mask=eraser)
    assert float(union_mask[0, 20, 20]) == 0.0 and float(stack[0, 20, 20]) == 0.0
    assert float(union_mask[0, 8, 20]) == 1.0

    frame = torch.zeros((1, 40, 40, 3), dtype=torch.float32)
    overlay = picker_helpers.render_numbered_overlay(frame, [{"id": "b1", "mask": square_soft}], {"b1"})
    assert overlay.shape == (1, 40, 40, 3) and float(overlay.max()) > 0.0

    tolerant_state = picker_helpers.parse_picker_state('{"added": [{"id": "p1", "points": [{"x": NaN, "y": 0.5, "label": 1}, {"x": 0.2, "y": Infinity, "label": 1}, {"x": 0.4, "y": 0.6, "label": 1}]}, '
                                                       '{"id": "b1", "strokes": [{"pts": [[0.1, 0.2]]}, {"r": 0.0, "pts": [[0.1, 0.2]]}, {"r": 0.1, "pts": [[NaN, 0.2], [0.5, 0.5]], "opacity": null, "hardness": null}]}], "next": "bad"}')
    assert len(tolerant_state["added"]) == 2
    assert tolerant_state["added"][0]["points"] == [{"x": 0.4, "y": 0.6, "label": 1}]
    assert tolerant_state["added"][1]["strokes"] == [{"r": 0.1, "pts": [[0.5, 0.5]]}]
    assert tolerant_state["next"] == 3

    session = {"_assets": {}}
    obj = {"id": "o1", "label": "brush", "source": "brush", "score": 1.0, "mask": square_soft}
    first_meta = picker_helpers.serialize_panel_object("sess1", session, obj, (40, 40), 40, 40)
    first_asset_id = obj["_asset_id"]
    assert first_asset_id in session["_assets"] and first_meta["mask_url"].endswith(first_asset_id)
    session["_assets"].pop(first_asset_id)
    second_meta = picker_helpers.serialize_panel_object("sess1", session, obj, (40, 40), 40, 40)
    assert obj["_asset_id"] != first_asset_id
    assert obj["_asset_id"] in session["_assets"] and second_meta["mask_url"].endswith(obj["_asset_id"])

    ring_a = torch.zeros((40, 40), dtype=torch.float32)
    ring_a[5:35, 5:35] = 1.0
    ring_a[12:28, 12:28] = 0.0
    inner_b = torch.zeros((40, 40), dtype=torch.float32)
    inner_b[15:22, 15:22] = 1.0
    obj_a = {"id": "a1", "label": "person", "source": "auto", "score": 0.9, "mask": ring_a}
    obj_b = {"id": "b1", "label": "bag", "source": "auto", "score": 0.85, "mask": inner_b}
    obj_brush = {"id": "u1", "label": "brush", "source": "brush", "score": 1.0, "mask": ring_a.clone()}
    cleaned = picker_helpers.clean_detected_object_masks([obj_a, obj_b, obj_brush], fill_holes=True, close_radius=0)
    assert float(cleaned[0]["mask"][13, 13]) == 1.0
    assert float(cleaned[0]["mask"][18, 18]) == 0.0
    assert cleaned[2] is obj_brush and float(cleaned[2]["mask"][13, 13]) == 0.0

    notched_a = torch.zeros((40, 40), dtype=torch.float32)
    notched_a[5:35, 5:35] = 1.0
    notched_a[5:20, 18:22] = 0.0
    notch_b = torch.zeros((40, 40), dtype=torch.float32)
    notch_b[6:11, 18:22] = 1.0
    notch_objs = [{"id": "na", "label": "person", "source": "auto", "score": 0.9, "mask": notched_a}, {"id": "nb", "label": "strap", "source": "auto", "score": 0.8, "mask": notch_b}]
    unclosed = picker_helpers.clean_detected_object_masks(notch_objs, fill_holes=True, close_radius=0)
    assert float(unclosed[0]["mask"][15, 20]) == 0.0
    closed = picker_helpers.clean_detected_object_masks(notch_objs, fill_holes=True, close_radius=4)
    assert float(closed[0]["mask"][15, 20]) == 1.0
    assert float(closed[0]["mask"][8, 20]) == 0.0

    solid_a = torch.zeros((40, 40), dtype=torch.float32)
    solid_a[5:35, 5:35] = 1.0
    cleanup_session = {"frame": frame, "image_key": "img1", "auto": [{"id": "o1", "label": "person", "source": "auto", "score": 0.9, "mask": solid_a}], "entries": {}}
    edit_state = {"selected": ["o1"], "added": [{"id": "e1", "target": "o1", "image": "img1", "strokes": [{"r": 0.15, "pts": [[0.5, 0.5]], "shape": "square", "opacity": 1.0, "hardness": 1.0, "erase": True}]}]}
    collected = picker_helpers.collect_all_objects(cleanup_session, edit_state, fill_holes=True, close_radius=0)
    assert float(collected[0]["mask"][20, 20]) == 0.0

    # Off-edge multi-point stroke still paints overlapping radius onto frame border
    edge_stroke = picker_helpers.rasterize_strokes([{"r": 0.10, "pts": [[-0.05, 0.25], [-0.05, 0.75]], "hardness": 0.0}], height=40, width=40)
    expected_edge = (1.0 - (2.0 / 4.0))**2
    assert abs(float(edge_stroke[20, 0]) - expected_edge) < 1e-5
    assert float(edge_stroke[20, 3]) == 0.0

    # Soft 45-deg diagonal uses exact perpendicular distance (not LINE_8 1.0), and 1-pt matches 2-pt subpixel
    diag = picker_helpers.rasterize_strokes([{"r": 0.10, "pts": [[0.25, 0.25], [0.75, 0.75]], "hardness": 0.0}], height=40, width=40)
    expected_diag = (1.0 - (math.sqrt(0.5) / 4.0))**2
    assert abs(float(diag[16, 15]) - expected_diag) < 1e-5
    one_pt = picker_helpers.rasterize_strokes([{"r": 0.10, "pts": [[0.312, 0.437]], "hardness": 0.25}], height=40, width=40)
    two_pt = picker_helpers.rasterize_strokes([{"r": 0.10, "pts": [[0.312, 0.437], [0.312, 0.437]], "hardness": 0.25}], height=40, width=40)
    assert torch.allclose(one_pt, two_pt, atol=1e-6)

    # Cleanup preserves soft alpha outside filled holes, squeezes [1, H, W], rejects [2, H, W], and prevents shared-gap overlap
    soft_ring = torch.zeros((1, 40, 40), dtype=torch.float32)
    soft_ring[0, 5:35, 5:35] = 0.85
    soft_ring[0, 15:25, 15:25] = 0.0
    soft_ring[0, 4, 20] = 0.35
    soft_cleaned = picker_helpers.clean_detected_object_masks([{"id": "sr", "source": "auto", "score": 0.9, "mask": soft_ring}], fill_holes=True, close_radius=0)
    assert soft_cleaned[0]["mask"].shape == (40, 40)
    assert float(soft_cleaned[0]["mask"][20, 20]) == 1.0
    assert abs(float(soft_cleaned[0]["mask"][6, 6]) - 0.85) < 1e-5
    assert abs(float(soft_cleaned[0]["mask"][4, 20]) - 0.35) < 1e-5
    with pytest.raises(ValueError, match="2D"):
        picker_helpers.clean_detected_object_masks([{"id": "bad", "source": "auto", "score": 0.9, "mask": torch.zeros((2, 40, 40))}], fill_holes=True, close_radius=0)

    gap_left = torch.zeros((40, 40), dtype=torch.float32)
    gap_left[8:32, 5:18] = 1.0
    gap_left[14:26, 15:18] = 0.0
    gap_right = torch.zeros((40, 40), dtype=torch.float32)
    gap_right[8:32, 21:34] = 1.0
    gap_right[14:26, 21:24] = 0.0
    gap_objs = [
        {
            "id": "gl",
            "source": "auto",
            "score": 0.7,
            "mask": gap_left
        },
        {
            "id": "gr",
            "source": "auto",
            "score": 0.95,
            "mask": gap_right
        },
    ]
    gap_cleaned = picker_helpers.clean_detected_object_masks(gap_objs, fill_holes=False, close_radius=4)
    new_left = (gap_cleaned[0]["mask"] > 0.5) & (gap_left <= 0.5)
    new_right = (gap_cleaned[1]["mask"] > 0.5) & (gap_right <= 0.5)
    assert bool((new_left | new_right).any())
    assert not bool((new_left & new_right).any())

    # Evicted sessions and evicted assets return HTTP 410 with asset_evicted code; unknown returns 404
    picker_helpers._PICKER_SESSIONS.clear()
    picker_helpers._EVICTED_SESSIONS.clear()
    first_sid = "evict_s0"
    picker_helpers._remember_session(first_sid, {"_assets": {"frame": b"png0"}})
    for i in range(1, picker_helpers.MAX_PICKER_SESSIONS + 1):
        picker_helpers._remember_session(f"evict_s{i}", {"_assets": {"frame": b"png"}})
    evicted_sess_res = asyncio.run(picker_helpers.handle_segment_picker_asset(_FakeRequest(match_info={"session_id": first_sid, "asset_id": "frame"})))
    assert evicted_sess_res.status == 410 and json.loads(evicted_sess_res.text)["code"] == "asset_evicted"
    missing_sess_res = asyncio.run(picker_helpers.handle_segment_picker_asset(_FakeRequest(match_info={"session_id": "never_existed", "asset_id": "frame"})))
    assert missing_sess_res.status == 404 and json.loads(missing_sess_res.text)["code"] == "session_not_found"

    active_sid = f"evict_s{picker_helpers.MAX_PICKER_SESSIONS}"
    active_sess = picker_helpers._PICKER_SESSIONS[active_sid]
    tiny_img = picker_helpers.Image.new("RGBA", (2, 2), (255, 255, 255, 255))
    picker_helpers._store_session_asset(active_sess, "old_asset", tiny_img)
    for i in range(picker_helpers.MAX_SESSION_ASSETS + 1):
        picker_helpers._store_session_asset(active_sess, f"a_{i}", tiny_img)
    evicted_asset_res = asyncio.run(picker_helpers.handle_segment_picker_asset(_FakeRequest(match_info={"session_id": active_sid, "asset_id": "old_asset"})))
    assert evicted_asset_res.status == 410 and json.loads(evicted_asset_res.text)["code"] == "asset_evicted"

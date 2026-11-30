import asyncio
import json

import comfy.model_management
import torch

from ..helpers import segment_picker_helpers as picker_helpers
from ..nodes.model_nodes import UC_SAM3SegmentPicker


class _DummyDiffusionModel:
    def __call__(self, frame, text_embeddings=None, text_mask=None, boxes=None, threshold=0.5, orig_size=None):
        oh, ow = orig_size if orig_size is not None else (1008, 1008)
        b_boxes = torch.tensor([[[ow * 0.2, oh * 0.2, ow * 0.6, oh * 0.6]]], dtype=torch.float32)
        scores = torch.tensor([[2.5]], dtype=torch.float32)
        mask = torch.zeros((1, 1, oh, ow), dtype=torch.float32)
        mask[:, :, int(oh * 0.2) : int(oh * 0.6), int(ow * 0.2) : int(ow * 0.6)] = 1.0
        return {"boxes": b_boxes, "scores": scores, "masks": mask}

    def forward_segment(self, frame, mask_inputs=None, point_inputs=None, box_inputs=None):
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


def test_uc_sam3_segment_picker_contract(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))
    picker_helpers._PICKER_SESSIONS.clear()

    schema = UC_SAM3SegmentPicker.define_schema()
    assert schema.node_id == "UC_SAM3SegmentPicker"
    assert schema.is_output_node is True
    assert [out.id for out in schema.outputs] == ["mask", "masks", "bboxes", "tinted_image", "overlay_image", "selection_json"]
    for inp in schema.inputs:
        assert inp.tooltip
    for out in schema.outputs:
        assert out.tooltip

    image = torch.zeros((2, 120, 160, 3), dtype=torch.float32)
    model = _DummyModelWrapper()
    clip = _DummyClip()

    initial_state = json.dumps({"selected": ["a1", "p1", "e1"], "added": [{"id": "p1", "points": [{"x": 0.3, "y": 0.3, "label": 1}]}, {"id": "e1", "remove": True, "image": picker_helpers.compute_image_key(image[1:2]), "strokes": [{"r": 0.05, "pts": [[0.3, 0.3], [0.35, 0.35]]}]}], "next": 3})

    output = UC_SAM3SegmentPicker.execute(
        model=model,
        clip=clip,
        image=image,
        frame_index=99,  # clamps safely to frame index 1
        concepts="person",
        threshold=0.4,
        tiling=False,
        refine_iterations=1,
        picker_state=initial_state,
    )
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

    # Verify live /add, /edit, and /asset route handlers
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

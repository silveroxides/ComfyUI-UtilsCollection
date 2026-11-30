import comfy.model_management
import torch

from ..nodes.model_nodes import UC_SAM3Detect


class MultiBoundarySAM3DiffusionModel:
    """Mock simulating real-world multi-scale detector interactions:
    1. Outer border object: within 2% gap of left canvas edge x=0.
    2. Tile seam straddler: [700, 300, 1100, 700] spanning tile boundary at x=1008.
       - Global detects complete object [700, 300, 1100, 700] (score 1.5).
       - Tile 0 detects severed half [700, 300, 1008, 700] with higher local score (2.5).
    3. Small distant object: [1300, 500, 1400, 600], missed globally, detected only in Tile 1.
    """

    def __call__(self, frame, text_embeddings=None, text_mask=None, boxes=None, threshold=0.5, orig_size=None):
        oh, ow = orig_size if orig_size is not None else (1008, 1008)

        # Global pass: detected on padded canvas (padded dims: 1264 x 1664 when 32px pad)
        if ow > 1200:
            b_boxes = torch.tensor(
                [
                    # Object 1: canvas outer border at x=42 (maps to x=10 after unpad, within 2% of x=0)
                    [42.0, 132.0, 232.0, 332.0],
                    # Object 2: spans seam at x=1008 (32px pad -> [732, 332, 1132, 732])
                    [732.0, 332.0, 1132.0, 732.0],
                ],
                dtype=torch.float32,
            ).unsqueeze(0)
            scores = torch.tensor([[1.5, 1.4]], dtype=torch.float32)  # sigmoid > 0.5
            masks = torch.zeros((1, 2, oh, ow), dtype=torch.float32)
            # Create active mask pixels for Object 1 (x: 42..232) and Object 2 (x: 732..1132)
            masks[0, 0, 132:332, 42:232] = 1.0
            masks[0, 1, 332:732, 732:1132] = 1.0
            return {"boxes": b_boxes, "scores": scores, "masks": masks}

        # Tile passes:
        else:
            tile_idx = getattr(self, "_tile_idx", 0)
            self._tile_idx = tile_idx + 1

            if tile_idx == 0:
                # Tile 0: covers x: 0..1008, sees severed Object 2 [700..1008] with higher score (2.5)
                b_boxes = torch.tensor([[700.0, 300.0, 1008.0, 700.0]], dtype=torch.float32).unsqueeze(0)
                scores = torch.tensor([[2.5]], dtype=torch.float32)
                masks = torch.zeros((1, 1, oh, ow), dtype=torch.float32)
                masks[0, 0, 300:700, 700:1008] = 1.0
                return {"boxes": b_boxes, "scores": scores, "masks": masks}
            elif tile_idx == 2:
                # Tile 2: covers x: 592..1600 (x0=592), discovers novel small Object 3 at local [708..808] -> global [1300..1400]
                b_boxes = torch.tensor([[708.0, 500.0, 808.0, 600.0]], dtype=torch.float32).unsqueeze(0)
                scores = torch.tensor([[1.8]], dtype=torch.float32)
                masks = torch.zeros((1, 1, oh, ow), dtype=torch.float32)
                masks[0, 0, 500:600, 708:808] = 1.0
                return {"boxes": b_boxes, "scores": scores, "masks": masks}
            else:
                return {"boxes": torch.empty((1, 0, 4), dtype=torch.float32), "scores": torch.empty((1, 0), dtype=torch.float32), "masks": torch.empty((1, 0, oh, ow), dtype=torch.float32)}

    def forward_segment(self, frame, mask_inputs=None, point_inputs=None, box_inputs=None):
        if mask_inputs is not None:
            return mask_inputs
        return torch.ones((1, 1, 1008, 1008), dtype=torch.float32)


class DummySAM3Model:
    def __init__(self):
        self.diffusion_model = MultiBoundarySAM3DiffusionModel()

    def get_dtype(self):
        return torch.float32


class DummyModelWrapper:
    def __init__(self):
        self.model = DummySAM3Model()

    def model_patches_models(self):
        return []


def test_uc_sam3_detect_multi_boundary_hierarchy_contract(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))

    schema = UC_SAM3Detect.define_schema()
    assert schema.node_id == "UC_SAM3Detect"
    input_ids = [inp.id for inp in schema.inputs]
    assert "tiling" in input_ids
    assert "edge_padding" in input_ids
    assert "border_gap_fill" in input_ids
    for inp in schema.inputs:
        assert inp.tooltip is not None
    for out in schema.outputs:
        assert out.tooltip is not None

    image = torch.zeros((1, 1200, 1600, 3), dtype=torch.float32)
    model = DummyModelWrapper()
    conditioning = [(torch.zeros((1, 10, 64)), {"sam3_multi_cond": [{"cond": torch.zeros((1, 10, 64)), "attention_mask": torch.ones((1, 10), dtype=torch.int64), "max_detections": 10}]})]

    output = UC_SAM3Detect.execute(model=model, image=image, conditioning=conditioning, threshold=0.5, refine_iterations=1, tiling=True, edge_padding=True, border_gap_fill=0.02, individual_masks=True)
    masks, bboxes = output.args
    assert len(bboxes) == 1
    frame_boxes = bboxes[0]

    # Exactly 3 objects must be detected:
    # 1. Outer canvas edge object (with 2% gap snapped to x=0)
    # 2. Complete tile-seam straddler (full width 400, NOT severed at 1008)
    # 3. Novel small object discovered by tile
    assert len(frame_boxes) == 3

    # Verify Object 1 touches outer canvas edge (x=0) due to 2% border gap snapping
    edge_obj = next(b for b in frame_boxes if abs(b["x"] - 0.0) < 1e-4)
    assert abs(edge_obj["x"] - 0.0) < 1e-4
    assert edge_obj["width"] >= 190.0

    # Verify Object 2 preserved full macro bounds across the seam
    # High-score severed tile box [700..1008, width 308] must NOT have suppressed the full box [700..1100, width 400]
    seam_obj = next(b for b in frame_boxes if abs(b["x"] - 700.0) < 2.0)
    assert abs(seam_obj["width"] - 400.0) < 2.0, f"Expected full width 400, got severed width {seam_obj['width']}"

    # Verify Object 3 (novel small tile object) was discovered
    novel_obj = next(b for b in frame_boxes if b["x"] > 1200.0)
    assert abs(novel_obj["width"] - 100.0) < 2.0

    # Verify Object 1 mask was filled to the left border x=0
    obj1_idx = next(i for i, b in enumerate(frame_boxes) if abs(b["x"] - 0.0) < 1e-4)
    mask_obj1 = masks[obj1_idx]  # [1200, 1600]
    # Row 200 is inside Object 1 [y: 100..300]. Pixels from col 0 to 10 must be filled (=1.0)
    assert (mask_obj1[200, :10] == 1.0).all(), "Border gap was not filled to x=0"

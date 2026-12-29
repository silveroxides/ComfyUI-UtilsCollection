import base64
import json
import logging
import string
import unicodedata
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from functools import cached_property, lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torchaudio.functional
from torch import Tensor
from torch.distributions import Categorical

from .image_helpers import format_video_timestamp

try:
    import tiktoken
except ImportError:
    tiktoken = None
import math
import numbers
import os
import re
import tempfile
from contextlib import closing
from pathlib import Path

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths
import node_helpers
import numpy as np
import torch
import torch.nn.functional as F
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.nested_tensor import NestedTensor
from unifiedefficientloader import IncrementalSafetensorsWriter, MemoryEfficientSafeOpen

from ..model_assets import MODEL_MIGRATIONS, download_huggingface_model, get_model_migration
from ..models.densepose import DensePoseModel
from ..models.depth_anything import DA3Base, DA3Large, DA3MonoLarge, DA3Small
from ..models.minimax_h3_latent_upscaler import DEFAULT_CHUNK_FRAMES as H3_UPSCALER_DEFAULT_CHUNK_FRAMES
from ..models.minimax_h3_latent_upscaler import MiniMaxH3LatentUpscaler2D
from ..models.openpose import BodyPoseModel, FacePoseModel, HandPoseModel
from ..models.rtmpose import AP10KPoseEstimator, RTMPoseEstimator
from ..models.whisper import ModelDimensions, Whisper
from ..models.yolo import YOLO11xDetect, YOLOv8mDetect, YOLOv8mSeg, YOLOv8nSeg, YOLOv8sDetect
from ..models.yolox import YOLOXDetector
from .encoder_helpers import _encode_minimax_h3_audio_reference, encode_minimax_h3_ref_vlm, fuse_minimax_h3_ref_vlm_images, prepare_minimax_h3_reference_image, prepare_minimax_h3_reference_video, validate_minimax_h3_clip_continuation_media
from .helper_functions import atomic_uel_writer
from .minimax_h3_guide_helpers import splice_conditioning
from .video_helpers import VideoCompareType, audio_overlap_similarity, compute_video_signatures, cross_correlate_video_signatures, rank_video_overlap_candidates
from .whisper_timing_helpers import add_word_timestamps, alignment_heads, detect_whisper_speech_regions, is_segment_anomaly, next_words_segment, prune_silent_tail_words

MINIMAX_H3_CONTINUATION_CANDIDATE_COMPARE_TYPE = VideoCompareType.DHASH

SAM3_WORKING_SIZE = 1008
SAM3_EDGE_PADDING = 32

MODEL_FOLDER = MODEL_MIGRATIONS["folder_category"]
MODEL_REPO = MODEL_MIGRATIONS["hf_repo"]
CHECKPOINTS = {"body": (get_model_migration("openpose_body")["filename"], BodyPoseModel), "hand": (get_model_migration("openpose_hand")["filename"], HandPoseModel), "face": (get_model_migration("openpose_face")["filename"], FacePoseModel)}


def register_openpose_paths():
    base, *relative = Path(MODEL_MIGRATIONS["folder_relative"]).parts
    for directory in folder_paths.get_folder_paths(base):
        folder_paths.add_model_folder_path(MODEL_FOLDER, os.path.join(directory, *relative))
    paths, extensions = folder_paths.folder_names_and_paths[MODEL_FOLDER]
    folder_paths.folder_names_and_paths[MODEL_FOLDER] = (paths, extensions | {".safetensors"})


def load_openpose_model(kind):
    return load_migrated_pose_model(f"openpose_{kind}", CHECKPOINTS[kind][1])


def load_migrated_pose_model(kind, architecture):
    specification = get_model_migration(kind)
    if specification["architecture"] != architecture.__name__:
        raise ValueError(f"Migration architecture mismatch for {kind}")
    category = specification.get("folder_category", MODEL_FOLDER)
    path = download_huggingface_model(category, specification["filename"], MODEL_REPO, specification["hf_path"])
    return load_pose_safetensors(path, architecture)


def load_pose_safetensors(path, architecture):
    model = architecture()
    handler = MemoryEfficientSafeOpen(str(path), low_memory=True)
    try:
        expected = model.state_dict()
        lazy_parameters = set()
        # Dynamic VRAM Linear leaves parameters unset until checkpoint loading.
        # Describe those tensors without allocating a second full weight buffer.
        for name, module in model.named_modules():
            if isinstance(module, comfy.ops.disable_weight_init.Linear) and module.weight is None:
                prefix = f"{name}." if name else ""
                dtype = module.weight_comfy_model_dtype or torch.get_default_dtype()
                expected[prefix + "weight"] = torch.empty((module.out_features, module.in_features), device="meta", dtype=dtype)
                lazy_parameters.add(prefix + "weight")
                if module.comfy_need_lazy_init_bias:
                    expected[prefix + "bias"] = torch.empty(module.out_features, device="meta", dtype=dtype)
                    lazy_parameters.add(prefix + "bias")
        actual_keys = set(handler.keys())
        missing = sorted(set(expected) - actual_keys)
        unexpected = sorted(actual_keys - set(expected))
        if missing or unexpected:
            raise ValueError(f"Invalid {architecture.__name__} checkpoint keys in {path}: missing ({len(missing)})={missing[:10]}, unexpected ({len(unexpected)})={unexpected[:10]}.")
        metadata = handler.metadata() or {}
        if metadata.get("architecture") != architecture.__name__:
            raise ValueError(f"Expected architecture metadata {architecture.__name__}")
        for key, tensor in expected.items():
            if tuple(handler.get_shape(key)) != tuple(tensor.shape) or handler.get_dtype(key) != tensor.dtype:
                raise ValueError(f"Invalid {architecture.__name__} tensor: {key}")
        keys = list(expected)
        stream = handler.async_stream(keys, batch_size=1, prefetch_batches=1, pin_memory=False)
        consumed = 0
        try:
            for batch in stream:
                for key, tensor in batch:
                    if key != keys[consumed]:
                        raise RuntimeError(f"Unexpected pose checkpoint stream key: {key}")
                    if key in lazy_parameters:
                        comfy.utils.set_attr_param(model, key, tensor)
                    else:
                        comfy.utils.copy_to_param(model, key, tensor)
                    handler.mark_processed(key)
                    consumed += 1
            if consumed != len(keys):
                raise RuntimeError("Incomplete pose checkpoint stream")
        finally:
            stream.close()
    finally:
        handler.close()
    model.train(False)
    offload = comfy.model_management.unet_offload_device()
    model.to(offload)
    return comfy.model_patcher.CoreModelPatcher(model, load_device=comfy.model_management.get_torch_device(), offload_device=offload)


def openpose_forward(patcher, images):
    comfy.model_management.throw_exception_if_processing_interrupted()
    comfy.model_management.load_models_gpu([patcher])
    array = np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2), dtype=np.float32)
    tensor = (torch.from_numpy(array) / 256.0 - 0.5).to(patcher.load_device)
    output = patcher.model(tensor)
    if isinstance(output, tuple):
        return tuple(value.detach().movedim(1, -1).cpu().numpy() for value in output)
    return output.detach().movedim(1, -1).cpu().numpy()


DWPOSE_CHECKPOINTS = {"detector": get_model_migration("dwpose_detector")["filename"], "pose": get_model_migration("dwpose_pose")["filename"]}


def load_dwpose_model(kind):
    return load_migrated_pose_model(f"dwpose_{kind}", YOLOXDetector if kind == "detector" else RTMPoseEstimator)


def dwpose_forward(patcher, images):
    comfy.model_management.throw_exception_if_processing_interrupted()
    comfy.model_management.load_models_gpu([patcher])
    dtype = next(patcher.model.parameters()).dtype
    tensor = torch.from_numpy(np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))).to(device=patcher.load_device, dtype=dtype)
    output = patcher.model(tensor)
    if isinstance(output, (tuple, list)):
        return tuple(value.detach().float().cpu().numpy() for value in output)
    return output.detach().float().cpu().numpy()


def load_animal_pose_model(kind):
    if kind == "detector":
        return load_dwpose_model("detector")
    return load_migrated_pose_model("animalpose", AP10KPoseEstimator)


def load_densepose_model():
    return load_migrated_pose_model("densepose_r50", DensePoseModel)


def densepose_forward(patcher, images, **options):
    comfy.model_management.throw_exception_if_processing_interrupted()
    comfy.model_management.load_models_gpu([patcher])
    tensor = torch.from_numpy(np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))).to(patcher.load_device)
    return patcher.model(tensor, **options)


YOLO_FOLDER = "yolo"
YOLO_MIGRATIONS = {
    "segm/face_yolov8m-seg_60.safetensors": ("yolo_segm_face_v8m", YOLOv8mSeg),
    "segm/person_yolov8m-seg.safetensors": ("yolo_segm_person_v8m", YOLOv8mSeg),
    "segm/skin_yolov8m-seg_400.safetensors": ("yolo_segm_skin_v8m", YOLOv8mSeg),
    "segm/hair_yolov8n-seg_60.safetensors": ("yolo_segm_hair_v8n", YOLOv8nSeg),
    "bbox/face_yolov8m.safetensors": ("yolo_bbox_face_v8m", YOLOv8mDetect),
    "bbox/hand_yolov8s.safetensors": ("yolo_bbox_hand_v8s", YOLOv8sDetect),
    "bbox/yolo11x-train28-best.safetensors": ("yolo_bbox_watermark_v11x", YOLO11xDetect),
}
YOLO_MODELS = tuple(YOLO_MIGRATIONS)
_YOLO_ALIASES = {
    **{
        name: name
        for name in YOLO_MIGRATIONS
    },
    **{
        name.removesuffix(".safetensors") + ".pt": name
        for name in YOLO_MIGRATIONS
    },
    **{
        name.split("/", 1)[1]: name
        for name in YOLO_MIGRATIONS
    },
    **{
        name.split("/", 1)[1].removesuffix(".safetensors") + ".pt": name
        for name in YOLO_MIGRATIONS
    },
    **{
        kind: name
        for name, (kind, _) in YOLO_MIGRATIONS.items()
    },
}


def register_yolo_paths():
    for category, relative in (("yolo", ("yolo", )), ("yolo_segm", ("yolo", "segm")), ("yolo_bbox", ("yolo", "bbox"))):
        folder_paths.add_model_folder_path(category, os.path.join(folder_paths.models_dir, *relative))
        paths, extensions = folder_paths.folder_names_and_paths[category]
        folder_paths.folder_names_and_paths[category] = (paths, extensions | {".safetensors"})


def get_yolo_model_names():
    return list(YOLO_MODELS)


def resolve_yolo_model_name(model_name):
    normalized = str(model_name or "").strip().replace("\\", "/")
    if normalized in _YOLO_ALIASES:
        return _YOLO_ALIASES[normalized]
    raise ValueError(f"Unknown YOLO model: {model_name!r}. Available models: {', '.join(YOLO_MODELS)}")


def load_yolo_model(model_name):
    canonical_name = resolve_yolo_model_name(model_name)
    kind, architecture = YOLO_MIGRATIONS[canonical_name]
    register_yolo_paths()
    specification = get_model_migration(kind)
    patcher = load_migrated_pose_model(kind, architecture)
    patcher.model.task = specification["task"]
    patcher.model.imgsz = int(specification["imgsz"])
    patcher.model.labels = tuple(specification["labels"])
    patcher.model.model_name = canonical_name
    return patcher


def yolo_forward(patcher, images_nchw):
    comfy.model_management.throw_exception_if_processing_interrupted()
    comfy.model_management.load_models_gpu([patcher])
    dtype = next(patcher.model.parameters()).dtype
    output = patcher.model(images_nchw.to(device=patcher.load_device, dtype=dtype))
    if isinstance(output, (tuple, list)):
        return tuple(value.detach().float() for value in output)
    return output.detach().float()


DEPTH_ANYTHING_FOLDER = "depthanything3"
DEPTH_ANYTHING_MIGRATIONS = {"da3_small.safetensors": ("da3_small", DA3Small), "da3_base.safetensors": ("da3_base", DA3Base), "da3_large.safetensors": ("da3_large", DA3Large), "da3mono_large.safetensors": ("da3mono_large", DA3MonoLarge)}
DEPTH_ANYTHING_MODELS = tuple(DEPTH_ANYTHING_MIGRATIONS)
_DEPTH_ANYTHING_ALIASES = {
    **{
        name: name
        for name in DEPTH_ANYTHING_MIGRATIONS
    },
    **{
        name.removesuffix(".safetensors"): name
        for name in DEPTH_ANYTHING_MIGRATIONS
    },
    **{
        name.replace("_", "-"): name
        for name in DEPTH_ANYTHING_MIGRATIONS
    },
    **{
        name.removesuffix(".safetensors").replace("_", "-"): name
        for name in DEPTH_ANYTHING_MIGRATIONS
    },
    **{
        kind: name
        for name, (kind, _) in DEPTH_ANYTHING_MIGRATIONS.items()
    },
}


def register_depth_anything_paths():
    folder_paths.add_model_folder_path(DEPTH_ANYTHING_FOLDER, os.path.join(folder_paths.models_dir, "depthanything3"))
    paths, extensions = folder_paths.folder_names_and_paths[DEPTH_ANYTHING_FOLDER]
    folder_paths.folder_names_and_paths[DEPTH_ANYTHING_FOLDER] = (paths, extensions | {".safetensors"})


def get_depth_anything_model_names():
    return list(DEPTH_ANYTHING_MODELS)


def resolve_depth_anything_model_name(model_name):
    normalized = str(model_name or "").strip().replace("\\", "/").split("/")[-1].lower()
    if normalized in _DEPTH_ANYTHING_ALIASES:
        return _DEPTH_ANYTHING_ALIASES[normalized]
    raise ValueError(f"Unknown Depth Anything 3 model: {model_name!r}. Available models: {', '.join(DEPTH_ANYTHING_MODELS)}")


def load_depth_anything_model(model_name):
    canonical_name = resolve_depth_anything_model_name(model_name)
    kind, architecture = DEPTH_ANYTHING_MIGRATIONS[canonical_name]
    register_depth_anything_paths()
    patcher = load_migrated_pose_model(kind, architecture)
    patcher.model.model_name = canonical_name
    return patcher


def depth_anything_forward(patcher, images_5d, ref_view_strategy="saddle_balanced", compute_ray=False):
    comfy.model_management.throw_exception_if_processing_interrupted()
    comfy.model_management.load_models_gpu([patcher])
    dtype = next(patcher.model.parameters()).dtype
    output = patcher.model(images_5d.to(device=patcher.load_device, dtype=dtype), ref_view_strategy=ref_view_strategy, compute_ray=compute_ray)
    return {key: value.detach().float().cpu() if torch.is_tensor(value) else value for key, value in output.items()}


def _extract_text_prompts(conditioning, device, dtype):
    cond_meta = conditioning[0][1]
    multi = cond_meta.get("sam3_multi_cond")
    prompts = []
    if multi is not None:
        for entry in multi:
            embedding = entry["cond"].to(device=device, dtype=dtype)
            mask = entry["attention_mask"]
            if mask is None:
                mask = torch.ones(embedding.shape[:2], dtype=torch.int64, device=device)
            else:
                mask = mask.to(device)
            prompts.append((embedding, mask, entry.get("max_detections", 1)))
    else:
        embedding = conditioning[0][0].to(device=device, dtype=dtype)
        mask = cond_meta.get("attention_mask")
        if mask is None:
            mask = torch.ones(embedding.shape[:2], dtype=torch.int64, device=device)
        else:
            mask = mask.to(device)
        prompts.append((embedding, mask, 1))
    return prompts


def _axis_tile_slices(length: int, tile_size: int = SAM3_WORKING_SIZE, overlap_ratio: float = 0.5) -> list[tuple[int, int]]:
    """Calculates overlapping tile coordinate slices covering the entire length."""
    if length <= tile_size:
        return [(0, length)]
    step = max(1, int(tile_size * (1.0 - overlap_ratio)))
    count = math.ceil((length - tile_size) / step) + 1
    actual_step = (length - tile_size) / (count - 1)
    slices = []
    for index in range(count):
        start = round(index * actual_step)
        end = min(length, start + tile_size)
        start = max(0, end - tile_size)
        slices.append((start, end))
    return slices


def _generate_2d_tiles(height: int, width: int, tile_size: int = SAM3_WORKING_SIZE, overlap_ratio: float = 0.5) -> list[tuple[int, int, int, int]]:
    """Generates 2D overlapping (y0, y1, x0, x1) tile bounds covering height and width."""
    y_slices = _axis_tile_slices(height, tile_size, overlap_ratio)
    x_slices = _axis_tile_slices(width, tile_size, overlap_ratio)
    return [(y0, y1, x0, x1) for y0, y1 in y_slices for x0, x1 in x_slices]


def _box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculates pairwise IoU and IoA (intersection over boxes1 area) matrices.

    Returns:
        (iou, ioa1): both of shape [len(boxes1), len(boxes2)]
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        device = boxes1.device if boxes1.numel() > 0 else boxes2.device
        return torch.empty((len(boxes1), len(boxes2)), device=device), torch.empty((len(boxes1), len(boxes2)), device=device)

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-6)
    ioa1 = inter / area1[:, None].clamp(min=1e-6)
    return iou, ioa1


def _fill_border_proximity_gaps(mask: torch.Tensor, border_ratio: float = 0.02) -> torch.Tensor:
    """Fills tiny gaps between active mask pixels and outer canvas borders within border_ratio fraction of image dimensions."""
    if border_ratio <= 0.0 or mask.numel() == 0:
        return mask
    m = (mask > 0).float().clone()
    h, w = m.shape[-2:]
    gap_h = max(1, int(round(h * border_ratio)))
    gap_w = max(1, int(round(w * border_ratio)))

    # Top border: fill upward from the first active row to 0 for columns with active pixels in [0, gap_h)
    top_band = m[..., :gap_h, :]
    top_fill = torch.flip(torch.cumsum(torch.flip(top_band, dims=[-2]), dim=-2), dims=[-2]) > 0
    m[..., :gap_h, :] = torch.where(top_fill, torch.ones_like(top_band), top_band)

    # Bottom border: fill downward from the last active row to H for columns with active pixels in [H - gap_h, H)
    bot_band = m[..., h - gap_h:, :]
    bot_fill = torch.cumsum(bot_band, dim=-2) > 0
    m[..., h - gap_h:, :] = torch.where(bot_fill, torch.ones_like(bot_band), bot_band)

    # Left border: fill leftward from the first active col to 0 for rows with active pixels in [0, gap_w)
    left_band = m[..., :, :gap_w]
    left_fill = torch.flip(torch.cumsum(torch.flip(left_band, dims=[-1]), dim=-1), dims=[-1]) > 0
    m[..., :, :gap_w] = torch.where(left_fill, torch.ones_like(left_band), left_band)

    # Right border: fill rightward from the last active col to W for rows with active pixels in [W - gap_w, W)
    right_band = m[..., :, w - gap_w:]
    right_fill = torch.cumsum(right_band, dim=-1) > 0
    m[..., :, w - gap_w:] = torch.where(right_fill, torch.ones_like(right_band), right_band)

    return m


def _snap_box_to_borders(box: dict[str, float], height: int, width: int, border_ratio: float = 0.02) -> dict[str, float]:
    """Snaps bbox coordinates to 0 or canvas limits if within border_ratio fraction of the outer edge."""
    if border_ratio <= 0.0:
        return box
    gap_h = max(1, int(round(height * border_ratio)))
    gap_w = max(1, int(round(width * border_ratio)))
    x1, y1 = float(box["x"]), float(box["y"])
    x2, y2 = x1 + float(box["width"]), y1 + float(box["height"])

    if x1 <= gap_w:
        x1 = 0.0
    if y1 <= gap_h:
        y1 = 0.0
    if float(width) - x2 <= gap_w:
        x2 = float(width)
    if float(height) - y2 <= gap_h:
        y2 = float(height)

    return {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1, "score": box["score"]}


def _box_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    """Performs IoU non-maximum suppression on [N, 4] xyxy bounding boxes."""
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        idx = order[0].item()
        keep.append(idx)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(x1[idx], x1[rest])
        yy1 = torch.maximum(y1[idx], y1[rest])
        xx2 = torch.minimum(x2[idx], x2[rest])
        yy2 = torch.minimum(y2[idx], y2[rest])
        w = (xx2 - xx1).clamp(min=0.0)
        h = (yy2 - yy1).clamp(min=0.0)
        intersection = w * h
        union = areas[idx] + areas[rest] - intersection
        iou = intersection / union.clamp(min=1e-6)
        order = rest[iou <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def _refine_mask_crop(sam3_model, orig_image_hwc, coarse_mask, box_xyxy, height, width, device, dtype, iterations):
    """Refines coarse detector mask on a padded bounding-box crop via SAM decoder and unions with coarse mask."""

    def _coarse_fallback():
        return (F.interpolate(coarse_mask.unsqueeze(0).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0] > 0).float()

    if iterations <= 0:
        return _coarse_fallback()

    pad_frac = 0.1
    x1, y1, x2, y2 = box_xyxy.tolist()
    bw, bh = x2 - x1, y2 - y1
    cx1 = max(0, int(x1 - bw * pad_frac))
    cy1 = max(0, int(y1 - bh * pad_frac))
    cx2 = min(width, int(x2 + bw * pad_frac))
    cy2 = min(height, int(y2 + bh * pad_frac))
    if cx2 <= cx1 or cy2 <= cy1:
        return _coarse_fallback()

    crop = orig_image_hwc[cy1:cy2, cx1:cx2, :3]
    crop_1008 = comfy.utils.common_upscale(crop.unsqueeze(0).movedim(-1, 1), SAM3_WORKING_SIZE, SAM3_WORKING_SIZE, "bilinear", crop="disabled")
    crop_frame = crop_1008.to(device=device, dtype=dtype)
    crop_h, crop_w = cy2 - cy1, cx2 - cx1

    mask_h, mask_w = coarse_mask.shape[-2:]
    mx1, my1 = int(cx1 / width * mask_w), int(cy1 / height * mask_h)
    mx2, my2 = int(cx2 / width * mask_w), int(cy2 / height * mask_h)
    if mx2 <= mx1 or my2 <= my1:
        return _coarse_fallback()

    mask_logit = coarse_mask[..., my1:my2, mx1:mx2].unsqueeze(0).unsqueeze(0)
    for _ in range(iterations):
        coarse_input = F.interpolate(mask_logit, size=(SAM3_WORKING_SIZE, SAM3_WORKING_SIZE), mode="bilinear", align_corners=False)
        mask_logit = sam3_model.forward_segment(crop_frame, mask_inputs=coarse_input)

    refined_crop = F.interpolate(mask_logit, size=(crop_h, crop_w), mode="bilinear", align_corners=False)
    full_mask = torch.zeros(1, 1, height, width, device=device, dtype=dtype)
    full_mask[:, :, cy1:cy2, cx1:cx2] = refined_crop
    coarse_full = F.interpolate(coarse_mask.unsqueeze(0).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)
    return ((full_mask[0] > 0) | (coarse_full[0] > 0)).float()


MINIMAX_H3_REF_FOLDER = "minimax_h3_refs"
MINIMAX_H3_REF_METADATA_KEY = "refmod_meta"
MINIMAX_H3_REF_FORMAT = 5
MINIMAX_H3_CLIP_CONTINUATION_METADATA_KEY = "minimax_h3_clip_continuation"
MINIMAX_H3_CLIP_CONTINUATION_FORMAT = 1


def _minimax_h3_clip_continuation_root() -> Path:
    return Path(folder_paths.get_output_directory()).resolve()


def _minimax_h3_clip_continuation_relative_prefix(filename_prefix: str) -> Path:
    if not isinstance(filename_prefix, str) or not filename_prefix:
        raise ValueError("MiniMax H3 Clip Continuation filename prefix must not be empty.")
    relative = Path(filename_prefix)
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{index}" for index in range(1, 10)), *(f"LPT{index}" for index in range(1, 10))}
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError("MiniMax H3 Clip Continuation filename prefix must stay inside output.")
    for part in relative.parts:
        stem = part.split(".", 1)[0].upper()
        if part in {"", ".", ".."} or ":" in part or part[-1:] in {".", " "} or stem in reserved or any(ord(character) < 32 for character in part):
            raise ValueError("MiniMax H3 Clip Continuation filename prefix contains an unsupported path component.")
    return relative


def _minimax_h3_clip_continuation_path(filename_prefix: str, clip_index: int) -> Path:
    if isinstance(clip_index, bool) or not isinstance(clip_index, numbers.Integral) or clip_index < 1:
        raise ValueError("MiniMax H3 Clip Continuation clip index must be at least 1.")
    root = _minimax_h3_clip_continuation_root()
    prefix = _minimax_h3_clip_continuation_relative_prefix(filename_prefix)
    path = (root / f"{prefix}_{int(clip_index):05d}.safetensors").resolve()
    if root not in path.parents:
        raise ValueError("MiniMax H3 Clip Continuation filename prefix must stay inside output.")
    return path


def _minimax_h3_clip_continuation_saved_path(relative_path: str) -> Path:
    """Resolve a Save node's output-relative continuation filename."""
    relative = _minimax_h3_clip_continuation_relative_prefix(relative_path)
    if relative.suffix.lower() != ".safetensors":
        raise ValueError("MiniMax H3 Clip Continuation path must name a .safetensors file.")
    root = _minimax_h3_clip_continuation_root()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("MiniMax H3 Clip Continuation path must stay inside output.")
    return path


def trim_minimax_h3_clip_continuation(images: torch.Tensor, audio: dict | None, trim_leading_frames: int, trim_trailing_frames: int = 0, fps: float = 24.0, match_tail: bool = True) -> tuple[torch.Tensor, dict | None]:
    """Trim clip ends and keep decoded audio sample-aligned."""
    if not torch.is_tensor(images) or images.ndim != 4 or images.shape[0] < 1:
        raise ValueError("MiniMax H3 Clip Continuation images must be non-empty BHWC frames.")
    if (isinstance(trim_leading_frames, bool) or not isinstance(trim_leading_frames, numbers.Integral) or isinstance(trim_trailing_frames, bool) or not isinstance(trim_trailing_frames, numbers.Integral) or trim_leading_frames < 0 or trim_trailing_frames < 0 or trim_leading_frames + trim_trailing_frames >= images.shape[0]):
        raise ValueError("MiniMax H3 Clip Continuation trim frames must leave at least one frame.")
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("MiniMax H3 Clip Continuation fps must be positive.")
    stop = images.shape[0] - int(trim_trailing_frames) if trim_trailing_frames else None
    frames = images[int(trim_leading_frames):stop]
    if audio is None:
        return frames, None
    waveform = audio.get("waveform") if isinstance(audio, Mapping) else None
    sample_rate = audio.get("sample_rate") if isinstance(audio, Mapping) else None
    if not torch.is_tensor(waveform) or waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in {1, 2} or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("MiniMax H3 Clip Continuation audio must be one mono or stereo waveform with a positive sample rate.")
    start = round(int(trim_leading_frames) * sample_rate / fps)
    if start >= waveform.shape[-1]:
        raise ValueError("MiniMax H3 Clip Continuation trim removes all audio.")
    waveform = waveform[..., start:]
    if trim_trailing_frames and not match_tail:
        trail = round(int(trim_trailing_frames) * sample_rate / fps)
        if trail >= waveform.shape[-1]:
            raise ValueError("MiniMax H3 Clip Continuation trim removes all audio.")
        waveform = waveform[..., :waveform.shape[-1] - trail]
    elif match_tail or trim_trailing_frames:
        wanted = round(frames.shape[0] * sample_rate / fps)
        waveform = waveform[..., :wanted]
        if waveform.shape[-1] < wanted:
            waveform = F.pad(waveform, (0, wanted - waveform.shape[-1]))
    return frames, {"waveform": waveform, "sample_rate": sample_rate}


def combine_minimax_h3_clip_continuations(clips: Sequence[torch.Tensor], audio_clips: Sequence[dict | None], fps: int = 24) -> tuple[torch.Tensor, dict | None]:
    """Join already-trimmed H3 clips with audio normalized to each clip duration."""
    if not clips:
        raise ValueError("Connect at least one MiniMax H3 Clip Continuation clip.")
    if len(audio_clips) not in {0, len(clips)}:
        raise ValueError("Connect either no audio clips or one audio clip per image clip.")
    frames = []
    expected_shape = None
    for clip in clips:
        if not torch.is_tensor(clip) or clip.ndim != 4 or clip.shape[0] < 1:
            raise ValueError("Every MiniMax H3 Clip Continuation clip must be non-empty BHWC frames.")
        shape = tuple(clip.shape[1:])
        if expected_shape is None:
            expected_shape = shape
        elif shape != expected_shape:
            raise ValueError("All MiniMax H3 Clip Continuation clips must have matching frame geometry.")
        frames.append(clip)
    merged_frames = torch.cat(frames, dim=0)
    if not audio_clips:
        return merged_frames, None
    target_rate = next((audio["sample_rate"] for audio in audio_clips if audio is not None), None)
    if target_rate is None:
        return merged_frames, None
    merged_audio = []
    for clip, audio in zip(clips, audio_clips):
        if audio is None:
            waveform = torch.zeros((1, 2, round(clip.shape[0] * target_rate / fps)))
        else:
            waveform, sample_rate = audio.get("waveform"), audio.get("sample_rate")
            if not torch.is_tensor(waveform) or waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in {1, 2} or not isinstance(sample_rate, int) or sample_rate <= 0:
                raise ValueError("Every MiniMax H3 Clip Continuation audio clip must be mono or stereo with a positive sample rate.")
            if sample_rate != target_rate:
                waveform = torchaudio.functional.resample(waveform, sample_rate, target_rate)
            if waveform.shape[1] == 1:
                waveform = waveform.repeat(1, 2, 1)
            wanted = round(clip.shape[0] * target_rate / fps)
            waveform = waveform[..., :wanted]
            if waveform.shape[-1] < wanted:
                waveform = F.pad(waveform, (0, wanted - waveform.shape[-1]))
        merged_audio.append(waveform)
    return merged_frames, {"waveform": torch.cat(merged_audio, dim=-1), "sample_rate": target_rate}


def accumulate_minimax_h3_clip_continuations(image_batches: Sequence[torch.Tensor], audio_batches: Sequence[dict | None]) -> tuple[torch.Tensor, dict | None]:
    """Join compatible accumulated clip batches without changing their audio."""
    if not image_batches or len(image_batches) != len(audio_batches):
        raise ValueError("MiniMax H3 Clip Continuation accumulation needs matching image and audio batches.")
    first = image_batches[0]
    if not torch.is_tensor(first) or first.ndim != 4 or first.shape[0] < 1:
        raise ValueError("MiniMax H3 Clip Continuation images must be non-empty BHWC frames.")
    image_shape = tuple(first.shape[1:])
    for images in image_batches:
        if not torch.is_tensor(images) or images.ndim != 4 or images.shape[0] < 1 or tuple(images.shape[1:]) != image_shape:
            raise ValueError("MiniMax H3 Clip Continuation accumulated images must have matching geometry.")
    if all(audio is None for audio in audio_batches):
        return torch.cat(tuple(image_batches), dim=0), None
    if any(audio is None for audio in audio_batches):
        raise ValueError("MiniMax H3 Clip Continuation accumulated clips must either all include audio or all omit it.")
    sample_rate = None
    waveforms = []
    for audio in audio_batches:
        waveform = audio.get("waveform") if isinstance(audio, Mapping) else None
        rate = audio.get("sample_rate") if isinstance(audio, Mapping) else None
        if not torch.is_tensor(waveform) or waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in {1, 2} or not isinstance(rate, int) or rate <= 0:
            raise ValueError("MiniMax H3 Clip Continuation accumulated audio must be one mono or stereo waveform with a positive sample rate.")
        if sample_rate is None:
            sample_rate = rate
        elif rate != sample_rate or waveform.shape[1] != waveforms[0].shape[1]:
            raise ValueError("MiniMax H3 Clip Continuation accumulated audio must have matching sample rates and channels.")
        waveforms.append(waveform)
    return torch.cat(tuple(image_batches), dim=0), {"waveform": torch.cat(waveforms, dim=-1), "sample_rate": sample_rate}


def concatenate_audio_list(audio_list: Sequence[dict | None]) -> dict | None:
    """Concatenate a sequence of audio dicts along time (dim=-1) with resampling and channel matching."""
    if not audio_list:
        return None
    valid_audios = []
    for item in audio_list:
        if item is None:
            continue
        if isinstance(item, list):
            for sub in item:
                if sub is not None and isinstance(sub, Mapping) and "waveform" in sub:
                    valid_audios.append(sub)
        elif isinstance(item, Mapping) and "waveform" in item:
            valid_audios.append(item)

    if not valid_audios:
        return None
    if len(valid_audios) == 1:
        return valid_audios[0]

    target_sr = None
    for a in valid_audios:
        sr = a.get("sample_rate")
        if isinstance(sr, int) and sr > 0:
            target_sr = sr
            break
    if target_sr is None:
        target_sr = 44100

    max_channels = 1
    for a in valid_audios:
        w = a.get("waveform")
        if torch.is_tensor(w):
            if w.ndim == 3 and w.shape[1] > max_channels:
                max_channels = min(w.shape[1], 2)
            elif w.ndim == 2 and w.shape[0] > max_channels:
                max_channels = min(w.shape[0], 2)

    waveforms = []
    for a in valid_audios:
        w = a.get("waveform")
        sr = a.get("sample_rate", target_sr)
        if not torch.is_tensor(w) or w.numel() == 0:
            continue
        if w.ndim == 1:
            w = w.unsqueeze(0).unsqueeze(0)
        elif w.ndim == 2:
            w = w.unsqueeze(0)
        elif w.ndim > 3:
            w = w.view(1, w.shape[-2], w.shape[-1])

        if w.shape[1] == 1 and max_channels == 2:
            w = w.repeat(1, 2, 1)
        elif w.shape[1] > 2:
            w = w[:, :2, :]

        if sr != target_sr and sr > 0:
            w = torchaudio.functional.resample(w, sr, target_sr)

        waveforms.append(w.to(dtype=torch.float32))

    if not waveforms:
        return None

    concatenated = torch.cat(waveforms, dim=-1)
    return {"waveform": concatenated, "sample_rate": target_sr}


def audio_list_to_batch(audio_list: Sequence[dict | None]) -> dict | None:
    """Pad and stack audio waveforms along batch dim (dim=0) into [B, C, max_N]."""
    if not audio_list:
        return None
    valid_audios = []
    for item in audio_list:
        if item is None:
            continue
        if isinstance(item, list):
            for sub in item:
                if sub is not None and isinstance(sub, Mapping) and "waveform" in sub:
                    valid_audios.append(sub)
        elif isinstance(item, Mapping) and "waveform" in item:
            valid_audios.append(item)

    if not valid_audios:
        return None

    target_sr = None
    for a in valid_audios:
        sr = a.get("sample_rate")
        if isinstance(sr, int) and sr > 0:
            target_sr = sr
            break
    if target_sr is None:
        target_sr = 44100

    max_channels = 1
    max_length = 0
    prepared = []
    for a in valid_audios:
        w = a.get("waveform")
        sr = a.get("sample_rate", target_sr)
        if not torch.is_tensor(w) or w.numel() == 0:
            continue
        if w.ndim == 1:
            w = w.unsqueeze(0).unsqueeze(0)
        elif w.ndim == 2:
            w = w.unsqueeze(0)
        elif w.ndim > 3:
            w = w.reshape(-1, w.shape[-2], w.shape[-1])

        in_lengths = a.get("uc_audio_lengths")
        use_in_lengths = (isinstance(in_lengths, (list, tuple)) and len(in_lengths) == w.shape[0] and w.shape[0] > 0 and all(isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= w.shape[-1] for n in in_lengths) and max(in_lengths) == w.shape[-1])
        for row_idx in range(w.shape[0]):
            row = w[row_idx:row_idx + 1, :, :(in_lengths[row_idx] if use_in_lengths else w.shape[-1])]
            if sr != target_sr and sr > 0:
                row = torchaudio.functional.resample(row, sr, target_sr)
            if row.shape[1] > max_channels:
                max_channels = min(row.shape[1], 2)
            if row.shape[-1] > max_length:
                max_length = row.shape[-1]
            prepared.append(row.to(dtype=torch.float32))

    if not prepared:
        return None

    uc_audio_lengths = [int(w.shape[-1]) for w in prepared]
    padded_list = []
    for w in prepared:
        if w.shape[1] == 1 and max_channels == 2:
            w = w.repeat(1, 2, 1)
        elif w.shape[1] > 2:
            w = w[:, :2, :]

        if w.shape[-1] < max_length:
            pad_amount = max_length - w.shape[-1]
            w = torch.nn.functional.pad(w, (0, pad_amount))
        padded_list.append(w)

    batched = torch.cat(padded_list, dim=0)
    result = {"waveform": batched, "sample_rate": target_sr}
    if len(uc_audio_lengths) > 1 and min(uc_audio_lengths) != max(uc_audio_lengths):
        result["uc_audio_lengths"] = uc_audio_lengths
    return result


def audio_batch_to_list(audio: Mapping | None) -> list[dict]:
    """Split a batched [B, C, N] audio dict into a list of individual [1, C, N] audio dicts."""
    if audio is None or not isinstance(audio, Mapping) or "waveform" not in audio:
        return []
    waveform = audio["waveform"]
    sample_rate = audio.get("sample_rate", 44100)
    if not torch.is_tensor(waveform) or waveform.numel() == 0:
        return []
    if waveform.ndim == 1:
        return [{"waveform": waveform.unsqueeze(0).unsqueeze(0), "sample_rate": sample_rate}]
    if waveform.ndim == 2:
        return [{"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}]
    batch_size = waveform.shape[0]
    return [{"waveform": waveform[i:i + 1].clone(), "sample_rate": sample_rate} for i in range(batch_size)]


def snapshot_minimax_h3_clip_continuation_media(media: dict | None) -> dict | None:
    """Detach queued continuation context from caller-owned tensors."""
    if media is None:
        return None
    frames = validate_minimax_h3_clip_continuation_media(media)
    snapshot = dict(media)
    snapshot["frames"] = frames.detach().cpu().clone() if frames is not None else None
    if media.get("audio") is not None:
        _continuation_audio_waveform(media["audio"])
        snapshot["audio"] = dict(media["audio"])
        snapshot["audio"]["waveform"] = media["audio"]["waveform"].detach().cpu().clone()
    else:
        snapshot["audio"] = None
    if media.get("latent") is not None and isinstance(media["latent"], dict):
        parts = h3_streams_from_latent(media["latent"])
        snapshot["latent"] = {"samples": NestedTensor(tuple(p.detach().cpu().clone() for p in parts))}
    return snapshot


def rank_minimax_h3_continuation_media_candidates(frames: torch.Tensor, current: torch.Tensor, maximum_frames: int, near_identical_tolerance: float) -> list[tuple[int, float]]:
    """Correlate saved target context; convert temporal offsets into leading cuts."""
    limit = min(int(maximum_frames), current.shape[0] - 1)
    if limit < 1:
        return []
    compare_type = MINIMAX_H3_CONTINUATION_CANDIDATE_COMPARE_TYPE
    reference = compute_video_signatures(frames, compare_type)
    query = compute_video_signatures(current[:limit], compare_type)
    tail_count = frames.shape[0]
    shortest = min(tail_count, limit)
    required = min(shortest, max(2, math.ceil(shortest * 0.5)))
    candidates = []
    for offset in range(tail_count - limit, tail_count - required + 1):
        result = cross_correlate_video_signatures(reference, query, compare_type=compare_type, min_overlap_fraction=0.5, min_overlap_frames=2, min_offset_frames=offset, max_offset_frames=offset)
        if result.overlap_frames:
            candidates.append((tail_count - result.offset_frames, result.distance))
    if not candidates:
        return []
    best_distance = min(distance for _, distance in candidates)
    ceiling = best_distance + float(near_identical_tolerance) / 100.0
    return [(overlap, distance) for overlap, distance in candidates if distance <= ceiling]


def align_minimax_h3_clip_continuation_join(previous: torch.Tensor, current: torch.Tensor, threshold: float, maximum_frames: int, near_identical_tolerance: float = 1.0, *, continuation_frames=None, previous_audio=None, current_audio=None, fps: int = 24, minimum_overlap_frames: int = 0) -> tuple[int, int] | None:
    """Score local temporal sequences, then choose an aligned two-sided seam."""
    logger = logging.getLogger(__name__)
    if tuple(previous.shape[1:]) != tuple(current.shape[1:]):
        raise ValueError("MiniMax H3 Clip Continuation overlap matching requires image batches with matching geometry.")
    reference_count = min(int(maximum_frames), previous.shape[0])
    query_count = min(int(maximum_frames), current.shape[0])
    minimum_overlap = int(minimum_overlap_frames)
    if continuation_frames is not None:
        context_candidates = rank_minimax_h3_continuation_media_candidates(continuation_frames, current, maximum_frames, near_identical_tolerance)
        if context_candidates:
            minimum_overlap = min(overlap for overlap, _distance in context_candidates)
    if min(reference_count, query_count) < 2:
        logger.warning("H3 join unchanged: search windows contain fewer than two frames.")
        return None
    reference = previous[-reference_count:]
    query = current[:query_count]
    origin = previous.shape[0] - reference_count
    compare_type = MINIMAX_H3_CONTINUATION_CANDIDATE_COMPARE_TYPE
    reference_signatures = compute_video_signatures(reference, compare_type)
    query_signatures = compute_video_signatures(query, compare_type)
    reference_features = _continuation_visual_features(reference)
    query_features = _continuation_visual_features(query)
    minimum = float(threshold) / 100.0
    tolerance = float(near_identical_tolerance) / 100.0
    context_offset = None
    if continuation_frames is not None:
        context_signatures = compute_video_signatures(continuation_frames, compare_type)
        anchors = [cross_correlate_video_signatures(context_signatures, signatures, compare_type) for signatures in (reference_signatures, query_signatures)]
        if all(anchor.distance <= 1.0 - minimum and (anchor.second_best_distance is None or anchor.second_best_distance > anchor.distance + tolerance) for anchor in anchors):
            context_offset = anchors[1].offset_frames - anchors[0].offset_frames
        else:
            logger.warning("H3 join: saved-tail alignment is weak or ambiguous; using actual-clip evidence.")
    audio_first = _continuation_audio_waveform(previous_audio) if previous_audio is not None else None
    audio_second = _continuation_audio_waveform(current_audio) if current_audio is not None else None
    if audio_first is not None and audio_second is not None and (audio_first[1] != audio_second[1] or audio_first[0].shape[0] != audio_second[0].shape[0]):
        raise ValueError("MiniMax H3 Clip Continuation overlap audio must have matching sample rates and channels.")
    candidates = []
    for offset in range(-query_count + 2, reference_count - 1):
        first_start, second_start = max(offset, 0), max(-offset, 0)
        count = min(reference_count - first_start, query_count - second_start)
        if count < minimum_overlap:
            continue
        first = reference_features[first_start:first_start + count]
        second = query_features[second_start:second_start + count]
        hashes_first = reference_signatures[first_start:first_start + count]
        hashes_second = query_signatures[second_start:second_start + count]
        hash_similarity = 1.0 - (hashes_first != hashes_second).float().mean(dim=1)
        frame_similarity = F.cosine_similarity(first, second, dim=1).clamp(0, 1)
        motion = 1.0 - ((first[1:] - first[:-1]) - (second[1:] - second[:-1])).abs().mean(dim=1).clamp(0, 1)
        hash_sum = [0.0, *hash_similarity.double().cumsum(0).tolist()]
        frame_sum = [0.0, *frame_similarity.double().cumsum(0).tolist()]
        motion_sum = [0.0, *motion.double().cumsum(0).tolist()]
        for start in range(count - 1):
            for stop in range(start + 2, count + 1):
                length = stop - start
                frame_score = (frame_sum[stop] - frame_sum[start]) / length
                motion_score = (motion_sum[stop - 1] - motion_sum[start]) / (length - 1)
                hash_score = (hash_sum[stop] - hash_sum[start]) / length
                score = min(hash_score, 0.7 * frame_score + 0.3 * motion_score)
                if score < minimum:
                    continue
                candidates.append((score, length, first_start + start, second_start + start, offset))
    if not candidates:
        logger.warning("H3 join unchanged: no sequence meets %.1f%% within %d/%d frames.", threshold, reference_count, query_count)
        return None
    floor = max(item[0] for item in candidates) - tolerance
    by_offset = {}
    for candidate in candidates:
        if candidate[0] >= floor:
            offset = candidate[4]
            existing = by_offset.get(offset)
            if existing is None or (candidate[1], candidate[0], candidate[2]) > (existing[1], existing[0], existing[2]):
                by_offset[offset] = candidate
    if not by_offset:
        logger.warning("H3 join unchanged: no alignment satisfies the supplied tolerance %s.", near_identical_tolerance)
        return None
    ranked = []
    for score, length, first_start, second_start, offset in by_offset.values():
        similarity = None
        if audio_first is not None and audio_second is not None:
            rate = audio_first[1]
            samples = round(length * rate / fps)
            left_start = round((origin + first_start) * rate / fps)
            right_start = round(second_start * rate / fps)
            left = audio_first[0][:, left_start:left_start + samples]
            right = audio_second[0][:, right_start:right_start + samples]
            if left.shape[-1] == samples and right.shape[-1] == samples:
                similarity = audio_overlap_similarity(left, right, length, fps, rate)
        if similarity is not None:
            score = 0.6 * score + 0.4 * similarity
        ranked.append((score, length, first_start, second_start, offset, similarity))
    floor = max(item[0] for item in ranked) - tolerance
    finalists = [item for item in ranked if item[0] >= floor]
    supported = [item for item in finalists if item[4] == context_offset]
    if len(supported) == 1:
        chosen = supported[0]
    elif len(finalists) == 1:
        chosen = finalists[0]
    else:
        logger.warning("H3 join unchanged: %d competing temporal alignments within %.1f%%.", len(finalists), near_identical_tolerance)
        return None
    _, length, first_start, second_start, _, similarity = chosen
    seams = []
    for step in range(1, length):
        previous_keep = origin + first_start + step
        current_skip = second_start + step
        first_before = reference_features[first_start + step - 1]
        first_after = reference_features[first_start + step]
        second_before = query_features[second_start + step - 1]
        second_after = query_features[second_start + step]
        bridge = second_after - first_before
        visual_error = ((bridge - (first_after - first_before)).square().mean() + (bridge - (second_after - second_before)).square().mean()).item()
        audio_error = 0.0
        if similarity is not None:
            left_cut = round(previous_keep * audio_first[1] / fps)
            right_cut = round(current_skip * audio_second[1] / fps)
            left_wave, right_wave = audio_first[0], audio_second[0]
            if 0 < left_cut < left_wave.shape[-1] and 0 < right_cut < right_wave.shape[-1]:
                bridge_audio = right_wave[:, right_cut] - left_wave[:, left_cut - 1]
                audio_error = ((bridge_audio - (left_wave[:, left_cut] - left_wave[:, left_cut - 1])).square().mean() + (bridge_audio - (right_wave[:, right_cut] - right_wave[:, right_cut - 1])).square().mean()).item()
        seams.append((visual_error, audio_error, -min(step, length - step), step, previous_keep, current_skip))
    chosen_seam = min(seams)
    previous_keep, current_skip = chosen_seam[-2:]
    logger.warning("H3 join: remove %d previous ending frames and %d current beginning frames; matched %d; audio %s.", previous.shape[0] - previous_keep, current_skip, length, "scored" if similarity is not None else "neutral")
    return previous_keep, current_skip


def find_minimax_h3_clip_continuation_join(previous: torch.Tensor, current: torch.Tensor, threshold: float, maximum_frames: int, near_identical_tolerance: float = 1.0, *, continuation_frames=None, previous_audio=None, current_audio=None, fps: int = 24) -> tuple[int, int] | None:
    """Forward legacy join to the active seam alignment implementation."""
    return align_minimax_h3_clip_continuation_join(previous, current, threshold, maximum_frames, near_identical_tolerance, continuation_frames=continuation_frames, previous_audio=previous_audio, current_audio=current_audio, fps=fps)


def _trailing_continuation_window(image_batches: Sequence[torch.Tensor], audio_batches: Sequence[dict | None], needed_frames: int) -> tuple[torch.Tensor, dict | None]:
    """Extract only trailing frames and audio needed for overlap matching without full concatenation."""
    if not image_batches:
        raise ValueError("Cannot window empty continuation batches.")
    selected_images = []
    selected_audio = []
    frames_accum = 0
    effective_needed = max(1, needed_frames)
    for img, aud in zip(reversed(image_batches), reversed(audio_batches)):
        selected_images.append(img)
        selected_audio.append(aud)
        frames_accum += img.shape[0]
        if frames_accum >= effective_needed:
            break
    selected_images.reverse()
    selected_audio.reverse()
    images, audio = accumulate_minimax_h3_clip_continuations(selected_images, selected_audio)
    if images.shape[0] > effective_needed:
        excess = images.shape[0] - effective_needed
        images, audio = trim_minimax_h3_clip_continuation(images, audio, excess, 0)
    return images, audio


def trim_minimax_h3_clip_continuation_batch(image_batches: Sequence[torch.Tensor], audio_batches: Sequence[dict | None], threshold: float, maximum_frames: int, near_identical_tolerance: float = 1.0, *, continuation_batches: Sequence[dict | None] | None = None, continuation_prune_range: float = 0.0) -> tuple[list[torch.Tensor], list[dict | None]]:
    """Trim detected continuation overlap once, after a complete batch is collected."""
    if not image_batches or len(image_batches) != len(audio_batches):
        raise ValueError("MiniMax H3 Clip Continuation batch trimming needs matching image and audio batches.")
    if continuation_batches is not None and len(continuation_batches) != len(image_batches):
        raise ValueError("MiniMax H3 Clip Continuation needs one continuation entry per image batch.")
    trimmed_images = [image_batches[0]]
    trimmed_audio = [audio_batches[0]]
    for index, (images, audio) in enumerate(zip(image_batches[1:], audio_batches[1:]), start=1):
        media = None if continuation_batches is None else continuation_batches[index]
        frames = None
        if media is not None:
            frames = validate_minimax_h3_clip_continuation_media(media)
        prune_range = float(continuation_prune_range)
        if not 0.0 <= prune_range <= 100.0:
            raise ValueError("MiniMax H3 continuation prune range must be from 0 to 100 percent.")
        needed_window = int(maximum_frames)
        if frames is not None and prune_range > 0:
            needed_window += round(frames.shape[0] * (prune_range / 2) / 100.0) + 2
        previous, previous_audio = _trailing_continuation_window(trimmed_images, trimmed_audio, needed_window)
        initial_prune = 0
        search_previous, search_images = previous, images
        search_frames = frames
        search_previous_audio, search_audio = previous_audio, audio
        if frames is not None and prune_range > 0:
            initial_prune = min(previous.shape[0] - 1, images.shape[0] - 1, round(frames.shape[0] * (prune_range / 2) / 100.0))
            if initial_prune:
                search_previous, search_previous_audio = trim_minimax_h3_clip_continuation(previous, previous_audio, 0, initial_prune)
                search_images, search_audio = trim_minimax_h3_clip_continuation(images, audio, initial_prune, 0)
                search_frames = frames[:-initial_prune]
        join = align_minimax_h3_clip_continuation_join(
            search_previous,
            search_images,
            threshold,
            maximum_frames,
            previous_audio=search_previous_audio,
            current_audio=search_audio,
            near_identical_tolerance=near_identical_tolerance,
            continuation_frames=search_frames,
            minimum_overlap_frames=(max(2, round(frames.shape[0] * max(0.0, 100.0 - prune_range) / 100.0)) if frames is not None and prune_range > 0 else 0),
        )
        if join is not None:
            previous_keep, current_skip = join
            remove = previous.shape[0] - previous_keep
            while remove >= trimmed_images[-1].shape[0]:
                remove -= trimmed_images.pop().shape[0]
                trimmed_audio.pop()
            if remove:
                trimmed_images[-1], trimmed_audio[-1] = trim_minimax_h3_clip_continuation(trimmed_images[-1], trimmed_audio[-1], 0, remove)
            images, audio = trim_minimax_h3_clip_continuation(images, audio, initial_prune + current_skip)
        trimmed_images.append(images)
        trimmed_audio.append(audio)
    return trimmed_images, trimmed_audio


def find_minimax_h3_clip_continuation_overlap(previous: torch.Tensor, current: torch.Tensor, threshold: int, maximum_frames: int = 56, previous_audio: dict | None = None, current_audio: dict | None = None, fps: int = 24, near_identical_tolerance: float = 1.0, *, candidate_overlaps: Sequence[tuple[int, float]] | None = None) -> int:
    """Return the strongest temporally consistent audiovisual overlap.

    Visual matching uses frame-level RGB and motion signatures instead of a
    single grayscale SSIM score. When both clips contain audio, normalized
    waveform correlation is a second independent gate; silent or too-short
    audio windows reject the candidate rather than producing a false perfect match.
    """
    if not torch.is_tensor(previous) or not torch.is_tensor(current) or previous.ndim != 4 or current.ndim != 4 or tuple(previous.shape[1:]) != tuple(current.shape[1:]):
        raise ValueError("MiniMax H3 Clip Continuation overlap matching requires image batches with matching geometry.")
    if isinstance(fps, bool) or not isinstance(fps, numbers.Real) or fps <= 0:
        raise ValueError("MiniMax H3 Clip Continuation overlap fps must be positive.")
    if not isinstance(near_identical_tolerance, numbers.Real) or near_identical_tolerance < 0:
        return 0
    limit = min(int(maximum_frames), previous.shape[0], current.shape[0] - 1)
    if candidate_overlaps is None:
        candidate_overlaps = rank_video_overlap_candidates(previous, current, limit, compare_type=MINIMAX_H3_CONTINUATION_CANDIDATE_COMPARE_TYPE)
    else:
        candidate_overlaps = [(overlap, distance) for overlap, distance in candidate_overlaps if 1 <= overlap <= limit]
    if not candidate_overlaps:
        return 0
    visual_previous = _continuation_visual_features(previous)
    visual_current = _continuation_visual_features(current)
    audio_enabled = previous_audio is not None or current_audio is not None
    if audio_enabled and (previous_audio is None or current_audio is None):
        audio_enabled = False
    audio_previous = _continuation_audio_waveform(previous_audio) if audio_enabled else None
    audio_current = _continuation_audio_waveform(current_audio) if audio_enabled else None
    if audio_enabled and (audio_previous[1] != audio_current[1] or audio_previous[0].shape[0] != audio_current[0].shape[0]):
        raise ValueError("MiniMax H3 Clip Continuation overlap audio must have matching sample rates and channels.")
    valid_candidates = []
    for overlap, _candidate_distance in candidate_overlaps:
        visual_first = visual_previous[-overlap:]
        visual_second = visual_current[:overlap]
        frame_similarity = F.cosine_similarity(visual_first, visual_second, dim=1).clamp(-1, 1)
        sequence_similarity = frame_similarity.clamp_min(0).quantile(0.15).item()
        if sequence_similarity * 100 < float(threshold):
            continue
        if overlap > 1:
            first_motion = visual_first[1:] - visual_first[:-1]
            second_motion = visual_second[1:] - visual_second[:-1]
            motion_similarity = 1.0 - (first_motion - second_motion).abs().mean(dim=1).clamp(0, 1)
            # Multi-frame overlap is a temporal contract: static scenery must
            # not dominate the score, so compare motion signatures directly.
            sequence_similarity = motion_similarity.clamp_min(0).quantile(0.15).item()
        if sequence_similarity * 100 < float(threshold):
            continue
        if audio_enabled:
            audio_similarity = audio_overlap_similarity(audio_previous[0], audio_current[0], overlap, fps, audio_previous[1])
            if audio_similarity is None:
                continue
            sequence_similarity = 0.6 * sequence_similarity + 0.4 * audio_similarity
            minimum_modality_score = float(threshold) / 100.0 * 0.8
            if audio_similarity < minimum_modality_score:
                continue
        valid_candidates.append((overlap, sequence_similarity))
    if not valid_candidates:
        return 0
    return max(valid_candidates, key=lambda item: (item[1], item[0]), default=(0, 0.0))[0]


def _continuation_visual_features(frames: torch.Tensor) -> torch.Tensor:
    """Build compact per-frame RGB/edge signatures for exact overlap matching."""
    samples = frames[..., :3].to(torch.float32).movedim(-1, 1)
    samples = F.interpolate(samples, size=(24, 24), mode="area")
    gray = 0.2126 * samples[:, :1] + 0.7152 * samples[:, 1:2] + 0.0722 * samples[:, 2:3]
    dx = gray[..., :, 1:] - gray[..., :, :-1]
    dy = gray[..., 1:, :] - gray[..., :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    feature = torch.cat((samples, gray, dx, dy, torch.ones_like(gray)), dim=1).flatten(1)
    return F.normalize(feature, dim=1, eps=1e-6)


def _continuation_audio_waveform(audio: dict) -> tuple[torch.Tensor, int]:
    waveform = audio.get("waveform") if isinstance(audio, Mapping) else None
    sample_rate = audio.get("sample_rate") if isinstance(audio, Mapping) else None
    if not torch.is_tensor(waveform) or waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in {1, 2} or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("MiniMax H3 Clip Continuation overlap audio must be mono or stereo with a positive sample rate.")
    return waveform[0].to(torch.float32), sample_rate


def save_minimax_h3_clip_continuation_media(frames: torch.Tensor | None, tail_frames: int, filename_prefix: str, clip_index: int, audio: dict | None = None, padded_frames: int = 0, latent: dict | None = None) -> str:
    if isinstance(tail_frames, bool) or not isinstance(tail_frames, numbers.Integral) or tail_frames not in {5, 22, 39, 56, 73, 90}:
        raise ValueError("MiniMax H3 Clip Continuation tail frames must be 5, 22, 39, 56, 73, or 90.")
    pad = int(padded_frames) if padded_frames is not None else 0
    if pad < 0:
        raise ValueError("Padded frames must be non-negative.")
    if frames is None and latent is None:
        raise ValueError("MiniMax H3 Clip Continuation Save requires either 'latent' or 'images' to be connected.")

    video_latent = None
    audio_latent = None
    if latent is not None:
        parts = h3_streams_from_latent(latent)
        if len(parts) < 2:
            raise ValueError("MiniMax H3 Clip Continuation latent must contain both video and audio streams.")
        video_latent = h3_video_from_latent(latent).detach().cpu().contiguous()
        audio_stream = parts[1]
        if audio_stream.ndim == 3:
            audio_stream = audio_stream.unsqueeze(0)
        if audio_stream.ndim != 4:
            raise ValueError(f"Expected audio latent [B, C, 2, T], got shape {tuple(audio_stream.shape)}")
        audio_latent = audio_stream.detach().cpu().contiguous()

    tail = None
    if frames is not None:
        media = {"format_version": 1, "frame_rate": 24, "frames": frames}
        frames = validate_minimax_h3_clip_continuation_media(media)
        if pad == 0 and frames.shape[0] > tail_frames:
            last_frame = frames[-1]
            auto_pad = 0
            for i in range(2, min(frames.shape[0] - tail_frames + 1, 18)):
                if (frames[-i] == last_frame).all():
                    auto_pad = i - 1
                else:
                    break
            if auto_pad > 0:
                is_silent = True
                if audio is not None and isinstance(audio.get("waveform"), torch.Tensor):
                    rate = audio.get("sample_rate", 32000)
                    pad_s = round(auto_pad * rate / 24)
                    if pad_s > 0 and audio["waveform"][..., -pad_s:].abs().max() > 1e-4:
                        is_silent = False
                if is_silent:
                    pad = auto_pad
        if frames.shape[0] < tail_frames + pad:
            detail = f"needs {tail_frames} frames" if not pad else f"needs {tail_frames + pad} frames ({tail_frames} tail + {pad} padded)"
            raise ValueError(f"MiniMax H3 Clip Continuation {detail} but received {frames.shape[0]}.")
        stop_idx = frames.shape[0] - pad
        start_idx = stop_idx - tail_frames
        tail = frames[start_idx:stop_idx].detach().cpu().contiguous()

    path = _minimax_h3_clip_continuation_path(filename_prefix, clip_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio_tail = None
    audio_rate = None
    if audio is not None:
        waveform = audio.get("waveform") if isinstance(audio, Mapping) else None
        audio_rate = audio.get("sample_rate") if isinstance(audio, Mapping) else None
        if not torch.is_tensor(waveform) or waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in {1, 2} or not isinstance(audio_rate, int) or audio_rate <= 0:
            raise ValueError("MiniMax H3 Clip Continuation audio must be one mono or stereo waveform with a positive sample rate.")
        if audio_rate == 32000:
            sample_count = round((tail_frames / 24) * 40) * 800
            pad_samples = round((pad / 24) * 40) * 800
        else:
            sample_count = round(tail_frames * audio_rate / 24)
            pad_samples = round(pad * audio_rate / 24)
        active_wave = waveform[..., :-pad_samples] if pad_samples and waveform.shape[-1] > pad_samples else waveform
        if active_wave.shape[-1] >= sample_count:
            audio_tail = active_wave[..., -sample_count:].detach().cpu().contiguous()
        else:
            audio_tail = F.pad(active_wave, (sample_count - active_wave.shape[-1], 0)).detach().cpu().contiguous()
    meta_dict = {"format_version": MINIMAX_H3_CLIP_CONTINUATION_FORMAT, "frame_rate": 24, "shape": list(tail.shape) if tail is not None else None, "audio_shape": list(audio_tail.shape) if audio_tail is not None else None, "audio_sample_rate": audio_rate, "padded_frames": pad, "tail_frames": int(tail_frames)}
    if video_latent is not None and audio_latent is not None:
        meta_dict["video_latent_shape"] = list(video_latent.shape)
        meta_dict["audio_latent_shape"] = list(audio_latent.shape)
    metadata = {MINIMAX_H3_CLIP_CONTINUATION_METADATA_KEY: json.dumps(meta_dict, separators=(",", ":"), sort_keys=True)}
    batch_items = []
    if tail is not None:
        batch_items.append(("frames", tail))
    if audio_tail is not None:
        batch_items.append(("audio", audio_tail))
    if video_latent is not None and audio_latent is not None:
        batch_items.append(("video_latent", video_latent))
        batch_items.append(("audio_latent", audio_latent))
    with atomic_uel_writer(path, metadata) as writer:
        writer.write_batch(batch_items)
    return str(path.relative_to(_minimax_h3_clip_continuation_root())).replace("\\", "/")


def get_latest_minimax_h3_clip_continuation_index(filename_prefix: str) -> int:
    """Find the highest saved clip index for a filename prefix, or 0 if none exist."""
    root = _minimax_h3_clip_continuation_root()
    prefix = _minimax_h3_clip_continuation_relative_prefix(filename_prefix)
    parent = (root / prefix).parent
    if not parent.exists():
        return 0
    pattern = re.compile(rf"^{re.escape(prefix.name)}_(\d{{5}})\.safetensors$")
    indices = []
    try:
        for entry in parent.iterdir():
            if entry.is_file():
                m = pattern.match(entry.name)
                if m:
                    try:
                        indices.append(int(m.group(1)))
                    except ValueError:
                        pass
    except OSError:
        return 0
    return max(indices) if indices else 0


def get_minimax_h3_clip_continuation_fingerprint(filename_prefix: str, clip_index: int) -> str:
    path = _minimax_h3_clip_continuation_path(filename_prefix, clip_index)
    return _minimax_h3_clip_continuation_fingerprint_path(path)


def _minimax_h3_clip_continuation_fingerprint_path(path: Path) -> str:
    stat = path.stat()
    return f"{path}:{stat.st_mtime_ns}:{stat.st_size}"


def load_minimax_h3_clip_continuation_media(filename_prefix: str, clip_index: int) -> dict:
    path = _minimax_h3_clip_continuation_path(filename_prefix, clip_index)
    return _load_minimax_h3_clip_continuation_media_path(path)


def load_minimax_h3_clip_continuation_media_path(relative_path: str) -> dict:
    """Load media from the exact relative path produced by Clip Continuation Save."""
    return _load_minimax_h3_clip_continuation_media_path(_minimax_h3_clip_continuation_saved_path(relative_path))


def get_minimax_h3_clip_continuation_path_fingerprint(relative_path: str) -> str:
    return _minimax_h3_clip_continuation_fingerprint_path(_minimax_h3_clip_continuation_saved_path(relative_path))


def _load_minimax_h3_clip_continuation_media_path(path: Path) -> dict:
    with MemoryEfficientSafeOpen(str(path), low_memory=True) as handle:
        keys = set(handle.keys())
        raw_meta_dict = handle.metadata() or {}
        if raw_meta_dict.get("format") == "h3_motion_context_av_v1" and keys == {"video", "audio"}:
            streamed = {}
            with closing(handle.async_stream(["video", "audio"], batch_size=1, prefetch_batches=1, pin_memory=False)) as stream:
                for batch in stream:
                    for name, value in batch:
                        try:
                            streamed[name] = value.detach().clone().contiguous()
                        finally:
                            handle.mark_processed(name)
            video_latent = streamed["video"]
            audio_latent = streamed["audio"]
            return {"format_version": 1, "frame_rate": 24, "frames": None, "latent": {"samples": NestedTensor((video_latent, audio_latent))}}

        allowed_keys = {"frames", "audio", "video_latent", "audio_latent"}
        has_frames = "frames" in keys
        has_latent = "video_latent" in keys and "audio_latent" in keys
        if not keys.issubset(allowed_keys) or (not has_frames and not has_latent):
            raise ValueError("MiniMax H3 Clip Continuation file must contain frames and optional audio only.")
        if ("video_latent" in keys) != ("audio_latent" in keys):
            raise ValueError("MiniMax H3 Clip Continuation file must contain both video_latent and audio_latent.")
        if "audio" in keys and not has_frames:
            raise ValueError("MiniMax H3 Clip Continuation file must contain frames and optional audio only.")

        raw_metadata = raw_meta_dict.get(MINIMAX_H3_CLIP_CONTINUATION_METADATA_KEY)
        if raw_metadata is None:
            raise ValueError("MiniMax H3 Clip Continuation file has no metadata.")
        try:
            metadata = json.loads(raw_metadata)
        except json.JSONDecodeError as exc:
            raise ValueError("MiniMax H3 Clip Continuation metadata is invalid JSON.") from exc
        if not isinstance(metadata, dict) or metadata.get("format_version") != MINIMAX_H3_CLIP_CONTINUATION_FORMAT or metadata.get("frame_rate") != 24:
            raise ValueError("MiniMax H3 Clip Continuation file has invalid frame metadata.")

        if has_frames:
            shape = handle.get_shape("frames")
            if metadata.get("shape") != list(shape) or len(shape) != 4 or shape[0] < 5 or min(shape[1:3]) < 1 or shape[3] != 3 or not handle.get_dtype("frames").is_floating_point:
                raise ValueError("MiniMax H3 Clip Continuation file has invalid frame metadata.")
        if has_latent:
            v_shape = handle.get_shape("video_latent")
            a_shape = handle.get_shape("audio_latent")
            if metadata.get("video_latent_shape") != list(v_shape) or metadata.get("audio_latent_shape") != list(a_shape) or len(v_shape) != 5 or len(a_shape) != 4:
                raise ValueError("MiniMax H3 Clip Continuation file has invalid latent metadata.")

        frames, audio, video_latent, audio_latent = None, None, None, None
        names = sorted(handle.keys())
        with closing(handle.async_stream(names, batch_size=1, prefetch_batches=1, pin_memory=False)) as stream:
            for batch in stream:
                try:
                    if len(batch) != 1 or batch[0][0] not in allowed_keys:
                        raise ValueError("MiniMax H3 Clip Continuation stream returned an unexpected tensor.")
                    tensor_name, tensor_val = batch[0][0], batch[0][1].detach().clone()
                    if tensor_name == "frames":
                        frames = tensor_val
                    elif tensor_name == "audio":
                        audio = tensor_val
                    elif tensor_name == "video_latent":
                        video_latent = tensor_val
                    elif tensor_name == "audio_latent":
                        audio_latent = tensor_val
                finally:
                    for name, _value in batch:
                        handle.mark_processed(name)
        if has_frames and frames is None:
            raise ValueError("MiniMax H3 Clip Continuation file has no frames.")
    if frames is not None:
        validate_minimax_h3_clip_continuation_media({"format_version": 1, "frame_rate": 24, "frames": frames})
    result = {"format_version": 1, "frame_rate": 24, "frames": frames}
    if audio is not None:
        if metadata.get("audio_shape") != list(audio.shape) or metadata.get("audio_sample_rate") is None:
            raise ValueError("MiniMax H3 Clip Continuation file has invalid audio metadata.")
        result["audio"] = {"waveform": audio, "sample_rate": metadata["audio_sample_rate"]}
    if video_latent is not None and audio_latent is not None:
        result["latent"] = {"samples": NestedTensor((video_latent, audio_latent))}
    if "padded_frames" in metadata:
        result["padded_frames"] = metadata["padded_frames"]
    if "tail_frames" in metadata:
        result["tail_frames"] = int(metadata["tail_frames"])
    return result


# ---------------------------------------------------------------------------
# Native MiniMax H3 Latent Motion Context Continuation helpers
# ---------------------------------------------------------------------------

H3_CONTINUATION_FPS = 24
H3_AUDIO_LATENT_FPS = 40
H3_VIDEO_LATENT_CHANNELS = 24
H3_AUDIO_LATENT_CHANNELS = 32
H3_AUDIO_CHANNELS = 2
H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
H3_FRAME_RESCALE = 5.0 / 3.0
H3_VIDEO_RUN_GRID = (124, 107, 90, 73, 56, 39, 22, 5, 1)

_H3_LAYOUT_CHECKED = None


class _H3LayoutStub:

    def __init__(self, shape):
        self.shape = shape


def _h3_layout_origin(layout) -> float:
    a, b, kind = layout.segments[-1]
    if kind != "video" or b <= a:
        raise RuntimeError(f"Expected the target video rows to be the last layout segment, found {kind!r} spanning {b - a} rows.")
    return float(layout.position_ids[a, 0])


def _h3_layout_seg(layout, kind: str) -> list[tuple[int, int]]:
    return [(a, b) for a, b, k in layout.segments if k == kind]


def ensure_minimax_h3_layout_contract() -> None:
    """Verify once that ComfyUI's MiniMax H3 PackedLayout places video and fractional/negative audio keyframes accurately."""
    global _H3_LAYOUT_CHECKED
    if _H3_LAYOUT_CHECKED is True:
        return
    if isinstance(_H3_LAYOUT_CHECKED, str):
        raise RuntimeError(_H3_LAYOUT_CHECKED)

    try:
        import comfy.ldm.minimax.model as mm
    except ImportError:
        return

    if not hasattr(mm, "PackedLayout") or not hasattr(mm, "FRAME_RESCALE"):
        return

    try:
        text_len, latent_t, lh, lw, audio_t = 7, 7, 22, 38, 16
        fr = mm.FRAME_RESCALE

        def build(keyframes=None, refs=None):
            return mm.PackedLayout(text_len, latent_t, lh, lw, audio_t, keyframes=keyframes, refs=refs)

        video = _H3LayoutStub((1, 24, 1, lh, lw))
        lay = build(keyframes=[{"resolved_frame_index": p, "latent": video} for p in (0, 3)])
        o = _h3_layout_origin(lay)
        got = [float(lay.position_ids[a, 0]) - o for a, _ in _h3_layout_seg(lay, "cond")]
        want = [0.0, fr * 3]
        if len(got) != 2 or any(abs(g - w) > 1e-9 for g, w in zip(got, want)):
            raise RuntimeError(f"Keyframe anchors no longer sit at FRAME_RESCALE per pixel frame: got {got}, expected {want}")

        lay = build(keyframes=[{"resolved_frame_index": 3, "latent": video}], refs=[{"kind": "audio", "ref_audio_t": 8}])
        a, _ = _h3_layout_seg(lay, "cond")[0]
        gap = float(lay.position_ids[a, 0]) - _h3_layout_origin(lay)
        if abs(gap - fr * 3) > 1e-9:
            raise RuntimeError(f"A reference moved keyframe anchors relative to the target: got {gap:.6f}, expected {fr * 3:.6f}")

        rt, end_coord = 40, 8
        end_frame = end_coord / fr
        idx = end_frame - rt / fr
        lay = build(keyframes=[{"resolved_frame_index": idx, "audio_latent": _H3LayoutStub((1, 32, 2, rt))}])
        spans = _h3_layout_seg(lay, "cond_audio")
        if len(spans) != 1:
            raise RuntimeError(f"A keyframe carrying an audio latent produced {len(spans)} cond_audio segments, expected 1")
        a, b = spans[0]
        if b - a != 2 * rt:
            raise RuntimeError(f"Pinned audio window has {b - a} rows for {rt} latent steps, expected {2 * rt}")
        o = _h3_layout_origin(lay)
        t = lay.position_ids[a:b, 0]
        start = float(t.min()) - o
        end = start + float(rt)
        if abs(end - fr * end_frame) > 1e-9:
            raise RuntimeError(f"Pinned audio window ends {end:.6f} past target origin, expected {fr * end_frame:.6f}")
        if start >= 0.0:
            raise RuntimeError(f"Pinned audio window starts {start:.6f} past target origin; expected negative start before origin")
    except Exception as exc:
        _H3_LAYOUT_CHECKED = f"MiniMax H3 layout contract check failed: {exc}"
        raise RuntimeError(_H3_LAYOUT_CHECKED) from exc

    _H3_LAYOUT_CHECKED = True


def h3_pixel_frames_for_latent_steps(latent_t: int) -> int:
    """Pixel frames covered by latent_t latent steps."""
    return sum(H3_FRAME_PER_TOKEN[k % 5] for k in range(int(latent_t)))


def h3_step_offsets(latent_t: int) -> list[int]:
    """Pixel-frame index at which each latent step begins."""
    out, acc = [], 0
    for k in range(int(latent_t)):
        out.append(acc)
        acc += H3_FRAME_PER_TOKEN[k % 5]
    return out


def h3_steps_for_frames(n: int) -> int | None:
    """Latent steps covering exactly n pixel frames from cycle position 0, or None."""
    k, covered = 0, 0
    while covered < n:
        covered += H3_FRAME_PER_TOKEN[k % 5]
        k += 1
    return k if covered == n else None


def h3_streams_from_latent(latent: Any) -> list[torch.Tensor]:
    """Unpack an H3 AV latent into its contained video and audio streams."""
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError("Expected a MiniMax H3 AV latent dict with a 'samples' key.")
    samples = latent["samples"]
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif hasattr(samples, "tensors"):
        parts = list(samples.tensors)
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(f"Expected a MiniMax H3 AV latent (nested video/audio pair), got {type(samples)!r}")
    if not parts:
        raise ValueError("MiniMax H3 AV latent contains no streams.")
    return parts


def h3_video_from_latent(latent: Any) -> torch.Tensor:
    """Extract the 5D video stream [B, C, T, H, W] from an H3 AV latent."""
    video = h3_streams_from_latent(latent)[0]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if video.ndim != 5:
        raise ValueError(f"Expected video latent [B, C, T, H, W], got shape {tuple(video.shape)}")
    return video


def h3_video_tail_from_latent(latent: Any, n: int) -> tuple[list[torch.Tensor], list[int], int]:
    """Slice the last n pixel frames of video straight out of an H3 AV latent."""
    video = h3_video_from_latent(latent)
    total = int(video.shape[2])
    steps = h3_steps_for_frames(int(n))
    if steps is None:
        raise ValueError(f"A {n}-frame window is not a whole number of latent steps. Use 5, 22, 39, 56, 73, or 90.")
    if steps > total:
        raise ValueError(f"Asked for {steps} latent steps, but context_latent only has {total}.")
    start = total - steps
    if start % 5 != 0:
        raise RuntimeError(f"The {steps}-step tail of a {total}-step latent starts at cycle position {start % 5}, not 0.")
    covered = h3_pixel_frames_for_latent_steps(steps)
    if covered != n:
        raise RuntimeError(f"{steps} steps cover {covered} frames, expected {n}.")
    blocks = [video[:1, :, start + k:start + k + 1].clone() for k in range(steps)]
    return blocks, h3_step_offsets(steps), covered


def h3_audio_tail_from_latent(latent: Any, a_frames: int) -> tuple[torch.Tensor, int, float]:
    """Slice the last a_frames worth of audio steps straight out of an H3 AV latent."""
    parts = h3_streams_from_latent(latent)
    if len(parts) < 2:
        raise ValueError("context_latent has no audio stream. Wire the sampler output of an H3 AV graph.")
    video, audio = parts[0], parts[1]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    if audio.ndim != 4:
        raise ValueError(f"Expected audio latent [B, C, 2, T], got shape {tuple(audio.shape)}")
    total_t = int(audio.shape[-1])
    frames = h3_pixel_frames_for_latent_steps(int(video.shape[2]))
    overhang = total_t - H3_FRAME_RESCALE * frames
    if not (-0.5 < overhang < 0.5):
        overhang = 0.0
    rt = int(round(float(a_frames) / float(H3_CONTINUATION_FPS) * float(H3_AUDIO_LATENT_FPS)))
    if rt > total_t:
        rt = total_t
    if rt < 1:
        raise ValueError("Audio continuation window is empty.")
    tail = audio[:1, ..., total_t - rt:].clone()
    return tail, rt, float(overhang)


def h3_encode_tail_audio(audio_vae: Any, audio: Mapping, seconds: float, cache: Any = None) -> tuple[torch.Tensor, int]:
    """Encode the last `seconds` of a clip's audio with the H3 audio VAE."""
    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sr != vae_sr:
        waveform = torchaudio.functional.resample(waveform, sr, vae_sr)
    want = int(round(seconds * vae_sr))
    have = int(waveform.shape[-1])
    if have >= want:
        waveform = waveform[..., have - want:]
    prepared = waveform[:1].movedim(1, -1)
    z = cache.encode_vae(audio_vae, prepared) if cache is not None and hasattr(cache, "encode_vae") else audio_vae.encode(prepared)
    return z, int(z.shape[-1])


def apply_minimax_h3_clip_continuation(conditioning: Any, latent: Any, tail_frames: int | str = 22, audio_tail_frames: int = 24, *, continuation_latent: Any = None, continuation_media: dict | None = None, continuation_frames: torch.Tensor | None = None, continuation_audio: dict | None = None, vae: Any = None, audio_vae: Any = None, cache: Any = None) -> tuple[Any, int]:
    """Pin previous-clip video and audio tails onto H3 conditioning using exact Clip Continuation keyframes."""
    media_type = "video+audio"
    if continuation_media is not None and isinstance(continuation_media, Mapping):
        media_type = continuation_media.get("media_type", "video+audio")
        if continuation_latent is None and continuation_media.get("latent") is not None:
            continuation_latent = continuation_media["latent"]
        if continuation_frames is None and continuation_media.get("frames") is not None:
            continuation_frames = validate_minimax_h3_clip_continuation_media(continuation_media)
        if continuation_audio is None and continuation_media.get("audio") is not None:
            continuation_audio = continuation_media["audio"]
        if "tail_frames" in continuation_media and tail_frames is None:
            tail_frames = int(continuation_media["tail_frames"])

    audio_off = audio_tail_frames is not None and int(audio_tail_frames) < 0
    use_video = media_type in ("video+audio", "video only") and (continuation_latent is not None or continuation_frames is not None)
    use_audio = (not audio_off) and media_type in ("video+audio", "audio only") and (continuation_latent is not None or continuation_audio is not None)
    if not use_video and not use_audio:
        return conditioning, 0

    ensure_minimax_h3_layout_contract()
    tail_frames = int(tail_frames) if tail_frames is not None else 22

    video = h3_video_from_latent(latent)
    latent_t = int(video.shape[2])
    width = int(video.shape[4]) * 16
    height = int(video.shape[3]) * 16
    frame_count = h3_pixel_frames_for_latent_steps(latent_t)

    keyframes = []
    span = 0
    if use_video:
        if continuation_latent is not None:
            src_video = h3_video_from_latent(continuation_latent)
            src_w = int(src_video.shape[4]) * 16
            src_h = int(src_video.shape[3]) * 16
            if src_w != width or src_h != height:
                raise ValueError(f"continuation_latent is {src_w}x{src_h} but target clip is {width}x{height}. Latents cannot be resized across clips.")
            if int(src_video.shape[1]) != int(video.shape[1]):
                raise ValueError(f"continuation_latent has {int(src_video.shape[1])} channels, target clip has {int(video.shape[1])}.")
            available = h3_pixel_frames_for_latent_steps(int(src_video.shape[2]))
            video_src = "latent"
        else:
            if vae is None:
                raise ValueError("MiniMax H3 Clip Continuation requires a video VAE.")
            available = int(continuation_frames.shape[0])
            video_src = "pixels"

        n = min(int(tail_frames), available)
        if n < 1:
            raise ValueError("No frames available to pin for MiniMax H3 continuation.")
        run = next((g for g in H3_VIDEO_RUN_GRID if g <= n), 1)
        n = run
        if n >= frame_count:
            raise ValueError(f"MiniMax H3 Clip Continuation tail frames ({n}) cannot exceed or equal the target frame count ({frame_count}).")

        if video_src == "latent":
            blocks, offsets, covered = h3_video_tail_from_latent(continuation_latent, n)
            span = covered
        else:
            samples = continuation_frames[available - n:, ..., :3].movedim(-1, 1)
            tail = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
            enc = cache.encode_vae(vae, tail) if cache is not None and hasattr(cache, "encode_vae") else vae.encode(tail)
            if getattr(enc, "ndim", 0) != 5:
                raise ValueError(f"Video VAE encode returned shape {tuple(getattr(enc, 'shape', ()))}, expected [B, C, T, H, W].")
            steps = int(enc.shape[2])
            covered = h3_pixel_frames_for_latent_steps(steps)
            if covered != n:
                expected_steps = h3_steps_for_frames(n) or steps
                if steps < expected_steps and steps >= 1:
                    offsets = h3_step_offsets(steps)
                    blocks = [enc[:, :, k:k + 1] for k in range(steps)]
                    span = n
                else:
                    raise RuntimeError(f"{n} frames encoded to {steps} latent steps covering {covered} frames; VAE grid mismatch.")
            else:
                offsets = h3_step_offsets(steps)
                blocks = [enc[:, :, k:k + 1] for k in range(steps)]
                span = covered

        for p, blk in zip(offsets, blocks):
            keyframes.append({"resolved_frame_index": p, "latent": blk})

    audio_kf = None
    if use_audio:
        effective_span = float(span if span > 0 else min(int(tail_frames), frame_count - 1))
        audio_tail_val = int(audio_tail_frames) if audio_tail_frames is not None else 0
        a_frames = audio_tail_val if audio_tail_val > 0 else int(effective_span)
        if continuation_latent is not None and len(h3_streams_from_latent(continuation_latent)) >= 2:
            audio_latent, ref_audio_t, overhang = h3_audio_tail_from_latent(continuation_latent, a_frames)
        else:
            if audio_vae is None:
                raise ValueError("MiniMax H3 Clip Continuation audio requires an audio_vae input (or continuation_latent).")
            audio_latent, ref_audio_t = h3_encode_tail_audio(audio_vae, continuation_audio, a_frames / float(H3_CONTINUATION_FPS), cache=cache)
            overhang = 0.0
        if a_frames == int(effective_span):
            end_coord = round(H3_FRAME_RESCALE * effective_span)
        else:
            end_coord = round(H3_FRAME_RESCALE * effective_span + overhang)
        if a_frames >= int(effective_span):
            end_coord = min(end_coord, ref_audio_t)
        end_frame = end_coord / H3_FRAME_RESCALE
        audio_kf = {"resolved_frame_index": end_frame - ref_audio_t / H3_FRAME_RESCALE, "audio_latent": audio_latent}

    head_end = span
    tail_kfs = [audio_kf] if audio_kf is not None else []
    out = []
    for emb, extra in conditioning:
        d = extra.copy()
        prior = d.get("minimax_keyframes") or []
        kept = []
        for kf in prior:
            p = kf.get("resolved_frame_index", 0)
            if p >= frame_count:
                raise ValueError(f"Conditioning carries a keyframe anchored at frame {p}, but target clip is only {frame_count} frames.")
            if p < head_end:
                continue
            kept.append(dict(kf))
        combined_kfs = kept + keyframes + tail_kfs
        combined_kfs.sort(key=lambda item: float(item["resolved_frame_index"]))
        d["minimax_keyframes"] = combined_kfs
        d["minimax_frame_count"] = frame_count
        d["minimax_trim_frames"] = span
        out.append([emb, d])

    return out, span


def h3_video_latent_t(frame_count: int) -> int:
    """Return the MiniMax H3 video latent length for an aligned frame count."""
    if frame_count < 5:
        raise ValueError("frame_count must be at least 5")
    if frame_count % 17 != 5:
        raise ValueError("frame_count must satisfy the MiniMax H3 17k + 5 grid")
    if frame_count == 5:
        return 2
    return ((frame_count - 5) // 17) * 5 + 2


def h3_frame_count_from_video_latent_t(video_t: int) -> int:
    """Return the pixel-frame count represented by a MiniMax H3 video latent."""
    if video_t < 2:
        raise ValueError("video temporal length must be at least 2")
    if (video_t - 2) % 5 != 0:
        raise ValueError("video temporal length must satisfy the MiniMax H3 5k + 2 grid")
    groups = (video_t - 2) // 5
    return groups * 17 + 5


def h3_audio_t_at_frame_boundary(frame_index: int) -> int:
    """Return the cumulative 40 Hz audio-latent index at a 24 fps frame boundary."""
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    return round(frame_index * H3_AUDIO_LATENT_FPS / H3_CONTINUATION_FPS)


def _extract_h3_av_streams(latent: Any, *, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and extract the structural video/audio streams of an H3 latent."""
    if not isinstance(latent, dict):
        raise TypeError(f"{name} must be a dict containing a 'samples' entry")
    if "samples" not in latent:
        raise ValueError(f"{name} is missing the required 'samples' entry")

    samples = latent["samples"]
    if not isinstance(samples, NestedTensor):
        raise TypeError(f"{name}['samples'] must be a comfy.nested_tensor.NestedTensor")

    streams = samples.tensors
    if len(streams) != 2:
        raise ValueError(f"{name}['samples'] must contain exactly two streams: video then audio")
    video, audio = streams
    if not isinstance(video, torch.Tensor):
        raise TypeError(f"{name} video stream must be a torch.Tensor")
    if not isinstance(audio, torch.Tensor):
        raise TypeError(f"{name} audio stream must be a torch.Tensor")
    if video.ndim != 5:
        raise ValueError(f"{name} video must have shape [1, 24, T, H, W], got {tuple(video.shape)}")
    if audio.ndim != 4:
        raise ValueError(f"{name} audio must have shape [1, 32, 2, T_audio], got {tuple(audio.shape)}")
    if video.shape[0] != 1 or audio.shape[0] != 1:
        raise ValueError(f"{name} video and audio batch sizes must both be 1")
    if video.shape[1] != H3_VIDEO_LATENT_CHANNELS:
        raise ValueError(f"{name} video must have {H3_VIDEO_LATENT_CHANNELS} channels")
    if audio.shape[1] != H3_AUDIO_LATENT_CHANNELS:
        raise ValueError(f"{name} audio must have {H3_AUDIO_LATENT_CHANNELS} latent channels")
    if audio.shape[2] != H3_AUDIO_CHANNELS:
        raise ValueError(f"{name} audio must have {H3_AUDIO_CHANNELS} channels")
    if video.shape[3] <= 0 or video.shape[4] <= 0:
        raise ValueError(f"{name} video spatial dimensions must be positive")
    if audio.shape[-1] <= 0:
        raise ValueError(f"{name} audio temporal length must be positive")

    h3_frame_count_from_video_latent_t(video.shape[2])
    return video, audio


def validate_h3_av_latent(latent: Any, *, name: str) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Validate and extract a cumulative MiniMax H3 video/audio latent pair."""
    video, audio = _extract_h3_av_streams(latent, name=name)
    frame_count = h3_frame_count_from_video_latent_t(video.shape[2])
    expected_audio_t = h3_audio_t_at_frame_boundary(frame_count)
    if audio.shape[-1] != expected_audio_t:
        raise ValueError(f"{name} audio temporal length must be {expected_audio_t} for {frame_count} frames, got {audio.shape[-1]}")
    return video, audio, frame_count


def _valid_window_audio_lengths(frame_count: int) -> tuple[int, ...]:
    """Return possible audio lengths for a frame-aligned slice of the global timeline."""
    numerator = frame_count * H3_AUDIO_LATENT_FPS
    lower, remainder = divmod(numerator, H3_CONTINUATION_FPS)
    if remainder == 0:
        return (lower, )
    return (lower, lower + 1)


def validate_h3_av_window(latent: Any, *, name: str) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Validate an H3 AV window while allowing global-boundary audio rounding."""
    video, audio = _extract_h3_av_streams(latent, name=name)
    frame_count = h3_frame_count_from_video_latent_t(video.shape[2])
    valid_audio_lengths = _valid_window_audio_lengths(frame_count)
    if audio.shape[-1] not in valid_audio_lengths:
        expected = " or ".join(str(length) for length in valid_audio_lengths)
        raise ValueError(f"{name} audio temporal length must be {expected} for an aligned {frame_count}-frame window, got {audio.shape[-1]}")
    return video, audio, frame_count


@dataclass(frozen=True)
class _ContinuationLayout:
    window_frame_count: int
    overlap_video_t: int
    new_video_t: int
    overlap_audio_t: int
    new_audio_t: int
    transition_video_t: int
    transition_audio_t: int


def calculate_guided_continuation_layout(previous_frame_count: int, overlap_frames: int, extension_frames: int) -> _ContinuationLayout:
    """Resolve a fresh target whose leading span is hidden motion context."""
    if overlap_frames < 5 or overlap_frames % 17 != 5:
        raise ValueError("overlap_frames must be at least 5 and satisfy 17k + 5")
    if overlap_frames > previous_frame_count:
        raise ValueError("overlap_frames cannot exceed the previous latent's frame count")
    if extension_frames < 17 or extension_frames % 17 != 0:
        raise ValueError("extension_frames must be at least 17 and be a multiple of 17")

    overlap_video_t = h3_video_latent_t(overlap_frames)
    new_video_t = extension_frames // 17 * 5
    window_frame_count = overlap_frames + extension_frames
    if overlap_video_t + new_video_t != h3_video_latent_t(window_frame_count):
        raise ValueError("guided continuation window does not satisfy the MiniMax H3 video grid")

    overlap_start_frame = previous_frame_count - overlap_frames
    extended_frame_count = previous_frame_count + extension_frames
    previous_audio_end = h3_audio_t_at_frame_boundary(previous_frame_count)
    overlap_audio_start = h3_audio_t_at_frame_boundary(overlap_start_frame)
    extended_audio_end = h3_audio_t_at_frame_boundary(extended_frame_count)
    return _ContinuationLayout(window_frame_count=window_frame_count, overlap_video_t=overlap_video_t, new_video_t=new_video_t, overlap_audio_t=previous_audio_end - overlap_audio_start, new_audio_t=extended_audio_end - previous_audio_end, transition_video_t=0, transition_audio_t=0)


def assemble_guided_target(previous_video: torch.Tensor, previous_audio: torch.Tensor, layout: _ContinuationLayout) -> dict[str, NestedTensor]:
    """Allocate an entirely fresh AV target for motion-context continuation."""
    video = previous_video.new_zeros((1, H3_VIDEO_LATENT_CHANNELS, layout.overlap_video_t + layout.new_video_t, previous_video.shape[3], previous_video.shape[4]))
    audio = previous_audio.new_zeros((1, H3_AUDIO_LATENT_CHANNELS, H3_AUDIO_CHANNELS, layout.overlap_audio_t + layout.new_audio_t))
    return {"samples": NestedTensor((video, audio))}


def apply_latent_tail_guide_to_conditioning(positive: Any, previous_av_latent: Any, target_av_latent: Any, overlap_video_tokens: int, overlap_audio_tokens: int) -> Any:
    """Append one native synchronized AV guide built from the previous latent tail."""
    previous_video, previous_audio, previous_frame_count = validate_h3_av_latent(previous_av_latent, name="previous_av_latent")
    target_video, target_audio, target_frame_count = validate_h3_av_window(target_av_latent, name="target_av_latent")
    if previous_video.shape[3:] != target_video.shape[3:]:
        raise ValueError("target_av_latent video spatial dimensions must match previous latent")

    guide_frames = h3_frame_count_from_video_latent_t(overlap_video_tokens)
    if not isinstance(positive, list) or not positive:
        raise TypeError("positive must be a non-empty ComfyUI CONDITIONING list")

    first = positive[0]
    if not isinstance(first, (list, tuple)) or len(first) < 2:
        raise TypeError("positive entries must contain a tensor and metadata mapping")
    metadata = first[1]
    keyframes = [dict(k) for k in metadata.get("minimax_keyframes", [])]

    for kf in keyframes:
        pos = kf.get("resolved_frame_index")
        if pos is not None and 0 <= float(pos) < guide_frames:
            raise ValueError("positive already contains a MiniMax H3 guide inside the latent-tail overlap")

    keyframes.append({"resolved_frame_index": 0, "latent": previous_video[:, :, -overlap_video_tokens:].clone(), "audio_latent": previous_audio[..., -overlap_audio_tokens:].clone()})
    keyframes.sort(key=lambda kf: float(kf["resolved_frame_index"]))
    return node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})


def assemble_appended_continuation(previous_av_latent: Any, sampled_window: Any, overlap_video_tokens: int, overlap_audio_tokens: int, transition_video_tokens: int = 0, transition_audio_tokens: int = 0) -> tuple[dict, int]:
    """Trim hidden context, optionally replace a transition, and append new tokens."""
    previous_video, previous_audio, previous_frame_count = validate_h3_av_latent(previous_av_latent, name="previous_av_latent")
    sampled_video, sampled_audio = _extract_h3_av_streams(sampled_window, name="sampled_window")

    new_video = sampled_video[:, :, overlap_video_tokens:]
    new_audio = sampled_audio[..., overlap_audio_tokens:]
    if transition_video_tokens > 0:
        sampled_video_transition = sampled_video[:, :, overlap_video_tokens - transition_video_tokens:overlap_video_tokens]
        sampled_audio_transition = sampled_audio[..., overlap_audio_tokens - transition_audio_tokens:overlap_audio_tokens]
        previous_video_prefix = previous_video[:, :, :-transition_video_tokens]
        previous_audio_prefix = previous_audio[..., :-transition_audio_tokens]
    else:
        sampled_video_transition = sampled_video[:, :, :0]
        sampled_audio_transition = sampled_audio[..., :0]
        previous_video_prefix = previous_video
        previous_audio_prefix = previous_audio

    extended_video = torch.cat((previous_video_prefix, sampled_video_transition, new_video), dim=2)
    extended_audio = torch.cat((previous_audio_prefix, sampled_audio_transition, new_audio), dim=-1)
    total_length = h3_frame_count_from_video_latent_t(extended_video.shape[2])

    extended_latent = {"samples": NestedTensor((extended_video, extended_audio))}
    return extended_latent, total_length


def _register_minimax_h3_ref_folder() -> None:
    path = os.path.join(folder_paths.models_dir, MINIMAX_H3_REF_FOLDER)
    if MINIMAX_H3_REF_FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[MINIMAX_H3_REF_FOLDER] = ([path], {".safetensors"})
    else:
        folder_paths.add_model_folder_path(MINIMAX_H3_REF_FOLDER, path)


_register_minimax_h3_ref_folder()


def list_minimax_h3_refs() -> list[str]:
    return [name for name in folder_paths.get_filename_list(MINIMAX_H3_REF_FOLDER) if name.lower().endswith(".safetensors")]


def get_minimax_h3_ref_input_fingerprint(filename: str) -> str:
    path = _minimax_h3_ref_load_path(filename)
    stat = os.stat(path)
    return f"{path}:{stat.st_mtime_ns}:{stat.st_size}"


def _validate_visual_latent(latent: torch.Tensor, kind: str) -> torch.Tensor:
    if not torch.is_tensor(latent) or latent.ndim != 5 or latent.shape[0] != 1:
        raise ValueError(f"MiniMax H3 {kind} VAE must return a [1, 24, T, H, W] latent.")
    if not torch.is_floating_point(latent) or not torch.isfinite(latent).all():
        raise ValueError(f"MiniMax H3 {kind} VAE must return finite floating-point values.")
    if latent.shape[1] != 24 or latent.shape[2] < 1 or min(latent.shape[3:]) < 2 or latent.shape[3] % 2 or latent.shape[4] % 2:
        raise ValueError(f"MiniMax H3 {kind} VAE must return a non-empty [1, 24, T, H, W] latent.")
    if kind == "image" and latent.shape[2] != 1:
        raise ValueError("MiniMax H3 image VAE must return exactly one latent frame per image.")
    return latent.detach()


def _validate_audio_latent(latent: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(latent) or latent.ndim != 4 or tuple(latent.shape[:3]) != (1, 32, 2) or latent.shape[-1] < 1:
        raise ValueError("MiniMax H3 audio VAE must return a non-empty [1, 32, 2, T] latent.")
    if not torch.is_floating_point(latent) or not torch.isfinite(latent).all():
        raise ValueError("MiniMax H3 audio VAE must return finite floating-point values.")
    return latent.detach()


def _minimax_h3_ref_metadata(ref: dict) -> dict:
    metadata = ref.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("MiniMax H3 Ref metadata must be a dictionary.")
    return dict(metadata)


def _validate_minimax_h3_ref(ref: dict) -> dict:
    if not isinstance(ref, dict):
        raise ValueError("MiniMax H3 Ref must be a reference dictionary.")
    kind = ref.get("kind")
    if kind not in {"image", "video", "audio"}:
        raise ValueError("MiniMax H3 Ref kind must be image, video, or audio.")
    latent = ref.get("latent")
    if kind == "audio":
        latent = _validate_audio_latent(latent)
    else:
        latent = _validate_visual_latent(latent, kind)
    validated = {"kind": kind, "latent": latent, "metadata": _minimax_h3_ref_metadata(ref)}
    embedding = ref.get("vlm_embedding")
    tags = ref.get("vlm_tags")
    if embedding is not None or tags is not None:
        if kind == "audio":
            raise ValueError("MiniMax H3 audio Ref cannot contain VLM conditioning.")
        if not torch.is_tensor(embedding) or embedding.ndim != 3 or embedding.shape[0] != 1 or min(embedding.shape) < 1 or not torch.is_floating_point(embedding) or not torch.isfinite(embedding).all():
            raise ValueError("MiniMax H3 Ref VLM embedding must be a finite [1, tokens, features] tensor.")
        if not torch.is_tensor(tags) or tags.ndim != 1 or tags.dtype != torch.long or tags.shape[0] != embedding.shape[1]:
            raise ValueError("MiniMax H3 Ref VLM tags must match its embedding sequence.")
        presentation = validated["metadata"].get("vlm_presentation")
        if presentation in {"image_numbered", "video_numbered_2fps"}:
            number = validated["metadata"].get("vlm_reference_number")
            if (presentation == "image_numbered") != (kind == "image") or isinstance(number, bool) or not isinstance(number, numbers.Integral) or number < 17:
                raise ValueError("MiniMax H3 Ref Qwen number or media type is invalid.")
        validated["vlm_embedding"] = embedding.detach()
        validated["vlm_tags"] = tags.detach()
    return validated


def minimax_h3_ref_resolution_grid(resolution: int) -> int:
    if isinstance(resolution, bool) or not isinstance(resolution, numbers.Integral) or resolution < 32 or resolution % 32:
        raise ValueError("Reference resolution must be at least 32 pixels, in multiples of 32.")
    return resolution // 16


def _minimax_h3_ref_pool_shape(latent: torch.Tensor, grid_long_edge: int, latent_frames: int | None) -> tuple[int, int, int]:
    if grid_long_edge < 2 or grid_long_edge % 2:
        raise ValueError("MiniMax H3 Ref grid long edge must be an even integer of at least 2.")
    frames, height, width = latent.shape[2:]
    source_long_edge = max(height, width)
    scale = min(1.0, grid_long_edge / source_long_edge)
    target_height = max(2, min(height, int(round(height * scale / 2)) * 2))
    target_width = max(2, min(width, int(round(width * scale / 2)) * 2))
    target_frames = frames if latent_frames is None else min(frames, max(1, int(latent_frames)))
    return target_frames, target_height, target_width


def _pool_minimax_h3_visual_latent(latent: torch.Tensor, grid_long_edge: int, latent_frames: int | None) -> torch.Tensor:
    target_shape = _minimax_h3_ref_pool_shape(latent, grid_long_edge, latent_frames)
    if target_shape == tuple(latent.shape[2:]):
        return latent.clone()
    return F.adaptive_avg_pool3d(latent.to(torch.float32), target_shape).to(latent.dtype)


def _refine_minimax_h3_visual_latent(source: torch.Tensor, pooled: torch.Tensor, refine_steps: int) -> torch.Tensor:
    if refine_steps < 1:
        raise ValueError("MiniMax H3 Ref refinement steps must be at least 1.")
    with torch.inference_mode(False), torch.enable_grad():
        target = source.detach().to(torch.float32).clone()
        candidate = pooled.detach().to(torch.float32).clone().requires_grad_(True)
        optimizer = torch.optim.Adam([candidate], lr=0.02)
        for _ in range(refine_steps):
            optimizer.zero_grad()
            reconstruction = F.interpolate(candidate, size=target.shape[2:], mode="trilinear", align_corners=False)
            F.mse_loss(reconstruction, target).backward()
            optimizer.step()
    return candidate.detach().to(source.dtype)


def _compress_minimax_h3_visual_ref(ref: dict, compression: str, grid_long_edge: int, latent_frames: int | None, refine_steps: int) -> dict:
    ref = _validate_minimax_h3_ref(ref)
    if ref["kind"] == "audio":
        raise ValueError("Visual compression cannot be applied to an audio Ref.")
    if compression not in {"encode", "pooled", "refined"}:
        raise ValueError("MiniMax H3 Ref compression must be encode, pooled, or refined.")
    metadata = _minimax_h3_ref_metadata(ref)
    metadata["compression"] = compression
    metadata.setdefault("source_shape", "x".join(str(dimension) for dimension in ref["latent"].shape[2:]))
    if compression == "encode":
        return {**ref, "metadata": metadata}
    pooled = _pool_minimax_h3_visual_latent(ref["latent"], grid_long_edge, latent_frames)
    latent = pooled if compression == "pooled" else _refine_minimax_h3_visual_latent(ref["latent"], pooled, refine_steps)
    metadata.update({"grid_long_edge": grid_long_edge, "latent_frames": latent_frames, "refine_steps": refine_steps if compression == "refined" else 0})
    return {**ref, "latent": latent, "metadata": metadata}


def _flatten_image_inputs(images) -> list[torch.Tensor]:
    flat = []
    if isinstance(images, (list, tuple)):
        for item in images:
            flat.extend(_flatten_image_inputs(item))
    elif torch.is_tensor(images):
        if images.ndim == 4:
            for b in range(images.shape[0]):
                flat.append(images[b:b + 1])
        elif images.ndim == 3:
            flat.append(images.unsqueeze(0))
    return flat


def _unwrap_nested(val):
    while isinstance(val, (list, tuple)):
        val = val[0] if len(val) > 0 else None
    if isinstance(val, dict):
        return {k: _unwrap_nested(v) for k, v in val.items()}
    return val


def create_minimax_h3_image_refs(images, vae, compression: str = "encode", grid_long_edge: int = 16, refine_steps: int = 100, description: str = "", clip=None, vlm_resolution: int = 384, vlm_reference_start: int = 17, fuse_images: bool = True, target_resolution: int | None = None) -> list[dict]:
    flat_images = _flatten_image_inputs(images)
    if not flat_images:
        raise ValueError("MiniMax H3 Ref images must contain at least one valid image.")
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise ValueError("MiniMax H3 Ref images require a visual VAE input.")

    # Rescale each image along longer edge to target_resolution (nearest multiple of 32), preserving aspect ratio
    if target_resolution is not None and target_resolution >= 32:
        tgt = max(32, round(target_resolution / 32) * 32)
        prepared_sources = []
        for img in flat_images:
            h, w = img.shape[1:3]
            scale = min(1.0, tgt / max(w, h))
            new_w = max(32, round(w * scale / 32) * 32)
            new_h = max(32, round(h * scale / 32) * 32)
            if (w, h) != (new_w, new_h):
                samples = img[..., :3].movedim(-1, 1)
                img = comfy.utils.common_upscale(samples, new_w, new_h, "lanczos", "center").movedim(1, -1)
            prepared_sources.append(img)
        flat_images = prepared_sources

    def _prepare_source(source):
        if target_resolution is not None and target_resolution >= 32:
            return source
        return prepare_minimax_h3_reference_image(source, 2048, 2048, "max")

    if not fuse_images:
        refs = []
        for index, source in enumerate(flat_images):
            prepared = _prepare_source(source)
            latent = _validate_visual_latent(vae.encode(prepared), "image")
            metadata = {"description": description, "source": "image"}
            ref = {"kind": "image", "latent": latent, "metadata": metadata}
            if clip is not None:
                ref["vlm_embedding"], ref["vlm_tags"] = encode_minimax_h3_ref_vlm(clip, "image", prepared, vlm_resolution, vlm_reference_start + index)
                metadata.update({"vlm_presentation": "image_numbered", "vlm_resolution": vlm_resolution, "vlm_reference_number": vlm_reference_start + index})
            refs.append(_compress_minimax_h3_visual_ref(ref, compression, grid_long_edge, None, refine_steps))
        return refs
    fused = None
    output_dtype = None
    # For fusion, match subsequent image sizes to the first image if they differ
    first_h, first_w = flat_images[0].shape[1:3]
    for index, source in enumerate(flat_images):
        if source.shape[1:3] != (first_h, first_w):
            samples = source[..., :3].movedim(-1, 1)
            samples = comfy.utils.common_upscale(samples, first_w, first_h, "lanczos", "center")
            source = samples.movedim(1, -1)
        prepared = _prepare_source(source)
        latent = _validate_visual_latent(vae.encode(prepared), "image")
        if fused is None:
            output_dtype = latent.dtype
            fused = latent.to(device="cpu", dtype=torch.float32).clone() if len(flat_images) > 1 else latent
        else:
            if latent.shape != fused.shape:
                raise ValueError("MiniMax H3 Ref images must produce matching VAE latent shapes for fusion.")
            fused.lerp_(latent.to(device="cpu", dtype=torch.float32), 1.0 / (index + 1))
    metadata = {"description": description, "source": "image", "source_images": len(flat_images)}
    ref = {"kind": "image", "latent": fused.to(output_dtype), "metadata": metadata}
    if clip is not None:
        matched_batch = torch.cat([_prepare_source(img if img.shape[1:3] == (first_h, first_w) else comfy.utils.common_upscale(img[..., :3].movedim(-1, 1), first_w, first_h, "lanczos", "center").movedim(1, -1)) for img in flat_images], dim=0)
        ref["vlm_embedding"], ref["vlm_tags"] = fuse_minimax_h3_ref_vlm_images(clip, matched_batch, vlm_resolution, vlm_reference_start)
        metadata.update({"vlm_presentation": "image_numbered", "vlm_resolution": vlm_resolution, "vlm_reference_number": vlm_reference_start})
    return [_compress_minimax_h3_visual_ref(ref, compression, grid_long_edge, None, refine_steps)]


def create_minimax_h3_video_ref(video: torch.Tensor, vae, compression: str = "encode", grid_long_edge: int = 16, latent_frames: int = 16, refine_steps: int = 100, description: str = "", clip=None, vlm_resolution: int = 384, vlm_reference_start: int = 17) -> dict:
    if not torch.is_tensor(video) or video.ndim != 4:
        raise ValueError("MiniMax H3 Ref video must be a BHWC frame batch.")
    if vae is None or not callable(getattr(vae, "encode", None)):
        raise ValueError("MiniMax H3 Ref video requires a visual VAE input.")
    _frames, block = prepare_minimax_h3_reference_video(video, vae, video.shape[0], encode_reference=True)
    latent = _validate_visual_latent(block["latent"], "video")
    ref = {"kind": "video", "latent": latent, "metadata": {"description": description, "source": "video", "source_frames": int(video.shape[0]), "prepared_frames": int(_frames.shape[0])}}
    if clip is not None:
        ref["vlm_embedding"], ref["vlm_tags"] = encode_minimax_h3_ref_vlm(clip, "video", _frames, vlm_resolution, vlm_reference_start)
        ref["metadata"].update({"vlm_presentation": "video_numbered_2fps", "vlm_resolution": vlm_resolution, "vlm_reference_number": vlm_reference_start})
    return _compress_minimax_h3_visual_ref(ref, compression, grid_long_edge, latent_frames, refine_steps)


def create_minimax_h3_audio_ref(audio: dict, audio_vae, description: str = "") -> dict:
    if not isinstance(audio, Mapping) or not torch.is_tensor(audio.get("waveform")):
        raise ValueError("MiniMax H3 Ref audio must contain a waveform tensor.")
    waveform, sample_rate = audio["waveform"], audio.get("sample_rate")
    if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in {1, 2} or waveform.shape[-1] < 1 or not torch.is_floating_point(waveform) or not torch.isfinite(waveform).all() or not isinstance(sample_rate, (int, float)) or not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("MiniMax H3 Ref audio requires one finite mono or stereo waveform batch and a positive sample rate.")
    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)
    if audio_vae is None or not callable(getattr(audio_vae, "encode", None)):
        raise ValueError("MiniMax H3 Ref audio requires an audio VAE input.")
    encoded = _encode_minimax_h3_audio_reference({"waveform": waveform, "sample_rate": sample_rate}, audio_vae)
    latent = _validate_audio_latent(encoded["audio_latent"])
    target_rate = getattr(audio_vae, "audio_sample_rate", 32000)
    return {"kind": "audio", "latent": latent, "metadata": {"description": description, "source": "audio", "source_shape": str(latent.shape[-1]), "sample_rate": int(target_rate)}}


def _minimax_h3_ref_storage_metadata(ref: dict) -> dict:
    ref = _validate_minimax_h3_ref(ref)
    latent = ref["latent"]
    metadata = _minimax_h3_ref_metadata(ref)
    compression = metadata.get("compression", "encode")
    mode = "training" if compression in {"pooled", "refined"} else "encode"
    stored = {
        "_format_version": MINIMAX_H3_REF_FORMAT if "vlm_embedding" in ref else 4,
        "kind": ref["kind"],
        "name": metadata.get("name", ""),
        "latent_t": latent.shape[-1] if ref["kind"] == "audio" else latent.shape[2],
        "latent_h": 0 if ref["kind"] == "audio" else latent.shape[3],
        "latent_w": 0 if ref["kind"] == "audio" else latent.shape[4],
        "mode": mode,
        "source": metadata.get("source", ref["kind"]),
        "source_shape": metadata.get("source_shape", "x".join(str(dimension) for dimension in latent.shape[2:])),
        "pool": f"{latent.shape[-1]}" if ref["kind"] == "audio" else f"{latent.shape[2]}x{latent.shape[3]}x{latent.shape[4]}",
        "optimize_steps": int(metadata.get("refine_steps", 0)),
        "tags": metadata.get("tags", []),
        "description": metadata.get("description", ""),
        "concept_type": metadata.get("concept_type", "generic"),
        "sample_rate": int(metadata.get("sample_rate", 32000)),
        "shape": list(latent.shape),
        "dimensions": ({
            "latent_t": latent.shape[2],
            "latent_h": latent.shape[3],
            "latent_w": latent.shape[4]
        } if ref["kind"] != "audio" else {
            "ref_audio_t": latent.shape[-1]
        }),
        "metadata": metadata,
    }
    if "vlm_embedding" in ref:
        stored["vlm_shape"] = list(ref["vlm_embedding"].shape)
        stored["vlm_tags"] = ref["vlm_tags"].shape[0]
    if "refmod_config" in metadata:
        stored["refmod_config"] = metadata["refmod_config"]
    return stored


def _minimax_h3_ref_output_root() -> str:
    paths = folder_paths.get_folder_paths(MINIMAX_H3_REF_FOLDER)
    if not paths:
        raise ValueError("MiniMax H3 Ref folder has no registered output path.")
    return str(Path(paths[0]).resolve())


def _minimax_h3_ref_relative_prefix(filename_prefix: str) -> Path:
    if not isinstance(filename_prefix, str) or not filename_prefix:
        raise ValueError("MiniMax H3 Ref filename prefix must not be empty.")
    relative = Path(filename_prefix)
    return _minimax_h3_ref_safe_relative(relative, "filename prefix")


def _minimax_h3_ref_safe_relative(relative: Path, label: str) -> Path:
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{index}" for index in range(1, 10)), *(f"LPT{index}" for index in range(1, 10))}
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError(f"MiniMax H3 Ref {label} must stay inside the Ref folder.")
    for part in relative.parts:
        stem = part.split(".", 1)[0].upper()
        if part in {"", ".", ".."} or ":" in part or part[-1:] in {".", " "} or stem in reserved or any(ord(character) < 32 for character in part):
            raise ValueError(f"MiniMax H3 Ref {label} contains an unsupported path component.")
    return relative


def _minimax_h3_ref_load_path(filename: str) -> str:
    if not isinstance(filename, str) or not filename.lower().endswith(".safetensors"):
        raise ValueError("MiniMax H3 Ref files must use the .safetensors format.")
    relative = Path(filename)
    _minimax_h3_ref_safe_relative(relative, "filename")
    path = Path(folder_paths.get_full_path_or_raise(MINIMAX_H3_REF_FOLDER, filename)).resolve()
    for root in folder_paths.get_folder_paths(MINIMAX_H3_REF_FOLDER):
        root_path = Path(root).resolve()
        if root_path == path.parent or root_path in path.parents:
            return str(path)
    raise ValueError("MiniMax H3 Ref filename resolves outside the Ref folder.")


def _next_minimax_h3_ref_path(root: str, prefix: Path, index: int) -> str:
    candidate = Path(root, f"{prefix}_{index:04d}.safetensors")
    root_path = Path(root).resolve()
    resolved = candidate.resolve()
    if root_path not in resolved.parents:
        raise ValueError("MiniMax H3 Ref filename prefix must stay inside the Ref folder.")
    while resolved.exists():
        index += 1
        resolved = Path(root, f"{prefix}_{index:04d}.safetensors").resolve()
        if root_path not in resolved.parents:
            raise ValueError("MiniMax H3 Ref filename prefix must stay inside the Ref folder.")
    return str(resolved)


def save_minimax_h3_ref_collection(refs: list[dict], filename_prefix: str, bundle: bool = False) -> list[str]:
    if not isinstance(refs, (list, tuple)) or not refs:
        raise ValueError("MiniMax H3 Ref Save requires at least one Ref input.")
    root = _minimax_h3_ref_output_root()
    prefix = _minimax_h3_ref_relative_prefix(filename_prefix)
    if bundle:
        if len(refs) > 256:
            raise ValueError("MiniMax H3 Ref bundle cannot contain more than 256 references.")
        refs = [_validate_minimax_h3_ref(ref) for ref in refs]
        header = {"_format_version": 5, "kind": "bundle", "name": prefix.name, "members": [_minimax_h3_ref_storage_metadata(ref) for ref in refs]}
        metadata = {MINIMAX_H3_REF_METADATA_KEY: json.dumps(header, separators=(",", ":"), sort_keys=True)}
        next_index = 1
        while True:
            target = _next_minimax_h3_ref_path(root, prefix, next_index)
            next_index = int(Path(target).stem.rsplit("_", 1)[-1]) + 1
            os.makedirs(os.path.dirname(target), exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=".ref-", suffix=".tmp", dir=os.path.dirname(target))
            os.close(descriptor)
            try:
                with IncrementalSafetensorsWriter(temporary, metadata=metadata, max_workers=1) as writer:
                    batch_items = []
                    for index, ref in enumerate(refs):
                        batch_items.append((f"ref_{index}", ref["latent"]))
                        if "vlm_embedding" in ref:
                            batch_items.append((f"ref_{index}.vlm_embedding", ref["vlm_embedding"]))
                            batch_items.append((f"ref_{index}.vlm_tags", ref["vlm_tags"]))
                    writer.write_batch(batch_items)
                if os.name == "nt":
                    os.rename(temporary, target)
                else:
                    os.link(temporary, target)
                return [os.path.relpath(target, root).replace("\\", "/")]
            except FileExistsError:
                pass
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    saved = []
    next_index = 1
    for ref in refs:
        ref = _validate_minimax_h3_ref(ref)
        metadata = {MINIMAX_H3_REF_METADATA_KEY: json.dumps(_minimax_h3_ref_storage_metadata(ref), separators=(",", ":"), sort_keys=True)}
        while True:
            target = _next_minimax_h3_ref_path(root, prefix, next_index)
            next_index = int(Path(target).stem.rsplit("_", 1)[-1]) + 1
            os.makedirs(os.path.dirname(target), exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=".ref-", suffix=".tmp", dir=os.path.dirname(target))
            os.close(descriptor)
            try:
                with IncrementalSafetensorsWriter(temporary, metadata=metadata, max_workers=1) as writer:
                    batch_items = [("latent", ref["latent"].detach())]
                    if "vlm_embedding" in ref:
                        batch_items.append(("vlm_embedding", ref["vlm_embedding"]))
                        batch_items.append(("vlm_tags", ref["vlm_tags"]))
                    writer.write_batch(batch_items)
                if os.name == "nt":
                    os.rename(temporary, target)
                else:
                    os.link(temporary, target)
                break
            except FileExistsError:
                pass
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        saved.append(os.path.relpath(target, root).replace("\\", "/"))
    return saved


def load_minimax_h3_ref(filename: str) -> dict:
    path = _minimax_h3_ref_load_path(filename)
    with MemoryEfficientSafeOpen(path, low_memory=True) as handle:
        tensor_names = set(handle.keys())
        if tensor_names not in ({"latent"}, {"latent", "vlm_embedding", "vlm_tags"}):
            raise ValueError("MiniMax H3 Ref file has an invalid tensor set.")
        headers = handle.metadata() or {}
        header = headers.get(MINIMAX_H3_REF_METADATA_KEY, headers.get("ref_meta"))
        if header is None:
            raise ValueError("File does not contain MiniMax H3 reference metadata.")
        try:
            stored = json.loads(header)
        except json.JSONDecodeError as exc:
            raise ValueError("MiniMax H3 Ref metadata is invalid JSON.") from exc
        if not isinstance(stored, dict):
            raise ValueError("MiniMax H3 Ref metadata must be a dictionary.")
        metadata = stored.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("MiniMax H3 Ref metadata must be a dictionary.")
        metadata = dict(metadata)
        for key in ("name", "description", "source", "source_shape", "tags", "concept_type", "sample_rate", "refmod_config"):
            if key in stored:
                metadata.setdefault(key, stored[key])
        steps = stored.get("optimize_steps", 0)
        metadata.setdefault("refine_steps", steps)
        mode = stored.get("mode", "encode")
        metadata.setdefault("compression", "encode" if mode in {"encode", "full"} else "refined" if steps else "pooled")
        kind = stored.get("kind")
        shape = handle.get_shape("latent")
        if not handle.get_dtype("latent").is_floating_point:
            raise ValueError("MiniMax H3 Ref latent must contain floating-point values.")
        if kind == "audio":
            valid_shape = len(shape) == 4 and tuple(shape[:3]) == (1, 32, 2) and shape[-1] > 0
        elif kind in {"image", "video"}:
            valid_shape = len(shape) == 5 and tuple(shape[:2]) == (1, 24) and shape[2] > 0 and min(shape[3:]) >= 2 and not shape[3] % 2 and not shape[4] % 2
            valid_shape = valid_shape and (kind != "image" or shape[2] == 1)
        else:
            raise ValueError("MiniMax H3 Ref kind must be image, video, or audio.")
        if not valid_shape:
            raise ValueError(f"MiniMax H3 {kind} Ref has an invalid latent shape: {shape}.")
        if "shape" in stored and stored["shape"] != list(shape):
            raise ValueError("MiniMax H3 Ref metadata does not match its latent tensor.")
        expected_dimensions = {"latent_t": shape[2], "latent_h": shape[3], "latent_w": shape[4]} if kind != "audio" else {"ref_audio_t": shape[-1]}
        if "dimensions" in stored and stored["dimensions"] != expected_dimensions:
            raise ValueError("MiniMax H3 Ref metadata dimensions do not match its latent tensor.")
        expected_header_dimensions = {"latent_t": shape[-1], "latent_h": 0, "latent_w": 0} if kind == "audio" else {"latent_t": shape[2], "latent_h": shape[3], "latent_w": shape[4]}
        if any(key in stored and stored[key] != value for key, value in expected_header_dimensions.items()):
            raise ValueError("MiniMax H3 Ref header dimensions do not match its latent tensor.")
        if "vlm_embedding" in tensor_names:
            vlm_shape = handle.get_shape("vlm_embedding")
            tag_shape = handle.get_shape("vlm_tags")
            if kind == "audio" or len(vlm_shape) != 3 or vlm_shape[0] != 1 or min(vlm_shape) < 1 or tag_shape != (vlm_shape[1], ):
                raise ValueError("MiniMax H3 Ref has invalid VLM tensor shapes.")
            if not handle.get_dtype("vlm_embedding").is_floating_point or handle.get_dtype("vlm_tags") != torch.long:
                raise ValueError("MiniMax H3 Ref has invalid VLM tensor dtypes.")
            if ("vlm_shape" in stored and stored["vlm_shape"] != list(vlm_shape)) or ("vlm_tags" in stored and stored["vlm_tags"] != tag_shape[0]):
                raise ValueError("MiniMax H3 Ref VLM metadata does not match its tensors.")
        tensors = {}
        with closing(handle.async_stream(sorted(tensor_names), batch_size=1, prefetch_batches=1, pin_memory=False)) as stream:
            for batch in stream:
                try:
                    if len(batch) != 1 or batch[0][0] not in tensor_names:
                        raise ValueError("MiniMax H3 Ref stream returned an unexpected tensor.")
                    tensors[batch[0][0]] = batch[0][1].detach().clone()
                finally:
                    for index in range(len(batch)):
                        handle.mark_processed(batch[index][0])
                    del batch
        if set(tensors) != tensor_names:
            raise ValueError("MiniMax H3 Ref stream did not return its tensors.")
    return _validate_minimax_h3_ref({"kind": kind, "metadata": metadata, **tensors})


def load_minimax_h3_ref_collection(filename: str) -> list[dict]:
    path = _minimax_h3_ref_load_path(filename)
    with MemoryEfficientSafeOpen(path, low_memory=True) as handle:
        headers = handle.metadata() or {}
        header = headers.get(MINIMAX_H3_REF_METADATA_KEY, headers.get("ref_meta"))
        if header is None:
            raise ValueError("File does not contain MiniMax H3 reference metadata.")
        try:
            stored = json.loads(header)
        except json.JSONDecodeError as exc:
            raise ValueError("MiniMax H3 Ref metadata is invalid JSON.") from exc
        if not isinstance(stored, dict):
            raise ValueError("MiniMax H3 Ref metadata must be a dictionary.")
        if stored.get("kind") != "bundle":
            return [load_minimax_h3_ref(filename)]
        members = stored.get("members")
        if stored.get("_format_version") != 5 or not isinstance(members, list) or not 1 <= len(members) <= 256:
            raise ValueError("MiniMax H3 Ref bundle has an unsupported member list.")
        expected = set()
        for index, member in enumerate(members):
            if not isinstance(member, dict) or member.get("kind") not in {"image", "video", "audio"}:
                raise ValueError("MiniMax H3 Ref bundle has an invalid member.")
            key = f"ref_{index}"
            expected.add(key)
            shape = handle.get_shape(key) if key in handle.keys() else ()
            if "shape" in member and member["shape"] != list(shape):
                raise ValueError("MiniMax H3 Ref bundle member shape does not match its tensor.")
            if "vlm_shape" in member:
                expected.update({f"{key}.vlm_embedding", f"{key}.vlm_tags"})
        if set(handle.keys()) != expected:
            raise ValueError("MiniMax H3 Ref bundle has an invalid tensor set.")
        for index, member in enumerate(members):
            key = f"ref_{index}"
            shape = handle.get_shape(key)
            if member["kind"] == "audio":
                valid = len(shape) == 4 and tuple(shape[:3]) == (1, 32, 2) and shape[-1] > 0
            else:
                valid = len(shape) == 5 and tuple(shape[:2]) == (1, 24) and shape[2] > 0 and min(shape[3:]) >= 2 and not shape[3] % 2 and not shape[4] % 2
                valid = valid and (member["kind"] != "image" or shape[2] == 1)
            if not valid or not handle.get_dtype(key).is_floating_point:
                raise ValueError("MiniMax H3 Ref bundle member has an invalid latent tensor.")
            if "vlm_shape" in member:
                vlm_shape = handle.get_shape(f"{key}.vlm_embedding")
                tag_shape = handle.get_shape(f"{key}.vlm_tags")
                if member["kind"] == "audio" or len(vlm_shape) != 3 or vlm_shape[0] != 1 or min(vlm_shape) < 1 or tag_shape != (vlm_shape[1], ) or not handle.get_dtype(f"{key}.vlm_embedding").is_floating_point or handle.get_dtype(f"{key}.vlm_tags") != torch.long:
                    raise ValueError("MiniMax H3 Ref bundle member has invalid VLM tensors.")
        tensors = {}
        with closing(handle.async_stream(sorted(expected), batch_size=1, prefetch_batches=1, pin_memory=False)) as stream:
            for batch in stream:
                try:
                    if len(batch) != 1 or batch[0][0] not in expected:
                        raise ValueError("MiniMax H3 Ref bundle stream returned an unexpected tensor.")
                    tensors[batch[0][0]] = batch[0][1].detach().clone()
                finally:
                    for name, _tensor in batch:
                        handle.mark_processed(name)
        if set(tensors) != expected:
            raise ValueError("MiniMax H3 Ref bundle stream did not return all tensors.")
    refs = []
    for index, member in enumerate(members):
        key = f"ref_{index}"
        latent = tensors[key]
        if latent.ndim != (4 if member["kind"] == "audio" else 5):
            raise ValueError("MiniMax H3 Ref bundle member has an invalid latent rank.")
        dimensions = {"latent_t": latent.shape[-1], "latent_h": 0, "latent_w": 0} if member["kind"] == "audio" else {"latent_t": latent.shape[2], "latent_h": latent.shape[3], "latent_w": latent.shape[4]}
        if any(field in member and member[field] != value for field, value in dimensions.items()):
            raise ValueError("MiniMax H3 Ref bundle member dimensions do not match its tensor.")
        metadata = member.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("MiniMax H3 Ref bundle member metadata must be a dictionary.")
        metadata = dict(metadata)
        for field in ("name", "description", "source", "source_shape", "tags", "concept_type", "sample_rate", "refmod_config"):
            if field in member:
                metadata.setdefault(field, member[field])
        steps = member.get("optimize_steps", 0)
        metadata.setdefault("refine_steps", steps)
        mode = member.get("mode", "encode")
        metadata.setdefault("compression", "encode" if mode in {"encode", "full"} else "refined" if steps else "pooled")
        ref = {"kind": member["kind"], "latent": latent, "metadata": metadata}
        if "vlm_shape" in member:
            ref["vlm_embedding"] = tensors[f"{key}.vlm_embedding"]
            ref["vlm_tags"] = tensors[f"{key}.vlm_tags"]
            if member["vlm_shape"] != list(ref["vlm_embedding"].shape) or member.get("vlm_tags") != ref["vlm_tags"].shape[0]:
                raise ValueError("MiniMax H3 Ref bundle member VLM metadata does not match its tensors.")
        refs.append(_validate_minimax_h3_ref(ref))
    return refs


def _minimax_h3_ref_lowpass_visual(latent: torch.Tensor) -> torch.Tensor:
    height, width = latent.shape[-2:]
    kernel_height, kernel_width = min(8, height), min(8, width)
    flat = latent.to(torch.float32).permute(0, 1, 2, 3, 4).reshape(-1, 1, height, width)
    pooled = F.avg_pool2d(flat, (kernel_height, kernel_width), stride=(kernel_height, kernel_width), ceil_mode=True)
    restored = F.interpolate(pooled, size=(height, width), mode="bilinear", align_corners=False)
    return restored.reshape_as(latent).to(latent.dtype)


def _minimax_h3_ref_lowpass_audio(latent: torch.Tensor) -> torch.Tensor:
    frames = latent.shape[-1]
    kernel = min(8, frames)
    flat = latent.to(torch.float32).reshape(-1, 1, frames)
    pooled = F.avg_pool1d(flat, kernel, stride=kernel, ceil_mode=True)
    restored = F.interpolate(pooled, size=frames, mode="linear", align_corners=False)
    return restored.reshape_as(latent).to(latent.dtype)


def _minimax_h3_ref_native_block(ref: dict, retention: float) -> dict | None:
    if retention == 0.0:
        return None
    latent = ref["latent"]
    if retention != 1.0:
        lowpass = _minimax_h3_ref_lowpass_audio(latent) if ref["kind"] == "audio" else _minimax_h3_ref_lowpass_visual(latent)
        latent = torch.lerp(lowpass, latent, retention)
    if ref["kind"] == "audio":
        return {"kind": "audio", "ref_audio_t": latent.shape[-1], "audio_latent": latent}
    if ref["kind"] == "image":
        return {"kind": "image", "latent": latent, "latent_h": latent.shape[3], "latent_w": latent.shape[4]}
    return {"kind": "video", "latent": latent, "latent_t": latent.shape[2], "latent_h": latent.shape[3], "latent_w": latent.shape[4], "ref_audio_t": 0, "audio_latent": None}


def _minimax_h3_native_ref_token_count(block: dict) -> int:
    kind = block.get("kind")
    if kind == "audio":
        return int(block["ref_audio_t"]) * 2
    if kind == "image":
        return (int(block["latent_h"]) // 2) * (int(block["latent_w"]) // 2)
    if kind in {"video", "video_audio"}:
        visual = int(block["latent_t"]) * (int(block["latent_h"]) // 2) * (int(block["latent_w"]) // 2)
        return visual + int(block.get("ref_audio_t", 0)) * 2
    raise ValueError("Conditioning contains an unsupported MiniMax H3 reference block.")


def flatten_minimax_h3_ref_collections(ref_collections: dict) -> list[dict]:
    refs = []
    for _name, collection in sorted((ref_collections or {}).items(), key=lambda item: int(item[0].rsplit("_", 1)[-1])):
        if collection is not None:
            refs.extend(collection)
    return refs


def format_minimax_h3_ref_info(refs: list[dict]) -> str:
    summaries = []
    for ref in refs:
        ref = _validate_minimax_h3_ref(ref)
        latent = ref["latent"]
        token_cost = latent.shape[-1] * 2 if ref["kind"] == "audio" else latent.shape[2] * (latent.shape[3] // 2) * (latent.shape[4] // 2)
        summary = f"{ref['kind']} {tuple(latent.shape)} ({token_cost} tokens)"
        source_images = ref["metadata"].get("source_images")
        if ref["kind"] == "image" and isinstance(source_images, numbers.Integral) and source_images > 1:
            summary += f"; fused {source_images} images"
        if "vlm_embedding" in ref:
            number = ref["metadata"].get("vlm_reference_number")
            label = f"<{'Picture' if ref['kind'] == 'image' else 'Video'} {number}> " if number is not None else ""
            summary += f"; Qwen {label}{ref['vlm_embedding'].shape[1]} tokens"
        metadata = ref["metadata"]
        if ref["kind"] == "video" and "prepared_frames" in metadata and "source_frames" in metadata and metadata["prepared_frames"] != metadata["source_frames"]:
            summary += f"; prepared {metadata['prepared_frames']} of {metadata['source_frames']} frames"
        summaries.append(summary)
    return f"{len(refs)} ref(s): " + "; ".join(summaries)


def apply_minimax_h3_refs_to_conditioning(conditioning, refs: list[dict], retention: float = 1.0, max_ref_tokens: int = 0):
    if not isinstance(refs, (list, tuple)) or not refs:
        raise ValueError("MiniMax H3 Ref Apply requires at least one Ref input.")
    if not 0.0 <= float(retention) <= 1.0:
        raise ValueError("MiniMax H3 Ref retention must be from 0 to 1.")
    if isinstance(max_ref_tokens, bool) or not isinstance(max_ref_tokens, numbers.Integral) or max_ref_tokens < 0:
        raise ValueError("MiniMax H3 Ref max tokens must be zero or a positive integer.")
    validated_refs = [_validate_minimax_h3_ref(ref) for ref in refs]
    new_blocks = [block for ref in validated_refs if (block := _minimax_h3_ref_native_block(ref, float(retention))) is not None]
    output = []
    for embedding, metadata in conditioning:
        if not isinstance(metadata, dict):
            raise ValueError("Conditioning entries must contain metadata dictionaries.")
        existing_blocks = list(metadata.get("minimax_refs", []))
        all_blocks = existing_blocks + new_blocks
        if max_ref_tokens and sum(_minimax_h3_native_ref_token_count(block) for block in all_blocks) > int(max_ref_tokens):
            raise ValueError(f"MiniMax H3 Ref token budget of {max_ref_tokens} would be exceeded.")
        new_metadata = dict(metadata)
        new_metadata["minimax_refs"] = all_blocks
        output.append([embedding, new_metadata])
    if float(retention) > 0:
        used_labels = set()
        for ref in validated_refs:
            if "vlm_embedding" in ref:
                presentation = ref["metadata"].get("vlm_presentation")
                if presentation not in {"image_visual", "video_visual_2fps", "image_numbered", "video_numbered_2fps"}:
                    raise ValueError("MiniMax H3 Ref Qwen presentation is outdated; re-extract the reference.")
                if presentation in {"image_numbered", "video_numbered_2fps"}:
                    label = (ref["kind"], ref["metadata"]["vlm_reference_number"])
                    if label in used_labels:
                        raise ValueError(f"MiniMax H3 Ref has duplicate {label[0]} number {label[1]}.")
                    used_labels.add(label)
                output = splice_conditioning(output, [[ref["vlm_embedding"], {"minimax_token_tags": ref["vlm_tags"]}]])
    return output


def detect_sam3(model, image, conditioning=None, bboxes=None, positive_coords=None, negative_coords=None, threshold=0.5, refine_iterations=2, individual_masks=False, edge_padding=True, tiling=True, border_gap_fill=0.02):
    batch, height, width, _ = image.shape

    def boxes_to_tensor(box_list):
        return torch.tensor([[[(box["x"] + box["width"] / 2) / width, (box["y"] + box["height"] / 2) / height, box["width"] / width, box["height"] / height] for box in box_list]], dtype=torch.float32)

    per_frame_boxes = None
    if bboxes is not None:
        if isinstance(bboxes, dict):
            per_frame_boxes = [boxes_to_tensor([bboxes])] * batch
        elif isinstance(bboxes, list) and bboxes and isinstance(bboxes[0], list):
            per_frame_boxes = [boxes_to_tensor(frame_boxes) if frame_boxes else None for frame_boxes in bboxes]
            per_frame_boxes.extend([per_frame_boxes[-1] if per_frame_boxes else None] * max(0, batch - len(per_frame_boxes)))
        elif isinstance(bboxes, list) and bboxes:
            per_frame_boxes = [boxes_to_tensor(bboxes)] * batch

    positive_points = json.loads(positive_coords) if positive_coords else []
    negative_points = json.loads(negative_coords) if negative_coords else []

    comfy.model_management.load_model_gpu(model)
    device = comfy.model_management.get_torch_device()
    dtype = model.model.get_dtype()
    sam3_model = model.model.diffusion_model

    point_inputs = None
    if positive_points or negative_points:
        coordinates = [[point["x"] / width * SAM3_WORKING_SIZE, point["y"] / height * SAM3_WORKING_SIZE] for point in positive_points + negative_points]
        point_inputs = {"point_coords": torch.tensor([coordinates], dtype=dtype, device=device), "point_labels": torch.tensor([[1] * len(positive_points) + [0] * len(negative_points)], dtype=torch.int32, device=device)}

    conditionings = _extract_text_prompts(conditioning, device, dtype) if conditioning else []
    has_text = len(conditionings) > 0

    canvas_pad = SAM3_EDGE_PADDING if edge_padding else 0
    padded_height = height + canvas_pad * 2
    padded_width = width + canvas_pad * 2

    if canvas_pad > 0:
        image_channels_first = image[..., :3].movedim(-1, 1)
        image_padded = F.pad(image_channels_first, (canvas_pad, canvas_pad, canvas_pad, canvas_pad), mode="replicate")
        image_in = comfy.utils.common_upscale(image_padded, SAM3_WORKING_SIZE, SAM3_WORKING_SIZE, "bilinear", crop="disabled")
    else:
        image_in = comfy.utils.common_upscale(image[..., :3].movedim(-1, 1), SAM3_WORKING_SIZE, SAM3_WORKING_SIZE, "bilinear", crop="disabled")

    all_bboxes, all_masks = [], []
    progress = comfy.utils.ProgressBar(batch)

    for index in range(batch):
        frame = image_in[index:index + 1].to(device=device, dtype=dtype)
        frame_boxes = per_frame_boxes[index].to(device=device, dtype=dtype) if per_frame_boxes is not None and per_frame_boxes[index] is not None else None
        bbox_dicts, frame_masks = [], []

        # Point prompts: tracker SAM decoder path with iterative refinement
        if point_inputs is not None:
            mask_logit = sam3_model.forward_segment(frame, point_inputs=point_inputs)
            for _ in range(max(0, refine_iterations - 1)):
                mask_logit = sam3_model.forward_segment(frame, mask_inputs=mask_logit)
            mask = F.interpolate(mask_logit, size=(height, width), mode="bilinear", align_corners=False)
            point_mask = (mask[0] > 0).float()
            if border_gap_fill > 0.0:
                point_mask = _fill_border_proximity_gaps(point_mask, border_ratio=border_gap_fill)
            frame_masks.append(point_mask)

        # Box prompts: SAM decoder path (segment inside each box when no text conditioning)
        if frame_boxes is not None and not has_text:
            for cx, cy, box_width, box_height in frame_boxes[0].tolist():
                sam_box = torch.tensor([[[(cx - box_width / 2) * SAM3_WORKING_SIZE, (cy - box_height / 2) * SAM3_WORKING_SIZE], [(cx + box_width / 2) * SAM3_WORKING_SIZE, (cy + box_height / 2) * SAM3_WORKING_SIZE]]], device=device, dtype=dtype)
                mask_logit = sam3_model.forward_segment(frame, box_inputs=sam_box)
                for _ in range(max(0, refine_iterations - 1)):
                    mask_logit = sam3_model.forward_segment(frame, mask_inputs=mask_logit)
                mask = F.interpolate(mask_logit, size=(height, width), mode="bilinear", align_corners=False)
                box_mask = (mask[0] > 0).float()
                if border_gap_fill > 0.0:
                    box_mask = _fill_border_proximity_gaps(box_mask, border_ratio=border_gap_fill)
                frame_masks.append(box_mask)

        # Text prompts: multi-stage global + optional tiled detection
        for embedding, text_mask, max_detections in conditionings:
            cand_boxes_list = []
            cand_scores_list = []
            cand_masks_list = []

            # Stage 1: Global detection on whole frame
            global_results = sam3_model(frame, text_embeddings=embedding, text_mask=text_mask, boxes=frame_boxes, threshold=threshold, orig_size=(padded_height, padded_width))
            g_boxes = global_results["boxes"][0]
            g_scores = global_results["scores"][0].sigmoid()
            g_masks = global_results["masks"][0]
            g_keep = g_scores > threshold

            accepted_boxes_list = []
            accepted_scores_list = []
            accepted_masks_list = []

            if g_keep.any():
                kept_g_boxes = g_boxes[g_keep]
                kept_g_scores = g_scores[g_keep]
                kept_g_masks = g_masks[g_keep]

                if canvas_pad > 0:
                    kept_g_boxes = kept_g_boxes.clone()
                    kept_g_boxes[:, 0] = (kept_g_boxes[:, 0] - canvas_pad).clamp(min=0.0, max=float(width))
                    kept_g_boxes[:, 1] = (kept_g_boxes[:, 1] - canvas_pad).clamp(min=0.0, max=float(height))
                    kept_g_boxes[:, 2] = (kept_g_boxes[:, 2] - canvas_pad).clamp(min=0.0, max=float(width))
                    kept_g_boxes[:, 3] = (kept_g_boxes[:, 3] - canvas_pad).clamp(min=0.0, max=float(height))
                    kept_g_masks = kept_g_masks[:, canvas_pad:height + canvas_pad, canvas_pad:width + canvas_pad]

                valid = (kept_g_boxes[:, 2] > kept_g_boxes[:, 0]) & (kept_g_boxes[:, 3] > kept_g_boxes[:, 1])
                kept_g_boxes = kept_g_boxes[valid]
                kept_g_scores = kept_g_scores[valid]
                kept_g_masks = kept_g_masks[valid]

                if kept_g_boxes.numel() > 0:
                    g_nms = _box_nms(kept_g_boxes, kept_g_scores, iou_threshold=0.5)
                    accepted_boxes_list.append(kept_g_boxes[g_nms])
                    accepted_scores_list.append(kept_g_scores[g_nms])
                    accepted_masks_list.append(kept_g_masks[g_nms])

            # Stage 2: 2D Overlapping Tiling
            tile_cand_boxes = []
            tile_cand_scores = []
            tile_cand_masks = []

            if tiling and (height > SAM3_WORKING_SIZE or width > SAM3_WORKING_SIZE):
                for y0, y1, x0, x1 in _generate_2d_tiles(height, width, SAM3_WORKING_SIZE, overlap_ratio=0.5):
                    th, tw = y1 - y0, x1 - x0
                    tile_crop = image[index:index + 1, y0:y1, x0:x1, :3]
                    tile_upscaled = comfy.utils.common_upscale(tile_crop.movedim(-1, 1), SAM3_WORKING_SIZE, SAM3_WORKING_SIZE, "bilinear", crop="disabled")
                    tile_frame = tile_upscaled.to(device=device, dtype=dtype)

                    tile_results = sam3_model(tile_frame, text_embeddings=embedding, text_mask=text_mask, threshold=threshold, orig_size=(th, tw))
                    t_boxes = tile_results["boxes"][0]
                    t_scores = tile_results["scores"][0].sigmoid()
                    t_masks = tile_results["masks"][0]
                    t_keep = t_scores > threshold

                    if t_keep.any():
                        kept_t_boxes = t_boxes[t_keep]
                        kept_t_scores = t_scores[t_keep]
                        kept_t_masks = t_masks[t_keep]

                        global_t_boxes = kept_t_boxes.clone()
                        global_t_boxes[:, 0] = (global_t_boxes[:, 0] + x0).clamp(min=0.0, max=float(width))
                        global_t_boxes[:, 1] = (global_t_boxes[:, 1] + y0).clamp(min=0.0, max=float(height))
                        global_t_boxes[:, 2] = (global_t_boxes[:, 2] + x0).clamp(min=0.0, max=float(width))
                        global_t_boxes[:, 3] = (global_t_boxes[:, 3] + y0).clamp(min=0.0, max=float(height))

                        full_coarse = torch.zeros(kept_t_masks.shape[0], height, width, device=device, dtype=dtype)
                        full_coarse[:, y0:y1, x0:x1] = kept_t_masks

                        tile_cand_boxes.append(global_t_boxes)
                        tile_cand_scores.append(kept_t_scores)
                        tile_cand_masks.append(full_coarse)

            # Stage 3: Strict Scale-Hierarchy Fusion
            if accepted_boxes_list:
                accepted_boxes = torch.cat(accepted_boxes_list, dim=0)
                accepted_scores = torch.cat(accepted_scores_list, dim=0)
                accepted_masks = torch.cat(accepted_masks_list, dim=0)
            else:
                accepted_boxes = torch.empty((0, 4), device=device, dtype=torch.float32)
                accepted_scores = torch.empty((0, ), device=device, dtype=torch.float32)
                accepted_masks = torch.empty((0, height, width), device=device, dtype=dtype)

            if tile_cand_boxes:
                raw_t_boxes = torch.cat(tile_cand_boxes, dim=0)
                raw_t_scores = torch.cat(tile_cand_scores, dim=0)
                raw_t_masks = torch.cat(tile_cand_masks, dim=0)

                t_nms = _box_nms(raw_t_boxes, raw_t_scores, iou_threshold=0.5)
                raw_t_boxes = raw_t_boxes[t_nms]
                raw_t_scores = raw_t_scores[t_nms]
                raw_t_masks = raw_t_masks[t_nms]

                if accepted_boxes.numel() > 0:
                    t_iou, t_ioa = _box_iou_matrix(raw_t_boxes, accepted_boxes)

                    novel_t_indices = []
                    for t_idx in range(len(raw_t_boxes)):
                        max_ioa = t_ioa[t_idx].max().item() if t_ioa.shape[1] > 0 else 0.0
                        max_iou = t_iou[t_idx].max().item() if t_iou.shape[1] > 0 else 0.0

                        if max_ioa > 0.25 or max_iou > 0.25:
                            best_g_idx = t_ioa[t_idx].argmax().item()
                            accepted_masks[best_g_idx] = (accepted_masks[best_g_idx] > 0) | (raw_t_masks[t_idx] > 0)
                        else:
                            novel_t_indices.append(t_idx)

                    if novel_t_indices:
                        novel_idx_tensor = torch.tensor(novel_t_indices, dtype=torch.long, device=device)
                        accepted_boxes = torch.cat([accepted_boxes, raw_t_boxes[novel_idx_tensor]], dim=0)
                        accepted_scores = torch.cat([accepted_scores, raw_t_scores[novel_idx_tensor]], dim=0)
                        accepted_masks = torch.cat([accepted_masks, raw_t_masks[novel_idx_tensor]], dim=0)
                else:
                    accepted_boxes = raw_t_boxes
                    accepted_scores = raw_t_scores
                    accepted_masks = raw_t_masks

            # Stage 4: Top-K, High-Res Refinement, and Border Gap Compensation at Original Scale
            if accepted_boxes.numel() > 0:
                final_order = accepted_scores.argsort(descending=True)[:max_detections]
                final_boxes = accepted_boxes[final_order].cpu()
                final_scores = accepted_scores[final_order].cpu()
                final_masks = accepted_masks[final_order]

                for box, score in zip(final_boxes, final_scores):
                    raw_dict = {"x": float(box[0]), "y": float(box[1]), "width": float(box[2] - box[0]), "height": float(box[3] - box[1]), "score": float(score)}
                    snapped_dict = _snap_box_to_borders(raw_dict, height, width, border_ratio=border_gap_fill)
                    bbox_dicts.append(snapped_dict)

                for mask, box in zip(final_masks, final_boxes):
                    refined_mask = _refine_mask_crop(sam3_model, image[index], mask, box, height, width, device, dtype, refine_iterations)
                    if border_gap_fill > 0.0:
                        refined_mask = _fill_border_proximity_gaps(refined_mask, border_ratio=border_gap_fill)
                    frame_masks.append(refined_mask)

        all_bboxes.append(bbox_dicts)
        if frame_masks:
            combined = torch.cat(frame_masks, dim=0)
            all_masks.append(combined if individual_masks else (combined > 0).any(dim=0).float())
        elif individual_masks:
            all_masks.append(torch.zeros(0, height, width, device=comfy.model_management.intermediate_device()))
        else:
            all_masks.append(torch.zeros(height, width, device=comfy.model_management.intermediate_device()))
        progress.update(1)

    intermediate_device = comfy.model_management.intermediate_device()
    masks = [m.to(intermediate_device) for m in all_masks]
    return (torch.cat(masks, dim=0) if individual_masks else torch.stack(masks), all_bboxes)


# Whisper helpers adapted from OpenAI Whisper (MIT).
WHISPER_SAMPLE_RATE = 16000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_CHUNK_LENGTH = 30
WHISPER_N_SAMPLES = WHISPER_SAMPLE_RATE * WHISPER_CHUNK_LENGTH
WHISPER_N_FRAMES = WHISPER_N_SAMPLES // WHISPER_HOP_LENGTH


def prepare_whisper_audio(audio):
    waveform = audio["waveform"]
    sample_rate = audio["sample_rate"]
    if waveform.ndim != 3 or min(waveform.shape) < 1:
        raise ValueError("Whisper expects AUDIO with shape [batch, channels, samples].")
    if sample_rate <= 0:
        raise ValueError("Whisper expects a positive audio sample rate.")
    mono = waveform.detach().to(dtype=torch.float32).mean(dim=1)
    if int(sample_rate) != WHISPER_SAMPLE_RATE:
        mono = torchaudio.functional.resample(mono, int(sample_rate), WHISPER_SAMPLE_RATE)
    return mono.contiguous()


def whisper_pad_or_trim(array, length=WHISPER_N_SAMPLES):
    array = array[..., :length]
    return F.pad(array, (0, length - array.shape[-1])) if array.shape[-1] < length else array


def whisper_log_mel_spectrogram(audio, n_mels=80, padding=0):
    if n_mels not in (80, 128):
        raise ValueError(f"Unsupported Whisper mel bins: {n_mels}")
    if padding:
        audio = F.pad(audio, (0, padding))
    window = torch.hann_window(WHISPER_N_FFT, device=audio.device, dtype=audio.dtype)
    stft = torch.stft(audio, WHISPER_N_FFT, WHISPER_HOP_LENGTH, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs().square()
    with np.load(load_whisper_asset_path("mel_filters.npz"), allow_pickle=False) as archive:
        filters = torch.from_numpy(archive[f"mel_{n_mels}"]).to(device=audio.device, dtype=audio.dtype)
    log_spec = (filters @ magnitudes).clamp(min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0


WHISPER_LANGUAGES = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
    "ko": "korean",
    "fr": "french",
    "ja": "japanese",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "ar": "arabic",
    "sv": "swedish",
    "it": "italian",
    "id": "indonesian",
    "hi": "hindi",
    "fi": "finnish",
    "vi": "vietnamese",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "th": "thai",
    "ur": "urdu",
    "hr": "croatian",
    "bg": "bulgarian",
    "lt": "lithuanian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "fa": "persian",
    "lv": "latvian",
    "bn": "bengali",
    "sr": "serbian",
    "az": "azerbaijani",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "ne": "nepali",
    "mn": "mongolian",
    "bs": "bosnian",
    "kk": "kazakh",
    "sq": "albanian",
    "sw": "swahili",
    "gl": "galician",
    "mr": "marathi",
    "pa": "punjabi",
    "si": "sinhala",
    "km": "khmer",
    "sn": "shona",
    "yo": "yoruba",
    "so": "somali",
    "af": "afrikaans",
    "oc": "occitan",
    "ka": "georgian",
    "be": "belarusian",
    "tg": "tajik",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "yi": "yiddish",
    "lo": "lao",
    "uz": "uzbek",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "tk": "turkmen",
    "nn": "nynorsk",
    "mt": "maltese",
    "sa": "sanskrit",
    "lb": "luxembourgish",
    "my": "myanmar",
    "bo": "tibetan",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "tt": "tatar",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "ba": "bashkir",
    "jw": "javanese",
    "yue": "cantonese",
}

WHISPER_LANGUAGE_TOKENS = tuple(f"<|{code}|>" for code in WHISPER_LANGUAGES)

# language code lookup by name, with a few language aliases
WHISPER_TO_LANGUAGE_CODE = {**{language: code for code, language in WHISPER_LANGUAGES.items()}, "burmese": "my", "valencian": "ca", "flemish": "nl", "haitian": "ht", "letzeburgesch": "lb", "pushto": "ps", "panjabi": "pa", "moldavian": "ro", "moldovan": "ro", "sinhalese": "si", "castilian": "es", "mandarin": "zh"}


@dataclass
class WhisperTokenizer:
    """Native tokenizer with upstream Unicode-aware word grouping."""

    def split_to_word_tokens(self, tokens: List[int]):
        if self.language in {"zh", "ja", "th", "lo", "my", "yue"}:
            # These languages don't typically use spaces, so it is difficult to split words
            # without morpheme analysis. Here, we instead split words at any
            # position where the tokens are decoded as valid unicode points
            return self.split_tokens_on_unicode(tokens)

        return self.split_tokens_on_spaces(tokens)

    def split_tokens_on_unicode(self, tokens: List[int]):
        decoded_full = self.decode_with_timestamps(tokens)
        replacement_char = "\ufffd"

        words = []
        word_tokens = []
        current_tokens = []
        unicode_offset = 0

        for token in tokens:
            current_tokens.append(token)
            decoded = self.decode_with_timestamps(current_tokens)

            if replacement_char not in decoded or decoded_full[unicode_offset + decoded.index(replacement_char)] == replacement_char:
                words.append(decoded)
                word_tokens.append(current_tokens)
                current_tokens = []
                unicode_offset += len(decoded)

        return words, word_tokens

    def split_tokens_on_spaces(self, tokens: List[int]):
        subwords, subword_tokens_list = self.split_tokens_on_unicode(tokens)
        words = []
        word_tokens = []

        for subword, subword_tokens in zip(subwords, subword_tokens_list):
            special = subword_tokens[0] >= self.eot
            with_space = subword.startswith(" ")
            punctuation = subword.strip() in string.punctuation
            if special or with_space or punctuation or len(words) == 0:
                words.append(subword)
                word_tokens.append(subword_tokens)
            else:
                words[-1] = words[-1] + subword
                word_tokens[-1].extend(subword_tokens)

        return words, word_tokens

    encoding: "tiktoken.Encoding"
    num_languages: int
    language: Optional[str] = None
    task: Optional[str] = None
    sot_sequence: Tuple[int] = ()
    special_tokens: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        for special in self.encoding.special_tokens_set:
            special_token = self.encoding.encode_single_token(special)
            self.special_tokens[special] = special_token

        sot: int = self.special_tokens["<|startoftranscript|>"]
        translate: int = self.special_tokens["<|translate|>"]
        transcribe: int = self.special_tokens["<|transcribe|>"]

        sot_sequence = [sot]
        if self.language is not None:
            sot_sequence.append(self.to_language_token(self.language))
        if self.task is not None:
            task_token: int = transcribe if self.task == "transcribe" else translate
            sot_sequence.append(task_token)

        self.sot_sequence = tuple(sot_sequence)

    def encode(self, text, **kwargs):
        return self.encoding.encode(text, **kwargs)

    def decode(self, token_ids: List[int], **kwargs) -> str:
        token_ids = [t for t in token_ids if t < self.timestamp_begin]
        return self.encoding.decode(token_ids, **kwargs)

    def decode_with_timestamps(self, token_ids: List[int], **kwargs) -> str:
        """
        Timestamp tokens are above other special tokens' id range and are ignored by `decode()`.
        This method decodes given tokens with timestamps tokens annotated, e.g. "<|1.08|>".
        """
        return self.encoding.decode(token_ids, **kwargs)

    @cached_property
    def eot(self) -> int:
        return self.encoding.eot_token

    @cached_property
    def transcribe(self) -> int:
        return self.special_tokens["<|transcribe|>"]

    @cached_property
    def translate(self) -> int:
        return self.special_tokens["<|translate|>"]

    @cached_property
    def sot(self) -> int:
        return self.special_tokens["<|startoftranscript|>"]

    @cached_property
    def sot_lm(self) -> int:
        return self.special_tokens["<|startoflm|>"]

    @cached_property
    def sot_prev(self) -> int:
        return self.special_tokens["<|startofprev|>"]

    @cached_property
    def no_speech(self) -> int:
        return self.special_tokens["<|nospeech|>"]

    @cached_property
    def no_timestamps(self) -> int:
        return self.special_tokens["<|notimestamps|>"]

    @cached_property
    def timestamp_begin(self) -> int:
        return self.special_tokens["<|0.00|>"]

    @cached_property
    def language_token(self) -> int:
        """Returns the token id corresponding to the value of the `language` field"""
        if self.language is None:
            raise ValueError("This tokenizer does not have language token configured")

        return self.to_language_token(self.language)

    def to_language_token(self, language):
        if language in WHISPER_LANGUAGES and (token := self.special_tokens.get(f"<|{language}|>", None)):
            return token

        raise KeyError(f"Language {language} not found in tokenizer.")

    @cached_property
    def all_language_tokens(self) -> Tuple[int]:
        result = []
        for token, token_id in self.special_tokens.items():
            if token.strip("<|>") in WHISPER_LANGUAGES:
                result.append(token_id)
        return tuple(result)[:self.num_languages]

    @cached_property
    def all_language_codes(self) -> Tuple[str]:
        return tuple(self.decode([_l]).strip("<|>") for _l in self.all_language_tokens)

    @cached_property
    def sot_sequence_including_notimestamps(self) -> Tuple[int]:
        return tuple(list(self.sot_sequence) + [self.no_timestamps])

    @cached_property
    def non_speech_tokens(self) -> Tuple[int]:
        """
        Returns the list of tokens to suppress in order to avoid any speaker tags or non-speech
        annotations, to prevent sampling texts that are not actually spoken in the audio, e.g.

        - ♪♪♪
        - ( SPEAKING FOREIGN LANGUAGE )
        - [DAVID] Hey there,

        keeping basic punctuations like commas, periods, question marks, exclamation points, etc.
        """
        symbols = list('"#()*+/:;<=>@[\\]^_`{|}~「」『』')
        symbols += "<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪".split()

        # symbols that may be a single token or multiple tokens depending on the tokenizer.
        # In case they're multiple tokens, suppress the first token, which is safe because:
        # These are between U+2640 and U+267F miscellaneous symbols that are okay to suppress
        # in generations, and in the 3-byte UTF-8 representation they share the first two bytes.
        miscellaneous = set("♩♪♫♬♭♮♯")
        assert all(0x2640 <= ord(c) <= 0x267F for c in miscellaneous)

        # allow hyphens "-" and single quotes "'" between words, but not at the beginning of a word
        result = {self.encoding.encode(" -")[0], self.encoding.encode(" '")[0]}
        for symbol in symbols + list(miscellaneous):
            for tokens in [self.encoding.encode(symbol), self.encoding.encode(" " + symbol)]:
                if len(tokens) == 1 or symbol in miscellaneous:
                    result.add(tokens[0])

        return tuple(sorted(result))


@lru_cache(maxsize=None)
def whisper_get_encoding(name: str = "gpt2", num_languages: int = 99):
    if tiktoken is None:
        raise RuntimeError("Whisper requires tiktoken. Install tiktoken in ComfyUI's Python environment and restart ComfyUI.")
    vocab_path = load_whisper_asset_path(f"{name}.tiktoken")
    with open(vocab_path, encoding="utf-8") as vocab_file:
        ranks = {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in vocab_file if line)}
    n_vocab = len(ranks)
    special_tokens = {}

    specials = ["<|endoftext|>", "<|startoftranscript|>", *WHISPER_LANGUAGE_TOKENS[:num_languages], "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>", *[f"<|{i * 0.02:.2f}|>" for i in range(1501)]]

    for token in specials:
        special_tokens[token] = n_vocab
        n_vocab += 1

    return tiktoken.Encoding(name=os.path.basename(vocab_path), explicit_n_vocab=n_vocab, pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""", mergeable_ranks=ranks, special_tokens=special_tokens)


@lru_cache(maxsize=None)
def whisper_get_tokenizer(
    multilingual: bool,
    *,
    num_languages: int = 99,
    language: Optional[str] = None,
    task: Optional[str] = None,  # Literal["transcribe", "translate", None]
) -> WhisperTokenizer:
    if language is not None:
        language = language.lower()
        if language not in WHISPER_LANGUAGES:
            if language in WHISPER_TO_LANGUAGE_CODE:
                language = WHISPER_TO_LANGUAGE_CODE[language]
            else:
                raise ValueError(f"Unsupported language: {language}")

    if multilingual:
        encoding_name = "multilingual"
        language = language or "en"
        task = task or "transcribe"
    else:
        encoding_name = "gpt2"
        language = None
        task = None

    encoding = whisper_get_encoding(name=encoding_name, num_languages=num_languages)

    return WhisperTokenizer(encoding=encoding, num_languages=num_languages, language=language, task=task)


def whisper_compression_ratio(text):
    encoded = text.encode("utf-8")
    return len(encoded) / len(zlib.compress(encoded))


def detect_whisper_language(model: "Whisper", mel: Tensor, tokenizer: WhisperTokenizer = None) -> Tuple[Tensor, List[dict]]:
    """
    Detect the spoken language in the audio, and return them as list of strings, along with the ids
    of the most probable language tokens and the probability distribution over all language tokens.
    This is performed outside the main decode loop in order to not interfere with kv-caching.

    Returns
    -------
    language_tokens : Tensor, shape = (n_audio,)
        ids of the most probable language tokens, which appears after the startoftranscript token.
    language_probs : List[Dict[str, float]], length = n_audio
        list of dictionaries containing the probability distribution over all languages.
    """
    if tokenizer is None:
        tokenizer = whisper_get_tokenizer(model.is_multilingual, num_languages=model.num_languages)
    if tokenizer.language is None or tokenizer.language_token not in tokenizer.sot_sequence:
        raise ValueError("This model doesn't have language tokens so it can't perform lang id")

    single = mel.ndim == 2
    if single:
        mel = mel.unsqueeze(0)

    # skip encoder forward pass if already-encoded audio features were given
    if mel.shape[-2:] != (model.dims.n_audio_ctx, model.dims.n_audio_state):
        mel = model.encoder(mel)

    # forward pass using a single token, startoftranscript
    n_audio = mel.shape[0]
    x = torch.tensor([[tokenizer.sot]] * n_audio).to(mel.device)  # [n_audio, 1]
    logits = model.logits(x, mel)[:, 0]

    # collect detected languages; suppress all non-language tokens
    mask = torch.ones(logits.shape[-1], dtype=torch.bool)
    mask[list(tokenizer.all_language_tokens)] = False
    logits[:, mask] = -np.inf
    language_tokens = logits.argmax(dim=-1)
    language_token_probs = logits.softmax(dim=-1).cpu()
    language_probs = [{c: language_token_probs[i, j].item() for j, c in zip(tokenizer.all_language_tokens, tokenizer.all_language_codes)} for i in range(n_audio)]

    if single:
        language_tokens = language_tokens[0]
        language_probs = language_probs[0]

    return language_tokens, language_probs


@dataclass(frozen=True)
class WhisperDecodingOptions:
    # whether to perform X->X "transcribe" or X->English "translate"
    task: str = "transcribe"

    # language that the audio is in; uses detected language if None
    language: Optional[str] = None

    # sampling-related options
    temperature: float = 0.0
    sample_len: Optional[int] = None  # maximum number of tokens to sample
    best_of: Optional[int] = None  # number of independent sample trajectories, if t > 0
    beam_size: Optional[int] = None  # number of beams in beam search, if t == 0
    patience: Optional[float] = None  # patience in beam search (arxiv:2204.05424)

    # "alpha" in Google NMT, or None for length norm, when ranking generations
    # to select which to return among the beams or best-of-N samples
    length_penalty: Optional[float] = None

    # text or tokens to feed as the prompt or the prefix; for more info:
    # https://github.com/openai/whisper/discussions/117#discussioncomment-3727051
    prompt: Optional[Union[str, List[int]]] = None  # for the previous context
    prefix: Optional[Union[str, List[int]]] = None  # to prefix the current context

    # list of tokens ids (or comma-separated token ids) to suppress
    # "-1" will suppress a set of symbols as defined in `tokenizer.non_speech_tokens()`
    suppress_tokens: Optional[Union[str, Iterable[int]]] = "-1"
    suppress_blank: bool = True  # this will suppress blank outputs

    # timestamp sampling options
    without_timestamps: bool = False  # use <|notimestamps|> to sample text tokens only
    max_initial_timestamp: Optional[float] = 1.0

    # implementation details


@dataclass(frozen=True)
class WhisperDecodingResult:
    audio_features: Tensor
    language: str
    language_probs: Optional[Dict[str, float]] = None
    tokens: List[int] = field(default_factory=list)
    text: str = ""
    avg_logprob: float = np.nan
    no_speech_prob: float = np.nan
    temperature: float = np.nan
    compression_ratio: float = np.nan


class WhisperInference:

    def logits(self, tokens: Tensor, audio_features: Tensor) -> Tensor:
        """Perform a forward pass on the decoder and return per-token logits"""
        raise NotImplementedError

    def rearrange_kv_cache(self, source_indices) -> None:
        """Update the key-value cache according to the updated beams"""
        raise NotImplementedError

    def cleanup_caching(self) -> None:
        """Clean up any resources or hooks after decoding is finished"""
        pass


class WhisperPyTorchInference(WhisperInference):

    def __init__(self, model: "Whisper", initial_token_length: int):
        self.model: "Whisper" = model
        self.initial_token_length = initial_token_length
        self.kv_cache = {}
        self.hooks = []

        key_modules = [block.attn.key for block in self.model.decoder.blocks]
        value_modules = [block.attn.value for block in self.model.decoder.blocks]
        self.kv_modules = key_modules + value_modules

    def logits(self, tokens: Tensor, audio_features: Tensor) -> Tensor:
        if not self.kv_cache:
            self.kv_cache, self.hooks = self.model.install_kv_cache_hooks()

        if tokens.shape[-1] > self.initial_token_length:
            # only need to use the last token except in the first forward pass
            tokens = tokens[:, -1:]

        return self.model.decoder(tokens, audio_features, kv_cache=self.kv_cache)

    def cleanup_caching(self):
        for hook in self.hooks:
            hook.remove()

        self.kv_cache = {}
        self.hooks = []

    def rearrange_kv_cache(self, source_indices):
        if source_indices != list(range(len(source_indices))):
            for module in self.kv_modules:
                # update the key/value cache to contain the selected sequences
                self.kv_cache[module] = self.kv_cache[module][source_indices].detach()


class WhisperSequenceRanker:

    def rank(self, tokens: List[List[Tensor]], sum_logprobs: List[List[float]]) -> List[int]:
        """
        Given a list of groups of samples and their cumulative log probabilities,
        return the indices of the samples in each group to select as the final result
        """
        raise NotImplementedError


class WhisperMaximumLikelihoodRanker(WhisperSequenceRanker):
    """
    Select the sample with the highest log probabilities, penalized using either
    a simple length normalization or Google NMT paper's length penalty
    """

    def __init__(self, length_penalty: Optional[float]):
        self.length_penalty = length_penalty

    def rank(self, tokens: List[List[Tensor]], sum_logprobs: List[List[float]]):

        def scores(logprobs, lengths):
            result = []
            for logprob, length in zip(logprobs, lengths):
                if self.length_penalty is None:
                    penalty = length
                else:
                    # from the Google NMT paper
                    penalty = ((5 + length) / 6)**self.length_penalty
                result.append(logprob / penalty)
            return result

        # get the sequence with the highest score
        lengths = [[len(t) for t in s] for s in tokens]
        return [np.argmax(scores(p, l)) for p, l in zip(sum_logprobs, lengths)]


class WhisperTokenDecoder:

    def reset(self):
        """Initialize any stateful variables for decoding a new sequence"""

    def update(self, tokens: Tensor, logits: Tensor, sum_logprobs: Tensor) -> Tuple[Tensor, bool]:
        """Specify how to select the next token, based on the current trace and logits

        Parameters
        ----------
        tokens : Tensor, shape = (n_batch, current_sequence_length)
            all tokens in the context so far, including the prefix and sot_sequence tokens

        logits : Tensor, shape = (n_batch, vocab_size)
            per-token logits of the probability distribution at the current step

        sum_logprobs : Tensor, shape = (n_batch)
            cumulative log probabilities for each sequence

        Returns
        -------
        tokens : Tensor, shape = (n_batch, current_sequence_length + 1)
            the tokens, appended with the selected next token

        completed : bool
            True if all sequences has reached the end of text

        """
        raise NotImplementedError

    def finalize(self, tokens: Tensor, sum_logprobs: Tensor) -> Tuple[Sequence[Sequence[Tensor]], List[List[float]]]:
        """Finalize search and return the final candidate sequences

        Parameters
        ----------
        tokens : Tensor, shape = (n_audio, n_group, current_sequence_length)
            all tokens in the context so far, including the prefix and sot_sequence

        sum_logprobs : Tensor, shape = (n_audio, n_group)
            cumulative log probabilities for each sequence

        Returns
        -------
        tokens : Sequence[Sequence[Tensor]], length = n_audio
            sequence of Tensors containing candidate token sequences, for each audio input

        sum_logprobs : List[List[float]], length = n_audio
            sequence of cumulative log probabilities corresponding to the above

        """
        raise NotImplementedError


class WhisperGreedyDecoder(WhisperTokenDecoder):

    def __init__(self, temperature: float, eot: int):
        self.temperature = temperature
        self.eot = eot

    def update(self, tokens: Tensor, logits: Tensor, sum_logprobs: Tensor) -> Tuple[Tensor, bool]:
        if self.temperature == 0:
            next_tokens = logits.argmax(dim=-1)
        else:
            next_tokens = Categorical(logits=logits / self.temperature).sample()

        logprobs = F.log_softmax(logits.float(), dim=-1)
        current_logprobs = logprobs[torch.arange(logprobs.shape[0]), next_tokens]
        sum_logprobs += current_logprobs * (tokens[:, -1] != self.eot)

        next_tokens[tokens[:, -1] == self.eot] = self.eot
        tokens = torch.cat([tokens, next_tokens[:, None]], dim=-1)

        completed = (tokens[:, -1] == self.eot).all()
        return tokens, completed

    def finalize(self, tokens: Tensor, sum_logprobs: Tensor):
        # make sure each sequence has at least one EOT token at the end
        tokens = F.pad(tokens, (0, 1), value=self.eot)
        return tokens, sum_logprobs.tolist()


class WhisperBeamSearchDecoder(WhisperTokenDecoder):

    def __init__(self, beam_size: int, eot: int, inference: WhisperInference, patience: Optional[float] = None):
        self.beam_size = beam_size
        self.eot = eot
        self.inference = inference
        self.patience = patience or 1.0
        self.max_candidates: int = round(beam_size * self.patience)
        self.finished_sequences = None

        assert self.max_candidates > 0, f"Invalid beam size ({beam_size}) or patience ({patience})"

    def reset(self):
        self.finished_sequences = None

    def update(self, tokens: Tensor, logits: Tensor, sum_logprobs: Tensor) -> Tuple[Tensor, bool]:
        if tokens.shape[0] % self.beam_size != 0:
            raise ValueError(f"{tokens.shape}[0] % {self.beam_size} != 0")

        n_audio = tokens.shape[0] // self.beam_size
        if self.finished_sequences is None:  # for the first update
            self.finished_sequences = [{} for _ in range(n_audio)]

        logprobs = F.log_softmax(logits.float(), dim=-1)
        next_tokens, source_indices, finished_sequences = [], [], []
        for i in range(n_audio):
            scores, sources, finished = {}, {}, {}

            # STEP 1: calculate the cumulative log probabilities for possible candidates
            for j in range(self.beam_size):
                idx = i * self.beam_size + j
                prefix = tokens[idx].tolist()
                for logprob, token in zip(*logprobs[idx].topk(self.beam_size + 1)):
                    new_logprob = (sum_logprobs[idx] + logprob).item()
                    sequence = tuple(prefix + [token.item()])
                    scores[sequence] = new_logprob
                    sources[sequence] = idx

            # STEP 2: rank the candidates and keep the top beam_size sequences for each audio
            saved = 0
            for sequence in sorted(scores, key=scores.get, reverse=True):
                if sequence[-1] == self.eot:
                    finished[sequence] = scores[sequence]
                else:
                    sum_logprobs[len(next_tokens)] = scores[sequence]
                    next_tokens.append(sequence)
                    source_indices.append(sources[sequence])

                    saved += 1
                    if saved == self.beam_size:
                        break

            finished_sequences.append(finished)

        tokens = torch.tensor(next_tokens, device=tokens.device)
        self.inference.rearrange_kv_cache(source_indices)

        # add newly finished sequences to self.finished_sequences
        assert len(self.finished_sequences) == len(finished_sequences)
        for previously_finished, newly_finished in zip(self.finished_sequences, finished_sequences):
            for seq in sorted(newly_finished, key=newly_finished.get, reverse=True):
                if len(previously_finished) >= self.max_candidates:
                    break  # the candidate list is full
                previously_finished[seq] = newly_finished[seq]

        # mark as completed if all audio has enough number of samples
        completed = all(len(sequences) >= self.max_candidates for sequences in self.finished_sequences)
        return tokens, completed

    def finalize(self, preceding_tokens: Tensor, sum_logprobs: Tensor):
        # collect all finished sequences, including patience, and add unfinished ones if not enough
        sum_logprobs = sum_logprobs.cpu()
        for i, sequences in enumerate(self.finished_sequences):
            if len(sequences) < self.beam_size:  # when not enough sequences are finished
                for j in list(np.argsort(sum_logprobs[i]))[::-1]:
                    sequence = preceding_tokens[i, j].tolist() + [self.eot]
                    sequences[tuple(sequence)] = sum_logprobs[i][j].item()
                    if len(sequences) >= self.beam_size:
                        break

        tokens: List[List[Tensor]] = [[torch.tensor(seq) for seq in sequences.keys()] for sequences in self.finished_sequences]
        sum_logprobs: List[List[float]] = [list(sequences.values()) for sequences in self.finished_sequences]
        return tokens, sum_logprobs


class WhisperLogitFilter:

    def apply(self, logits: Tensor, tokens: Tensor) -> None:
        """Apply any filtering or masking to logits in-place

        Parameters
        ----------
        logits : Tensor, shape = (n_batch, vocab_size)
            per-token logits of the probability distribution at the current step

        tokens : Tensor, shape = (n_batch, current_sequence_length)
            all tokens in the context so far, including the prefix and sot_sequence tokens

        """
        raise NotImplementedError


class WhisperSuppressBlank(WhisperLogitFilter):

    def __init__(self, tokenizer: WhisperTokenizer, sample_begin: int):
        self.tokenizer = tokenizer
        self.sample_begin = sample_begin

    def apply(self, logits: Tensor, tokens: Tensor):
        if tokens.shape[1] == self.sample_begin:
            logits[:, self.tokenizer.encode(" ") + [self.tokenizer.eot]] = -np.inf


class WhisperSuppressTokens(WhisperLogitFilter):

    def __init__(self, suppress_tokens: Sequence[int]):
        self.suppress_tokens = list(suppress_tokens)

    def apply(self, logits: Tensor, tokens: Tensor):
        logits[:, self.suppress_tokens] = -np.inf


class WhisperApplyTimestampRules(WhisperLogitFilter):

    def __init__(self, tokenizer: WhisperTokenizer, sample_begin: int, max_initial_timestamp_index: Optional[int]):
        self.tokenizer = tokenizer
        self.sample_begin = sample_begin
        self.max_initial_timestamp_index = max_initial_timestamp_index

    def apply(self, logits: Tensor, tokens: Tensor):
        # suppress <|notimestamps|> which is handled by without_timestamps
        if self.tokenizer.no_timestamps is not None:
            logits[:, self.tokenizer.no_timestamps] = -np.inf

        # timestamps have to appear in pairs, except directly before EOT; mask logits accordingly
        for k in range(tokens.shape[0]):
            sampled_tokens = tokens[k, self.sample_begin:]
            seq = [t for t in sampled_tokens.tolist()]
            last_was_timestamp = len(seq) >= 1 and seq[-1] >= self.tokenizer.timestamp_begin
            penultimate_was_timestamp = len(seq) < 2 or seq[-2] >= self.tokenizer.timestamp_begin

            if last_was_timestamp:
                if penultimate_was_timestamp:  # has to be non-timestamp
                    logits[k, self.tokenizer.timestamp_begin:] = -np.inf
                else:  # cannot be normal text tokens
                    logits[k, :self.tokenizer.eot] = -np.inf

            timestamps = sampled_tokens[sampled_tokens.ge(self.tokenizer.timestamp_begin)]
            if timestamps.numel() > 0:
                # timestamps shouldn't decrease; forbid timestamp tokens smaller than the last
                # also force each segment to have a nonzero length, to prevent infinite looping
                if last_was_timestamp and not penultimate_was_timestamp:
                    timestamp_last = timestamps[-1]
                else:
                    timestamp_last = timestamps[-1] + 1
                logits[k, self.tokenizer.timestamp_begin:timestamp_last] = -np.inf

        if tokens.shape[1] == self.sample_begin:
            # suppress generating non-timestamp tokens at the beginning
            logits[:, :self.tokenizer.timestamp_begin] = -np.inf

            # apply the `max_initial_timestamp` option
            if self.max_initial_timestamp_index is not None:
                last_allowed = self.tokenizer.timestamp_begin + self.max_initial_timestamp_index
                logits[:, last_allowed + 1:] = -np.inf

        # if sum of probability over timestamps is above any other token, sample timestamp
        logprobs = F.log_softmax(logits.float(), dim=-1)
        for k in range(tokens.shape[0]):
            timestamp_logprob = logprobs[k, self.tokenizer.timestamp_begin:].logsumexp(dim=-1)
            max_text_token_logprob = logprobs[k, :self.tokenizer.timestamp_begin].max()
            if timestamp_logprob > max_text_token_logprob:
                logits[k, :self.tokenizer.timestamp_begin] = -np.inf


class WhisperDecodingTask:
    inference: WhisperInference
    sequence_ranker: WhisperSequenceRanker
    decoder: WhisperTokenDecoder
    logit_filters: List[WhisperLogitFilter]

    def __init__(self, model: "Whisper", options: WhisperDecodingOptions):
        self.model = model

        language = options.language or "en"
        tokenizer = whisper_get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language=language, task=options.task)
        self.tokenizer: WhisperTokenizer = tokenizer
        self.options: WhisperDecodingOptions = self._verify_options(options)

        self.n_group: int = options.beam_size or options.best_of or 1
        self.n_ctx: int = model.dims.n_text_ctx
        self.sample_len: int = options.sample_len or model.dims.n_text_ctx // 2

        self.sot_sequence: Tuple[int] = tokenizer.sot_sequence
        if self.options.without_timestamps:
            self.sot_sequence = tokenizer.sot_sequence_including_notimestamps

        self.initial_tokens: Tuple[int] = self._get_initial_tokens()
        self.sample_begin: int = len(self.initial_tokens)
        self.sot_index: int = self.initial_tokens.index(tokenizer.sot)

        # inference: implements the forward pass through the decoder, including kv caching
        self.inference = WhisperPyTorchInference(model, len(self.initial_tokens))

        # sequence ranker: implements how to rank a group of sampled sequences
        self.sequence_ranker = WhisperMaximumLikelihoodRanker(options.length_penalty)

        # decoder: implements how to select the next tokens, given the autoregressive distribution
        if options.beam_size is not None:
            self.decoder = WhisperBeamSearchDecoder(options.beam_size, tokenizer.eot, self.inference, options.patience)
        else:
            self.decoder = WhisperGreedyDecoder(options.temperature, tokenizer.eot)

        # logit filters: applies various rules to suppress or penalize certain tokens
        self.logit_filters = []
        if self.options.suppress_blank:
            self.logit_filters.append(WhisperSuppressBlank(self.tokenizer, self.sample_begin))
        if self.options.suppress_tokens:
            self.logit_filters.append(WhisperSuppressTokens(self._get_suppress_tokens()))
        if not options.without_timestamps:
            precision = WHISPER_CHUNK_LENGTH / model.dims.n_audio_ctx  # usually 0.02 seconds
            max_initial_timestamp_index = None
            if options.max_initial_timestamp:
                max_initial_timestamp_index = round(self.options.max_initial_timestamp / precision)
            self.logit_filters.append(WhisperApplyTimestampRules(tokenizer, self.sample_begin, max_initial_timestamp_index))

    def _verify_options(self, options: WhisperDecodingOptions) -> WhisperDecodingOptions:
        if options.beam_size is not None and options.best_of is not None:
            raise ValueError("beam_size and best_of can't be given together")
        if options.temperature == 0:
            if options.best_of is not None:
                raise ValueError("best_of with greedy sampling (T=0) is not compatible")
        if options.patience is not None and options.beam_size is None:
            raise ValueError("patience requires beam_size to be given")
        if options.length_penalty is not None and not (0 <= options.length_penalty <= 1):
            raise ValueError("length_penalty (alpha) should be a value between 0 and 1")

        return options

    def _get_initial_tokens(self) -> Tuple[int]:
        tokens = list(self.sot_sequence)

        if prefix := self.options.prefix:
            prefix_tokens = self.tokenizer.encode(" " + prefix.strip()) if isinstance(prefix, str) else prefix
            if self.sample_len is not None:
                max_prefix_len = self.n_ctx // 2 - self.sample_len
                prefix_tokens = prefix_tokens[-max_prefix_len:]
            tokens = tokens + prefix_tokens

        if prompt := self.options.prompt:
            prompt_tokens = self.tokenizer.encode(" " + prompt.strip()) if isinstance(prompt, str) else prompt
            tokens = [self.tokenizer.sot_prev] + prompt_tokens[-(self.n_ctx // 2 - 1):] + tokens

        return tuple(tokens)

    def _get_suppress_tokens(self) -> Tuple[int]:
        suppress_tokens = self.options.suppress_tokens

        if isinstance(suppress_tokens, str):
            suppress_tokens = [int(t) for t in suppress_tokens.split(",")]

        if -1 in suppress_tokens:
            suppress_tokens = [t for t in suppress_tokens if t >= 0]
            suppress_tokens.extend(self.tokenizer.non_speech_tokens)
        elif suppress_tokens is None or len(suppress_tokens) == 0:
            suppress_tokens = []  # interpret empty string as an empty list
        else:
            assert isinstance(suppress_tokens, list), "suppress_tokens must be a list"

        suppress_tokens.extend([self.tokenizer.transcribe, self.tokenizer.translate, self.tokenizer.sot, self.tokenizer.sot_prev, self.tokenizer.sot_lm])
        if self.tokenizer.no_speech is not None:
            # no-speech probability is collected separately
            suppress_tokens.append(self.tokenizer.no_speech)

        return tuple(sorted(set(suppress_tokens)))

    def _get_audio_features(self, mel: Tensor):
        mel = mel.to(dtype=self.model.compute_dtype)

        if mel.shape[-2:] == (self.model.dims.n_audio_ctx, self.model.dims.n_audio_state):
            # encoded audio features are given; skip audio encoding
            audio_features = mel
        else:
            audio_features = self.model.encoder(mel)

        if audio_features.dtype != self.model.compute_dtype:
            raise TypeError(f"audio_features has an incorrect dtype: {audio_features.dtype}")

        return audio_features

    def _detect_language(self, audio_features: Tensor, tokens: Tensor):
        languages = [self.options.language] * audio_features.shape[0]
        lang_probs = None

        if self.options.language is None or self.options.task == "lang_id":
            lang_tokens, lang_probs = detect_whisper_language(self.model, audio_features, self.tokenizer)
            languages = [max(probs, key=probs.get) for probs in lang_probs]
            if self.options.language is None:
                tokens[:, self.sot_index + 1] = lang_tokens  # write language tokens

        return languages, lang_probs

    def _main_loop(self, audio_features: Tensor, tokens: Tensor):
        n_batch = tokens.shape[0]
        sum_logprobs: Tensor = torch.zeros(n_batch, device=audio_features.device)
        no_speech_probs = [np.nan] * n_batch

        try:
            for i in range(self.sample_len):
                throw_exception_if_processing_interrupted()
                logits = self.inference.logits(tokens, audio_features)

                if i == 0 and self.tokenizer.no_speech is not None:  # save no_speech_probs
                    probs_at_sot = logits[:, self.sot_index].float().softmax(dim=-1)
                    no_speech_probs = probs_at_sot[:, self.tokenizer.no_speech].tolist()

                # now we need to consider the logits at the last token only
                logits = logits[:, -1]

                # apply the logit filters, e.g. for suppressing or applying penalty to
                for logit_filter in self.logit_filters:
                    logit_filter.apply(logits, tokens)

                # expand the tokens tensor with the selected next tokens
                tokens, completed = self.decoder.update(tokens, logits, sum_logprobs)

                if completed or tokens.shape[-1] > self.n_ctx:
                    break
        finally:
            self.inference.cleanup_caching()

        return tokens, sum_logprobs, no_speech_probs

    def run(self, mel: Tensor) -> List[WhisperDecodingResult]:
        self.decoder.reset()
        tokenizer: WhisperTokenizer = self.tokenizer
        n_audio: int = mel.shape[0]

        audio_features: Tensor = self._get_audio_features(mel)  # encoder forward pass
        tokens: Tensor = torch.tensor([self.initial_tokens]).repeat(n_audio, 1)

        # detect language if requested, overwriting the language token
        languages, language_probs = self._detect_language(audio_features, tokens)
        if self.options.task == "lang_id":
            return [WhisperDecodingResult(audio_features=features, language=language, language_probs=probs) for features, language, probs in zip(audio_features, languages, language_probs)]

        # repeat text tensors by the group size, for beam search or best-of-n sampling
        tokens = tokens.repeat_interleave(self.n_group, dim=0).to(audio_features.device)

        # call the main sampling loop
        tokens, sum_logprobs, no_speech_probs = self._main_loop(audio_features, tokens)

        # reshape the tensors to have (n_audio, n_group) as the first two dimensions
        audio_features = audio_features[::self.n_group]
        no_speech_probs = no_speech_probs[::self.n_group]
        assert audio_features.shape[0] == len(no_speech_probs) == n_audio

        tokens = tokens.reshape(n_audio, self.n_group, -1)
        sum_logprobs = sum_logprobs.reshape(n_audio, self.n_group)

        # get the final candidates for each group, and slice between the first sampled token and EOT
        tokens, sum_logprobs = self.decoder.finalize(tokens, sum_logprobs)
        tokens: List[List[Tensor]] = [[t[self.sample_begin:(t == tokenizer.eot).nonzero()[0, 0]] for t in s] for s in tokens]

        # select the top-ranked sample in each group
        selected = self.sequence_ranker.rank(tokens, sum_logprobs)
        tokens: List[List[int]] = [t[i].tolist() for i, t in zip(selected, tokens)]
        texts: List[str] = [tokenizer.decode(t).strip() for t in tokens]

        sum_logprobs: List[float] = [lp[i] for i, lp in zip(selected, sum_logprobs)]
        avg_logprobs: List[float] = [lp / (len(t) + 1) for t, lp in zip(tokens, sum_logprobs)]

        fields = (texts, languages, tokens, audio_features, avg_logprobs, no_speech_probs)
        if len(set(map(len, fields))) != 1:
            raise RuntimeError(f"inconsistent result lengths: {list(map(len, fields))}")

        return [WhisperDecodingResult(audio_features=features, language=language, tokens=tokens, text=text, avg_logprob=avg_logprob, no_speech_prob=no_speech_prob, temperature=self.options.temperature, compression_ratio=whisper_compression_ratio(text)) for text, language, tokens, features, avg_logprob, no_speech_prob in zip(*fields)]


def decode_whisper(model: "Whisper", mel: Tensor, options: WhisperDecodingOptions = WhisperDecodingOptions(), **kwargs) -> Union[WhisperDecodingResult, List[WhisperDecodingResult]]:
    """
    Performs decoding of 30-second audio segment(s), provided as Mel spectrogram(s).

    Parameters
    ----------
    model: Whisper
        the Whisper model instance

    mel: torch.Tensor, shape = (80, 3000) or (*, 80, 3000)
        A tensor containing the Mel spectrogram(s)

    options: WhisperDecodingOptions
        A dataclass that contains all necessary options for decoding 30-second segments

    Returns
    -------
    result: Union[WhisperDecodingResult, List[WhisperDecodingResult]]
        The result(s) of decoding contained in `WhisperDecodingResult` dataclass instance(s)
    """
    if single := mel.ndim == 2:
        mel = mel.unsqueeze(0)

    if kwargs:
        options = replace(options, **kwargs)

    result = WhisperDecodingTask(model, options).run(mel)

    return result[0] if single else result


WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v2", "large-v3")
WHISPER_REPO = "silveroxides/ComfyUI-UtilsCollection-Models"


def register_whisper_paths():
    folder_paths.add_model_folder_path("whisper", os.path.join(folder_paths.models_dir, "whisper"))
    paths, extensions = folder_paths.folder_names_and_paths["whisper"]
    folder_paths.folder_names_and_paths["whisper"] = (paths, extensions | {".safetensors", ".tiktoken", ".npz", ".dict"})


def load_whisper_asset_path(filename: str) -> str:
    register_whisper_paths()
    return download_huggingface_model("whisper", filename, WHISPER_REPO, f"audio/whisper/{filename}")


def load_whisper_model(model_name):
    if model_name not in WHISPER_MODELS:
        raise ValueError(f"Unknown Whisper model: {model_name}")
    path = load_whisper_asset_path(f"{model_name}.safetensors")
    return load_whisper_safetensors(path, model_name)


def whisper_dimensions(metadata, model_name):
    if metadata.get("architecture") != "openai-whisper" or metadata.get("official_model") != model_name:
        raise ValueError(f"Expected native Whisper {model_name} checkpoint metadata.")
    dimensions = json.loads(metadata["dims"])
    if set(dimensions) != {field.name for field in fields(ModelDimensions)} or any(type(value) is not int or value <= 0 for value in dimensions.values()):
        raise ValueError("Invalid Whisper dimensions metadata.")
    dims = ModelDimensions(**dimensions)
    state, heads, layers = {"tiny": (384, 6, 4), "base": (512, 8, 6), "small": (768, 12, 12), "medium": (1024, 16, 24), "large-v2": (1280, 20, 32), "large-v3": (1280, 20, 32)}[model_name]
    expected = ModelDimensions(128 if model_name == "large-v3" else 80, 1500, state, heads, layers, 51866 if model_name == "large-v3" else 51865, 448, state, heads, layers)
    if dims != expected:
        raise ValueError(f"Checkpoint dimensions do not match Whisper {model_name}.")
    return dims


def load_whisper_safetensors(path, model_name):
    handler = MemoryEfficientSafeOpen(str(path), low_memory=True)
    try:
        dims = whisper_dimensions(handler.metadata() or {}, model_name)
        # Meta construction avoids an additional full-sized allocation before UEL streaming.
        with torch.device("meta"):
            model = Whisper(dims)
        model.alignment_heads = alignment_heads(model_name, dims)
        expected = dict(model.state_dict())
        for name, module in model.named_modules():
            if isinstance(module, comfy.ops.disable_weight_init.Linear) and module.weight is None:
                expected[f"{name}.weight"] = torch.empty((module.out_features, module.in_features), device="meta")
                if module.comfy_need_lazy_init_bias:
                    expected[f"{name}.bias"] = torch.empty(module.out_features, device="meta")
        actual_keys = set(handler.keys())
        if actual_keys != set(expected):
            raise ValueError(f"Invalid Whisper checkpoint keys: missing={sorted(set(expected) - actual_keys)[:10]}, unexpected={sorted(actual_keys - set(expected))[:10]}")
        for name, tensor in expected.items():
            if tuple(handler.get_shape(name)) != tuple(tensor.shape) or handler.get_dtype(name) not in (torch.float32, torch.float16, torch.bfloat16):
                raise ValueError(f"Invalid Whisper checkpoint tensor: {name}")
        stream = handler.async_stream(list(expected), batch_size=1, prefetch_batches=1, pin_memory=False)
        consumed = set()
        try:
            for batch in stream:
                comfy.model_management.throw_exception_if_processing_interrupted()
                for name, tensor in batch:
                    comfy.utils.set_attr_param(model, name, tensor)
                    handler.mark_processed(name)
                    consumed.add(name)
        finally:
            stream.close()
        if consumed != set(expected):
            raise RuntimeError("Incomplete Whisper checkpoint stream.")
    finally:
        handler.close()
    offload_device = comfy.model_management.unet_offload_device()
    model.decoder.mask = torch.full((dims.n_text_ctx, dims.n_text_ctx), -torch.inf, device=offload_device).triu_(1)
    load_device = comfy.model_management.get_torch_device()
    model.compute_dtype = comfy.model_management.unet_dtype(load_device, model_params=sum(t.numel() for t in expected.values()), supported_dtypes=[torch.float16, torch.float32])
    model.device = offload_device
    model.train(False).to(offload_device)
    return comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device)


def _is_prompted_silent_tail(result, prompt, logprob_threshold=-1.0):
    if not prompt:
        return False
    compression_ratio = getattr(result, "compression_ratio", 1.0)
    if result.no_speech_prob > 0.35 and result.avg_logprob <= logprob_threshold:
        return True
    return result.no_speech_prob > 0.25 and compression_ratio > 2.4


def whisper_decode_with_fallback(model, mel, language, task, prompt, *, no_speech_threshold=0.6, logprob_threshold=-1.0, compression_ratio_threshold=2.4):
    for temperature in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        comfy.model_management.throw_exception_if_processing_interrupted()
        result = decode_whisper(model, mel, WhisperDecodingOptions(language=language, task=task, prompt=prompt, temperature=temperature))
        needs_fallback = result.compression_ratio > compression_ratio_threshold or result.avg_logprob < logprob_threshold
        if no_speech_threshold is not None and result.no_speech_prob > no_speech_threshold and result.avg_logprob <= logprob_threshold:
            needs_fallback = False
        elif _is_prompted_silent_tail(result, prompt, logprob_threshold=logprob_threshold):
            needs_fallback = False
        if not needs_fallback:
            break
    return result


def transcribe_whisper(model, waveform, task, language, word_timestamps=False, *, silence_filter=True, no_speech_threshold=0.6, hallucination_silence_threshold=2.0, condition_on_previous_text=False):
    total_duration = waveform.shape[-1] / WHISPER_SAMPLE_RATE
    if silence_filter:
        regions, speech_mask = detect_whisper_speech_regions(waveform, sample_rate=WHISPER_SAMPLE_RATE)
    else:
        regions = [(0, waveform.shape[-1])] if waveform.shape[-1] > 0 else []
        speech_mask = torch.zeros(0, dtype=torch.bool)
    if not regions:
        return {"text": "", "segments": [], "language": language}

    region_mels = []
    for region_start, region_end in regions:
        region_mel = whisper_log_mel_spectrogram(waveform[..., region_start:region_end], model.dims.n_mels, padding=WHISPER_N_SAMPLES)
        region_mels.append((region_start, region_end, region_mel))

    if language == "auto":
        first_window = whisper_pad_or_trim(region_mels[0][2], WHISPER_N_FRAMES).to(device=model.device, dtype=model.compute_dtype)
        _, probabilities = detect_whisper_language(model, first_window)
        language = max(probabilities, key=probabilities.get)
    tokenizer = whisper_get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language=language, task=task)
    input_stride = WHISPER_N_FRAMES // model.dims.n_audio_ctx
    time_precision = input_stride * WHISPER_HOP_LENGTH / WHISPER_SAMPLE_RATE
    logprob_threshold = -1.0
    hal_threshold = hallucination_silence_threshold if (word_timestamps and hallucination_silence_threshold is not None and hallucination_silence_threshold > 0.0) else None
    all_tokens, segments = [], []
    total_frames = sum(max(0, m.shape[-1] - WHISPER_N_FRAMES) for _, _, m in region_mels)
    progress = comfy.utils.ProgressBar(max(1, total_frames))
    completed_frames = 0

    for region_start, region_end, mel in region_mels:
        content_frames = mel.shape[-1] - WHISPER_N_FRAMES
        if content_frames <= 0:
            continue
        region_offset = region_start / WHISPER_SAMPLE_RATE
        region_duration = (region_end - region_start) / WHISPER_SAMPLE_RATE
        seek = 0
        prompt_reset_since = len(all_tokens)
        last_speech_timestamp = 0.0
        while seek < content_frames:
            comfy.model_management.throw_exception_if_processing_interrupted()
            previous_seek = seek
            time_offset = seek * WHISPER_HOP_LENGTH / WHISPER_SAMPLE_RATE
            segment_size = min(WHISPER_N_FRAMES, content_frames - seek)
            window_duration = segment_size * WHISPER_HOP_LENGTH / WHISPER_SAMPLE_RATE
            window_end_time = time_offset + window_duration
            window = whisper_pad_or_trim(mel[:, seek:seek + segment_size], WHISPER_N_FRAMES).to(device=model.device, dtype=model.compute_dtype)
            prompt = all_tokens[prompt_reset_since:] if condition_on_previous_text else []
            if no_speech_threshold == 0.6:
                result = whisper_decode_with_fallback(model, window, language, task, prompt)
            else:
                result = whisper_decode_with_fallback(model, window, language, task, prompt, no_speech_threshold=no_speech_threshold)
            is_silent = (no_speech_threshold is not None and result.no_speech_prob > no_speech_threshold and result.avg_logprob <= logprob_threshold) or _is_prompted_silent_tail(result, prompt, logprob_threshold=logprob_threshold)
            if is_silent:
                prompt_reset_since = len(all_tokens)
                seek += segment_size
                progress.update_absolute(min(total_frames, completed_frames + min(content_frames, seek)))
                continue

            tokens = result.tokens
            timestamps = [token >= tokenizer.timestamp_begin for token in tokens]
            single_timestamp_ending = timestamps[-2:] == [False, True]
            consecutive = [i + 1 for i in range(len(tokens) - 1) if timestamps[i] and timestamps[i + 1]]
            current_segments = []

            def add_segment(start, end, selected_tokens):
                text = tokenizer.decode([token for token in selected_tokens if token < tokenizer.eot])
                # Timestamp tokens may extend into the padded final window.
                start, end = min(start, region_duration), min(end, region_duration)
                if end <= start or not text.strip():
                    return
                current_segments.append({"start": start, "end": end, "text": text, "tokens": selected_tokens})

            if consecutive:
                if single_timestamp_ending:
                    consecutive.append(len(tokens))
                last_slice = 0
                for current_slice in consecutive:
                    selected = tokens[last_slice:current_slice]
                    add_segment(time_offset + (selected[0] - tokenizer.timestamp_begin) * time_precision, time_offset + (selected[-1] - tokenizer.timestamp_begin) * time_precision, selected)
                    last_slice = current_slice
                if single_timestamp_ending:
                    seek += segment_size
                else:
                    seek += (tokens[last_slice - 1] - tokenizer.timestamp_begin) * input_stride
            else:
                segment_duration = window_duration
                timestamp_values = [token for token in tokens if token >= tokenizer.timestamp_begin]
                if timestamp_values and timestamp_values[-1] != tokenizer.timestamp_begin:
                    segment_duration = (timestamp_values[-1] - tokenizer.timestamp_begin) * time_precision
                add_segment(time_offset, time_offset + segment_duration, tokens)
                seek += segment_size

            if word_timestamps and current_segments:
                add_word_timestamps(segments=current_segments, model=model, tokenizer=tokenizer, mel=window, num_frames=segment_size, last_speech_timestamp=last_speech_timestamp, time_offset=time_offset)
                for segment in current_segments:
                    for word in segment["words"]:
                        word["start"] = min(max(0.0, word["start"]), region_duration)
                        word["end"] = min(max(word["start"], word["end"]), region_duration)
                    segment["start"] = min(max(0.0, segment["start"]), region_duration)
                    segment["end"] = min(max(segment["start"], segment["end"]), region_duration)
                ends = [word["end"] for segment in current_segments for word in segment["words"]]
                if not single_timestamp_ending and ends and ends[-1] > time_offset:
                    seek = round(ends[-1] * WHISPER_SAMPLE_RATE / WHISPER_HOP_LENGTH)

                if hal_threshold is not None:
                    first_segment = next_words_segment(current_segments)
                    if first_segment is not None and is_segment_anomaly(first_segment):
                        gap = first_segment["start"] - time_offset
                        if gap > hal_threshold:
                            seek = max(previous_seek + 1, previous_seek + round(gap * WHISPER_SAMPLE_RATE / WHISPER_HOP_LENGTH))
                            progress.update_absolute(min(total_frames, completed_frames + min(content_frames, seek)))
                            continue

                    hal_last_end = last_speech_timestamp
                    for si, segment in enumerate(current_segments):
                        if not segment.get("words"):
                            continue
                        if is_segment_anomaly(segment):
                            next_segment = next_words_segment(current_segments[si + 1:])
                            hal_next_start = next_segment["words"][0]["start"] if next_segment is not None else window_end_time
                            silence_before = (segment["start"] - hal_last_end > hal_threshold or segment["start"] < hal_threshold or segment["start"] - time_offset < 2.0)
                            silence_after = (hal_next_start - segment["end"] > hal_threshold or is_segment_anomaly(next_segment) or window_end_time - segment["end"] < 2.0)
                            if silence_before and silence_after:
                                seek = max(
                                    previous_seek + 1,
                                    round(max(time_offset + 1.0, segment["start"]) * WHISPER_SAMPLE_RATE / WHISPER_HOP_LENGTH),
                                )
                                if region_duration - segment["end"] < hal_threshold:
                                    seek = content_frames
                                current_segments[si:] = []
                                break
                        hal_last_end = segment["end"]

                surviving_ends = [word["end"] for segment in current_segments for word in segment["words"]]
                if surviving_ends:
                    last_speech_timestamp = surviving_ends[-1]
            if seek <= previous_seek:
                raise RuntimeError("Whisper produced non-advancing timestamps; transcription cannot continue.")
            for segment in current_segments:
                segment["start"] = min(max(0.0, segment["start"] + region_offset), total_duration)
                segment["end"] = min(max(segment["start"], segment["end"] + region_offset), total_duration)
                if "words" in segment:
                    for word in segment["words"]:
                        word["start"] = min(max(0.0, word["start"] + region_offset), total_duration)
                        word["end"] = min(max(word["start"], word["end"] + region_offset), total_duration)
                all_tokens.extend(segment.pop("tokens"))
                segments.append(segment)
            if not condition_on_previous_text or result.temperature > 0.5:
                prompt_reset_since = len(all_tokens)
            progress.update_absolute(min(total_frames, completed_frames + min(content_frames, seek)))
        completed_frames += content_frames

    if silence_filter and word_timestamps and segments and speech_mask.numel() > 0:
        segments = prune_silent_tail_words(segments, speech_mask)
    text = "".join(segment["text"] for segment in segments) if segments else ""
    return {"text": text, "segments": segments, "language": language}


def reference_syllable_key(text):
    text = text.strip().lower().replace("’", "'").replace("‘", "'")
    while text and unicodedata.category(text[0]).startswith("P"):
        text = text[1:]
    while text and unicodedata.category(text[-1]).startswith("P"):
        text = text[:-1]
    return text


def reference_syllable_counts(keys):
    """Read only requested counts; differing pronunciation counts remain unknown."""
    counts = {}
    with Path(load_whisper_asset_path("cmudict.dict")).open(encoding="utf-8") as dictionary:
        for line in dictionary:
            entry, _, pronunciation = line.partition(" ")
            key = entry.split("(", 1)[0]
            if key not in keys:
                continue
            count = sum(phone[-1:] in ("0", "1", "2") for phone in pronunciation.split("#", 1)[0].split())
            if key not in counts:
                counts[key] = count
            elif counts[key] != count:
                counts[key] = None
    return counts


def partition_reference_phrase(words, counts):
    """Optimize whole-word groups without crossing a textual phrase boundary."""
    syllables = [counts.get(reference_syllable_key(word["word"])) for word in words]
    if not all(syllables):
        return [words]
    size = len(words)
    scores = [(0, 0, 0)] * (size + 1)
    ends = [size] * size
    for left in range(size - 1, -1, -1):
        total = 0
        best = None
        for right in range(left + 1, size + 1):
            total += syllables[right - 1]
            tail = scores[right]
            score = (tail[0] + max(4 - total, 0, total - 6), tail[1] + 1, tail[2] + (total - 5)**2)
            # Later ends win exact ties: the earliest group is longer.
            if best is None or score <= best:
                best, ends[left] = score, right
        scores[left] = best
    groups = []
    left = 0
    while left < size:
        right = ends[left]
        groups.append(words[left:right])
        left = right
    return groups


def format_reference_transcript_phrases(segments, language, timestamp_format="00.000s", duration=None):
    """Format word-timed phrases into syllable-partitioned timestamped lines."""
    phrases, phrase = [], []
    words_stream = []
    for segment in segments:
        if "words" in segment and segment["words"]:
            words_stream.extend(segment["words"])
        else:
            words_stream.append({"word": segment.get("text", ""), "start": segment.get("start", 0.0), "end": segment.get("end", 0.0)})
    for word in words_stream:
        text = word["word"].strip()
        if not text or (duration is not None and duration <= 0):
            continue
        if duration is not None and (float(word["end"]) < 0 or float(word["start"]) >= duration):
            continue
        first_letter = next((character for character in text if character.isalpha()), "")
        if phrase and first_letter.isupper():
            phrases.append(phrase)
            phrase = []
        phrase.append(word)
        ending = text.rstrip("\"'’”»›)]}）］｝」』】")
        single_capital_comma = len(phrase) == 1 and first_letter.isupper() and ending.endswith(tuple(",，、"))
        if ending.endswith(tuple(",，、.。!！?？")) and not single_capital_comma:
            phrases.append(phrase)
            phrase = []
    if phrase:
        phrases.append(phrase)
    counts = {}
    if phrases and language == "en":
        keys = {reference_syllable_key(word["word"]) for phrase in phrases for word in phrase}
        counts = reference_syllable_counts(keys)
    lines = []
    for phrase in phrases:
        for words in partition_reference_phrase(phrase, counts):
            start_raw = float(words[0]["start"])
            end_raw = float(words[-1]["end"])
            start_seconds = min(duration, max(0.0, start_raw)) if duration is not None else max(0.0, start_raw)
            end_seconds = min(duration, max(0.0, end_raw)) if duration is not None else max(0.0, end_raw)
            word_count = sum(any(character.isalnum() for character in word["word"]) for word in words)
            aligned_seconds = sum(max(0.0, (min(duration, float(word["end"])) if duration is not None else float(word["end"])) - (max(0.0, float(word["start"])) if duration is not None else float(word["start"]))) for word in words)
            # Gaps between words are pauses, not evidence of stretched speech.
            if aligned_seconds > word_count:
                continue
            start = format_video_timestamp(start_seconds, timestamp_format)
            end = format_video_timestamp(end_seconds, timestamp_format)
            text = "".join(word["word"].replace("\r", " ").replace("\n", " ") for word in words).strip()
            lines.append(f"[{start}–{end}] {text}")
    return "\n".join(lines)


def transcribe_reference_audio(whisper_model, source_audio, prepared_audio, timestamp_format, frame_count):
    """Return clip-relative speech lines; never transcribe synthetic no-track audio."""
    if whisper_model is None or source_audio is None:
        return ""
    waveform = source_audio.get("waveform")
    if waveform is None or waveform.numel() == 0:
        return ""
    _, segment_batches, languages = run_whisper(whisper_model, prepared_audio, "transcribe", "auto", word_timestamps=True)
    if len(segment_batches) != 1:
        raise ValueError("H3 reference transcription requires one audio recording.")
    segments = json.loads(segment_batches[0])
    duration = frame_count / 24
    return format_reference_transcript_phrases(segments, languages[0], timestamp_format=timestamp_format, duration=duration)


def run_whisper(patcher, audio, task, language, word_timestamps=False, *, silence_filter=True, no_speech_threshold=0.6, hallucination_silence_threshold=2.0, condition_on_previous_text=False):
    if tiktoken is None:
        raise RuntimeError("Whisper requires tiktoken. Install tiktoken in ComfyUI's Python environment and restart ComfyUI.")
    if task not in ("transcribe", "translate"):
        raise ValueError(f"Unknown Whisper task: {task}")
    if language != "auto" and language not in WHISPER_LANGUAGES:
        raise ValueError(f"Unknown Whisper language: {language}")
    if language != "auto" and WHISPER_LANGUAGE_TOKENS.index(f"<|{language}|>") >= patcher.model.num_languages:
        raise ValueError(f"Whisper checkpoint does not support language: {language}")
    extra_kwargs = {}
    if not silence_filter:
        extra_kwargs["silence_filter"] = silence_filter
    if no_speech_threshold != 0.6:
        extra_kwargs["no_speech_threshold"] = no_speech_threshold
    if hallucination_silence_threshold != 2.0:
        extra_kwargs["hallucination_silence_threshold"] = hallucination_silence_threshold
    if condition_on_previous_text:
        extra_kwargs["condition_on_previous_text"] = condition_on_previous_text
    recordings = prepare_whisper_audio(audio)
    comfy.model_management.load_models_gpu([patcher])
    transcripts, segments, languages = [], [], []
    for waveform in recordings:
        comfy.model_management.throw_exception_if_processing_interrupted()
        if word_timestamps:
            result = transcribe_whisper(patcher.model, waveform, task, language, word_timestamps=True, **extra_kwargs)
        else:
            result = transcribe_whisper(patcher.model, waveform, task, language, **extra_kwargs)
        transcripts.append(result["text"])
        segments.append(json.dumps(result["segments"], ensure_ascii=False))
        languages.append(result["language"])
    return transcripts, segments, languages


LATENT_UPSCALE_MODELS_FOLDER = "latent_upscale_models"
MINIMAX_H3_UPSCALER_PLACEHOLDER = "(place .safetensors models in models/latent_upscale_models)"


def get_minimax_h3_latent_upscale_model_names() -> list[str]:
    names = [name for name in folder_paths.get_filename_list(LATENT_UPSCALE_MODELS_FOLDER) if name.lower().endswith(".safetensors")]
    return names if names else [MINIMAX_H3_UPSCALER_PLACEHOLDER]


def _collect_expected_module_shapes(model: torch.nn.Module) -> tuple[dict[str, tuple[int, ...]], set[str]]:
    expected = {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}
    lazy_parameters: set[str] = set()
    for name, module in model.named_modules():
        if getattr(module, "weight", "present") is not None:
            continue
        prefix = f"{name}." if name else ""
        weight_shape: tuple[int, ...] | None = None
        bias_size: int | None = None
        if isinstance(module, torch.nn.Linear):
            weight_shape = (module.out_features, module.in_features)
            bias_size = module.out_features
        elif isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
            weight_shape = (module.out_channels, module.in_channels // module.groups, *module.kernel_size)
            bias_size = module.out_channels
        elif isinstance(module, torch.nn.GroupNorm):
            weight_shape = (module.num_channels, )
            bias_size = module.num_channels
        if weight_shape is not None:
            expected[prefix + "weight"] = weight_shape
            lazy_parameters.add(prefix + "weight")
            if getattr(module, "comfy_need_lazy_init_bias", False) and bias_size is not None:
                expected[prefix + "bias"] = (bias_size, )
                lazy_parameters.add(prefix + "bias")
    return expected, lazy_parameters


def _build_minimax_h3_latent_upscaler_from_header(handler: MemoryEfficientSafeOpen, key_to_raw: Mapping[str, str], model_name: str, model_dtype: torch.dtype) -> torch.nn.Module:
    if "resizer.conv_in.weight" in key_to_raw:
        conv_in_shape = tuple(handler.get_shape(key_to_raw["resizer.conv_in.weight"]))
        if len(conv_in_shape) != 4:
            raise ValueError(f"Expected 4D resizer.conv_in.weight in {model_name}, got shape {conv_in_shape}.")
        channels, in_channels = int(conv_in_shape[0]), int(conv_in_shape[1])
        if "resizer.conv_out.weight" in key_to_raw:
            out_ch = int(handler.get_shape(key_to_raw["resizer.conv_out.weight"])[0])
            if in_channels != out_ch:
                raise ValueError(f"Unsupported input/output channel mismatch ({in_channels} vs {out_ch}) in {model_name}.")
        in_blocks = max((int(m.group(1)) for k in key_to_raw if (m := re.match(r"^resizer\.in_blocks\.(\d+)\.", k))), default=-1) + 1
        out_blocks = max((int(m.group(1)) for k in key_to_raw if (m := re.match(r"^resizer\.out_blocks\.(\d+)\.", k))), default=-1) + 1
        if in_blocks < 1 or out_blocks < 1:
            raise ValueError(f"Missing resizer block weights in {model_name}.")
        emb_raw = key_to_raw.get("resizer.embed.linear.0.weight")
        if emb_raw is None:
            raise ValueError(f"Missing resizer.embed.linear.0.weight in {model_name}.")
        emb_shape = tuple(handler.get_shape(emb_raw))
        embed_dim, emb_in_dim = int(emb_shape[0]), int(emb_shape[1])
        if emb_in_dim == 96:
            dual_embed_freq, tier_dim = 16, 32
        elif emb_in_dim > 0 and emb_in_dim % 4 == 0:
            dual_embed_freq, tier_dim = emb_in_dim // 4, 0
        else:
            raise ValueError(f"Unsupported scale embedding input dimension {emb_in_dim} in {model_name}.")
        learned_ks = sorted({int(m.group(1)) for k in key_to_raw if (m := re.match(r"^resizer\.learned_up\.branches\.(\d+)\.", k))})
        if "temporal_blocks.0.dwconv.weight" in key_to_raw:
            temporal_every = 2
            temporal_kernel = int(handler.get_shape(key_to_raw["temporal_blocks.0.dwconv.weight"])[2])
        else:
            temporal_every = 0
            temporal_kernel = 5
        return MiniMaxH3LatentUpscaler2D(
            in_channels=in_channels,
            channels=channels,
            in_blocks=in_blocks,
            out_blocks=out_blocks,
            embed_dim=embed_dim,
            dual_embed_freq=dual_embed_freq,
            tier_dim=tier_dim,
            temporal_every=temporal_every,
            temporal_kernel=temporal_kernel,
            learned_upsample_ks=learned_ks,
            dtype=model_dtype,
            operations=comfy.ops.disable_weight_init,
        )

    if "conv_in.weight" in key_to_raw and "in_blocks.0.emb_layers.1.weight" in key_to_raw:
        conv_in_shape = tuple(handler.get_shape(key_to_raw["conv_in.weight"]))
        if len(conv_in_shape) == 5:
            from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler

            in_blocks = len({k.split(".")[1] for k in key_to_raw if k.startswith("in_blocks.") and ".in_layers." in k})
            out_blocks = len({k.split(".")[1] for k in key_to_raw if k.startswith("out_blocks.") and ".in_layers." in k})
            dw_raw = next((raw for k, raw in key_to_raw.items() if k.startswith("in_blocks.") and k.endswith(".dwconv.weight")), None)
            temporal_kernel = int(handler.get_shape(dw_raw)[2]) if dw_raw is not None else 5
            return MiniMaxH3LatentUpscaler(in_channels=int(conv_in_shape[1]), channels=int(conv_in_shape[0]), in_blocks=in_blocks, out_blocks=out_blocks, temporal_kernel=temporal_kernel, dtype=model_dtype, operations=comfy.ops.disable_weight_init)

    raise ValueError(f"Unsupported MiniMax H3 latent upscaler checkpoint in {model_name!r}. Expected a MiniMax H3 2D or 3D .safetensors upscaler.")


def load_minimax_h3_latent_upscale_model(model_name: str):
    cleaned = str(model_name or "").strip()
    if not cleaned or cleaned.startswith("(") or not cleaned.lower().endswith(".safetensors"):
        raise ValueError("MiniMax H3 Latent Upscale Loader requires a .safetensors checkpoint placed in models/latent_upscale_models.")
    model_path = folder_paths.get_full_path_or_raise(LATENT_UPSCALE_MODELS_FOLDER, cleaned)
    model_dtype = comfy.model_management.vae_dtype(allowed_dtypes=[torch.float16, torch.bfloat16, torch.float32])

    handler = MemoryEfficientSafeOpen(str(model_path), low_memory=True)
    try:
        raw_keys = list(handler.keys())
        has_prefix = any(k.startswith("upscaler.") for k in raw_keys)
        key_to_raw = {k[len("upscaler."):]: k for k in raw_keys if k.startswith("upscaler.")} if has_prefix else {k: k for k in raw_keys}
        model = _build_minimax_h3_latent_upscaler_from_header(handler, key_to_raw, cleaned, model_dtype)
        expected, lazy_parameters = _collect_expected_module_shapes(model)
        missing = sorted(set(expected) - set(key_to_raw))
        unexpected = sorted(set(key_to_raw) - set(expected))
        if missing or unexpected:
            raise ValueError(f"Checkpoint key mismatch in {cleaned}: missing ({len(missing)})={missing[:10]}, unexpected ({len(unexpected)})={unexpected[:10]}.")
        for logical_key, exp_shape in expected.items():
            actual_shape = tuple(handler.get_shape(key_to_raw[logical_key]))
            if actual_shape != exp_shape:
                raise ValueError(f"Checkpoint shape mismatch for {logical_key} in {cleaned}: expected {exp_shape}, got {actual_shape}.")

        ordered_logical = list(expected)
        ordered_raw = [key_to_raw[k] for k in ordered_logical]
        stream = handler.async_stream(ordered_raw, batch_size=1, prefetch_batches=1, pin_memory=False)
        consumed = 0
        try:
            for batch in stream:
                for raw_key, tensor in batch:
                    try:
                        if raw_key != ordered_raw[consumed]:
                            raise RuntimeError(f"Unexpected UEL stream key order: expected {ordered_raw[consumed]}, received {raw_key}.")
                        logical_key = ordered_logical[consumed]
                        if tensor.dtype == torch.float8_e4m3fn or (tensor.is_floating_point() and tensor.dtype != model_dtype):
                            tensor = tensor.to(dtype=model_dtype)
                        if logical_key in lazy_parameters:
                            comfy.utils.set_attr_param(model, logical_key, tensor)
                        else:
                            comfy.utils.copy_to_param(model, logical_key, tensor)
                        consumed += 1
                    finally:
                        handler.mark_processed(raw_key)
            if consumed != len(ordered_raw):
                raise RuntimeError(f"Incomplete UEL stream for {cleaned}: loaded {consumed} of {len(ordered_raw)} tensors.")
        finally:
            close_stream = getattr(stream, "close", None)
            if callable(close_stream):
                close_stream()
    finally:
        handler.close()

    model.train(False)
    comfy.model_management.archive_model_dtypes(model)
    offload_device = comfy.model_management.unet_offload_device()
    model.to(offload_device)
    return comfy.model_patcher.CoreModelPatcher(model, load_device=comfy.model_management.get_torch_device(), offload_device=offload_device)


def compute_minimax_h3_upscale_latent_hw(h_in: int, w_in: int, mode: Mapping[str, Any], align: int = 32, downsample: int = 16) -> tuple[int, int, float]:
    if h_in < 1 or w_in < 1:
        raise ValueError("Input latent spatial dimensions must be positive.")
    selected = str(mode.get("mode", "scale_by")).strip()
    if selected in ("scale_by", "scale by multiplier"):
        scale_val = float(mode.get("scale", 2.0))
        w_px = w_in * downsample * scale_val
        h_px = h_in * downsample * scale_val
        eff_scale = scale_val
    elif selected in ("dimensions", "target dimensions"):
        w_px = float(mode["width"])
        h_px = float(mode["height"])
        eff_scale = (w_px / (w_in * downsample) + h_px / (h_in * downsample)) / 2.0
    elif selected == "megapixels":
        mp = float(mode["megapixels"])
        if mp <= 0:
            raise ValueError("Target megapixels must be positive.")
        target_pixels = mp * 1024.0 * 1024.0
        aspect = w_in / h_in
        h_px = math.sqrt(target_pixels / aspect)
        w_px = h_px * aspect
        eff_scale = (w_px / (w_in * downsample) + h_px / (h_in * downsample)) / 2.0
    else:
        raise ValueError(f"Unsupported MiniMax H3 latent upscale sizing mode: {selected!r}.")

    alignment = max(1, int(align))
    w_aligned = round(w_px / alignment) * alignment
    h_aligned = round(h_px / alignment) * alignment
    w_final = round(w_aligned / downsample) * downsample
    h_final = round(h_aligned / downsample) * downsample
    w_out = max(1, int(w_final // downsample))
    h_out = max(1, int(h_final // downsample))
    if eff_scale < 1.0 and (w_out < w_in or h_out < h_in):
        raise ValueError("MiniMax H3 Latent Upscale supports upscaling only (effective scale >= 1.0).")
    return h_out, w_out, eff_scale


def upscale_minimax_h3_latent(patcher: Any, latent: Mapping[str, Any], mode: Mapping[str, Any], align: int = 32, sharpness: int = 1, temporal_chunking: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(latent, Mapping) or "samples" not in latent:
        raise ValueError("Expected a LATENT dictionary containing 'samples'.")
    if patcher is None or not hasattr(patcher, "model"):
        raise ValueError("Expected a loaded LATENT_UPSCALE_MODEL.")

    samples = latent["samples"]
    is_nested = isinstance(samples, NestedTensor) or bool(getattr(samples, "is_nested", False))
    if is_nested:
        streams = list(samples.tensors) if hasattr(samples, "tensors") else list(samples.unbind())
        if not streams:
            raise ValueError("MiniMax H3 AV latent contains no tensor streams.")
        video = streams[0]
        extra_streams = tuple(streams[1:])
    else:
        video = samples
        extra_streams = ()

    if not torch.is_tensor(video) or video.ndim not in (4, 5):
        raise ValueError(f"Expected 4D [B, C, H, W] or 5D [B, C, T, H, W] video latent, got {type(video).__name__} {tuple(getattr(video, 'shape', ()))}.")

    was_4d = video.ndim == 4
    video_5d = video.unsqueeze(2) if was_4d else video
    expected_ch = int(getattr(patcher.model, "in_channels", getattr(getattr(patcher.model, "conv_in", None), "in_channels", 24)))
    if video_5d.shape[1] != expected_ch:
        raise ValueError(f"Expected {expected_ch}-channel MiniMax H3 video latent, got {video_5d.shape[1]} channels.")

    _, _, t_in, h_in, w_in = video_5d.shape
    h_out, w_out, _ = compute_minimax_h3_upscale_latent_hw(h_in, w_in, mode, align=align)
    if (h_out, w_out) == (h_in, w_in):
        return dict(latent)

    tc = temporal_chunking or {}
    tc_mode = str(tc.get("temporal_chunking", "chunked")).strip().lower()
    chunk_frames = int(tc.get("chunk_frames", H3_UPSCALER_DEFAULT_CHUNK_FRAMES)) if tc_mode == "chunked" else None

    comfy.model_management.throw_exception_if_processing_interrupted()
    size = (t_in, h_out, w_out)
    model = patcher.model
    if isinstance(model, MiniMaxH3LatentUpscaler2D):
        mem_req = model.memory_required(video_5d.shape, size, chunk_frames=chunk_frames)
    elif hasattr(model, "memory_required"):
        mem_req = model.memory_required(video_5d.shape, size)
    else:
        mem_req = 0

    comfy.model_management.load_models_gpu([patcher], memory_required=mem_req)
    compute_dtype = patcher.model_dtype() or torch.float16
    vin = video_5d.to(device=patcher.load_device, dtype=compute_dtype)
    if isinstance(model, MiniMaxH3LatentUpscaler2D):
        upscaled = model(vin, size, sharpness=int(sharpness), chunk_frames=chunk_frames)
    else:
        upscaled = model(vin, size)

    upscaled = upscaled.to(device=comfy.model_management.intermediate_device(), dtype=video.dtype)
    if was_4d:
        upscaled = upscaled.squeeze(2)

    out = dict(latent)
    out["samples"] = NestedTensor((upscaled, *extra_streams)) if is_nested else upscaled
    out.pop("noise_mask", None)
    return out

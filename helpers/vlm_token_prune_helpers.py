"""Standalone, model-agnostic pixel-importance visual token pruning helpers for VLMs.

Pure PyTorch implementation with no dependency on video-generation or encoder helpers.
Designed to be reusable inside ComfyUI Core or any multimodal text-generation wrapper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

VLM_TOKEN_PRUNE_CONFIG_KEY = "uc_vlm_token_prune"
VLM_TOKEN_PRUNE_MODES = ("off", "adaptive", "keep_ratio", "threshold")
DEFAULT_VLM_PRUNE_KEEP_RATIO = 0.5
DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD = 0.02
DEFAULT_VLM_PRUNE_MOTION_THRESHOLD = 0.015
DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS = 16


@dataclass(frozen=True)
class VlmTokenPruneStats:
    """Summary of visual tokens kept and dropped during a single multimodal pass."""

    media_blocks: int
    tokens_before: int
    tokens_after: int
    tokens_dropped: int
    drop_percent: float
    per_block: tuple[tuple[str, int, int], ...]


def _default_prune_config() -> dict[str, Any]:
    return {
        "mode": "off",
        "keep_ratio": DEFAULT_VLM_PRUNE_KEEP_RATIO,
        "detail_threshold": DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD,
        "motion_threshold": DEFAULT_VLM_PRUNE_MOTION_THRESHOLD,
        "min_keep_tokens": DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS,
        "apply_to_images": True,
        "apply_to_video": True,
        "log_stats": True,
    }


def _validate_prune_config(mode: str, keep_ratio: float, detail_threshold: float, motion_threshold: float, min_keep_tokens: int) -> tuple[str, float, float, float, int]:
    mode_str = str(mode)
    if mode_str not in VLM_TOKEN_PRUNE_MODES:
        raise ValueError(f"VLM token pruner mode must be one of {VLM_TOKEN_PRUNE_MODES}, got {mode!r}.")
    ratio = float(keep_ratio)
    if not math.isfinite(ratio) or ratio < 0.05 or ratio > 1.0:
        raise ValueError(f"keep_ratio must be finite and in [0.05, 1.0], got {keep_ratio!r}.")
    detail_thr = float(detail_threshold)
    if not math.isfinite(detail_thr) or detail_thr < 0.0:
        raise ValueError(f"detail_threshold must be finite and >= 0, got {detail_threshold!r}.")
    motion_thr = float(motion_threshold)
    if not math.isfinite(motion_thr) or motion_thr < 0.0:
        raise ValueError(f"motion_threshold must be finite and >= 0, got {motion_threshold!r}.")
    if isinstance(min_keep_tokens, bool) or int(min_keep_tokens) < 1:
        raise ValueError(f"min_keep_tokens must be an integer >= 1, got {min_keep_tokens!r}.")
    return mode_str, ratio, detail_thr, motion_thr, int(min_keep_tokens)


def patch_vlm_token_pruner(
    clip,
    mode: str = "adaptive",
    keep_ratio: float = DEFAULT_VLM_PRUNE_KEEP_RATIO,
    detail_threshold: float = DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD,
    motion_threshold: float = DEFAULT_VLM_PRUNE_MOTION_THRESHOLD,
    min_keep_tokens: int = DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS,
    apply_to_images: bool = True,
    apply_to_video: bool = True,
    log_stats: bool = True,
):
    """Clone a CLIP/VLM object and attach or clear pixel-importance token pruning settings."""
    mode_str, ratio, detail_thr, motion_thr, floor = _validate_prune_config(mode, keep_ratio, detail_threshold, motion_threshold, min_keep_tokens)
    cloned = clip.clone()
    patcher = cloned.patcher
    options = dict(patcher.model_options)
    if mode_str == "off":
        options.pop(VLM_TOKEN_PRUNE_CONFIG_KEY, None)
    else:
        options[VLM_TOKEN_PRUNE_CONFIG_KEY] = {
            "mode": mode_str,
            "keep_ratio": ratio,
            "detail_threshold": detail_thr,
            "motion_threshold": motion_thr,
            "min_keep_tokens": floor,
            "apply_to_images": bool(apply_to_images),
            "apply_to_video": bool(apply_to_video),
            "log_stats": bool(log_stats),
        }
    patcher.model_options = options
    return cloned


def read_vlm_token_prune_config(clip) -> dict[str, Any]:
    """Read token pruning settings from a CLIP/VLM object, defaulting to mode='off'."""
    config = _default_prune_config()
    patcher = getattr(clip, "patcher", None)
    options = getattr(patcher, "model_options", None) if patcher is not None else None
    raw = options.get(VLM_TOKEN_PRUNE_CONFIG_KEY) if isinstance(options, dict) else None
    if isinstance(raw, dict):
        config.update(raw)
        if config.get("mode") not in VLM_TOKEN_PRUNE_MODES:
            config["mode"] = "off"
    return config


def _to_nchw_float32(frame_hwc: torch.Tensor) -> torch.Tensor:
    """Normalize an HWC or BHWC (B=1) image tensor to NCHW float32."""
    if frame_hwc.ndim == 4:
        if frame_hwc.shape[0] != 1:
            raise ValueError(f"Expected single frame tensor with B=1, got shape {tuple(frame_hwc.shape)}.")
        frame_hwc = frame_hwc[0]
    if frame_hwc.ndim != 3:
        raise ValueError(f"Expected HWC image tensor, got shape {tuple(frame_hwc.shape)}.")
    return frame_hwc.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)


def score_image_patch_importance(frame_hwc: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    """Score each visual grid cell by spatial gradient energy plus local patch variance."""
    gh, gw = int(grid_h), int(grid_w)
    if gh < 1 or gw < 1:
        raise ValueError(f"grid_h and grid_w must be >= 1, got ({grid_h}, {grid_w}).")
    x = _to_nchw_float32(frame_hwc)
    _, _, height, width = x.shape

    grad_map = torch.zeros((1, 1, height, width), dtype=torch.float32, device=x.device)
    if width > 1:
        dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        grad_map[:, :, :, 1:] = grad_map[:, :, :, 1:] + dx
    if height > 1:
        dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        grad_map[:, :, 1:, :] = grad_map[:, :, 1:, :] + dy

    pooled_grad = F.adaptive_avg_pool2d(grad_map, (gh, gw))
    mean_x = F.adaptive_avg_pool2d(x, (gh, gw))
    mean_x2 = F.adaptive_avg_pool2d(x * x, (gh, gw))
    local_var = (mean_x2 - mean_x * mean_x).clamp_min(0.0).mean(dim=1, keepdim=True)
    return (pooled_grad + local_var).reshape(gh * gw)


def score_video_pair_importance(
    pair_thwc: torch.Tensor,
    grid_h: int,
    grid_w: int,
    prev_frame_hwc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a video frame pair by averaged spatial detail plus temporal frame-difference motion."""
    if pair_thwc.ndim != 4 or pair_thwc.shape[0] < 1:
        raise ValueError(f"Expected THWC video pair tensor with T>=1, got shape {tuple(pair_thwc.shape)}.")
    gh, gw = int(grid_h), int(grid_w)
    f0 = pair_thwc[0]
    f1 = pair_thwc[1] if pair_thwc.shape[0] > 1 else f0

    detail = 0.5 * (score_image_patch_importance(f0, gh, gw) + score_image_patch_importance(f1, gh, gw))

    x0 = _to_nchw_float32(f0)
    x1 = _to_nchw_float32(f1)
    motion_map = (x1 - x0).abs().mean(dim=1, keepdim=True)
    if prev_frame_hwc is not None:
        x_prev = _to_nchw_float32(prev_frame_hwc)
        if x_prev.shape[-2:] == x0.shape[-2:]:
            motion_map = motion_map + (x0 - x_prev.to(device=x0.device)).abs().mean(dim=1, keepdim=True)
    motion = F.adaptive_avg_pool2d(motion_map, (gh, gw)).reshape(gh * gw)
    return detail + motion, motion


def _apply_min_keep_floor(mask: torch.Tensor, scores: torch.Tensor, floor: int) -> torch.Tensor:
    kept = int(mask.sum().item())
    if kept >= floor:
        return mask
    result = mask.clone()
    missing = floor - kept
    # Bias already-kept tokens so topk strictly fills from dropped indices.
    fill_scores = scores.masked_fill(result, float("-inf"))
    fill_indices = torch.topk(fill_scores, k=missing, largest=True, sorted=False).indices
    result[fill_indices] = True
    return result


def build_token_keep_mask(
    scores: torch.Tensor,
    mode: str,
    keep_ratio: float = DEFAULT_VLM_PRUNE_KEEP_RATIO,
    min_keep_tokens: int = DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS,
    detail_threshold: float = DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD,
    motion_scores: torch.Tensor | None = None,
    motion_threshold: float = 0.0,
) -> torch.Tensor:
    """Build a 1D boolean keep mask of shape (N,) on scores.device from importance scores."""
    flat = scores.reshape(-1)
    total = int(flat.numel())
    if total == 0:
        return torch.zeros((0, ), dtype=torch.bool, device=flat.device)
    if mode == "off":
        return torch.ones((total, ), dtype=torch.bool, device=flat.device)

    floor = min(total, max(1, int(min_keep_tokens)))
    cap = min(total, max(floor, math.ceil(total * float(keep_ratio))))

    if mode == "keep_ratio":
        if cap >= total:
            return torch.ones((total, ), dtype=torch.bool, device=flat.device)
        keep_idx = torch.topk(flat, k=cap, largest=True, sorted=False).indices
        mask = torch.zeros((total, ), dtype=torch.bool, device=flat.device)
        mask[keep_idx] = True
        return mask

    # threshold and adaptive both start from threshold survivors.
    mask = flat >= float(detail_threshold)
    if motion_scores is not None:
        mflat = motion_scores.reshape(-1).to(device=flat.device)
        mask = mask | (mflat >= float(motion_threshold))

    if mode == "threshold":
        return _apply_min_keep_floor(mask, flat, floor)

    if mode == "adaptive":
        kept = int(mask.sum().item())
        if kept > cap:
            surviving_scores = flat.masked_fill(~mask, float("-inf"))
            keep_idx = torch.topk(surviving_scores, k=cap, largest=True, sorted=False).indices
            capped = torch.zeros((total, ), dtype=torch.bool, device=flat.device)
            capped[keep_idx] = True
            return capped
        return _apply_min_keep_floor(mask, flat, floor)

    raise ValueError(f"Unsupported VLM token pruner mode: {mode!r}.")


def splice_pruned_visual_tokens(
    embeds: torch.Tensor,
    embeds_info: list[dict[str, Any]],
    keep_masks: list[torch.Tensor | None],
    position_ids: torch.Tensor | None = None,
    visual_pos_masks: torch.Tensor | None = None,
    deepstack_embeds: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor | None, torch.Tensor | None, list[torch.Tensor] | None, VlmTokenPruneStats]:
    """Drop pruned visual tokens from embeddings and auxiliary tensors without renumbering kept M-RoPE coordinates."""
    if len(keep_masks) != len(embeds_info):
        raise ValueError(f"keep_masks length ({len(keep_masks)}) must match embeds_info length ({len(embeds_info)}).")

    seq_len = int(embeds.shape[1])
    seq_keep = torch.ones((seq_len, ), dtype=torch.bool, device=embeds.device)
    ordered = sorted(enumerate(embeds_info), key=lambda pair: int(pair[1]["index"]))

    vis_keep_parts: list[torch.Tensor] = []
    updated_info: list[dict[str, Any]] = []
    per_block: list[tuple[str, int, int]] = []
    cumulative_drop = 0
    tokens_before = 0
    tokens_after = 0
    media_blocks = 0

    for orig_idx, info in ordered:
        start = int(info["index"])
        size = int(info["size"])
        new_entry = dict(info)
        if info.get("type") == "image":
            raw_mask = keep_masks[orig_idx]
            if raw_mask is None:
                mask = torch.ones((size, ), dtype=torch.bool, device=embeds.device)
            else:
                mask = raw_mask.reshape(-1).to(device=embeds.device, dtype=torch.bool)
                if int(mask.numel()) != size:
                    raise ValueError(f"Keep mask length ({int(mask.numel())}) does not match visual span size ({size}).")
            seq_keep[start:start + size] = mask
            vis_keep_parts.append(mask)
            kept = int(mask.sum().item())
            dropped = size - kept
            new_entry["index"] = start - cumulative_drop
            new_entry["size"] = kept
            cumulative_drop += dropped
            tokens_before += size
            tokens_after += kept
            media_blocks += 1
            kind = str(info.get("textgen_source_kind") or info.get("type") or "image")
            per_block.append((kind, size, kept))
        else:
            new_entry["index"] = start - cumulative_drop
        updated_info.append(new_entry)

    tokens_dropped = tokens_before - tokens_after
    drop_percent = (100.0 * tokens_dropped / tokens_before) if tokens_before > 0 else 0.0
    stats = VlmTokenPruneStats(
        media_blocks=media_blocks,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_dropped=tokens_dropped,
        drop_percent=drop_percent,
        per_block=tuple(per_block),
    )

    if tokens_dropped == 0:
        return embeds, updated_info, position_ids, visual_pos_masks, deepstack_embeds, stats

    pruned_embeds = embeds[:, seq_keep, :]
    pruned_position_ids = position_ids[..., seq_keep.to(device=position_ids.device)] if position_ids is not None else None
    pruned_visual_pos_masks = visual_pos_masks[:, seq_keep.to(device=visual_pos_masks.device)] if visual_pos_masks is not None else None
    pruned_deepstack: list[torch.Tensor] | None = None
    if deepstack_embeds is not None:
        vis_keep = torch.cat(vis_keep_parts, dim=0) if vis_keep_parts else torch.zeros((0, ), dtype=torch.bool, device=embeds.device)
        pruned_deepstack = [ds[vis_keep.to(device=ds.device)] for ds in deepstack_embeds]

    return pruned_embeds, updated_info, pruned_position_ids, pruned_visual_pos_masks, pruned_deepstack, stats

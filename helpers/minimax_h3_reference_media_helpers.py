from __future__ import annotations

import io as stdlib_io
import logging
import math
import numbers
import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
from typing import NamedTuple

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import node_helpers
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from comfy.text_encoders.minimax import token_tags_from_embeds_info

from .encoder_helpers import (
    MINIMAX_H3_TEMPORAL_FUSION_MODES,
    _active_clip_model,
    _conditioning_token_span,
    _encode_preprocessed_clip_model,
    _encode_scheduled_with_visual_path,
    _minimax_h3_equivalent_square_pool_shape,
    _minimax_h3_text_entries,
    _position_biased_similarity_scores,
    _resolve_clip_transformer,
    build_token_to_conditioning_map,
    encode_embedding_classical_scaled_bias,
    fuse_visual_token_sources,
    minimax_h3_reference_video_size,
    qwen3vl_visual_encoder_path,
    resolve_consensus_blend_settings,
    strip_contextual_weight_syntax,
    visual_fusion_grid,
)
from .minimax_h3_cache_helpers import H3EncoderCache, temporal_cache_settings
from .minimax_h3_guide_helpers import LAYOUT_KEY, build_layout
from .minimax_h3_temporal_helpers import encode_temporal_conditioning, fuse_temporal_block, minimax_h3_temporal_frame_pairs


def is_minimax_h3_text_encoder(clip) -> bool:
    """Return True if the connected CLIP object is MiniMax H3 (qwen3vl_32b)."""
    stage = getattr(clip, "cond_stage_model", None)
    for owner in (getattr(clip, "tokenizer", None), stage):
        key_name = getattr(owner, "clip_name", None)
        if isinstance(key_name, str):
            return key_name == "qwen3vl_32b"
    if stage is not None:
        model = getattr(stage, "clip_model", stage)
        return type(model).__name__.lower() == "qwen3vl_32b"
    return False


def minimax_h3_frame_count(length: int) -> int:
    """Calculate the snapped frame count on MiniMax H3's 17k+5 temporal grid."""
    length = int(length)
    if length <= 5:
        return 5
    return ((length - 5 + 16) // 17) * 17 + 5


H3_REF_TOKEN_PRUNE_MODES = ("off", "adaptive", "fixed_rate", "threshold")
H3_REF_IMAGE_PRUNE_MODES = ("off", "prune_latent", "prune_vlm", "prune_both")
_H3_CODEC_VIDEO_CFG = {"preset": "ultrafast", "crf": 33, "gop": 250, "residual_short_side": None}
_H3_CODEC_IMAGE_CFG = {"preset": "superfast", "crf": 35, "gop": 1, "residual_short_side": 1024}
_H3_CODEC_X264_PARAMS = "scenecut=0:bframes=0:ref=1:aq-mode=0"
_H3_CODEC_FPS = 24


class H3RefPruneMasks(NamedTuple):
    """Per-token boolean keep masks [T_lat, H/32, W/32] for DiT and optional Qwen3-VL vision pruning."""

    keep: torch.Tensor
    vlm_keep: torch.Tensor | None = None
    motion: np.ndarray | None = None
    res: np.ndarray | None = None


def h3_codec_frame_groups(num_frames: int) -> list[int]:
    """First pixel frame index of each MiniMax H3 temporal token frame (17-frame clip pattern: 1, 4, 4, 4, 4)."""
    starts: list[int] = []
    for start in range(0, int(num_frames), 17):
        starts.append(start)
        starts.extend(range(start + 1, min(start + 17, int(num_frames)), 4))
    return starts


def _to_rgb24_padded(frames: torch.Tensor) -> np.ndarray:
    """Convert [H, W, 3] or [T, H, W, 3] float [0, 1] / uint8 tensor into contiguous uint8 [T, H', W', 3] padded to 32px."""
    t = frames.detach()
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.shape[-1] > 3:
        t = t[..., :3]
    if t.dtype != torch.uint8:
        t = t.float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    for dim in (1, 2):
        size = int(t.shape[dim])
        rem = size % 32
        if rem:
            pad = 32 - rem
            if size == 1:
                idx = torch.zeros(size + pad, dtype=torch.long, device=t.device)
            else:
                idx = torch.arange(size + pad, dtype=torch.long, device=t.device)
                idx = torch.where(idx < size, idx, (2 * (size - 1) - idx).clamp(0, size - 1))
            t = t.index_select(dim, idx)
    return np.ascontiguousarray(t.cpu().numpy())


def _aggregate_mb_signals(motion_sq: np.ndarray, res_sum: np.ndarray, coded: np.ndarray, num_frames: int, h: int, w: int, token_px: int = 32) -> tuple[np.ndarray, np.ndarray]:
    groups = h3_codec_frame_groups(num_frames)
    n = token_px // 16
    motion = np.maximum.reduceat((motion_sq * coded).reshape(num_frames, h // token_px, n, w // token_px, n).max((2, 4)), groups, axis=0)
    res = np.maximum.reduceat((res_sum * coded).reshape(num_frames, h // token_px, n, w // token_px, n).sum((2, 4)), groups, axis=0)
    return np.sqrt(np.maximum(motion.astype(np.float32), 0.0)), res.astype(np.float32) / np.float32(token_px * token_px)


def _intra_luma_mb_residual(y_f32: np.ndarray) -> np.ndarray:
    """Estimate H.264 intra prediction residual (sum of |diff| per 16x16 MB) via min(DC, horizontal, vertical) predictors."""
    h, w = y_f32.shape
    mb_h, mb_w = h // 16, w // 16
    blocks = y_f32.reshape(mb_h, 16, mb_w, 16).transpose(0, 2, 1, 3)  # [mb_h, mb_w, 16, 16]
    dc_err = np.abs(blocks - blocks.mean(axis=(2, 3), keepdims=True)).sum(axis=(2, 3))
    top = np.empty((mb_h, mb_w, 1, 16), dtype=np.float32)
    top[0] = 128.0
    if mb_h > 1:
        top[1:] = blocks[:-1, :, 15:16, :]
    v_err = np.abs(blocks - top).sum(axis=(2, 3))
    left = np.empty((mb_h, mb_w, 16, 1), dtype=np.float32)
    left[:, 0] = 128.0
    if mb_w > 1:
        left[:, 1:] = blocks[:, :-1, :, 15:16]
    h_err = np.abs(blocks - left).sum(axis=(2, 3))
    return np.minimum(dc_err, np.minimum(v_err, h_err))


def _extract_codec_signals_pyav(rgb_np: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """In-memory PyAV libx264 encode/decode extracting macroblock motion vectors and motion-compensated luma residuals."""
    import av

    t, h, w, _ = rgb_np.shape
    mb_h, mb_w = h // 16, w // 16
    gop = int(cfg["gop"])
    buf = stdlib_io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=_H3_CODEC_FPS)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv444p"
        stream.options = {
            "preset": str(cfg["preset"]),
            "crf": str(cfg["crf"]),
            "g": str(gop),
            "threads": str(max(1, (h + 15) // 16 // 2)),
            "x264-params": f"keyint={gop}:min-keyint={gop}:{_H3_CODEC_X264_PARAMS}",
        }
        for fi in range(t):
            vf = av.VideoFrame.from_ndarray(rgb_np[fi], format="rgb24")
            for packet in stream.encode(vf):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    buf.seek(0)

    motion_sq = np.zeros((t, mb_h, mb_w), dtype=np.float32)
    res_sum = np.zeros((t, mb_h, mb_w), dtype=np.float32)
    coded = np.ones((t, mb_h, mb_w), dtype=np.bool_)
    prev_y: np.ndarray | None = None

    with av.open(buf, mode="r") as inp:
        vstream = inp.streams.video[0]
        vstream.codec_context.options = {"flags2": "+export_mvs"}
        vstream.codec_context.thread_count = min(8, os.cpu_count() or 1)
        for fi, frame in enumerate(inp.decode(video=0)):
            if fi >= t:
                break
            cur_y = frame.to_ndarray(format="gray").astype(np.float32)
            mvs = frame.side_data.get("MOTION_VECTORS")
            if prev_y is None or fi == 0 or int(frame.pict_type) == 1:
                res_sum[fi] = _intra_luma_mb_residual(cur_y)
            else:
                pred_y = prev_y.copy()
                if mvs is not None and len(mvs) > 0:
                    for mv in mvs:
                        scale = float(mv.motion_scale) if mv.motion_scale else 4.0
                        dx = float(mv.motion_x) / scale
                        dy = float(mv.motion_y) / scale
                        mag2 = dx * dx + dy * dy
                        my = max(0, min(mb_h - 1, int(mv.dst_y) // 16))
                        mx = max(0, min(mb_w - 1, int(mv.dst_x) // 16))
                        if mag2 > motion_sq[fi, my, mx]:
                            motion_sq[fi, my, mx] = mag2
                        bw = max(1, int(mv.w))
                        bh = max(1, int(mv.h))
                        dy0 = max(0, min(h - bh, int(mv.dst_y) - bh // 2))
                        dx0 = max(0, min(w - bw, int(mv.dst_x) - bw // 2))
                        sy0 = max(0, min(h - bh, int(mv.src_y) - bh // 2))
                        sx0 = max(0, min(w - bw, int(mv.src_x) - bw // 2))
                        pred_y[dy0:dy0 + bh, dx0:dx0 + bw] = prev_y[sy0:sy0 + bh, sx0:sx0 + bw]
                diff = np.abs(cur_y - pred_y).reshape(mb_h, 16, mb_w, 16).sum(axis=(1, 3))
                res_sum[fi] = diff
                coded[fi] = (motion_sq[fi] > 0.0) | (diff > 16.0)
            prev_y = cur_y

    return _aggregate_mb_signals(motion_sq, res_sum, coded, t, h, w)


def _codec_threshold_decision(motion: np.ndarray, res: np.ndarray, cfg: dict, h: int, w: int, motion_threshold: float, detail_threshold: float) -> np.ndarray:
    motion_px = float(motion_threshold)
    residual = float(detail_threshold)
    s0 = cfg["residual_short_side"]
    if s0 is not None:
        residual *= (float(s0) / max(float(s0), float(min(h, w))))**0.5
    return (motion >= np.float32(motion_px * (h * w / (480.0 * 640.0))**0.5)) | (res > np.float32(residual))


def _percentile_rank(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1).float()
    n = flat.numel()
    if n <= 1 or bool(flat.max() == flat.min()):
        return torch.zeros_like(x, dtype=torch.float32)
    sorted_vals, order = torch.sort(flat)
    _, counts = torch.unique_consecutive(sorted_vals, return_counts=True)
    mean_rank = torch.repeat_interleave(torch.cumsum(counts, 0) - counts + (counts - 1) / 2.0, counts)
    ranks = torch.empty_like(mean_rank)
    ranks[order] = mean_rank
    return (ranks / float(n - 1)).reshape(x.shape)


def _priority_drop_mask(motion: torch.Tensor, res: torch.Tensor, drop_rate: float) -> torch.Tensor:
    score = _percentile_rank(res) * (1.0 + _percentile_rank(motion))
    keep_count = max(1, round((1.0 - float(drop_rate)) * score.numel()))
    keep = torch.zeros(score.numel(), dtype=torch.bool)
    keep[torch.argsort(score.reshape(-1), descending=True, stable=True)[:keep_count]] = True
    return keep.reshape(score.shape)


def _resolve_video_keep_from_signals(
    motion: np.ndarray,
    res: np.ndarray,
    h_px: int,
    w_px: int,
    *,
    mode: str,
    drop_rate: float,
    motion_threshold: float,
    detail_threshold: float,
) -> torch.Tensor:
    """Compute a boolean video token keep mask from codec motion/residual grids."""
    resolved_mode = str(mode or "off").strip().lower()
    if resolved_mode not in H3_REF_TOKEN_PRUNE_MODES or resolved_mode == "off":
        raise ValueError(f"Unsupported active MiniMax H3 reference token pruning mode: {mode!r}")
    floor = _codec_threshold_decision(motion, res, _H3_CODEC_VIDEO_CFG, h_px, w_px, motion_threshold=motion_threshold, detail_threshold=detail_threshold)
    keep = torch.from_numpy(floor)
    if resolved_mode in ("adaptive", "fixed_rate"):
        rate = float(drop_rate)
        if not 0.0 < rate < 1.0:
            raise ValueError(f"prune_drop_rate must be in (0, 1), got {rate!r}")
        if resolved_mode == "fixed_rate" or (1.0 - float(floor.mean()) < rate):
            keep = _priority_drop_mask(torch.from_numpy(motion), torch.from_numpy(res), rate)
    if not keep.any():
        keep.view(-1)[0] = True
    return keep


def retarget_h3_prune_masks_for_latent(
    masks: H3RefPruneMasks,
    latent: torch.Tensor,
    *,
    mode: str,
    drop_rate: float,
    motion_threshold: float = 5.0,
    detail_threshold: float = 1.0,
) -> H3RefPruneMasks:
    """Retarget video DiT prune masks to match a pooled/refined latent grid while preserving VLM keep masks."""
    target_grid = (int(latent.shape[2]), (int(latent.shape[3]) + 1) // 2, (int(latent.shape[4]) + 1) // 2)
    if tuple(masks.keep.shape) == target_grid:
        return masks
    if masks.motion is not None and masks.res is not None:
        motion_pooled = F.adaptive_max_pool3d(torch.from_numpy(masks.motion).to(torch.float32).unsqueeze(0).unsqueeze(0), target_grid).squeeze(0).squeeze(0).numpy()
        res_pooled = F.adaptive_avg_pool3d(torch.from_numpy(masks.res).to(torch.float32).unsqueeze(0).unsqueeze(0), target_grid).squeeze(0).squeeze(0).numpy()
        keep_pooled = _resolve_video_keep_from_signals(
            motion_pooled,
            res_pooled,
            target_grid[1] * 32,
            target_grid[2] * 32,
            mode=mode,
            drop_rate=drop_rate,
            motion_threshold=motion_threshold,
            detail_threshold=detail_threshold,
        )
    else:
        motion_pooled = None
        res_pooled = None
        keep_pooled = F.adaptive_max_pool3d(masks.keep.to(torch.float32).unsqueeze(0).unsqueeze(0), target_grid).squeeze(0).squeeze(0) > 0.5
        if not keep_pooled.any():
            keep_pooled.view(-1)[0] = True
    return H3RefPruneMasks(keep=keep_pooled, vlm_keep=masks.vlm_keep, motion=motion_pooled, res=res_pooled)


def compute_h3_reference_prune_masks(
    frames: torch.Tensor,
    kind: str,
    mode: str = "adaptive",
    drop_rate: float = 0.70,
    prune_vlm: bool = True,
    *,
    motion_threshold: float = 5.0,
    detail_threshold: float | None = None,
) -> H3RefPruneMasks:
    """Compute codec-guided [T_lat, H/32, W/32] token keep masks for a MiniMax H3 reference picture or video."""
    resolved_mode = str(mode or "off").strip().lower()
    if resolved_mode not in H3_REF_TOKEN_PRUNE_MODES or resolved_mode == "off":
        raise ValueError(f"Unsupported active MiniMax H3 reference token pruning mode: {mode!r}")
    rgb_np = _to_rgb24_padded(frames)
    t, h, w, _ = rgb_np.shape
    is_image = kind == "image" or t == 1
    cfg = _H3_CODEC_IMAGE_CFG if is_image else _H3_CODEC_VIDEO_CFG
    resolved_detail = float(1.5 if is_image else 1.0) if detail_threshold is None else float(detail_threshold)

    motion, res = _extract_codec_signals_pyav(rgb_np, cfg)

    if is_image:
        floor = _codec_threshold_decision(motion, res, cfg, h, w, motion_threshold=motion_threshold, detail_threshold=resolved_detail)
        keep = torch.from_numpy(floor)
        if not keep.any():
            keep.view(-1)[0] = True
    else:
        keep = _resolve_video_keep_from_signals(
            motion,
            res,
            h,
            w,
            mode=resolved_mode,
            drop_rate=drop_rate,
            motion_threshold=motion_threshold,
            detail_threshold=resolved_detail,
        )

    vlm_keep = keep.clone() if prune_vlm else None
    return H3RefPruneMasks(keep=keep, vlm_keep=vlm_keep, motion=motion, res=res)


def _or_resize_mask_2d(keep_2d: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resample 2D boolean mask [h, w] -> [height, width] keeping any target cell overlapping a kept source cell."""
    in_h, in_w = int(keep_2d.shape[0]), int(keep_2d.shape[1])

    def _spans(n_out: int, n_in: int) -> list[tuple[int, int]]:
        return [(i * n_in // n_out, max(-(-(i + 1) * n_in // n_out), i * n_in // n_out + 1)) for i in range(n_out)]

    rows = torch.stack([keep_2d[lo:hi].any(0) for lo, hi in _spans(height, in_h)], dim=0)
    return torch.stack([rows[:, lo:hi].any(1) for lo, hi in _spans(width, in_w)], dim=1)


def compute_vlm_vision_block_keeps(
    ref_specs: list[tuple[str, int, list[int] | None]],
    vlm_keeps: list[torch.Tensor | None],
    block_grids: list[tuple[int, int]],
    merge: int = 2,
    pairs: int = 2,
) -> tuple[list[torch.Tensor | None], dict[str, list[int]]]:
    """Build per-block 1D boolean keep masks (or None for unpruned blocks) matching embeds_info vision blocks."""
    grids = iter(block_grids)
    out: list[torch.Tensor | None] = []
    stats: dict[str, list[int]] = {"image": [0, 0, 0], "video": [0, 0, 0]}
    for (kind, num_frames, picked), keep in zip(ref_specs, vlm_keeps, strict=True):
        bucket = "image" if kind == "image" else "video"
        if kind == "image":
            gh, gw = next(grids)
            th, tw = gh // merge, gw // merge
            if keep is None:
                out.append(None)
            else:
                m = _or_resize_mask_2d(keep.bool().cpu()[0], th, tw).reshape(-1)
                out.append(m)
                stats[bucket][0] += int(m.numel())
                stats[bucket][1] += int(m.sum().item())
                stats[bucket][2] += 1
            continue
        sampled = picked if picked is not None else minimax_h3_video_sample_indices(num_frames, 2)
        num_blocks = (len(sampled) + pairs - 1) // pairs
        if keep is None:
            for _ in range(num_blocks):
                next(grids)
                out.append(None)
            continue
        keep_cpu = keep.bool().cpu()
        starts = h3_codec_frame_groups(num_frames)
        token_frame = [sum(s <= f for s in starts) - 1 for f in range(num_frames)]
        vid_in = 0
        vid_kept = 0
        for b in range(num_blocks):
            gh, gw = next(grids)
            first = 0 if b == 0 else sampled[b * pairs - 1] + 1
            last = sampled[min((b + 1) * pairs, len(sampled)) - 1]
            frames_b = sorted({token_frame[f] for f in range(first, min(last + 1, num_frames))})
            reduced = keep_cpu[frames_b].any(0) if frames_b else keep_cpu[0]
            m = _or_resize_mask_2d(reduced, gh // merge, gw // merge).reshape(-1)
            out.append(m)
            vid_in += int(m.numel())
            vid_kept += int(m.sum().item())
        stats[bucket][0] += vid_in
        stats[bucket][1] += vid_kept
        stats[bucket][2] += 1
    if next(grids, None) is not None:
        raise ValueError("More Qwen3-VL vision blocks than reference visual specifications during token pruning.")
    return out, stats


def combine_vlm_image_keep_masks(
    source_keeps: Sequence[torch.Tensor | None],
    grid_hw: tuple[int, int],
) -> torch.Tensor | None:
    """Combine participating 2D image VLM keep masks by logical OR onto a merged token grid (th, tw)."""
    if not source_keeps or any(k is None for k in source_keeps):
        return None
    th, tw = int(grid_hw[0]), int(grid_hw[1])
    if th <= 0 or tw <= 0:
        return None
    combined: torch.Tensor | None = None
    for k in source_keeps:
        k_cpu = k.bool().cpu()
        k_2d = k_cpu[0] if k_cpu.ndim == 3 else k_cpu
        resized = _or_resize_mask_2d(k_2d, th, tw)
        combined = resized if combined is None else (combined | resized)
    return combined.reshape(-1) if combined is not None else None


def _compute_vlm_vision_token_keep_with_stats(
    ref_specs: list[tuple[str, int, list[int] | None]],
    vlm_keeps: list[torch.Tensor | None],
    block_grids: list[tuple[int, int]],
    merge: int = 2,
    pairs: int = 2,
) -> tuple[torch.Tensor, dict[str, list[int]]]:
    block_keeps, stats = compute_vlm_vision_block_keeps(ref_specs, vlm_keeps, block_grids, merge=merge, pairs=pairs)
    out = [torch.ones((gh // merge) * (gw // merge), dtype=torch.bool) if m is None else m for m, (gh, gw) in zip(block_keeps, block_grids, strict=True)]
    flat = torch.cat(out, dim=0) if out else torch.ones(0, dtype=torch.bool)
    return flat, stats


def compute_vlm_vision_token_keep(
    ref_specs: list[tuple[str, int, list[int] | None]],
    vlm_keeps: list[torch.Tensor | None],
    block_grids: list[tuple[int, int]],
    merge: int = 2,
    pairs: int = 2,
) -> torch.Tensor:
    """Build flat bool keep mask over every Qwen3-VL vision token in presentation order.

    Args:
        ref_specs: list of (kind, num_frames, sampled_frame_indices_or_None) per visual item in presentation order.
            Items with vlm_keeps[i] is None keep all vision tokens (e.g. keyframes).
        vlm_keeps: matching list of bool [T_lat, H_tok, W_tok] or None.
        block_grids: list of (grid_h, grid_w) in 16px patches for each vision block in embeds_info order.
    """
    flat, _ = _compute_vlm_vision_token_keep_with_stats(ref_specs, vlm_keeps, block_grids, merge=merge, pairs=pairs)
    return flat


def _format_prune_delta(tokens_in: int, tokens_kept: int) -> str:
    pruned = tokens_in - tokens_kept
    pct = (100.0 * pruned / tokens_in) if tokens_in > 0 else 0.0
    return f"{tokens_in} -> {tokens_kept} (-{pruned}, {pct:.1f}%)"


def log_h3_encoder_token_pruning(references, conditioning) -> None:
    """Emit a concise single-line console summary when VLM and/or latent reference token pruning is active."""
    lat_stats: dict[str, list[int]] = {"image": [0, 0, 0], "video": [0, 0, 0]}
    for ref_blk in references or ():
        if not isinstance(ref_blk, Mapping):
            continue
        info = ref_blk.get("uc_ref_prune")
        keep = info.get("keep") if isinstance(info, Mapping) else None
        if not torch.is_tensor(keep):
            continue
        bucket = "image" if ref_blk.get("kind") == "image" else "video"
        lat_stats[bucket][0] += int(keep.numel())
        lat_stats[bucket][1] += int(keep.sum().item())
        lat_stats[bucket][2] += 1

    first_meta = conditioning[0][1] if (conditioning and len(conditioning[0]) > 1 and isinstance(conditioning[0][1], Mapping)) else {}
    text_rows = first_meta.get("uc_ref_prune_text_rows")
    vlm_stats = first_meta.get("uc_ref_prune_vlm_stats")
    vlm_active = torch.is_tensor(text_rows)
    lat_in = lat_stats["image"][0] + lat_stats["video"][0]
    lat_kept = lat_stats["image"][1] + lat_stats["video"][1]
    lat_active = lat_in > 0
    if not vlm_active and not lat_active:
        return

    media_kinds: list[str] = []
    for kind in ("image", "video"):
        vlm_cnt = int(vlm_stats.get(kind, (0, 0, 0))[2]) if isinstance(vlm_stats, Mapping) else 0
        if vlm_cnt > 0 or lat_stats[kind][2] > 0:
            media_kinds.append(kind)
    if not media_kinds and vlm_active:
        for ref_blk in references or ():
            if isinstance(ref_blk, Mapping) and ref_blk.get("kind") in ("image", "video", "video_audio"):
                k_name = "image" if ref_blk.get("kind") == "image" else "video"
                if k_name not in media_kinds:
                    media_kinds.append(k_name)
    media_str = "+".join(media_kinds) if media_kinds else "visual"
    target_str = "VLM+latent" if (vlm_active and lat_active) else ("VLM" if vlm_active else "latent")

    parts: list[str] = []
    if vlm_active:
        seq_in = int(text_rows.numel())
        seq_kept = int(text_rows.sum().item())
        win_suffix = f", windows={len(conditioning)}" if len(conditioning) > 1 else ""
        if isinstance(vlm_stats, Mapping) and (vlm_stats.get("image", [0])[0] > 0 or vlm_stats.get("video", [0])[0] > 0):
            v_in = int(vlm_stats.get("image", [0, 0, 0])[0]) + int(vlm_stats.get("video", [0, 0, 0])[0])
            v_kept = int(vlm_stats.get("image", [0, 0, 0])[1]) + int(vlm_stats.get("video", [0, 0, 0])[1])
            sub = [f"{k}[{vlm_stats[k][2]}] {vlm_stats[k][0]}->{vlm_stats[k][1]}" for k in ("image", "video") if k in vlm_stats and vlm_stats[k][2] > 0]
            parts.append(f"VLM vision {_format_prune_delta(v_in, v_kept)} ({', '.join(sub)}; text_seq {seq_in}->{seq_kept}{win_suffix})")
        else:
            parts.append(f"VLM text_seq {_format_prune_delta(seq_in, seq_kept)}{win_suffix}")
    if lat_active:
        sub = [f"{k}[{lat_stats[k][2]}] {lat_stats[k][0]}->{lat_stats[k][1]}" for k in ("image", "video") if lat_stats[k][2] > 0]
        parts.append(f"Latent masks {_format_prune_delta(lat_in, lat_kept)} ({', '.join(sub)})")

    logging.info("[UC MiniMax H3 Prune] Encoder (target=%s, media=%s): %s", target_str, media_str, " | ".join(parts))


@contextmanager
def qwen3vl_vision_token_prune_scope(
    clip,
    ref_specs: list[tuple[str, int, list[int] | None]],
    vlm_keeps: list[torch.Tensor | None],
    state: dict,
):
    """Scoped pre-hook on Qwen3-VL's language model to drop pruned vision tokens without duplicating Core VLM code."""
    if not any(k is not None for k in vlm_keeps):
        yield state
        return
    qwen = _resolve_clip_transformer(clip)
    llm = getattr(qwen, "model", None) if qwen is not None else None
    if llm is None:
        yield state
        return

    def _prune_pre_hook(_module, args, kwargs):
        vis = kwargs.get("visual_pos_masks")
        embeds = kwargs.get("embeds")
        embeds_info = kwargs.get("embeds_info") or []
        if vis is None or embeds is None or not embeds_info:
            logging.warning("[UtilsCollection MiniMax H3] Skipping vision-token pruning because required VLM hook inputs are missing.")
            return args, kwargs
        images = sorted((e for e in embeds_info if e.get("type") == "image"), key=lambda e: e["index"])
        if not images:
            logging.warning("[UtilsCollection MiniMax H3] Skipping vision-token pruning because embeds_info contains no image entries.")
            return args, kwargs
        grids: list[tuple[int, int]] = []
        for entry in images:
            extra = entry.get("extra")
            g = extra["grid"] if isinstance(extra, dict) else extra
            if g.ndim == 2:
                g = g[0]
            grids.append((int(g[1]), int(g[2])))
        raw_keep, vlm_stats = _compute_vlm_vision_token_keep_with_stats(ref_specs, vlm_keeps, grids)
        keep = raw_keep.to(device=vis.device)
        if int(vis.sum().item()) != int(keep.numel()):
            raise ValueError(f"Vision token prune mask length {keep.numel()} does not match {int(vis.sum().item())} vision tokens.")
        seq = int(embeds.shape[1])
        rows = torch.ones(seq, dtype=torch.bool, device=embeds.device)
        rows[vis[0]] = keep
        rows_cpu = rows.cpu()
        state["text_rows"] = rows_cpu
        state["vision_kept"] = int(keep.sum().item())
        state["vision_total"] = int(keep.numel())
        state["vlm_stats"] = vlm_stats

        new_kwargs = dict(kwargs)
        new_kwargs["embeds"] = embeds[:, rows]
        if new_kwargs.get("position_ids") is not None:
            new_kwargs["position_ids"] = new_kwargs["position_ids"][..., rows]
        if new_kwargs.get("attention_mask") is not None:
            new_kwargs["attention_mask"] = new_kwargs["attention_mask"][:, rows]
        new_kwargs["visual_pos_masks"] = vis[:, rows]
        if new_kwargs.get("deepstack_embeds") is not None:
            new_kwargs["deepstack_embeds"] = [d[keep] for d in new_kwargs["deepstack_embeds"]]
        if hasattr(qwen, "last_token_tags") and torch.is_tensor(qwen.last_token_tags) and qwen.last_token_tags.numel() == seq:
            qwen.last_token_tags = qwen.last_token_tags[rows_cpu]
        return args, new_kwargs

    handle = llm.register_forward_pre_hook(_prune_pre_hook, with_kwargs=True)
    try:
        yield state
    finally:
        handle.remove()


def _extract_uc_segment_meta(*sources) -> tuple[int | None, int | None]:
    ov = None
    pad = None
    for src in sources:
        if src is None:
            continue
        if ov is None:
            if hasattr(src, "_uc_overlap_frames"):
                ov = int(getattr(src, "_uc_overlap_frames"))
            elif isinstance(src, dict) and "_uc_overlap_frames" in src:
                ov = int(src["_uc_overlap_frames"])
        if pad is None:
            if hasattr(src, "_uc_padded_frames"):
                pad = int(getattr(src, "_uc_padded_frames"))
            elif isinstance(src, dict) and "_uc_padded_frames" in src:
                pad = int(src["_uc_padded_frames"])
    return ov, pad


def minimax_h3_empty_av_latent(width: int, height: int, length: int) -> tuple[dict, int]:
    """Create the batch-one joint video/audio latent expected by MiniMax H3."""
    ov, pad = _extract_uc_segment_meta(length)
    width = int(width)
    height = int(height)
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("MiniMax H3 width and height must be multiples of 32.")
    frame_count = minimax_h3_frame_count(length)
    video_t = 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2
    audio_t = round((frame_count / 24) * 40)
    device = comfy.model_management.intermediate_device()
    video = torch.zeros([1, 24, video_t, height // 16, width // 16], device=device)
    audio = torch.zeros([1, 32, 2, audio_t], device=device)
    out = {"samples": comfy.nested_tensor.NestedTensor((video, audio))}
    if ov is not None:
        out["uc_overlap_frames"] = ov
    if pad is not None:
        out["uc_padded_frames"] = pad
    return out, frame_count


def prepare_vlm_image(image: torch.Tensor, vlm_resolution: int) -> torch.Tensor:
    """Prepare a visual tensor for Qwen VLM presentation."""
    if not torch.is_tensor(image) or image.ndim != 4:
        raise ValueError("Expected 4D image tensor.")
    target = image[:1]
    if target.shape[-1] > 3:
        target = target[..., :3]
    b, h, w, c = target.shape
    if 256 <= vlm_resolution <= 4096:
        area = float(h * w)
        scale = math.sqrt(float(vlm_resolution * vlm_resolution) / area)
        th = max(28, round(h * scale / 28) * 28)
        tw = max(28, round(w * scale / 28) * 28)
        if (th, tw) != (h, w):
            chw = target.permute(0, 3, 1, 2)
            resized = F.interpolate(chw, size=(th, tw), mode="bilinear", align_corners=False)
            target = resized.permute(0, 2, 3, 1)
    return target


def prepare_minimax_h3_vlm_video_frames(frames: torch.Tensor, vlm_video_resolution: int) -> torch.Tensor:
    """Rescale video frames for Qwen VLM video conditioning."""
    if not torch.is_tensor(frames) or frames.ndim != 4:
        raise ValueError("Expected 4D video tensor.")
    if frames.shape[-1] > 3:
        frames = frames[..., :3]
    f, h, w, c = frames.shape
    if 256 <= vlm_video_resolution <= 4096:
        area = float(h * w)
        scale = math.sqrt(float(vlm_video_resolution * vlm_video_resolution) / area)
        th = max(28, round(h * scale / 28) * 28)
        tw = max(28, round(w * scale / 28) * 28)
        if (th, tw) != (h, w):
            chw = frames.permute(0, 3, 1, 2)
            resized = F.interpolate(chw, size=(th, tw), mode="bilinear", align_corners=False)
            frames = resized.permute(0, 2, 3, 1)
    return frames


def minimax_h3_video_sample_indices(frame_count: int, video_fps: int) -> list[int]:
    """Sample indices from video frames at specified FPS (assuming 24 fps native)."""
    step = max(1, round(24 / max(1, video_fps)))
    return list(range(0, frame_count, step))


def _unwrap_single(value):
    while isinstance(value, (tuple, list)):
        value = value[0] if len(value) > 0 else None
    return value


def _validate_minimax_h3_ref_media_audio_input(audio, audio_vae):
    audio_vae = _unwrap_single(audio_vae)
    if audio is None:
        return None, None, None
    if audio_vae is None:
        raise ValueError("MiniMax H3 requires audio_vae when audio is provided.")
    if not isinstance(audio, Mapping) or not torch.is_tensor(audio.get("waveform")):
        raise ValueError("MiniMax H3 audio must contain a waveform tensor.")
    waveform = audio["waveform"]
    sample_rate = audio.get("sample_rate")
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 3 or waveform.shape[-1] < 1 or not torch.isfinite(waveform).all() or not isinstance(sample_rate, (int, float)) or sample_rate <= 0:
        raise ValueError("MiniMax H3 audio requires a finite [batch, channels, samples] waveform and positive sample rate.")
    return audio_vae, waveform, sample_rate


def _encode_minimax_h3_audio_reference(audio, audio_vae, cache=None) -> dict | None:
    """Encode an audio track into an acoustic reference latent."""
    if audio is None:
        return None
    audio_vae, waveform, sample_rate = _validate_minimax_h3_ref_media_audio_input(audio, audio_vae)
    target_rate = getattr(audio_vae, "audio_sample_rate", 32000)
    if sample_rate != target_rate:
        waveform = torchaudio.functional.resample(waveform.float(), int(sample_rate), int(target_rate))
    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)
    elif waveform.shape[1] > 2:
        waveform = waveform[:, :2, :]
    hop_length = getattr(getattr(audio_vae, "first_stage_model", audio_vae), "hop_length", getattr(audio_vae, "downscale_ratio", None))
    if isinstance(hop_length, (int, float)) and hop_length > 1:
        hop = int(hop_length)
        rem = waveform.shape[-1] % hop
        if rem != 0:
            waveform = F.pad(waveform, (0, hop - rem))
    samples = waveform[:1].movedim(1, -1)
    latent = audio_vae.encode(samples) if cache is None else cache.encode_vae(audio_vae, samples, media="audio")
    if not torch.is_tensor(latent) or latent.ndim < 1 or latent.shape[-1] < 1:
        raise ValueError("MiniMax H3 audio VAE returned an invalid latent.")
    return {"kind": "audio", "audio_latent": latent, "ref_audio_t": latent.shape[-1]}


def _encode_minimax_h3_ref_media_video_frames(frames: torch.Tensor, vae, cache=None) -> dict:
    vae = _unwrap_single(vae)
    n = int(frames.shape[0])
    try:
        latent = vae.encode(frames) if cache is None else cache.encode_vae(vae, frames, media="video")
    except torch.OutOfMemoryError:
        if n > 22:
            k = (n - 5) // 17
            k1 = max(1, k // 2)
            split_idx = 5 + 17 * k1
            logging.warning("[UtilsCollection MiniMax H3] Video VAE OOM encoding %d frames; falling back to 2-chunk temporal split at frame %d.", n, split_idx)
            c1 = frames[:split_idx]
            c2 = frames[split_idx - 5:]
            lat1 = vae.encode(c1) if cache is None else cache.encode_vae(vae, c1, media="video")
            lat2 = vae.encode(c2) if cache is None else cache.encode_vae(vae, c2, media="video")
            latent = torch.cat([lat1, lat2[:, :, 2:]], dim=2)
        else:
            raise
    return {"kind": "video", "latent": latent, "latent_t": latent.shape[2], "latent_h": latent.shape[3], "latent_w": latent.shape[4], "ref_audio_t": 0, "audio_latent": None}


def prepare_minimax_h3_reference_video(video: torch.Tensor, vae, frame_count: int, encode_reference: bool = True, cache=None, generation_width: int | None = None, generation_height: int | None = None) -> tuple[torch.Tensor, dict | None]:
    """Format and VAE-encode video frames into an H3 reference block."""
    if not torch.is_tensor(video) or video.ndim != 4 or video.shape[0] < 1:
        raise ValueError("MiniMax H3 video must contain at least one frame.")
    frames = video
    if frames.shape[-1] > 3:
        frames = frames[..., :3]

    # Snap frames to H3's 17k+5 temporal grid
    n = min(frames.shape[0], int(frame_count))
    if n < 5:
        raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps).")
    while n % 17 != 5:
        n -= 1
    frames = frames[:n]

    # Canvas adaptation and strict 32-pixel spatial alignment for DiT 2x2 patches on 16x VAE
    source_height, source_width = frames.shape[1:3]
    target_width, target_height = minimax_h3_reference_video_size(source_width, source_height, generation_width, generation_height)

    if (frames.shape[2], frames.shape[1]) != (target_width, target_height):
        samples = frames.movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, target_width, target_height, "lanczos", "disabled")
        frames = samples.movedim(1, -1)

    ref_dict = None
    vae = _unwrap_single(vae)
    if encode_reference and vae is not None:
        ref_dict = _encode_minimax_h3_ref_media_video_frames(frames, vae, cache=cache)
    return frames, ref_dict


def extract_minimax_h3_reference_media(reference_media) -> tuple[list, list]:
    """
    Extracts and validates video and audio references from a reference_media container.
    Returns:
        parsed_videos: list of (video_tensor, paired_soundtrack_dict_or_None)
        parsed_audios: list of standalone_audio_dict
    """
    if not isinstance(reference_media, dict) and reference_media is not None:
        raise ValueError("MiniMax H3 reference_media must be a dictionary.")

    ref_videos = (reference_media or {}).get("reference_videos") or {}
    ref_video_audios = (reference_media or {}).get("reference_video_audios") or {}
    ref_audios = (reference_media or {}).get("reference_audios") or {}

    valid_videos = {k.split(".")[-1]: v for k, v in ref_videos.items() if v is not None}
    valid_video_audios = {k.split(".")[-1]: v for k, v in ref_video_audios.items() if v is not None}
    valid_audios = {k.split(".")[-1]: v for k, v in ref_audios.items() if v is not None}

    def get_ordinal(key):
        digits = re.findall(r"\d+", key)
        return int(digits[0]) if digits else 0

    parsed_videos = []
    used_soundtracks = set()
    if valid_videos:
        sorted_video_keys = sorted(valid_videos.keys(), key=get_ordinal)
        for k in sorted_video_keys:
            vid = valid_videos[k]
            v_ord = get_ordinal(k)
            soundtrack = None
            if v_ord:
                for a_key, a_val in valid_video_audios.items():
                    if a_val is not None and get_ordinal(a_key) == v_ord:
                        soundtrack = a_val
                        used_soundtracks.add(a_key)
                        break
            parsed_videos.append((vid, soundtrack))

    parsed_audios = []
    all_standalone = dict(valid_audios)
    for a_key, a_val in valid_video_audios.items():
        if a_key not in used_soundtracks and a_val is not None:
            all_standalone[a_key] = a_val

    if all_standalone:
        sorted_audio_keys = sorted(all_standalone.keys(), key=get_ordinal)
        for k in sorted_audio_keys:
            parsed_audios.append(all_standalone[k])

    return parsed_videos, parsed_audios


def _normalize_minimax_h3_ref_media_reference_images(reference_images, extra_kwargs: Mapping | None = None):
    ref_imgs = {k.split(".")[-1]: v for k, v in reference_images.items()} if isinstance(reference_images, dict) else {}
    if extra_kwargs:
        for k, v in extra_kwargs.items():
            norm_k = k.split(".")[-1]
            if norm_k.startswith("reference_image_") and v is not None:
                ref_imgs[norm_k] = v
    if not ref_imgs and not isinstance(reference_images, dict):
        return reference_images
    return ref_imgs


def _minimax_h3_ref_media_stage0_prepare(item: dict, cache) -> dict:
    clip = _unwrap_single(item.get("clip"))
    vae = _unwrap_single(item.get("vae"))
    audio_vae = _unwrap_single(item.get("audio_vae"))
    prompt = "" if item.get("prompt") is None else item.get("prompt")
    width = 1344 if item.get("width") is None else item.get("width")
    height = 768 if item.get("height") is None else item.get("height")
    length = 124 if item.get("length") is None else item.get("length")
    first_frame = item.get("first_frame")
    last_frame = item.get("last_frame")
    reference_images = _normalize_minimax_h3_ref_media_reference_images(item.get("reference_images"), item)
    multiplier = 1.0 if item.get("multiplier") is None else item.get("multiplier")
    ref_image_size = "match" if item.get("ref_image_size") is None else item.get("ref_image_size")
    ref_image_pruning = str(item.get("ref_image_pruning") or "off").strip().lower()
    if ref_image_pruning not in H3_REF_IMAGE_PRUNE_MODES:
        raise ValueError(f"Unsupported MiniMax H3 reference image pruning mode: {ref_image_pruning!r}")
    media_config = _unwrap_single(item.get("media_config"))
    img_prune_latent = ref_image_pruning in ("prune_latent", "prune_both")
    img_prune_vlm = ref_image_pruning in ("prune_vlm", "prune_both")
    ref_image_prune_threshold = 1.5 if item.get("ref_image_prune_threshold") is None else float(item.get("ref_image_prune_threshold"))
    ref_video_size = (media_config or {}).get("ref_video_size") or item.get("ref_video_size") or "core"
    vlm_resolution = 384 if item.get("vlm_resolution") is None else item.get("vlm_resolution")
    vlm_video_resolution = 384 if item.get("vlm_video_resolution") is None else item.get("vlm_video_resolution")
    reference_media = item.get("reference_media")
    visual_fusion_config = _unwrap_single(item.get("visual_fusion_config"))
    explicit_tf = bool(item.get("temporal_fusion", False))
    raw_cfg_tf_mode = (media_config or {}).get("temporal_fusion_mode", "off") if isinstance(media_config, Mapping) else "off"
    cfg_tf_mode = str(raw_cfg_tf_mode or "off").strip().lower()
    if cfg_tf_mode in ("disabled", "none", "false"):
        cfg_tf_mode = "off"
    if cfg_tf_mode not in MINIMAX_H3_TEMPORAL_FUSION_MODES:
        raise ValueError(f"Unsupported MiniMax H3 temporal fusion mode: {cfg_tf_mode}")
    temporal_fusion = explicit_tf or (cfg_tf_mode != "off")
    temporal_token_fusion = bool(item.get("temporal_token_fusion", False)) if explicit_tf else (cfg_tf_mode == "token_fusion")
    raw_item_tbc = _unwrap_single(item.get("text_blend_config"))
    cfg_text_blend = (media_config or {}).get("text_blend_config") if isinstance(media_config, Mapping) else None
    text_blend_config = raw_item_tbc if raw_item_tbc is not None else cfg_text_blend
    cfg_temp_vis = (media_config or {}).get("temporal_visual_fusion_config") if isinstance(media_config, Mapping) else None
    if cfg_temp_vis is not None:
        if not isinstance(cfg_temp_vis, Mapping):
            raise ValueError("MiniMax H3 temporal visual_fusion_config must be a mapping.")
        temporal_visual_config = dict(cfg_temp_vis)
    elif explicit_tf and visual_fusion_config is not None:
        temporal_visual_config = dict(visual_fusion_config)
    else:
        temporal_visual_config = {}

    parsed_videos, parsed_audios = extract_minimax_h3_reference_media(reference_media)
    if audio_vae is not None:
        for _vid_item, aud_item in parsed_videos:
            if aud_item is not None:
                _validate_minimax_h3_ref_media_audio_input(aud_item, audio_vae)
        for aud_item in parsed_audios:
            if aud_item is not None:
                _validate_minimax_h3_ref_media_audio_input(aud_item, audio_vae)

    latent, frame_count = minimax_h3_empty_av_latent(width, height, length)
    meta_sources = [length]
    for vid_item, aud_item in parsed_videos:
        meta_sources.extend((vid_item, aud_item))
    meta_sources.extend(parsed_audios)
    seg_ov, seg_pad = _extract_uc_segment_meta(*meta_sources)
    if seg_ov is not None:
        latent["uc_overlap_frames"] = seg_ov
    if seg_pad is not None:
        latent["uc_padded_frames"] = seg_pad

    video_fps = 2
    video_latent_mode = "full video"
    video_reference_resolution = 256
    video_latent_fps = 2.0
    refine_steps = 100
    ref_token_pruning = "off"
    prune_drop_rate = 0.70
    prune_motion_threshold = 5.0
    prune_detail_threshold = 1.0
    prune_vlm_tokens = True
    if media_config is not None:
        video_fps = int(media_config.get("video_fps", 2))
        video_latent_mode = media_config.get("video_latent_mode", "full video")
        video_reference_resolution = int(media_config.get("video_reference_resolution", 256))
        video_latent_fps = float(media_config.get("video_latent_fps", 2.0))
        refine_steps = int(media_config.get("refine_steps", 100))
        ref_token_pruning = str(media_config.get("ref_token_pruning", "off") or "off").strip().lower()
        prune_drop_rate = float(media_config.get("prune_drop_rate", 70)) / 100.0
        prune_motion_threshold = float(media_config.get("prune_motion_threshold", 5.0))
        prune_detail_threshold = float(media_config.get("prune_detail_threshold", 1.0))
        prune_vlm_tokens = bool(media_config.get("prune_vlm_tokens", True))

    encode_reference = video_latent_mode in ("full video", "pooled", "refined") and vae is not None
    vid_prune_latent = ref_token_pruning != "off" and encode_reference
    vid_prune_vlm = ref_token_pruning != "off" and prune_vlm_tokens
    prune_active = vid_prune_latent or vid_prune_vlm
    vid_prune_jobs: list[tuple[int, torch.Tensor]] = []

    prepared_reference_videos = []
    if parsed_videos:
        if ref_video_size not in ("core", "match"):
            raise ValueError(f"Unsupported MiniMax H3 reference video size: {ref_video_size}")
        for idx, (vid, soundtrack) in enumerate(parsed_videos):
            v_frames, _ = prepare_minimax_h3_reference_video(
                vid,
                vae,
                frame_count,
                encode_reference=False,
                cache=cache,
                generation_width=width if ref_video_size == "match" else None,
                generation_height=height if ref_video_size == "match" else None,
            )
            if prune_active:
                vid_prune_jobs.append((idx, v_frames))
            prepared_reference_videos.append((v_frames, soundtrack, None, None))

    flat_images = []
    if reference_images is not None:
        if isinstance(reference_images, dict):

            def get_num(k):
                digits = re.findall(r"\d+", k)
                return int(digits[0]) if digits else 0

            for k in sorted(reference_images.keys(), key=get_num):
                v = reference_images[k]
                if torch.is_tensor(v):
                    if v.ndim == 4:
                        for i in range(v.shape[0]):
                            flat_images.append(v[i:i + 1])
                    else:
                        flat_images.append(v)
        elif isinstance(reference_images, (list, tuple)):
            for v in reference_images:
                if torch.is_tensor(v):
                    if v.ndim == 4:
                        for i in range(v.shape[0]):
                            flat_images.append(v[i:i + 1])
                    else:
                        flat_images.append(v)
        elif torch.is_tensor(reference_images):
            if reference_images.ndim == 4:
                for i in range(reference_images.shape[0]):
                    flat_images.append(reference_images[i:i + 1])
            else:
                flat_images.append(reference_images)

    visual_sources = []
    if first_frame is not None:
        visual_sources.append(("first frame", first_frame))
    if last_frame is not None:
        visual_sources.append(("last frame", last_frame))
    visual_sources.extend((f"reference image {index}", image) for index, image in enumerate(flat_images, start=1))
    for label, image in visual_sources:
        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1 or image.shape[1] < 1 or image.shape[2] < 1 or image.shape[3] < 3:
            received = tuple(image.shape) if torch.is_tensor(image) else type(image).__name__
            raise ValueError(f"MiniMax H3 {label} must contain exactly one BHWC image with at least three channels (got {received}).")

    target_audio = _unwrap_single(item.get("target_audio"))
    if target_audio is not None:
        _validate_minimax_h3_ref_media_audio_input(target_audio, audio_vae)

    prepared_first = None
    if first_frame is not None and ref_image_size != "none" and vae is not None:
        samples = first_frame[..., :3].movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled")
        prepared_first = samples.movedim(1, -1)
    prepared_last = None
    if last_frame is not None and ref_image_size != "none" and vae is not None:
        samples = last_frame[..., :3].movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, width, height, "lanczos", "center")
        prepared_last = samples.movedim(1, -1)

    prepared_images: list[tuple[torch.Tensor, int, int] | None] = []
    img_prune_masks: list[H3RefPruneMasks | None] = [None] * len(flat_images)
    img_vlm_keeps: list[torch.Tensor | None] = [None] * len(flat_images)
    img_prune_jobs: list[tuple[int, torch.Tensor, bool]] = []
    for idx, img in enumerate(flat_images):
        score_img = img
        has_latent_img = False
        if ref_image_size != "none" and vae is not None:
            img_h, img_w = img.shape[1], img.shape[2]
            if ref_image_size == "match":
                scale = min(1.0, math.sqrt((width * height) / (img_w * img_h)))
            elif ref_image_size == "max":
                scale = min(1.0, 2048.0 / min(img_w, img_h))
            else:
                scale = 1.0
            tw = max(32, round(img_w * scale / 32) * 32)
            th = max(32, round(img_h * scale / 32) * 32)

            prepared_img = img
            if (img.shape[2], img.shape[1]) != (tw, th):
                samples = img[..., :3].movedim(-1, 1)
                samples = comfy.utils.common_upscale(samples, tw, th, "lanczos", "disabled")
                prepared_img = samples.movedim(1, -1)
            prepared_images.append((prepared_img, tw, th))
            score_img = prepared_img
            has_latent_img = True
        else:
            prepared_images.append(None)
        need_latent_mask = img_prune_latent and has_latent_img
        if need_latent_mask or img_prune_vlm:
            img_prune_jobs.append((idx, score_img[0] if score_img.ndim == 4 else score_img, need_latent_mask))

    vid_prune_masks: list[H3RefPruneMasks | None] = [None] * len(prepared_reference_videos)
    if vid_prune_jobs or img_prune_jobs:
        workers = max(1, min(3, len(vid_prune_jobs) + len(img_prune_jobs)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="uc_h3_ref_prune") as pool:
            vid_futures = [(vid_idx, pool.submit(compute_h3_reference_prune_masks, frames, "video", ref_token_pruning, prune_drop_rate, prune_vlm_tokens, motion_threshold=prune_motion_threshold, detail_threshold=prune_detail_threshold)) for vid_idx, frames in vid_prune_jobs]
            img_futures = [(idx, need_latent_mask, pool.submit(compute_h3_reference_prune_masks, frames, "image", "threshold", 0.70, img_prune_vlm, detail_threshold=ref_image_prune_threshold)) for idx, frames, need_latent_mask in img_prune_jobs]
            for vid_idx, fut in vid_futures:
                vid_prune_masks[vid_idx] = fut.result()
            for idx, need_latent_mask, fut in img_futures:
                res = fut.result()
                if need_latent_mask:
                    img_prune_masks[idx] = res
                if img_prune_vlm:
                    img_vlm_keeps[idx] = res.vlm_keep

    return {
        "clip": clip,
        "vae": vae,
        "audio_vae": audio_vae,
        "prompt": prompt,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "prepared_first": prepared_first,
        "prepared_last": prepared_last,
        "target_audio": target_audio,
        "has_target_audio": False,
        "valid_audio_latent_frames": 0,
        "prepared_images": prepared_images,
        "flat_images": flat_images,
        "parsed_audios": parsed_audios,
        "prepared_reference_videos": prepared_reference_videos,
        "prepared_reference_audios": [],
        "encode_reference": encode_reference,
        "video_latent_mode": video_latent_mode,
        "video_reference_resolution": video_reference_resolution,
        "video_latent_fps": video_latent_fps,
        "keyframes": [],
        "image_references": [],
        "references": [],
        "ref_prune_masks_by_id": {},
        "vid_prune_latent": vid_prune_latent,
        "vid_prune_masks": vid_prune_masks,
        "img_prune_masks": img_prune_masks,
        "img_vlm_keeps": img_vlm_keeps,
        "ref_token_pruning": ref_token_pruning if prune_active else "off",
        "prune_drop_rate": prune_drop_rate,
        "prune_motion_threshold": prune_motion_threshold,
        "prune_detail_threshold": prune_detail_threshold,
        "prune_vlm_tokens": vid_prune_vlm or (img_prune_vlm and bool(flat_images)),
        "latent": latent,
        "frame_count": frame_count,
        "seg_ov": seg_ov,
        "seg_pad": seg_pad,
        "multiplier": multiplier,
        "vlm_resolution": vlm_resolution,
        "vlm_video_resolution": vlm_video_resolution,
        "video_fps": video_fps,
        "refine_steps": refine_steps,
        "media_config": media_config,
        "visual_fusion_config": visual_fusion_config,
        "temporal_visual_config": temporal_visual_config,
        "temporal_fusion": temporal_fusion,
        "temporal_token_fusion": temporal_token_fusion,
        "text_blend_config": text_blend_config,
    }


def _minimax_h3_ref_media_stage2_vae(item: dict, stage1_res: dict, cache) -> None:
    vae = stage1_res["vae"]
    frame_count = stage1_res["frame_count"]
    prepared_first = stage1_res["prepared_first"]
    prepared_last = stage1_res["prepared_last"]
    prepared_images = stage1_res["prepared_images"]
    prepared_reference_videos = stage1_res["prepared_reference_videos"]
    encode_reference = stage1_res["encode_reference"]
    video_latent_mode = stage1_res["video_latent_mode"]
    video_reference_resolution = stage1_res["video_reference_resolution"]
    video_latent_fps = stage1_res["video_latent_fps"]
    refine_steps = int(stage1_res.get("refine_steps", 100))
    vid_prune_latent = bool(stage1_res.get("vid_prune_latent", False))
    vid_prune_masks = stage1_res.get("vid_prune_masks") or []
    img_prune_masks = stage1_res.get("img_prune_masks") or []

    ref_prune_masks_by_id: dict[int, H3RefPruneMasks] = {}
    updated_videos = []
    for idx, (v_frames, soundtrack, _old_v_ref, a_ref) in enumerate(prepared_reference_videos):
        v_ref = None
        if encode_reference and vae is not None:
            v_ref = _encode_minimax_h3_ref_media_video_frames(v_frames, vae, cache=cache)
            if video_latent_mode in ("pooled", "refined"):
                from .model_helpers import _refine_minimax_h3_visual_latent

                source_latent_t = v_ref["latent"].shape[2]
                target_latent_frames = max(1, min(source_latent_t, round(source_latent_t * (video_latent_fps / 24.0))))
                target_shape = _minimax_h3_equivalent_square_pool_shape(v_ref["latent"], video_reference_resolution, target_latent_frames)
                if target_shape == tuple(v_ref["latent"].shape[2:]):
                    pooled_latent = v_ref["latent"].clone()
                else:
                    pooled_latent = F.adaptive_avg_pool3d(v_ref["latent"].to(torch.float32), target_shape).to(v_ref["latent"].dtype)
                final_latent = _refine_minimax_h3_visual_latent(v_ref["latent"], pooled_latent, refine_steps) if video_latent_mode == "refined" else pooled_latent
                v_ref = {**v_ref, "latent": final_latent, "latent_t": final_latent.shape[2], "latent_h": final_latent.shape[3], "latent_w": final_latent.shape[4]}
            v_ref["kind"] = "video"
            v_ref["ref_audio_t"] = 0
            v_ref["audio_latent"] = None
            if vid_prune_latent and idx < len(vid_prune_masks) and vid_prune_masks[idx] is not None:
                ref_prune_masks_by_id[id(v_ref)] = retarget_h3_prune_masks_for_latent(
                    vid_prune_masks[idx],
                    v_ref["latent"],
                    mode=stage1_res["ref_token_pruning"],
                    drop_rate=stage1_res["prune_drop_rate"],
                    motion_threshold=stage1_res["prune_motion_threshold"],
                    detail_threshold=stage1_res["prune_detail_threshold"],
                )
        updated_videos.append((v_frames, soundtrack, v_ref, a_ref))

    keyframes = []
    if prepared_first is not None and vae is not None:
        latent_first = vae.encode(prepared_first) if cache is None else cache.encode_vae(vae, prepared_first, media="image")
        keyframes.append({"resolved_frame_index": 0, "latent": latent_first})
    if prepared_last is not None and vae is not None:
        latent_last = vae.encode(prepared_last) if cache is None else cache.encode_vae(vae, prepared_last, media="image")
        keyframes.append({"resolved_frame_index": frame_count - 1, "latent": latent_last})
    keyframes.sort(key=lambda kf: kf["resolved_frame_index"])

    image_references = []
    for idx, entry in enumerate(prepared_images):
        if entry is None or vae is None:
            continue
        prepared_img, tw, th = entry
        latent_img = vae.encode(prepared_img) if cache is None else cache.encode_vae(vae, prepared_img, media="image")
        img_ref = {"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": latent_img}
        image_references.append(img_ref)
        if idx < len(img_prune_masks) and img_prune_masks[idx] is not None:
            ref_prune_masks_by_id[id(img_ref)] = img_prune_masks[idx]

    stage1_res["prepared_reference_videos"] = updated_videos
    stage1_res["keyframes"] = keyframes
    stage1_res["image_references"] = image_references
    stage1_res["references"] = [*image_references, *(v_ref for _, _, v_ref, _ in updated_videos if v_ref is not None)]
    stage1_res["ref_prune_masks_by_id"] = ref_prune_masks_by_id


def _minimax_h3_ref_media_stage3_audio_vae(item: dict, stage1_res: dict, cache) -> None:
    audio_vae = stage1_res.get("audio_vae") if "audio_vae" in stage1_res else _unwrap_single(item.get("audio_vae"))
    prepared_reference_videos = stage1_res["prepared_reference_videos"]
    parsed_audios = stage1_res["parsed_audios"]

    ref_prune_masks_by_id = stage1_res.get("ref_prune_masks_by_id") or {}
    updated_reference_videos = []
    for v_frames, soundtrack, v_ref, _ in prepared_reference_videos:
        a_ref = None
        if soundtrack is not None and audio_vae is not None:
            a_ref = _encode_minimax_h3_audio_reference(soundtrack, audio_vae, cache=cache)
        if v_ref is not None and a_ref is not None:
            old_id = id(v_ref)
            v_ref = {**v_ref, "kind": "video_audio", "ref_audio_t": a_ref["ref_audio_t"], "audio_latent": a_ref["audio_latent"]}
            if old_id in ref_prune_masks_by_id:
                ref_prune_masks_by_id[id(v_ref)] = ref_prune_masks_by_id[old_id]
            a_ref = None
        updated_reference_videos.append((v_frames, soundtrack, v_ref, a_ref))

    prepared_reference_audios = []
    for aud in parsed_audios:
        a_ref = None
        if aud is not None and audio_vae is not None:
            a_ref = _encode_minimax_h3_audio_reference(aud, audio_vae, cache=cache)
        if aud is not None:
            prepared_reference_audios.append((aud, a_ref))

    references = list(stage1_res["image_references"])
    for _, _, v_ref, _ in updated_reference_videos:
        if v_ref is not None:
            references.append(v_ref)
    for _, _, _, a_ref in updated_reference_videos:
        if a_ref is not None:
            references.append(a_ref)
    for _, a_ref in prepared_reference_audios:
        if a_ref is not None:
            references.append(a_ref)

    stage1_res["prepared_reference_videos"] = updated_reference_videos
    stage1_res["prepared_reference_audios"] = prepared_reference_audios
    stage1_res["references"] = references

    target_audio = stage1_res.get("target_audio")
    if target_audio is not None:
        audio_vae_resolved, waveform, sample_rate = _validate_minimax_h3_ref_media_audio_input(target_audio, audio_vae)
        frame_count = stage1_res["frame_count"]
        target_duration_s = frame_count / 24.0
        max_samples = round(target_duration_s * float(sample_rate))
        if max_samples > 0 and waveform.shape[-1] > max_samples:
            waveform = waveform[..., :max_samples]
        if max_samples <= 0 or waveform.shape[-1] < 1:
            stage1_res["has_target_audio"] = False
            stage1_res["valid_audio_latent_frames"] = 0
        else:
            trimmed_audio = {**target_audio, "waveform": waveform}
            a_ref = _encode_minimax_h3_audio_reference(trimmed_audio, audio_vae_resolved, cache=cache)
            encoded = a_ref["audio_latent"]
            latent = stage1_res["latent"]
            video_lat, audio_lat = latent["samples"].unbind()
            if encoded.shape[:-1] != audio_lat.shape[:-1]:
                raise ValueError(f"MiniMax H3 target_audio latent shape {tuple(encoded.shape)} is incompatible with target audio latent {tuple(audio_lat.shape)}.")
            valid_audio_latent_frames = min(audio_lat.shape[-1], encoded.shape[-1])
            audio_lat = torch.zeros_like(audio_lat)
            audio_lat[..., :valid_audio_latent_frames] = encoded[..., :valid_audio_latent_frames].to(device=audio_lat.device, dtype=audio_lat.dtype)
            latent["samples"] = comfy.nested_tensor.NestedTensor((video_lat, audio_lat))
            stage1_res["has_target_audio"] = True
            stage1_res["valid_audio_latent_frames"] = valid_audio_latent_frames


def slice_pruned_minimax_token_tags(cond_list, text_rows) -> None:
    """Slice unpruned minimax_token_tags to match pruned conditioning sequence length."""
    if not torch.is_tensor(text_rows):
        return
    expected_len = int(text_rows.sum().item())
    for tensor, metadata in cond_list:
        tags = metadata.get("minimax_token_tags")
        if torch.is_tensor(tags) and tags.ndim == 1 and tags.numel() == text_rows.numel() and expected_len == tensor.shape[1] and tags.numel() != tensor.shape[1]:
            metadata["minimax_token_tags"] = tags[text_rows.to(device=tags.device, dtype=torch.bool)]


def _minimax_h3_ref_media_stage3_clip(item: dict, stage1_res: dict, cache):
    clip = cache.prepare_clip(stage1_res["clip"])
    prompt = stage1_res["prompt"]
    first_frame = stage1_res["first_frame"]
    last_frame = stage1_res["last_frame"]
    flat_images = stage1_res["flat_images"]
    prepared_reference_videos = stage1_res["prepared_reference_videos"]
    parsed_audios = stage1_res["parsed_audios"]
    vlm_resolution = stage1_res["vlm_resolution"]
    vlm_video_resolution = stage1_res["vlm_video_resolution"]
    video_fps = stage1_res["video_fps"]
    media_config = stage1_res["media_config"]
    temporal_visual_config = stage1_res.get("temporal_visual_config") or {}
    temporal_fusion = stage1_res["temporal_fusion"]
    temporal_token_fusion = stage1_res["temporal_token_fusion"]
    text_blend_config = stage1_res["text_blend_config"]
    multiplier = stage1_res["multiplier"]

    reference_items = []
    vlm_prune_specs: list[tuple[str, int, list[int] | None]] = []
    vlm_prune_keeps: list[torch.Tensor | None] = []
    ref_prune_masks_by_id = stage1_res.get("ref_prune_masks_by_id") or {}
    vid_prune_masks = stage1_res.get("vid_prune_masks") or []
    img_vlm_keeps = stage1_res.get("img_vlm_keeps") or []
    prune_vlm_tokens = bool(stage1_res.get("prune_vlm_tokens", False))

    if first_frame is not None:
        vlm_first = prepare_vlm_image(first_frame, vlm_resolution)
        reference_items.append({"type": "image", "data": vlm_first})
        vlm_prune_specs.append(("image", 1, None))
        vlm_prune_keeps.append(None)
    if last_frame is not None:
        vlm_last = prepare_vlm_image(last_frame, vlm_resolution)
        reference_items.append({"type": "image", "data": vlm_last})
        vlm_prune_specs.append(("image", 1, None))
        vlm_prune_keeps.append(None)
    for idx, img in enumerate(flat_images):
        vlm_img = prepare_vlm_image(img, vlm_resolution)
        reference_items.append({"type": "image", "data": vlm_img})
        vlm_prune_specs.append(("image", 1, None))
        vlm_prune_keeps.append(img_vlm_keeps[idx] if idx < len(img_vlm_keeps) else None)

    for idx, (v_frames, _s_track, v_ref, _a_ref) in enumerate(prepared_reference_videos):
        sample_indices = minimax_h3_video_sample_indices(v_frames.shape[0], video_fps)
        vlm_frames = prepare_minimax_h3_vlm_video_frames(v_frames[sample_indices], vlm_video_resolution)
        timestamps = [Fraction(index, 24) for index in sample_indices]
        if vlm_frames.shape[0] % 2 == 1:
            vlm_frames = torch.cat([vlm_frames, vlm_frames[-1:]], dim=0)
            timestamps.append(timestamps[-1])
        reference_items.append({"type": "video", "data": vlm_frames, "timestamps": timestamps})
        vlm_prune_specs.append(("video", int(v_frames.shape[0]), list(sample_indices)))
        mask_entry = vid_prune_masks[idx] if idx < len(vid_prune_masks) else (ref_prune_masks_by_id.get(id(v_ref)) if v_ref is not None else None)
        vlm_prune_keeps.append(mask_entry.vlm_keep if (prune_vlm_tokens and mask_entry is not None) else None)

    for _v_frames, s_track, _v_ref, _a_ref in prepared_reference_videos:
        if s_track is not None:
            reference_items.append({"type": "audio"})
    for aud in parsed_audios:
        if aud is not None:
            reference_items.append({"type": "audio"})

    temporal_encode = None
    if temporal_fusion and prepared_reference_videos:
        temporal_config = media_config or {}
        density = temporal_config.get("temporal_density", 1)
        method = temporal_config.get("temporal_fusion_method", "consensus")
        if isinstance(density, bool) or not isinstance(density, numbers.Integral) or not 1 <= density <= 24:
            raise ValueError("MiniMax H3 temporal density must be an integer from 1 to 24.")
        if method not in ("consensus", "spatial"):
            raise ValueError("Unsupported MiniMax H3 temporal fusion method.")
        default_consensus = {"blend_preset": "custom", "alignment_method": "index", "consensus_type": "median", "power_alpha": 2.0, "diversity_beta": 0.0, "rescale_norm": True, "global_scale": 1.0}
        settings = resolve_consensus_blend_settings(default_consensus if text_blend_config is None else text_blend_config)
        visual_config = temporal_visual_config
        visual_method = visual_config.get("visual_fusion_method", "off")
        enabled = settings["blend_preset"] != "off" if method == "consensus" else visual_method != "off"

        if density > 1 and enabled:
            all_frame_pairs = []
            for v_frames, _s_track, _v_ref, _a_ref in prepared_reference_videos:
                indices = minimax_h3_video_sample_indices(v_frames.shape[0], video_fps)
                v_pairs = minimax_h3_temporal_frame_pairs(v_frames.shape[0], indices, int(density))
                for block in v_pairs:
                    all_frame_pairs.append([(v_frames, pair) for pair in block])

            def fuse_video_block(sources, grids, deepstack):

                def compute():
                    return fuse_temporal_block(sources, method, settings, visual_config, grids, spatial_fuse_callback=fuse_visual_token_sources, position_score_callback=_position_biased_similarity_scores, deepstack_layers=deepstack)

                if len(sources) == 1 or temporal_token_fusion:
                    return compute()
                return cache.get_or_compute("encoded_section", {"sources": sources, "grids": grids, "deepstack": deepstack, "method": method, "settings": temporal_cache_settings(method, settings, visual_config), "section": "temporal_post_qwen", "device": str(sources[0].device)}, compute)

            def temporal_encode(tokens, encode_tokens_callback=None):
                return encode_temporal_conditioning(
                    clip,
                    tokens,
                    all_frame_pairs,
                    lambda pair_info: prepare_minimax_h3_vlm_video_frames(pair_info[0][list(pair_info[1])], vlm_video_resolution),
                    token_fusion=temporal_token_fusion,
                    fusion_callback=fuse_video_block,
                    encode_tokens_callback=encode_tokens_callback or (lambda value: _encode_scheduled_with_visual_path(clip, value, "grid-deepstack", cache=cache)),
                    active_clip_model_callback=_active_clip_model,
                    encode_preprocessed_callback=_encode_preprocessed_clip_model,
                    visual_context_callback=lambda: qwen3vl_visual_encoder_path(clip, "grid-deepstack"),
                    video_grid_callback=lambda data, size: visual_fusion_grid(data, size, False),
                    token_spans_callback=build_token_to_conditioning_map,
                    cache=cache,
                )

    tokenize_callback = lambda text: clip.tokenize(text, minimax_ref_items=reference_items)
    active_encode_callback = temporal_encode
    if active_encode_callback is None and prune_vlm_tokens and any(k is not None for k in vlm_prune_keeps):
        prune_section_inputs = {
            "uc_vlm_prune_keeps": [None if k is None else k.bool().cpu() for k in vlm_prune_keeps],
            "uc_vlm_prune_specs": [(k, n, None if s is None else list(s)) for k, n, s in vlm_prune_specs],
        }

        def active_encode_callback(tokens, encode_tokens_callback=None):

            def _compute():
                prune_state: dict = {}
                with qwen3vl_visual_encoder_path(clip, "grid-deepstack"), qwen3vl_vision_token_prune_scope(clip, vlm_prune_specs, vlm_prune_keeps, prune_state):
                    out_cond = clip.encode_from_tokens_scheduled(tokens)
                text_rows = prune_state.get("text_rows")
                if text_rows is not None:
                    cond_vals = {"uc_ref_prune_text_rows": text_rows}
                    if prune_state.get("vlm_stats") is not None:
                        cond_vals["uc_ref_prune_vlm_stats"] = prune_state["vlm_stats"]
                    out_cond = node_helpers.conditioning_set_values(out_cond, cond_vals)
                    slice_pruned_minimax_token_tags(out_cond, text_rows)
                return out_cond

            if cache is not None:
                return cache.encode_scheduled(clip, tokens, "grid-deepstack", _compute, section_inputs=prune_section_inputs)
            return _compute()

    conditioning = encode_embedding_classical_scaled_bias(clip, prompt, tokenize_callback=tokenize_callback, visual_encoder_path="grid-deepstack", encode_callback=active_encode_callback, cache=cache)

    actual_prompt = strip_contextual_weight_syntax(prompt or "")
    prompt_entries = _minimax_h3_text_entries(clip, actual_prompt)
    prompt_spans = [_conditioning_token_span(entry) for entry in prompt_entries]
    if any(span is None for span in prompt_spans):
        raise ValueError("MiniMax H3 prompt contains an unsupported embedding span.")
    prompt_length = sum(prompt_spans)

    layout_conditioning = []
    empty_padding = not actual_prompt and not reference_items
    for tensor, metadata in conditioning:
        metadata = metadata.copy()
        tags = metadata.get("minimax_token_tags")
        if not torch.is_tensor(tags) or tags.numel() != tensor.shape[1]:
            tags = token_tags_from_embeds_info(tensor.shape[1], metadata.get("embeds_info", {}))
            metadata["minimax_token_tags"] = tags
        boundary = 0 if empty_padding else tensor.shape[1] - prompt_length
        metadata[LAYOUT_KEY] = build_layout(tensor, tags, boundary)
        layout_conditioning.append([tensor, metadata])
    conditioning = layout_conditioning

    if multiplier != 1.0:
        scaled = []
        for tensor, metadata in conditioning:
            meta = metadata.copy()
            pooled = meta.get("pooled_output")
            if pooled is not None:
                meta["pooled_output"] = pooled * multiplier
            scaled.append([tensor * multiplier, meta])
        conditioning = scaled

    return conditioning


def _package_minimax_h3_ref_media_stage4(stage1_res: dict, conditioning):
    keyframes = stage1_res["keyframes"]
    references = stage1_res["references"]
    ref_prune_masks_by_id = stage1_res.get("ref_prune_masks_by_id") or {}
    seg_ov = stage1_res["seg_ov"]
    seg_pad = stage1_res["seg_pad"]
    frame_count = stage1_res["frame_count"]
    latent = stage1_res["latent"]

    text_rows = None
    vlm_stats = None
    if conditioning and len(conditioning[0]) > 1 and isinstance(conditioning[0][1], dict):
        text_rows = conditioning[0][1].get("uc_ref_prune_text_rows")
        vlm_stats = conditioning[0][1].get("uc_ref_prune_vlm_stats")
    if (ref_prune_masks_by_id or text_rows is not None) and references:
        tagged_refs = []
        any_tagged = False
        for ref_blk in references:
            mask_entry = ref_prune_masks_by_id.get(id(ref_blk))
            if mask_entry is not None:
                blk = dict(ref_blk)
                blk["uc_ref_prune"] = {"keep": mask_entry.keep.bool().cpu().clone(), "text_rows": text_rows, "vlm_stats": vlm_stats}
                tagged_refs.append(blk)
                any_tagged = True
            else:
                tagged_refs.append(ref_blk)
        if not any_tagged and text_rows is not None:
            for idx, ref_blk in enumerate(tagged_refs):
                if ref_blk.get("kind") in ("image", "video", "video_audio"):
                    blk = dict(ref_blk)
                    blk["uc_ref_prune"] = {"keep": None, "text_rows": text_rows, "vlm_stats": vlm_stats}
                    tagged_refs[idx] = blk
                    break
        references = tagged_refs

    has_target_audio = bool(stage1_res.get("has_target_audio", False))
    valid_audio_latent_frames = int(stage1_res.get("valid_audio_latent_frames") or 0)
    if has_target_audio:
        video_lat, audio_lat = latent["samples"].unbind()
        video_mask = torch.ones_like(video_lat)
        audio_mask = torch.ones_like(audio_lat)
        audio_mask[..., :valid_audio_latent_frames] = 0
        latent["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))

    metadata = {}
    if keyframes:
        metadata["minimax_keyframes"] = keyframes
    if references:
        metadata["minimax_refs"] = references
    if seg_ov is not None:
        metadata["uc_overlap_frames"] = seg_ov
    if seg_pad is not None:
        metadata["uc_padded_frames"] = seg_pad
    metadata["minimax_frame_count"] = frame_count
    conditioning = node_helpers.conditioning_set_values(conditioning, metadata)
    log_h3_encoder_token_pruning(references, conditioning)
    return conditioning, latent


def execute_batch_minimax_h3_reference_media_image_to_video(items: list[dict], enable_caching: str = "all") -> tuple[list, list]:
    """Execute MiniMax H3 Reference Media encoding across a list of entries in strictly type-ordered stages.

    Stages:
      0. CPU validation, frame resizing, and PyAV reference prune masks for entries 0..N-1
      1. All CLIP VLM encoding for entries 0..N-1 (25.8 GB Qwen3-VL loaded once first)
      2. All Video/Image VAE encoding for entries 0..N-1 (VAE remains loaded once)
      3. All Audio VAE encoding for entries 0..N-1 strictly last (Audio VAE loaded once)
      4. Assembly & Packaging in exact original order [0..N-1]
    """
    if not items:
        return [], []
    for item in items:
        clip = _unwrap_single(item.get("clip"))
        if not is_minimax_h3_text_encoder(clip):
            raise ValueError("Advanced MiniMax H3 Reference Media to Video requires the qwen3vl_32b text encoder.")

    with H3EncoderCache(enable_caching) as cache:
        stage_results = []
        for item in items:
            comfy.model_management.throw_exception_if_processing_interrupted()
            stage_results.append(_minimax_h3_ref_media_stage0_prepare(item, cache))

        clip_results = []
        for i, item in enumerate(items):
            comfy.model_management.throw_exception_if_processing_interrupted()
            clip_results.append(_minimax_h3_ref_media_stage3_clip(item, stage_results[i], cache))

        for i, item in enumerate(items):
            comfy.model_management.throw_exception_if_processing_interrupted()
            _minimax_h3_ref_media_stage2_vae(item, stage_results[i], cache)

        for i, item in enumerate(items):
            comfy.model_management.throw_exception_if_processing_interrupted()
            _minimax_h3_ref_media_stage3_audio_vae(item, stage_results[i], cache)

        all_conds = []
        all_latents = []
        for i in range(len(items)):
            comfy.model_management.throw_exception_if_processing_interrupted()
            cond, lat = _package_minimax_h3_ref_media_stage4(stage_results[i], clip_results[i])
            all_conds.append(cond)
            all_latents.append(lat)

        return all_conds, all_latents


def execute_advanced_minimax_h3_reference_media_image_to_video(
    clip,
    vae,
    prompt: str,
    width: int,
    height: int,
    length: int,
    first_frame=None,
    last_frame=None,
    reference_images=None,
    multiplier: float = 1.0,
    ref_image_size: str = "match",
    ref_image_pruning: str = "off",
    ref_image_prune_threshold: float = 1.5,
    ref_video_size: str = "core",
    vlm_resolution: int = 384,
    vlm_video_resolution: int = 384,
    media_config=None,
    audio_vae=None,
    cache=None,
    enable_caching: str = "all",
    reference_media=None,
    visual_fusion_config=None,
    temporal_fusion=False,
    temporal_token_fusion=False,
    text_blend_config=None,
    target_audio=None,
    **kwargs,
):
    """Build coordinated Qwen conditioning, H3 controls, and AV latent strictly from reference_media."""
    clip = _unwrap_single(clip)
    if not is_minimax_h3_text_encoder(clip):
        raise ValueError("Advanced MiniMax H3 Reference Media to Video requires the qwen3vl_32b text encoder.")
    item = {
        "clip": clip,
        "vae": vae,
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": length,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "reference_images": _normalize_minimax_h3_ref_media_reference_images(reference_images, kwargs),
        "multiplier": multiplier,
        "ref_image_size": ref_image_size,
        "ref_image_pruning": ref_image_pruning,
        "ref_image_prune_threshold": ref_image_prune_threshold,
        "ref_video_size": ref_video_size,
        "vlm_resolution": vlm_resolution,
        "vlm_video_resolution": vlm_video_resolution,
        "media_config": media_config,
        "audio_vae": audio_vae,
        "reference_media": reference_media,
        "visual_fusion_config": visual_fusion_config,
        "temporal_fusion": temporal_fusion,
        "temporal_token_fusion": temporal_token_fusion,
        "text_blend_config": text_blend_config,
        "target_audio": target_audio,
    }
    if cache is not None:
        prep = _minimax_h3_ref_media_stage0_prepare(item, cache)
        cond = _minimax_h3_ref_media_stage3_clip(item, prep, cache)
        _minimax_h3_ref_media_stage2_vae(item, prep, cache)
        _minimax_h3_ref_media_stage3_audio_vae(item, prep, cache)
        return _package_minimax_h3_ref_media_stage4(prep, cond)

    all_conds, all_latents = execute_batch_minimax_h3_reference_media_image_to_video([item], enable_caching=enable_caching)
    return all_conds[0], all_latents[0]

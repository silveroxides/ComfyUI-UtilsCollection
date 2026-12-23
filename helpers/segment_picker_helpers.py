"""Interactive SAM3 / SAM3.1 segment picker helpers, session cache, and PromptServer routes."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .model_helpers import detect_sam3

PICKER_PALETTE = [(230, 70, 60), (45, 125, 225), (50, 180, 90), (235, 205, 35), (205, 55, 180), (30, 200, 205), (240, 130, 35), (135, 75, 210), (120, 200, 60), (225, 95, 150), (80, 160, 230), (190, 150, 90)]
DEFAULT_PICKER_CONCEPTS = "person, animal"
PREVIEW_MAX_SIDE = 1024
MAX_PICKER_SESSIONS = 12
MAX_SESSION_ASSETS = 96
SESSION_TTL_SECONDS = 3600.0
MAX_SESSION_ASSET_BYTES = 32 * 1024 * 1024
MAX_TOTAL_ASSET_BYTES = 128 * 1024 * 1024
MAX_EVICTED_SESSION_TOMBSTONES = 128
MAX_EVICTED_SESSION_ASSETS = 256

_PICKER_SESSIONS: OrderedDict[str, dict] = OrderedDict()
_EVICTED_SESSIONS: OrderedDict[str, float] = OrderedDict()
_SESSION_LOCK = threading.RLock()
_ROUTES_REGISTERED = False


def parse_picker_state(raw_text: str | None) -> dict:
    """Parse serialized picker JSON state tolerantly."""

    def _finite_float(value) -> float | None:
        if isinstance(value, bool) or value is None:
            return None
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None

    try:
        parsed = json.loads(raw_text) if raw_text and raw_text.strip() else {}
    except (TypeError, ValueError):
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}

    raw_added = parsed.get("added") if isinstance(parsed.get("added"), list) else []
    added = []
    for raw_entry in raw_added:
        if not isinstance(raw_entry, dict) or not raw_entry.get("id"):
            continue
        before_count = len(added)
        entry_id = str(raw_entry["id"])
        text = str(raw_entry.get("text") or "").strip()
        if text:
            added.append({"id": entry_id, "text": text})
        elif isinstance(raw_entry.get("points"), list) and raw_entry["points"]:
            points = []
            for pt in raw_entry["points"]:
                if not isinstance(pt, dict):
                    continue
                px = _finite_float(pt.get("x"))
                py = _finite_float(pt.get("y"))
                if px is None or py is None:
                    continue
                points.append({"x": px, "y": py, "label": 1 if pt.get("label", 1) else 0})
            if any(pt["label"] for pt in points):
                added.append({"id": entry_id, "points": points})
        elif isinstance(raw_entry.get("strokes"), list) and raw_entry["strokes"]:
            strokes = []
            for st in raw_entry["strokes"]:
                if not isinstance(st, dict) or not isinstance(st.get("pts"), list):
                    continue
                radius = _finite_float(st.get("r"))
                if radius is None or radius <= 0.0:
                    continue
                pts = []
                for pair in st["pts"]:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        continue
                    sx = _finite_float(pair[0])
                    sy = _finite_float(pair[1])
                    if sx is None or sy is None:
                        continue
                    pts.append([sx, sy])
                if not pts:
                    continue
                normalized_stroke = {
                    "r": radius,
                    "pts": pts,
                }
                if st.get("erase"):
                    normalized_stroke["erase"] = True
                if "opacity" in st:
                    opacity = _finite_float(st["opacity"])
                    if opacity is not None:
                        normalized_stroke["opacity"] = max(0.0, min(1.0, opacity))
                if "hardness" in st:
                    hardness = _finite_float(st["hardness"])
                    if hardness is not None:
                        normalized_stroke["hardness"] = max(0.0, min(1.0, hardness))
                if "shape" in st:
                    normalized_stroke["shape"] = "square" if str(st["shape"]).lower() == "square" else "circle"
                strokes.append(normalized_stroke)
            if strokes:
                entry = {"id": entry_id, "image": str(raw_entry.get("image") or ""), "strokes": strokes}
                if raw_entry.get("target"):
                    entry["target"] = str(raw_entry["target"])
                added.append(entry)
        if raw_entry.get("remove") and len(added) > before_count:
            added[-1]["remove"] = True

    raw_selected = parsed.get("selected") if isinstance(parsed.get("selected"), list) else []
    selected = [str(item) for item in raw_selected if isinstance(item, (str, int))]
    raw_next = _finite_float(parsed.get("next"))
    next_id = int(raw_next) if raw_next is not None and raw_next >= 1 else len(added) + 1
    return {"selected": list(dict.fromkeys(selected)), "added": added, "next": next_id}


def split_concepts(text: str | None) -> list[str]:
    """Split comma/newline concept list into unique ordered labels."""
    return list(dict.fromkeys(part.strip() for part in str(text or "").replace("\n", ",").split(",") if part.strip()))


def entry_cache_key(entry: dict) -> str:
    """Stable signature for re-segmenting only when prompt parameters change."""
    return json.dumps({k: entry[k] for k in ("text", "points", "strokes", "remove", "target") if k in entry}, sort_keys=True)


def mask_bbox_xywh(mask: torch.Tensor) -> list[int]:
    """Return pixel [x, y, width, height] for a boolean [H, W] mask."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    return [x0, y0, x1 - x0, y1 - y0]


def deduplicate_masks(candidates: list[tuple[torch.Tensor, dict]], overlap_threshold: float = 0.8) -> list[tuple[torch.Tensor, dict]]:
    """Drop candidate masks that overlap heavily with an earlier kept mask."""
    kept: list[tuple[torch.Tensor, dict]] = []
    for mask, info in candidates:
        area = int(mask.sum())
        if any(int((mask & existing).sum()) > overlap_threshold * min(area, int(existing.sum())) for existing, _ in kept):
            continue
        kept.append((mask, info))
    return kept


def refine_picker_mask(mask_2d: torch.Tensor, expand: int = 0, feather: int = 0) -> torch.Tensor:
    """Apply elliptical pixel grow/contract and border-replicated Gaussian feathering to a 2D mask."""
    expand_px = int(expand or 0)
    feather_px = max(0, int(feather or 0))
    if expand_px != 0:
        radius = abs(expand_px)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        mask_u8 = (mask_2d.detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
        op = cv2.dilate if expand_px > 0 else cv2.erode
        morphed = op(mask_u8, kernel, iterations=1, borderType=cv2.BORDER_REPLICATE)
        out = torch.from_numpy(morphed.astype(np.float32) / 255.0)
    else:
        out = mask_2d.detach().cpu().float().clamp(0.0, 1.0)

    if feather_px > 0:
        sigma = max(float(feather_px) / 3.0, 0.1)
        kernel_radius = max(1, int(math.ceil(sigma * 3.0)))
        coords = torch.arange(-kernel_radius, kernel_radius + 1, dtype=torch.float32)
        kernel_1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
        kernel_1d = kernel_1d / kernel_1d.sum()
        padded = F.pad(out[None, None], (kernel_radius, kernel_radius, kernel_radius, kernel_radius), mode="replicate")
        blurred = F.conv2d(padded, kernel_1d.view(1, 1, 1, -1))
        blurred = F.conv2d(blurred, kernel_1d.view(1, 1, -1, 1))
        out = blurred[0, 0].clamp(0.0, 1.0)
    return out


_DETECTED_SOURCES = frozenset({"auto", "text", "point"})


def _fill_enclosed_holes(mask_bool: np.ndarray) -> np.ndarray:
    """Fill 4-connected background components that do not touch the image border."""
    if mask_bool.size == 0:
        return mask_bool
    inv = (~mask_bool).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(inv, connectivity=4)
    if num_labels <= 1:
        return np.ones_like(mask_bool, dtype=bool)
    if num_labels == 2:
        touches_border = bool((labels[0, :] == 1).any() or (labels[-1, :] == 1).any() or (labels[:, 0] == 1).any() or (labels[:, -1] == 1).any())
        return mask_bool if touches_border else np.ones_like(mask_bool, dtype=bool)
    border = np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]))
    border_labels = np.unique(border[border > 0])
    return mask_bool | (~np.isin(labels, border_labels))


def _squeeze_mask_2d(mask: torch.Tensor) -> np.ndarray:
    """Convert a mask tensor to a finite float32 [H, W] array in [0, 1], squeezing leading unit dims."""
    arr = mask.detach().cpu().float().numpy()
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [H, W] mask for cleanup, got shape {tuple(mask.shape)}.")
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def _object_priority_score(obj: dict) -> float:
    raw_score = obj.get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        return -1.0
    score = float(raw_score)
    return score if math.isfinite(score) else -1.0


def clean_detected_object_masks(objects: list[dict], fill_holes: bool = True, close_radius: int = 0) -> list[dict]:
    """Close small notches and fill enclosed holes on detected masks while preserving soft alpha and exclusive gap ownership."""
    do_fill = bool(fill_holes)
    radius = max(0, int(close_radius or 0))
    if not objects or (not do_fill and radius <= 0):
        return objects

    base_floats: dict[int, np.ndarray] = {}
    base_bins: dict[int, np.ndarray] = {}
    by_shape: dict[tuple[int, int], list[int]] = {}
    for idx, obj in enumerate(objects):
        if obj.get("source") in _DETECTED_SOURCES:
            mask_f = _squeeze_mask_2d(obj["mask"])
            base_floats[idx] = mask_f
            base_bins[idx] = mask_f > 0.5
            by_shape.setdefault(mask_f.shape, []).append(idx)
    if not base_bins:
        return objects

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)) if radius > 0 else None
    added_by_idx: dict[int, np.ndarray] = {}

    for shape, idxs in by_shape.items():
        orig_any = np.zeros(shape, dtype=bool)
        for idx in idxs:
            orig_any |= base_bins[idx]

        candidates: dict[int, np.ndarray] = {}
        claim_count = np.zeros(shape, dtype=np.int32)
        for idx in idxs:
            base_bin = base_bins[idx]
            work = base_bin
            if kernel is not None:
                work = cv2.morphologyEx(work.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel) > 127
            if do_fill:
                work = _fill_enclosed_holes(work)
            cand = (work & (~base_bin)) & (~orig_any)
            if cand.any():
                candidates[idx] = cand
                claim_count += cand

        if not candidates:
            continue

        contested = claim_count > 1
        if len(candidates) == 1 or not contested.any():
            added_by_idx.update(candidates)
            continue

        owner = np.full(shape, -1, dtype=np.int32)
        best_dist = np.full(shape, np.inf, dtype=np.float32)
        best_score = np.full(shape, -np.inf, dtype=np.float32)
        for idx, cand in candidates.items():
            c_pix = cand & contested
            if not c_pix.any():
                continue
            dist = cv2.distanceTransform((~base_bins[idx]).astype(np.uint8), cv2.DIST_L2, 3)[c_pix]
            score = _object_priority_score(objects[idx])
            cur_dist = best_dist[c_pix]
            cur_score = best_score[c_pix]
            better = (dist < cur_dist) | ((dist == cur_dist) & (score > cur_score))
            if better.any():
                c_owner = owner[c_pix]
                c_owner[better] = idx
                owner[c_pix] = c_owner
                cur_dist[better] = dist[better]
                best_dist[c_pix] = cur_dist
                cur_score[better] = score
                best_score[c_pix] = cur_score

        for idx, cand in candidates.items():
            resolved = np.where(contested, owner == idx, cand)
            if resolved.any():
                added_by_idx[idx] = resolved

    if not added_by_idx:
        return objects

    cleaned: list[dict] = []
    for idx, obj in enumerate(objects):
        added = added_by_idx.get(idx)
        if added is None:
            cleaned.append(obj)
            continue
        copy = {k: v for k, v in obj.items() if k != "_asset_id"}
        copy["mask"] = torch.from_numpy(np.where(added, 1.0, base_floats[idx]).astype(np.float32))
        cleaned.append(copy)
    return cleaned


def compose_selected_masks(selected_masks: list[torch.Tensor], height: int, width: int, expand: int = 0, feather: int = 0, cutout_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Build combined union mask [1, H, W], per-object stack [N, H, W], and pixel bounding boxes."""
    if not selected_masks:
        empty = torch.zeros(1, height, width, dtype=torch.float32)
        return empty, empty.clone(), []
    expand_px = int(expand or 0)
    feather_px = max(0, int(feather or 0))
    cutout_inv = (1.0 - cutout_mask.detach().cpu().float().clamp(0.0, 1.0)) if cutout_mask is not None else None

    def _apply_refinement(raw_mask: torch.Tensor) -> torch.Tensor:
        out = refine_picker_mask(raw_mask, expand=expand_px, feather=0) if expand_px != 0 else raw_mask.detach().cpu().float().clamp(0.0, 1.0)
        if cutout_inv is not None:
            out = out * cutout_inv
        if feather_px > 0:
            out = refine_picker_mask(out, expand=0, feather=feather_px)
        return out

    union_raw = torch.stack([mask.detach().cpu().float().clamp(0.0, 1.0) for mask in selected_masks]).amax(dim=0)
    union_mask = _apply_refinement(union_raw).unsqueeze(0)
    refined_list = [_apply_refinement(mask) for mask in selected_masks]
    stack = torch.stack(refined_list)
    bboxes = []
    for refined in refined_list:
        x, y, bw, bh = mask_bbox_xywh(refined > 0.01)
        if bw > 0 and bh > 0:
            bboxes.append({"x": int(x), "y": int(y), "width": int(bw), "height": int(bh)})
    return union_mask, stack, bboxes


def _segment_chebyshev_distance(gx: torch.Tensor, gy: torch.Tensor, ax: float, ay: float, bx: float, by: float) -> torch.Tensor:
    """Exact minimum L-infinity distance from broadcast grid axes (gx, gy) to segment (ax, ay)-(bx, by)."""
    dx, dy = bx - ax, by - ay
    ax_g, ay_g = gx - ax, gy - ay
    candidates = [torch.maximum(ax_g.abs(), ay_g.abs()), torch.maximum((gx - bx).abs(), (gy - by).abs())]
    for denom, numer in ((dx + dy, ax_g + ay_g), (dx - dy, ax_g - ay_g)):
        if abs(denom) > 1e-8:
            u = (numer / denom).clamp(0.0, 1.0)
            candidates.append(torch.maximum((ax_g - u * dx).abs(), (ay_g - u * dy).abs()))
    out = candidates[0]
    for cand in candidates[1:]:
        out = torch.minimum(out, cand)
    return out


def rasterize_strokes(strokes: list[dict], height: int, width: int, base: torch.Tensor | None = None) -> torch.Tensor:
    """Rasterize normalized brush/eraser strokes into a float32 [H, W] mask in [0, 1].

    Computes exact continuous subpixel Euclidean or Chebyshev segment distance inside
    each segment's tight ROI bbox so off-edge overlaps and soft diagonal brushes stay exact.
    """
    mask = torch.zeros((height, width), dtype=torch.float32) if base is None else base.detach().cpu().float().clamp(0.0, 1.0).clone()
    for stroke in strokes:
        raw_r = stroke.get("r")
        try:
            r_val = float(raw_r)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(r_val) or r_val <= 0.0:
            continue
        pts: list[tuple[float, float]] = []
        for pair in stroke.get("pts") or ():
            try:
                fx, fy = float(pair[0]), float(pair[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(fx) and math.isfinite(fy):
                pts.append((fx * width, fy * height))
        if not pts:
            continue
        radius = max(1.0, r_val * width)
        raw_opacity = float(stroke.get("opacity", 1.0))
        opacity = max(0.0, min(1.0, raw_opacity)) if math.isfinite(raw_opacity) else 1.0
        if opacity <= 0.0:
            continue
        raw_hardness = float(stroke.get("hardness", 1.0))
        hardness = max(0.0, min(1.0, raw_hardness)) if math.isfinite(raw_hardness) else 1.0
        shape = str(stroke.get("shape") or "circle").lower()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, int(math.floor(min(xs) - radius)) - 1)
        x1 = min(width, int(math.ceil(max(xs) + radius)) + 2)
        y0 = max(0, int(math.floor(min(ys) - radius)) - 1)
        y1 = min(height, int(math.ceil(max(ys) + radius)) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        dist = torch.full((y1 - y0, x1 - x0), float("inf"), dtype=torch.float32)
        gx_1d = torch.arange(x0, x1, dtype=torch.float32)
        gy_1d = torch.arange(y0, y1, dtype=torch.float32)
        segments = [(pts[0], pts[0])] if len(pts) == 1 else list(zip(pts[:-1], pts[1:]))
        for (ax, ay), (bx, by) in segments:
            sx0 = max(x0, int(math.floor(min(ax, bx) - radius)) - 1)
            sx1 = min(x1, int(math.ceil(max(ax, bx) + radius)) + 2)
            sy0 = max(y0, int(math.floor(min(ay, by) - radius)) - 1)
            sy1 = min(y1, int(math.ceil(max(ay, by) + radius)) + 2)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            sgx = gx_1d[sx0 - x0:sx1 - x0].unsqueeze(0)
            sgy = gy_1d[sy0 - y0:sy1 - y0].unsqueeze(1)
            if shape == "square":
                seg_dist = _segment_chebyshev_distance(sgx, sgy, ax, ay, bx, by)
            else:
                dx, dy = bx - ax, by - ay
                len_sq = dx * dx + dy * dy
                ax_g = sgx - ax
                ay_g = sgy - ay
                if len_sq <= 1e-8:
                    seg_dist = torch.hypot(ax_g, ay_g)
                else:
                    proj = ((ax_g * dx + ay_g * dy) / len_sq).clamp(0.0, 1.0)
                    seg_dist = torch.hypot(ax_g - proj * dx, ay_g - proj * dy)
            local = dist[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
            torch.minimum(local, seg_dist, out=local)
        t = dist / radius
        if hardness >= 1.0:
            falloff = (t <= 1.0).to(torch.float32)
        else:
            edge = ((t - hardness) / (1.0 - hardness)).clamp(0.0, 1.0)
            falloff = torch.where(t <= 1.0, (1.0 - edge)**2, torch.zeros_like(t))
        stroke_alpha = (falloff * opacity).clamp(0.0, 1.0)
        region = mask[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] = region * (1.0 - stroke_alpha) if stroke.get("erase") else region + stroke_alpha * (1.0 - region)
    return mask.clamp(0.0, 1.0)


def parse_hex_color(color_text: str | None) -> tuple[int, int, int]:
    """Parse #RRGGBB or #RGB hex string into an RGB 0..255 tuple."""
    cleaned = str(color_text or "").strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    try:
        return int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)
    except (ValueError, IndexError):
        return 255, 0, 255


def render_tinted_image(frame: torch.Tensor, mask: torch.Tensor, color: tuple[int, int, int], opacity: float) -> torch.Tensor:
    """Blend highlight color over selected pixels of [1, H, W, 3] frame."""
    rgb = torch.tensor(color, dtype=frame.dtype) / 255.0
    alpha = (mask[0].to(frame.dtype) * max(0.0, min(1.0, float(opacity))))[..., None]
    out = frame.clone()
    out[0, ..., :3] = frame[0, ..., :3] * (1.0 - alpha) + rgb * alpha
    return out


def render_numbered_overlay(frame: torch.Tensor, objects: list[dict], selected_ids: set[str]) -> torch.Tensor:
    """Render all detected/added object masks and ID labels onto [1, H, W, 3] frame."""
    rgb = (frame[0, ..., :3].clamp(0.0, 1.0) * 255.0).byte().numpy().astype(np.float32)
    height, _ = rgb.shape[:2]
    for index, obj in enumerate(objects):
        mask_np = obj["mask"].detach().cpu().numpy() > 0.5
        alpha = 0.6 if obj["id"] in selected_ids else 0.3
        tint = np.array(PICKER_PALETTE[index % len(PICKER_PALETTE)], dtype=np.float32)
        rgb[mask_np] = rgb[mask_np] * (1.0 - alpha) + tint * alpha

    canvas = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    font_size = max(14, height // 28)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    for index, obj in enumerate(objects):
        x, y, bw, bh = mask_bbox_xywh(obj["mask"] > 0.5)
        color = PICKER_PALETTE[index % len(PICKER_PALETTE)]
        if obj["id"] in selected_ids:
            draw.rectangle([x, y, x + bw, y + bh], outline=color, width=max(2, height // 300))
        draw.text((x + 4, y + 4), obj["id"], fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0)[None]


def encode_sam3_text_conditioning(clip, text: str, max_detections: int):
    """Encode plain text into SAM3 multi-detection conditioning metadata."""
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
    emb, meta = cond[0][0], dict(cond[0][1])
    meta["sam3_multi_cond"] = [{"cond": emb, "attention_mask": meta.get("attention_mask"), "max_detections": int(max_detections)}]
    return [[emb, meta]]


def segment_text_prompt(model, clip, frame: torch.Tensor, text: str, threshold: float, max_detections: int, tiling: bool, refine_iterations: int) -> list[tuple[torch.Tensor, dict]]:
    """Run SAM3 text detection using repository detect_sam3 pipeline."""
    height, width = frame.shape[1:3]
    conditioning = encode_sam3_text_conditioning(clip, text, max_detections)
    with torch.inference_mode():
        masks, all_bboxes = detect_sam3(model=model, image=frame, conditioning=conditioning, threshold=float(threshold), refine_iterations=int(refine_iterations), individual_masks=True, tiling=bool(tiling))
    if masks.numel() == 0:
        return []
    bool_masks = masks.cpu() > 0.5
    boxes = all_bboxes[0] if all_bboxes else []
    results = []
    for idx in range(bool_masks.shape[0]):
        score = round(float(boxes[idx].get("score", 0.0)), 3) if idx < len(boxes) else 0.0
        results.append((bool_masks[idx], {"score": score}))
    return results


def segment_point_prompt(model, frame: torch.Tensor, points: list[dict], threshold: float, refine_iterations: int) -> torch.Tensor:
    """Run fast single-frame SAM3 point prompt segmentation without 2D tiling."""
    height, width = frame.shape[1:3]
    pos = [{"x": float(pt["x"]) * width, "y": float(pt["y"]) * height} for pt in points if pt.get("label", 1)]
    neg = [{"x": float(pt["x"]) * width, "y": float(pt["y"]) * height} for pt in points if not pt.get("label", 1)]
    with torch.inference_mode():
        masks, _ = detect_sam3(model=model, image=frame, positive_coords=json.dumps(pos) if pos else None, negative_coords=json.dumps(neg) if neg else None, threshold=float(threshold), refine_iterations=max(1, int(refine_iterations)), individual_masks=True, tiling=False)
    if masks.numel() == 0:
        return torch.zeros(height, width, dtype=torch.bool)
    mask_2d = masks[0] if masks.ndim >= 3 else masks
    return mask_2d.cpu() > 0.5


def compute_image_key(frame: torch.Tensor) -> str:
    """Compact fingerprint of [1, H, W, 3] image content and dimensions."""
    thumb = torch.nn.functional.interpolate(frame[..., :3].movedim(-1, 1).float(), size=(64, 64), mode="area")
    digest = hashlib.sha1((thumb * 255.0).round().byte().numpy().tobytes())
    digest.update(str(tuple(frame.shape)).encode())
    return digest.hexdigest()[:12]


def _build_picker_spec(concepts: str, threshold: float, max_per_concept: int, min_area_ratio: float, tiling: bool, refine_iterations: int) -> dict:
    return {
        "concepts": ", ".join(split_concepts(concepts)),
        "threshold": round(float(threshold), 4),
        "max_per_concept": int(max_per_concept),
        "min_area_ratio": round(float(min_area_ratio), 5),
        "tiling": bool(tiling),
        "refine_iterations": int(refine_iterations),
    }


def _extract_picker_frame(image: torch.Tensor, frame_index: int) -> tuple[torch.Tensor, int]:
    if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] == 0:
        raise ValueError("SAM3 Segment Picker requires a non-empty 4D image tensor [B, H, W, C].")
    clamped_index = max(0, min(int(frame_index or 0), int(image.shape[0]) - 1))
    return image[clamped_index:clamped_index + 1, ..., :3].float().cpu(), clamped_index


def resolve_picker_model_key(model=None, dynprompt=None, unique_id: str | None = None) -> str:
    """Derive a stable model/clip identity across lazy runs and RAMPressureCache loader evictions."""
    node_id = str(unique_id or "")
    if dynprompt is not None and node_id and hasattr(dynprompt, "has_node") and dynprompt.has_node(node_id):
        visited: dict[str, int] = {}
        records: list = []

        def _visit(nid: str) -> int:
            if nid in visited:
                return visited[nid]
            idx = len(visited)
            visited[nid] = idx
            if not dynprompt.has_node(nid):
                records.append((idx, None, ()))
                return idx
            node = dynprompt.get_node(nid)
            raw_inputs = node.get("inputs") or {}
            items = []
            for key in sorted(raw_inputs.keys()):
                val = raw_inputs[key]
                if isinstance(val, (list, tuple)) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                    items.append((key, ("LINK", _visit(val[0]), int(val[1]))))
                else:
                    items.append((key, val))
            records.append((idx, node.get("class_type"), items))
            return idx

        root_inputs = dynprompt.get_node(node_id).get("inputs") or {}
        roots = []
        for socket_name in ("model", "clip"):
            link = root_inputs.get(socket_name)
            if isinstance(link, (list, tuple)) and len(link) == 2 and isinstance(link[0], str) and isinstance(link[1], int):
                roots.append((socket_name, _visit(link[0]), int(link[1])))
        if roots:
            payload = json.dumps({"roots": roots, "nodes": records}, sort_keys=True, default=str)
            return "graph:" + hashlib.sha1(payload.encode()).hexdigest()[:16]

    init = getattr(model, "cached_patcher_init", None)
    if isinstance(init, tuple) and len(init) >= 2:
        patches_uuid = str(getattr(model, "patches_uuid", ""))
        return "patcher:" + hashlib.sha1(f"{init[1]!r}:{patches_uuid}".encode()).hexdigest()[:16]
    return f"id:{id(getattr(model, 'model', model))}"


def _session_cache_key(frame: torch.Tensor, spec: dict, model=None, dynprompt=None, unique_id: str | None = None) -> str:
    digest = hashlib.sha1(compute_image_key(frame).encode())
    digest.update(json.dumps(spec, sort_keys=True).encode())
    digest.update(resolve_picker_model_key(model=model, dynprompt=dynprompt, unique_id=unique_id).encode())
    return digest.hexdigest()[:16]


def _ensure_asset_map_locked(session: dict) -> OrderedDict[str, bytes]:
    assets = session.get("_assets")
    if not isinstance(assets, OrderedDict):
        assets = OrderedDict(assets or {})
        session["_assets"] = assets
        session["_asset_bytes"] = sum(len(payload) for payload in assets.values())
    elif "_asset_bytes" not in session:
        session["_asset_bytes"] = sum(len(payload) for payload in assets.values())
    return assets


def _record_evicted_asset_locked(session: dict, asset_id: str) -> None:
    evicted_assets = session.get("_evicted_assets")
    if not isinstance(evicted_assets, OrderedDict):
        evicted_assets = OrderedDict()
        session["_evicted_assets"] = evicted_assets
    evicted_assets[asset_id] = None
    evicted_assets.move_to_end(asset_id)
    while len(evicted_assets) > MAX_EVICTED_SESSION_ASSETS:
        evicted_assets.popitem(last=False)


def _record_evicted_session_locked(session_id: str, now: float) -> None:
    _EVICTED_SESSIONS[session_id] = now
    _EVICTED_SESSIONS.move_to_end(session_id)
    while len(_EVICTED_SESSIONS) > MAX_EVICTED_SESSION_TOMBSTONES:
        _EVICTED_SESSIONS.popitem(last=False)


def _evict_session_locked(session_id: str, evicted: dict, now: float) -> None:
    assets = evicted.get("_assets")
    if isinstance(assets, dict):
        assets.clear()
    evicted["_asset_bytes"] = 0
    evicted.pop("_last_render", None)
    _record_evicted_session_locked(session_id, now)


def _total_asset_bytes_locked() -> int:
    total = 0
    for session in _PICKER_SESSIONS.values():
        if "_asset_bytes" in session:
            total += int(session["_asset_bytes"])
        else:
            assets = session.get("_assets")
            if isinstance(assets, dict):
                size = sum(len(payload) for payload in assets.values())
                session["_asset_bytes"] = size
                total += size
    return total


def _evict_session_assets_locked(session: dict, max_count: int, max_bytes: int, protect_key: str | None = None) -> None:
    assets = _ensure_asset_map_locked(session)
    total_bytes = int(session.get("_asset_bytes", 0))
    if len(assets) <= max_count and total_bytes <= max_bytes:
        return
    removable = [key for key in assets if key != "frame" and key != protect_key]
    for key in removable:
        if len(assets) <= max_count and total_bytes <= max_bytes:
            break
        removed = assets.pop(key, None)
        if removed is not None:
            total_bytes = max(0, total_bytes - len(removed))
            _record_evicted_asset_locked(session, key)
    session["_asset_bytes"] = total_bytes


def _prune_sessions_locked(now: float | None = None, exclude_session: dict | None = None) -> None:
    current = time.monotonic() if now is None else now
    if SESSION_TTL_SECONDS > 0:
        expired_ids = [sid for sid, sess in _PICKER_SESSIONS.items() if sess is not exclude_session and (current - float(sess.get("_last_access", current))) > SESSION_TTL_SECONDS]
        for sid in expired_ids:
            evicted = _PICKER_SESSIONS.pop(sid, None)
            if evicted is not None:
                _evict_session_locked(sid, evicted, current)

    while len(_PICKER_SESSIONS) > MAX_PICKER_SESSIONS:
        target_id = next((sid for sid, sess in _PICKER_SESSIONS.items() if sess is not exclude_session), None)
        if target_id is None:
            break
        evicted = _PICKER_SESSIONS.pop(target_id)
        _evict_session_locked(target_id, evicted, current)

    while _total_asset_bytes_locked() > MAX_TOTAL_ASSET_BYTES:
        target_id = next((sid for sid, sess in _PICKER_SESSIONS.items() if sess is not exclude_session), None)
        if target_id is None:
            break
        evicted = _PICKER_SESSIONS.pop(target_id)
        _evict_session_locked(target_id, evicted, current)


def _get_session_locked(session_id: str, touch: bool = True) -> tuple[dict | None, bool]:
    now = time.monotonic()
    _prune_sessions_locked(now=now)
    session = _PICKER_SESSIONS.get(session_id)
    if session is not None:
        if touch:
            session["_last_access"] = now
            _PICKER_SESSIONS.move_to_end(session_id)
        return session, False
    return None, session_id in _EVICTED_SESSIONS


def _remember_session(session_id: str, session: dict) -> dict:
    with _SESSION_LOCK:
        now = time.monotonic()
        _ensure_asset_map_locked(session)
        session.setdefault("_evicted_assets", OrderedDict())
        session["_last_access"] = now
        _EVICTED_SESSIONS.pop(session_id, None)
        _PICKER_SESSIONS[session_id] = session
        _PICKER_SESSIONS.move_to_end(session_id)
        _prune_sessions_locked(now=now, exclude_session=session)
    return session


def _auto_detect_objects(model, clip, frame: torch.Tensor, spec: dict) -> list[dict]:
    height, width = frame.shape[1:3]
    min_pixels = max(64, int(spec["min_area_ratio"] * height * width))
    found: list[tuple[torch.Tensor, dict]] = []
    for concept in split_concepts(spec["concepts"]):
        is_generic = concept.strip().casefold() in {"object", "objects"}
        for mask, info in segment_text_prompt(model, clip, frame, concept, spec["threshold"], spec["max_per_concept"], spec["tiling"], spec["refine_iterations"]):
            area = int(mask.sum())
            if area < min_pixels:
                continue
            if is_generic and area >= 0.25 * height * width:
                _, _, bw, bh = mask_bbox_xywh(mask)
                if bw >= 0.98 * width and bh >= 0.98 * height:
                    continue
            found.append((mask, {**info, "label": concept}))
    found = deduplicate_masks(found)
    found.sort(key=lambda item: mask_bbox_xywh(item[0])[0])
    return [{"id": f"a{idx + 1}", "label": info["label"], "source": "auto", "score": info["score"], "mask": mask} for idx, (mask, info) in enumerate(found)]


def _segment_entry(model, clip, frame: torch.Tensor, entry: dict, spec: dict) -> list[dict]:
    height, width = frame.shape[1:3]
    if entry.get("text"):
        hits = deduplicate_masks(segment_text_prompt(model, clip, frame, entry["text"], spec["threshold"], spec["max_per_concept"], spec["tiling"], spec["refine_iterations"]))
        hits.sort(key=lambda item: mask_bbox_xywh(item[0])[0])
        objs = [{"id": f"{entry['id']}.{idx}", "label": entry["text"], "source": "text", "entry": entry["id"], "score": info["score"], "mask": mask} for idx, (mask, info) in enumerate(hits)]
    elif entry.get("strokes"):
        mask = rasterize_strokes(entry["strokes"], height, width)
        objs = [{"id": entry["id"], "label": "brush", "source": "brush", "entry": entry["id"], "score": None, "mask": mask}] if mask.any() else []
    else:
        mask = segment_point_prompt(model, frame, entry["points"], spec["threshold"], spec["refine_iterations"])
        objs = [{"id": entry["id"], "label": "points", "source": "points", "entry": entry["id"], "score": None, "mask": mask}] if int(mask.sum()) >= 16 else []

    if entry.get("remove"):
        for obj in objs:
            obj["remove"] = True
            obj["label"] = "eraser" if entry.get("strokes") else "cutout"
    return objs


def picker_required_lazy_inputs(
    image: torch.Tensor,
    frame_index: int = 0,
    concepts: str = DEFAULT_PICKER_CONCEPTS,
    threshold: float = 0.4,
    max_per_concept: int = 8,
    min_area_ratio: float = 0.002,
    tiling: bool = True,
    refine_iterations: int = 2,
    picker_state: str = "{}",
    model=None,
    clip=None,
    dynprompt=None,
    unique_id: str | None = None,
) -> list[str]:
    """Return lazy upstream sockets ('model', 'clip') required for this picker execution."""
    if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] == 0:
        return []
    frame, _ = _extract_picker_frame(image, frame_index)
    spec = _build_picker_spec(concepts, threshold, max_per_concept, min_area_ratio, tiling, refine_iterations)
    session_id = _session_cache_key(frame, spec, model=model, dynprompt=dynprompt, unique_id=unique_id)
    with _SESSION_LOCK:
        session, _ = _get_session_locked(session_id, touch=True)
    if session is None:
        return [name for name, val in (("model", model), ("clip", clip)) if val is None]

    need_model = False
    need_clip = False
    state = parse_picker_state(picker_state)
    with _SESSION_LOCK:
        for entry in state["added"]:
            if entry.get("target") or entry.get("strokes"):
                continue
            cached = session["entries"].get(entry["id"])
            if cached is None or cached["key"] != entry_cache_key(entry):
                need_model = True
                if entry.get("text"):
                    need_clip = True
        has_session_model = session.get("model") is not None
        has_session_clip = session.get("clip") is not None
    required = []
    if need_model and model is None and not has_session_model:
        required.append("model")
    if need_clip and clip is None and not has_session_clip:
        required.append("clip")
    return required


def get_or_create_session(model, clip, frame: torch.Tensor, spec: dict, dynprompt=None, unique_id: str | None = None) -> tuple[str, dict]:
    """Return cached session or run initial concept segmentation on CPU frame."""
    session_id = _session_cache_key(frame, spec, model=model, dynprompt=dynprompt, unique_id=unique_id)
    with _SESSION_LOCK:
        session, _ = _get_session_locked(session_id, touch=True)
        if session is not None:
            if model is not None:
                session["model"] = model
            if clip is not None:
                session["clip"] = clip
            return session_id, session

    if model is None:
        raise RuntimeError("SAM3 Segment Picker requires a connected SAM3 model to initialize a new segmentation session.")
    if split_concepts(spec["concepts"]) and clip is None:
        raise RuntimeError("SAM3 Segment Picker requires a connected CLIP text encoder to detect text concepts.")
    auto_objs = _auto_detect_objects(model, clip, frame, spec)
    session = {"frame": frame.cpu(), "image_key": compute_image_key(frame), "spec": spec, "auto": auto_objs, "entries": {}, "model": model, "clip": clip, "_assets": OrderedDict(), "_asset_bytes": 0, "_evicted_assets": OrderedDict()}
    return session_id, _remember_session(session_id, session)


def ensure_entry_objects(session: dict, entry: dict) -> list[dict]:
    """Segment or rasterize one added entry once per cache key."""
    key = entry_cache_key(entry)
    with _SESSION_LOCK:
        cached = session["entries"].get(entry["id"])
        if cached is not None and cached["key"] == key:
            return cached["objects"]
        model = session.get("model")
        clip = session.get("clip")
        frame = session["frame"]
        spec = session["spec"]
    objs = _segment_entry(model, clip, frame, entry, spec)
    cached = {"key": key, "objects": objs}
    with _SESSION_LOCK:
        session["entries"][entry["id"]] = cached
    return cached["objects"]


def apply_object_brush_edits(session: dict, objects: list[dict], edits: list[dict]) -> list[dict]:
    """Apply ordered per-object brush/eraser stroke entries to base object masks."""
    if not edits:
        return objects
    with _SESSION_LOCK:
        height, width = session["frame"].shape[1:3]
    by_target: dict[str, list[dict]] = {}
    for edit in edits:
        by_target.setdefault(edit["target"], []).append(edit)

    updated = []
    for obj in objects:
        target_edits = by_target.get(obj["id"])
        if not target_edits:
            updated.append(obj)
            continue
        mask = obj["mask"]
        for edit in target_edits:
            mask = rasterize_strokes(edit["strokes"], height, width, base=mask)
        copy = {k: v for k, v in obj.items() if k != "_asset_id"}
        copy["mask"] = mask
        copy["edits"] = len(target_edits)
        updated.append(copy)
    return updated


def collect_all_objects(session: dict, state: dict, fill_holes: bool = True, close_radius: int = 0) -> list[dict]:
    """Assemble auto objects, user-added entries, object-aware cleanup, and per-object brush edits."""
    with _SESSION_LOCK:
        objects = list(session["auto"])
        image_key = session["image_key"]
    edits = []
    for entry in state["added"]:
        if entry.get("strokes") and entry.get("image") and entry["image"] != image_key:
            continue
        if entry.get("target"):
            edits.append(entry)
        else:
            objects.extend(ensure_entry_objects(session, entry))
    objects = clean_detected_object_masks(objects, fill_holes=fill_holes, close_radius=close_radius)
    return apply_object_brush_edits(session, objects, edits)


def find_base_object(session: dict, object_id: str) -> dict | None:
    """Locate base auto/added object before per-object brush edits."""
    with _SESSION_LOCK:
        for obj in session["auto"]:
            if obj["id"] == object_id:
                return obj
        for cached in session["entries"].values():
            for obj in cached["objects"]:
                if obj["id"] == object_id:
                    return obj
    return None


def _preview_dimensions(height: int, width: int) -> tuple[int, int]:
    scale = min(1.0, PREVIEW_MAX_SIDE / max(height, width))
    return max(1, round(width * scale)), max(1, round(height * scale))


def _encode_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _store_session_asset(session: dict, asset_id: str, image: Image.Image) -> str:
    payload = _encode_png_bytes(image)
    with _SESSION_LOCK:
        now = time.monotonic()
        assets = _ensure_asset_map_locked(session)
        previous = assets.get(asset_id)
        assets[asset_id] = payload
        assets.move_to_end(asset_id)
        session["_asset_bytes"] = max(0, int(session.get("_asset_bytes", 0)) - (len(previous) if previous is not None else 0)) + len(payload)
        evicted_assets = session.get("_evicted_assets")
        if isinstance(evicted_assets, dict):
            evicted_assets.pop(asset_id, None)
        session["_last_access"] = now
        _evict_session_assets_locked(session, MAX_SESSION_ASSETS, MAX_SESSION_ASSET_BYTES, protect_key=asset_id)
        _prune_sessions_locked(now=now, exclude_session=session)
    return asset_id


def serialize_panel_object(session_id: str, session: dict, obj: dict, preview_size: tuple[int, int], height: int, width: int) -> dict:
    """Convert object entry into JSON metadata and cached mask asset URL."""
    x, y, bw, bh = mask_bbox_xywh(obj["mask"])
    with _SESSION_LOCK:
        asset_id = obj.get("_asset_id")
        assets = _ensure_asset_map_locked(session)
        has_asset = bool(asset_id) and asset_id in assets
        if has_asset:
            assets.move_to_end(asset_id)
            session["_last_access"] = time.monotonic()
    if not has_asset:
        mask_np = np.nan_to_num(obj["mask"].detach().cpu().numpy(), nan=0.0, posinf=1.0, neginf=0.0)
        mask_u8 = np.rint(np.clip(mask_np, 0.0, 1.0) * 255.0).astype(np.uint8)
        alpha = Image.fromarray(mask_u8).resize(preview_size, Image.Resampling.BILINEAR)
        rgba = Image.new("RGBA", preview_size, (255, 255, 255, 0))
        rgba.putalpha(alpha)
        new_asset_id = f"m_{obj['id']}_{uuid.uuid4().hex[:8]}"
        with _SESSION_LOCK:
            asset_id = _store_session_asset(session, new_asset_id, rgba)
            obj["_asset_id"] = asset_id

    return {
        "id": obj["id"],
        "label": obj["label"],
        "source": obj["source"],
        "entry": obj.get("entry"),
        "score": obj["score"],
        "remove": bool(obj.get("remove")),
        "edits": int(obj.get("edits") or 0),
        "area": round(float(obj["mask"].float().mean()), 5),
        "box": [round(x / width, 4), round(y / height, 4), round(bw / width, 4), round(bh / height, 4)],
        "mask_url": f"/uc/api/segment_picker/asset/{session_id}/{asset_id}",
    }


def build_panel_payload(session_id: str, session: dict, objects: list[dict]) -> dict:
    """Create UI payload for the canvas widget from current session and objects."""
    with _SESSION_LOCK:
        frame = session["frame"]
        image_key = session["image_key"]
        assets = _ensure_asset_map_locked(session)
        has_frame = "frame" in assets
        if has_frame:
            assets.move_to_end("frame")
            session["_last_access"] = time.monotonic()
    height, width = frame.shape[1:3]
    preview_size = _preview_dimensions(height, width)
    if not has_frame:
        rgb = (frame[0, ..., :3].clamp(0.0, 1.0) * 255.0).byte().numpy()
        _store_session_asset(session, "frame", Image.fromarray(rgb).resize(preview_size, Image.LANCZOS))
    return {"session": session_id, "image_key": image_key, "width": int(width), "height": int(height), "image_url": f"/uc/api/segment_picker/asset/{session_id}/frame", "objects": [serialize_panel_object(session_id, session, obj, preview_size, height, width) for obj in objects]}


def run_sam3_segment_picker(
    model,
    clip,
    image: torch.Tensor,
    frame_index: int = 0,
    concepts: str = DEFAULT_PICKER_CONCEPTS,
    threshold: float = 0.4,
    max_per_concept: int = 8,
    min_area_ratio: float = 0.002,
    tiling: bool = True,
    refine_iterations: int = 2,
    tint_color: str = "#FF00FF",
    tint_opacity: float = 0.3,
    picker_state: str = "{}",
    expand: int = 0,
    feather: int = 0,
    fill_holes: bool = True,
    close_radius: int = 0,
    dynprompt=None,
    unique_id: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[dict], torch.Tensor, torch.Tensor, str, dict]:
    """Execute SAM3 segment picker on selected frame and return outputs plus UI payload."""
    register_segment_picker_routes()
    frame, clamped_index = _extract_picker_frame(image, frame_index)
    height, width = frame.shape[1:3]
    spec = _build_picker_spec(concepts, threshold, max_per_concept, min_area_ratio, tiling, refine_iterations)
    state = parse_picker_state(picker_state)
    session_id, session = get_or_create_session(model, clip, frame, spec, dynprompt=dynprompt, unique_id=unique_id)
    cleanup = (bool(fill_holes), max(0, int(close_radius or 0)))
    with _SESSION_LOCK:
        session["_cleanup"] = cleanup
        last_render = session.get("_last_render")
    parsed_tint = parse_hex_color(tint_color)
    render_key = (json.dumps(state, sort_keys=True), int(expand or 0), max(0, int(feather or 0)), cleanup, parsed_tint, round(float(tint_opacity), 4), clamped_index)
    if last_render is not None and last_render[0] == render_key:
        return last_render[1]

    objects = collect_all_objects(session, state, fill_holes=cleanup[0], close_radius=cleanup[1])
    by_id = {obj["id"]: obj for obj in objects}
    chosen = [by_id[item_id] for item_id in state["selected"] if item_id in by_id]

    cut_masks = [obj["mask"].float().clamp(0.0, 1.0) for obj in chosen if obj.get("remove")]
    cutout = torch.stack(cut_masks).amax(dim=0) if cut_masks else None
    kept_masks = [obj["mask"] for obj in chosen if not obj.get("remove")]

    mask, masks, bboxes = compose_selected_masks(kept_masks, height, width, expand=expand, feather=feather, cutout_mask=cutout)
    tinted_image = render_tinted_image(frame, mask, parsed_tint, tint_opacity)
    selected_ids = {obj["id"] for obj in chosen}
    overlay_image = render_numbered_overlay(frame, objects, selected_ids)

    payload = build_panel_payload(session_id, session, objects)
    summary = {"width": int(width), "height": int(height), "frame_index": clamped_index, "selected": [obj["id"] for obj in chosen], "objects": [{k: v for k, v in item.items() if k != "mask_url"} for item in payload["objects"]]}
    result = (mask, masks, bboxes, tinted_image, overlay_image, json.dumps(summary), payload)
    with _SESSION_LOCK:
        session["_last_render"] = (render_key, result)
    return result


async def handle_segment_picker_add(request):
    """HTTP handler for POST /uc/api/segment_picker/add."""
    from aiohttp import web

    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise TypeError("Expected JSON object")
        session_id = str(body.get("session") or "")
    except (ValueError, TypeError, KeyError):
        return web.json_response({"error": "Invalid request payload"}, status=400)

    with _SESSION_LOCK:
        session, was_evicted = _get_session_locked(session_id, touch=True)
        cleanup = session.get("_cleanup", (True, 0)) if session is not None else (True, 0)
    if session is None:
        if was_evicted:
            return web.json_response({"error": "Image session evicted. Run the node once, then add again.", "code": "asset_evicted"}, status=410)
        return web.json_response({"error": "Image session expired. Run the node once, then add again.", "code": "session_not_found"}, status=404)

    try:
        state = parse_picker_state(json.dumps({"added": [body.get("entry") or {}]}))
    except (ValueError, TypeError, KeyError):
        return web.json_response({"error": "Invalid request payload"}, status=400)
    if not state["added"]:
        return web.json_response({"error": "Provide a text prompt, positive point, or brush stroke."}, status=400)

    try:
        objs = ensure_entry_objects(session, state["added"][0])
    except Exception as exc:  # noqa: BLE001 - surfaced to canvas error bar
        return web.json_response({"error": f"SAM3 segmentation failed: {exc}"}, status=500)

    if any(obj.get("source") in _DETECTED_SOURCES for obj in objs):
        new_ids = {obj["id"] for obj in objs}
        with _SESSION_LOCK:
            existing = [obj for obj in session["auto"] if obj["id"] not in new_ids]
            for cached in session["entries"].values():
                existing.extend(obj for obj in cached["objects"] if obj["id"] not in new_ids)
        objs = clean_detected_object_masks(existing + objs, fill_holes=cleanup[0], close_radius=cleanup[1])[len(existing):]

    with _SESSION_LOCK:
        session.pop("_last_render", None)
        height, width = session["frame"].shape[1:3]
    preview_size = _preview_dimensions(height, width)
    return web.json_response({"objects": [serialize_panel_object(session_id, session, obj, preview_size, height, width) for obj in objs]})


async def handle_segment_picker_edit(request):
    """HTTP handler for POST /uc/api/segment_picker/edit."""
    from aiohttp import web

    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise TypeError("Expected JSON object")
        session_id = str(body.get("session") or "")
        target = str(body.get("target") or "")
        raw_edits = body.get("edits") or []
        if not isinstance(raw_edits, list):
            raise TypeError("Expected edits list")
    except (ValueError, TypeError, KeyError):
        return web.json_response({"error": "Invalid request payload"}, status=400)

    with _SESSION_LOCK:
        session, was_evicted = _get_session_locked(session_id, touch=True)
        cleanup = session.get("_cleanup", (True, 0)) if session is not None else (True, 0)
        image_key = session.get("image_key") if session is not None else None
    if session is None:
        if was_evicted:
            return web.json_response({"error": "Image session evicted. Run the node once, then edit again.", "code": "asset_evicted"}, status=410)
        return web.json_response({"error": "Image session expired. Run the node once, then edit again.", "code": "session_not_found"}, status=404)

    base_obj = find_base_object(session, target)
    if base_obj is None:
        return web.json_response({"error": f"Object {target} is not in this frame session."}, status=404)

    try:
        edits = [entry for entry in parse_picker_state(json.dumps({"added": raw_edits}))["added"] if entry.get("target") == target and (not entry["image"] or entry["image"] == image_key)]
    except (ValueError, TypeError, KeyError):
        return web.json_response({"error": "Invalid request payload"}, status=400)
    with _SESSION_LOCK:
        session.pop("_last_render", None)
        height, width = session["frame"].shape[1:3]
        others = []
        if base_obj.get("source") in _DETECTED_SOURCES:
            others = [obj for obj in session["auto"] if obj["id"] != target]
            for cached in session["entries"].values():
                others.extend(obj for obj in cached["objects"] if obj["id"] != target)
    preview_size = _preview_dimensions(height, width)
    if base_obj.get("source") in _DETECTED_SOURCES:
        base_obj = clean_detected_object_masks([base_obj, *others], fill_holes=cleanup[0], close_radius=cleanup[1])[0]
    edited_objs = apply_object_brush_edits(session, [base_obj], edits)
    return web.json_response({"objects": [serialize_panel_object(session_id, session, obj, preview_size, height, width) for obj in edited_objs]})


async def handle_segment_picker_asset(request):
    """HTTP handler for GET /uc/api/segment_picker/asset/{session_id}/{asset_id}."""
    from aiohttp import web

    session_id = request.match_info.get("session_id", "")
    asset_id = request.match_info.get("asset_id", "")
    with _SESSION_LOCK:
        session, was_evicted = _get_session_locked(session_id, touch=True)
        if session is None:
            if was_evicted:
                return web.json_response({"error": "Session evicted", "code": "asset_evicted"}, status=410)
            return web.json_response({"error": "Session not found", "code": "session_not_found"}, status=404)
        assets = _ensure_asset_map_locked(session)
        payload = assets.get(asset_id)
        if payload is not None:
            assets.move_to_end(asset_id)
            return web.Response(body=payload, content_type="image/png", headers={"Cache-Control": "no-store"})
        if asset_id in session.get("_evicted_assets", ()):
            return web.json_response({"error": "Asset evicted", "code": "asset_evicted"}, status=410)
    return web.json_response({"error": "Asset not found", "code": "asset_not_found"}, status=404)


def register_segment_picker_routes() -> None:
    """Register /uc/api/segment_picker/* routes on PromptServer if available."""
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    try:
        from server import PromptServer

        routes = PromptServer.instance.routes
        routes.post("/uc/api/segment_picker/add")(handle_segment_picker_add)
        routes.post("/uc/api/segment_picker/edit")(handle_segment_picker_edit)
        routes.get("/uc/api/segment_picker/asset/{session_id}/{asset_id}")(handle_segment_picker_asset)
        _ROUTES_REGISTERED = True
        logging.info("[UC_SAM3SegmentPicker] Registered /uc/api/segment_picker/* routes.")
    except Exception as exc:
        logging.debug("[UC_SAM3SegmentPicker] PromptServer unavailable for route registration: %s", exc)

"""Standalone, model-agnostic pixel-importance visual token pruning helpers for VLMs.

Pure PyTorch implementation with no dependency on video-generation or encoder helpers.
Designed to be reusable inside ComfyUI Core or any multimodal text-generation wrapper.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

VLM_TOKEN_PRUNE_CONFIG_KEY = "uc_vlm_token_prune"
VLM_TOKEN_PRUNE_MODES = ("off", "adaptive", "keep_ratio", "threshold")
VLM_TOKEN_PRUNE_SCORERS = ("hybrid_diversity", "cosine_novelty", "divprune", "leverage_score", "pixel_detail")
DEFAULT_VLM_PRUNE_SCORER = "hybrid_diversity"
DEFAULT_VLM_PRUNE_KEEP_RATIO = 0.5
DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD = 0.02
DEFAULT_VLM_PRUNE_MOTION_THRESHOLD = 0.015
DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS = 16
DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT = 0.5
DEFAULT_VLM_PRUNE_LEVERAGE_RANK = 16
DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP = 512
# Mathematical invariant tie-breaker for exact max-min cosine distance ties (e.g., mutually orthogonal tokens).
_DIVPRUNE_TIE_BREAK_EPSILON = 1e-6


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
        "scoring_method": DEFAULT_VLM_PRUNE_SCORER,
        "strip_formatting_filler": False,
        "hybrid_novelty_weight": DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT,
        "leverage_rank": DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
        "leverage_subsample_cap": DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
    }


def _validate_prune_config(
    mode: str,
    keep_ratio: float,
    detail_threshold: float,
    motion_threshold: float,
    min_keep_tokens: int,
    scoring_method: str = DEFAULT_VLM_PRUNE_SCORER,
    hybrid_novelty_weight: float = DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT,
    leverage_rank: int = DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
    leverage_subsample_cap: int = DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
) -> tuple[str, float, float, float, int, str, float, int, int]:
    mode_str = str(mode)
    if mode_str not in VLM_TOKEN_PRUNE_MODES:
        raise ValueError(f"VLM token pruner mode must be one of {VLM_TOKEN_PRUNE_MODES}, got {mode!r}.")
    scorer_str = str(scoring_method)
    if scorer_str not in VLM_TOKEN_PRUNE_SCORERS:
        raise ValueError(f"VLM token pruner scoring_method must be one of {VLM_TOKEN_PRUNE_SCORERS}, got {scoring_method!r}.")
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
    novelty_w = float(hybrid_novelty_weight)
    if not math.isfinite(novelty_w) or novelty_w < 0.0 or novelty_w > 1.0:
        raise ValueError(f"hybrid_novelty_weight must be finite and in [0.0, 1.0], got {hybrid_novelty_weight!r}.")
    if isinstance(leverage_rank, bool) or int(leverage_rank) < 1:
        raise ValueError(f"leverage_rank must be an integer >= 1, got {leverage_rank!r}.")
    if isinstance(leverage_subsample_cap, bool) or int(leverage_subsample_cap) < 1:
        raise ValueError(f"leverage_subsample_cap must be an integer >= 1, got {leverage_subsample_cap!r}.")
    return mode_str, ratio, detail_thr, motion_thr, int(min_keep_tokens), scorer_str, novelty_w, int(leverage_rank), int(leverage_subsample_cap)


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
    scoring_method: str = DEFAULT_VLM_PRUNE_SCORER,
    strip_formatting_filler: bool = False,
    hybrid_novelty_weight: float = DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT,
    leverage_rank: int = DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
    leverage_subsample_cap: int = DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
):
    """Clone a CLIP/VLM object and attach or clear visual token pruning settings."""
    mode_str, ratio, detail_thr, motion_thr, floor, scorer_str, novelty_w, lev_rank, lev_cap = _validate_prune_config(
        mode,
        keep_ratio,
        detail_threshold,
        motion_threshold,
        min_keep_tokens,
        scoring_method,
        hybrid_novelty_weight,
        leverage_rank,
        leverage_subsample_cap,
    )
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
            "scoring_method": scorer_str,
            "strip_formatting_filler": bool(strip_formatting_filler),
            "hybrid_novelty_weight": novelty_w,
            "leverage_rank": lev_rank,
            "leverage_subsample_cap": lev_cap,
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
        if config.get("scoring_method") not in VLM_TOKEN_PRUNE_SCORERS:
            config["scoring_method"] = DEFAULT_VLM_PRUNE_SCORER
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


def _normalize_block_embeddings(embeds: torch.Tensor) -> torch.Tensor:
    """Normalize a visual embedding block of shape (N, D) or (1, N, D) to (N, D) float32."""
    if embeds.ndim == 3:
        if embeds.shape[0] != 1:
            raise ValueError(f"Expected single visual block with B=1, got shape {tuple(embeds.shape)}.")
        embeds = embeds[0]
    if embeds.ndim != 2:
        raise ValueError(f"Expected 2D visual block embeddings (N, D), got shape {tuple(embeds.shape)}.")
    return embeds.detach().to(dtype=torch.float32)


def _minmax_normalize(scores: torch.Tensor) -> torch.Tensor:
    """Scale a 1D score tensor into [0, 1], returning zeros for constant inputs."""
    flat = scores.reshape(-1).to(dtype=torch.float32)
    if flat.numel() == 0:
        return flat
    lo = flat.min()
    span = flat.max() - lo
    if float(span.item()) <= 1e-12:
        return torch.zeros_like(flat)
    return (flat - lo) / span


def score_embedding_cosine_novelty(embeds_nd: torch.Tensor) -> torch.Tensor:
    """Score each token by 1 - mean cosine similarity to its k nearest neighbors (k <= 4)."""
    e = _normalize_block_embeddings(embeds_nd)
    n = int(e.shape[0])
    if n <= 1:
        return torch.ones((n, ), dtype=torch.float32, device=e.device)
    normed = F.normalize(e, p=2, dim=-1, eps=1e-8)
    k = min(4, n - 1)
    if n <= 2048:
        sim = normed @ normed.T
        sim.fill_diagonal_(float("-inf"))
        topk_sim = torch.topk(sim, k=k, dim=-1, largest=True).values
        return (1.0 - topk_sim.mean(dim=-1)).clamp_min(0.0)
    out = torch.empty((n, ), dtype=torch.float32, device=e.device)
    chunk = 512
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sim_chunk = normed[start:end] @ normed.T
        row_idx = torch.arange(end - start, device=e.device)
        col_idx = torch.arange(start, end, device=e.device)
        sim_chunk[row_idx, col_idx] = float("-inf")
        topk_sim = torch.topk(sim_chunk, k=k, dim=-1, largest=True).values
        out[start:end] = (1.0 - topk_sim.mean(dim=-1)).clamp_min(0.0)
    return out


def score_embedding_leverage(
    embeds_nd: torch.Tensor,
    rank: int = DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
    subsample_cap: int = DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
) -> torch.Tensor:
    """Score each token by its statistical leverage score in the top principal subspace."""
    e = _normalize_block_embeddings(embeds_nd)
    n, d = int(e.shape[0]), int(e.shape[1])
    if n <= 1:
        return torch.ones((n, ), dtype=torch.float32, device=e.device)
    centered = e - e.mean(dim=0, keepdim=True)
    r = min(max(1, int(rank)), max(1, min(n, d) - 1))
    if n > int(subsample_cap):
        u, _, _ = torch.pca_lowrank(centered, q=r, center=False)
    else:
        u, _, _ = torch.linalg.svd(centered, full_matrices=False)
    return (u[:, :r]**2).sum(dim=1)


def _divprune_selection_order(embeds_nd: torch.Tensor, keep_count: int) -> torch.Tensor:
    """Greedily pick tokens maximizing minimum cosine distance to already-selected tokens."""
    e = _normalize_block_embeddings(embeds_nd)
    n = int(e.shape[0])
    target = min(n, max(0, int(keep_count)))
    if target == 0:
        return torch.zeros((0, ), dtype=torch.long, device=e.device)
    normed = F.normalize(e, p=2, dim=-1, eps=1e-8)
    mean_dir = F.normalize(normed.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-8)
    dist_from_mean = 1.0 - (normed @ mean_dir.T).squeeze(-1)
    first = int(torch.argmax(dist_from_mean).item())
    selected = [first]
    min_dist = 1.0 - (normed @ normed[first])
    min_dist[first] = float("-inf")
    for _ in range(target - 1):
        # Break exact max-min distance ties (e.g. mutually orthogonal tokens) in favor of outliers farthest from the mean.
        nxt = int(torch.argmax(min_dist + _DIVPRUNE_TIE_BREAK_EPSILON * dist_from_mean).item())
        selected.append(nxt)
        cand_dist = 1.0 - (normed @ normed[nxt])
        min_dist = torch.minimum(min_dist, cand_dist)
        min_dist[nxt] = float("-inf")
    return torch.tensor(selected, dtype=torch.long, device=e.device)


def select_divprune_indices(embeds_nd: torch.Tensor, keep_count: int) -> torch.Tensor:
    """Return sorted 1D token indices selected by greedy max-min cosine diversity (DivPrune)."""
    e = _normalize_block_embeddings(embeds_nd)
    n = int(e.shape[0])
    target = min(n, max(0, int(keep_count)))
    if target >= n:
        return torch.arange(n, dtype=torch.long, device=e.device)
    order = _divprune_selection_order(e, target)
    return torch.sort(order).values


def score_visual_block_embeddings(
    block_embeds: torch.Tensor,
    scorer: str = DEFAULT_VLM_PRUNE_SCORER,
    pixel_scores: torch.Tensor | None = None,
    motion_scores: torch.Tensor | None = None,
    hybrid_novelty_weight: float = DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT,
    leverage_rank: int = DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
    leverage_subsample_cap: int = DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
) -> torch.Tensor:
    """Score visual tokens in a block using the requested statistical or pixel scorer."""
    if scorer not in VLM_TOKEN_PRUNE_SCORERS:
        raise ValueError(f"Unsupported VLM token pruner scorer: {scorer!r}.")
    e = _normalize_block_embeddings(block_embeds)
    n = int(e.shape[0])
    if n == 0:
        return torch.zeros((0, ), dtype=torch.float32, device=e.device)
    if scorer == "pixel_detail":
        if pixel_scores is not None:
            return pixel_scores.reshape(-1).to(device=e.device, dtype=torch.float32)
        return score_embedding_cosine_novelty(e)
    if scorer == "cosine_novelty":
        return score_embedding_cosine_novelty(e)
    if scorer == "leverage_score":
        return score_embedding_leverage(e, rank=leverage_rank, subsample_cap=leverage_subsample_cap)
    if scorer == "divprune":
        order = _divprune_selection_order(e, n)
        scores = torch.zeros((n, ), dtype=torch.float32, device=e.device)
        scores[order] = torch.linspace(1.0, 1.0 / n, steps=n, device=e.device, dtype=torch.float32)
        return scores
    novelty_w = max(0.0, min(1.0, float(hybrid_novelty_weight)))
    novelty = _minmax_normalize(score_embedding_cosine_novelty(e))
    leverage = _minmax_normalize(score_embedding_leverage(e, rank=leverage_rank, subsample_cap=leverage_subsample_cap))
    combined = novelty_w * novelty + (1.0 - novelty_w) * leverage
    if motion_scores is not None:
        combined = combined + _minmax_normalize(motion_scores.reshape(-1).to(device=e.device, dtype=torch.float32))
    return combined


def build_embedding_keep_mask(
    block_embeds: torch.Tensor,
    mode: str,
    scorer: str = DEFAULT_VLM_PRUNE_SCORER,
    keep_ratio: float = DEFAULT_VLM_PRUNE_KEEP_RATIO,
    min_keep_tokens: int = DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS,
    detail_threshold: float = DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD,
    motion_scores: torch.Tensor | None = None,
    motion_threshold: float = 0.0,
    pixel_scores: torch.Tensor | None = None,
    hybrid_novelty_weight: float = DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT,
    leverage_rank: int = DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
    leverage_subsample_cap: int = DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
) -> torch.Tensor:
    """Build a 1D boolean keep mask for a visual embedding block using the selected scorer."""
    if scorer == "pixel_detail" and pixel_scores is not None:
        return build_token_keep_mask(pixel_scores, mode=mode, keep_ratio=keep_ratio, min_keep_tokens=min_keep_tokens, detail_threshold=detail_threshold, motion_scores=motion_scores, motion_threshold=motion_threshold)
    e = _normalize_block_embeddings(block_embeds)
    total = int(e.shape[0])
    if total == 0:
        return torch.zeros((0, ), dtype=torch.bool, device=e.device)
    if mode == "off":
        return torch.ones((total, ), dtype=torch.bool, device=e.device)
    if scorer == "divprune":
        floor = min(total, max(1, int(min_keep_tokens)))
        cap = min(total, max(floor, math.ceil(total * float(keep_ratio))))
        keep_idx = select_divprune_indices(e, cap)
        mask = torch.zeros((total, ), dtype=torch.bool, device=e.device)
        mask[keep_idx] = True
        return mask
    scores = score_visual_block_embeddings(
        e,
        scorer=scorer,
        pixel_scores=pixel_scores,
        motion_scores=motion_scores,
        hybrid_novelty_weight=hybrid_novelty_weight,
        leverage_rank=leverage_rank,
        leverage_subsample_cap=leverage_subsample_cap,
    )
    return build_token_keep_mask(scores, mode=mode, keep_ratio=keep_ratio, min_keep_tokens=min_keep_tokens, detail_threshold=detail_threshold, motion_scores=motion_scores, motion_threshold=motion_threshold)


def strip_excessive_formatting_filler(text: str) -> tuple[str, int]:
    """Remove excessive Markdown and formatting noise while preserving prose, URLs, math, code contents, and <|...|> special tokens."""
    if not text:
        return text, 0
    special_tokens: list[str] = []

    def _stash_special(match: re.Match[str]) -> str:
        token_idx = len(special_tokens)
        special_tokens.append(match.group(0))
        return f"\x00UCSPEC{token_idx}\x00"

    cleaned = re.sub(r"<\|[^|<>\r\n]+\|>", _stash_special, text)
    # 1. Trailing spaces/tabs per line.
    cleaned = re.sub(r"[ \t]+(?=\r?\n|$)", "", cleaned)
    # 2. Standalone code-fence marker lines (inner code lines stay intact).
    cleaned = re.sub(r"^[ \t]*`{3,}[a-zA-Z0-9_+-]*[ \t]*(?:\r?\n|$)", "", cleaned, flags=re.MULTILINE)
    # 3. Inline backticks wrapping content.
    cleaned = re.sub(r"`([^`\r\n]+)`", r"\1", cleaned)
    # 4. Markdown horizontal rule lines.
    cleaned = re.sub(r"^[ \t]*[-*_]{3,}[ \t]*(?:\r?\n|$)", "", cleaned, flags=re.MULTILINE)
    # 5. Markdown table separator rows.
    cleaned = re.sub(r"^[ \t]*\|?(?:[ \t]*:?-{2,}:?[ \t]*\|)+[ \t]*:?-{2,}:?[ \t]*\|?[ \t]*(?:\r?\n|$)", "", cleaned, flags=re.MULTILINE)
    # 6. Normalize Markdown table rows (trim outer pipes and collapse padded cell separators).
    norm_lines = []
    for line in cleaned.split("\n"):
        if "|" in line:
            has_cr = line.endswith("\r")
            core = line[:-1] if has_cr else line
            core = re.sub(r"^[ \t]*\|[ \t]*", "", core)
            core = re.sub(r"[ \t]*\|[ \t]*$", "", core)
            core = re.sub(r"[ \t]*\|[ \t]*", " | ", core)
            line = f"{core}\r" if has_cr else core
        norm_lines.append(line)
    cleaned = "\n".join(norm_lines)
    # 7. Markdown heading prefixes.
    cleaned = re.sub(r"^[ \t]*#{1,6}[ \t]+", "", cleaned, flags=re.MULTILINE)
    # 8. Numeric list marker prefixes.
    cleaned = re.sub(r"^[ \t]*\d+[.)][ \t]+", "", cleaned, flags=re.MULTILINE)
    # 9. Unwrap paired **text**, __text__, and *text* without breaking 'a * b' or standalone '*'.
    cleaned = re.sub(r"\*\*([^\s*](?:[^*\r\n]*[^\s*])?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^\s_](?:[^_\r\n]*[^\s_])?)__", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\*)\*([^\s*](?:[^*\r\n]*[^\s*])?)\*(?!\*)", r"\1", cleaned)
    # 10. Collapse excessive leading indentation.
    cleaned = re.sub(r"^[ \t]{4,}", "", cleaned, flags=re.MULTILINE)
    # 11. Collapse 3+ consecutive newlines (including whitespace-only blank lines).
    cleaned = re.sub(r"\r?\n(?:[ \t]*\r?\n){2,}", "\n\n", cleaned)
    if special_tokens:
        cleaned = re.sub(r"\x00UCSPEC(\d+)\x00", lambda m: special_tokens[int(m.group(1))], cleaned)
    return cleaned, len(text) - len(cleaned)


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

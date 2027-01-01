"""Sampling helpers for windowed and looping generation workflows."""

import copy
import logging
import math
from collections.abc import Mapping
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
import torchaudio
from comfy.nested_tensor import NestedTensor
from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced, SplitSigmas

from .video_helpers import _H3SegmentInt as _H3SegmentInt
from .video_helpers import split_h3_video_components_into_segments as split_h3_video_components_into_segments

LOGGER = logging.getLogger("ComfyUI-UtilsCollection.sampling")

# MiniMax H3 grid constants
H3_FPS = 24
H3_AUDIO_FPS = 40
H3_FRAME_GROUP = 17
H3_FRAME_BASE = 5
H3_LATENT_GROUP = 5
H3_LATENT_BASE = 2

H3_VIDEO_T_DIM = 2
H3_AUDIO_T_DIM = 3

H3_CHUNK_SECONDS_OPTIONS = [
    "0.00s (single pass)",
    "2.33s (56 frames)",
    "3.04s (73 frames)",
    "3.75s (90 frames)",
    "4.46s (107 frames)",
    "5.17s (124 frames)",
    "5.88s (141 frames)",
    "6.58s (158 frames)",
    "7.29s (175 frames)",
    "8.00s (192 frames)",
    "8.71s (209 frames)",
    "9.42s (226 frames)",
    "10.12s (243 frames)",
    "10.83s (260 frames)",
    "12.25s (294 frames)",
    "13.67s (328 frames)",
    "15.08s (362 frames)",
    "16.50s (396 frames)",
    "17.92s (430 frames)",
    "20.04s (481 frames)",
]

H3_OVERLAP_SECONDS_OPTIONS = ["0.00s (no overlap)", "0.21s (5 frames)", "0.92s (22 frames)", "1.62s (39 frames)", "2.33s (56 frames)", "3.04s (73 frames)", "3.75s (90 frames)"]


def parse_h3_seconds_option(option_str: Any, default_frames: int = 0) -> int:
    """Parse integer frame count from a seconds combo option string like '5.17s (124 frames)'."""
    if isinstance(option_str, (int, float)):
        return max(0, int(option_str))
    if not isinstance(option_str, str):
        return default_frames
    import re

    match = re.search(r"\((\d+)\s*frames?\)", option_str)
    if match:
        return int(match.group(1))
    if "single pass" in option_str or "no overlap" in option_str:
        return 0
    # Try parsing direct number string
    try:
        val = float(option_str.replace("s", "").strip())
        if val <= 0:
            return 0
        from .parameter_helpers import h3_video_length_from_seconds

        return h3_video_length_from_seconds(val)
    except Exception:
        return default_frames


def h3_snap_latent_t(n: int) -> int:
    """Snap latent count to H3's 5j+2 temporal grid (minimum 2)."""
    if n < H3_LATENT_BASE:
        return H3_LATENT_BASE
    return H3_LATENT_GROUP * ((n - H3_LATENT_BASE) // H3_LATENT_GROUP) + H3_LATENT_BASE


def h3_snap_frame_count(n: int) -> int:
    """Snap frame count to H3's 17j+5 temporal grid (minimum 5)."""
    frames = max(H3_FRAME_BASE, int(n))
    while frames % H3_FRAME_GROUP != H3_FRAME_BASE:
        frames += 1
    return frames


def h3_latents_to_frames(latent_t: int) -> int:
    """Convert H3 video latent count (5j+2) to frame count (17j+5)."""
    return H3_FRAME_GROUP * ((int(latent_t) - H3_LATENT_BASE) // H3_LATENT_GROUP) + H3_FRAME_BASE


def h3_frames_to_latents(frames: int) -> int:
    """Convert H3 frame count (17j+5) to video latent count (5j+2)."""
    frames = int(frames)
    if frames <= H3_FRAME_BASE:
        return H3_LATENT_BASE
    return ((frames - H3_FRAME_BASE) // H3_FRAME_GROUP) * H3_LATENT_GROUP + H3_LATENT_BASE


def h3_frame_at_latent(latent_idx: int) -> int:
    """Frame index corresponding to video latent index on (1,4,4,4,4) pattern."""
    idx = int(latent_idx)
    groups = idx // H3_LATENT_GROUP
    rem = idx % H3_LATENT_GROUP
    offsets = (0, 1, 5, 9, 13)
    return groups * H3_FRAME_GROUP + offsets[rem]


def h3_frames_to_audio_t(frames: int) -> int:
    """Calculate H3 audio latents from frame count (40Hz audio vs 24fps video)."""
    return int(round(int(frames) / H3_FPS * H3_AUDIO_FPS))


def h3_audio_idx_at_video_latent(v_latent: int, total_v: int, total_a: int) -> int:
    """Compute matching audio latent index from video latent index."""
    if total_v <= 0 or total_a <= 0 or v_latent <= 0:
        return 0
    if v_latent >= total_v:
        return total_a
    target_frames = h3_frame_at_latent(v_latent)
    a_idx = h3_frames_to_audio_t(target_frames)
    return max(0, min(total_a, a_idx))


def h3_unpack_av(latent_dict: dict[str, Any], label: str = "latent") -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Unpack H3 joint AV latent nested tensor into video and audio tensors."""
    samples = latent_dict.get("samples") if isinstance(latent_dict, dict) else latent_dict
    if isinstance(samples, NestedTensor):
        sub_tensors = samples.unbind()
        if len(sub_tensors) < 2:
            return sub_tensors[0], None
        return sub_tensors[0], sub_tensors[-1]
    if torch.is_tensor(samples):
        if samples.ndim == 5:
            return samples, None
        raise ValueError(f"{label} has unrecognized tensor shape {tuple(samples.shape)}")
    raise TypeError(f"{label} has unexpected type {type(samples)}")


def h3_pack_av(orig_dict: dict[str, Any], video_tensor: torch.Tensor, audio_tensor: Optional[torch.Tensor] = None, noise_mask: Optional[Any] = None) -> dict[str, Any]:
    """Package video and audio tensors into an H3 AV latent dictionary."""
    out = dict(orig_dict) if isinstance(orig_dict, dict) else {}
    if audio_tensor is not None:
        out["samples"] = NestedTensor([video_tensor, audio_tensor])
    else:
        out["samples"] = video_tensor
    if noise_mask is not None:
        out["noise_mask"] = noise_mask
    elif "noise_mask" in out:
        del out["noise_mask"]
    return out


def h3_split_noise_mask(latent_dict: dict[str, Any]) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract individual video and audio noise masks from latent dict."""
    m = latent_dict.get("noise_mask") if isinstance(latent_dict, dict) else None
    if m is None:
        return None, None
    if isinstance(m, NestedTensor):
        parts = m.unbind()
        return parts[0], parts[-1]
    if getattr(m, "ndim", 0) == 5:
        return m, None
    return None, m


def prepare_h3_source_audio(audio: dict[str, Any], audio_vae: Any, audio_template: torch.Tensor, total_frames: int) -> tuple[torch.Tensor, dict[str, Any]]:
    """Fit raw source audio to an H3 clip and encode it into its audio latent."""
    if not isinstance(audio, Mapping) or not torch.is_tensor(audio.get("waveform")):
        raise ValueError("UC_H3LoopSampler source_audio must contain a waveform tensor.")
    waveform = audio["waveform"]
    sample_rate = audio.get("sample_rate")
    if waveform.ndim != 3 or waveform.shape[1] not in (1, 2) or waveform.shape[-1] < 1 or not torch.is_floating_point(waveform) or not torch.isfinite(waveform).all() or not isinstance(sample_rate, (int, float)) or sample_rate <= 0:
        raise ValueError("UC_H3LoopSampler source_audio requires a finite mono or stereo waveform and positive sample rate.")
    if audio_vae is None or not callable(getattr(audio_vae, "encode", None)):
        raise ValueError("UC_H3LoopSampler source_audio requires an audio_vae input.")

    source = waveform[:1]
    if source.shape[1] == 1:
        source = source.repeat(1, 2, 1)
    target_samples = int(round(int(total_frames) * float(sample_rate) / H3_FPS))
    if source.shape[-1] > target_samples:
        source = source[..., :target_samples]
    elif source.shape[-1] < target_samples:
        source = F.pad(source, (0, target_samples - source.shape[-1]))
    passthrough = {"waveform": source, "sample_rate": int(sample_rate)}

    vae_rate = getattr(audio_vae, "audio_sample_rate", sample_rate)
    encoded_source = source
    if vae_rate != sample_rate:
        encoded_source = torchaudio.functional.resample(encoded_source, sample_rate, vae_rate)
    hop = getattr(getattr(audio_vae, "first_stage_model", audio_vae), "hop_length", getattr(audio_vae, "downscale_ratio", None))
    if isinstance(hop, (int, float)) and hop > 1:
        remainder = encoded_source.shape[-1] % int(hop)
        if remainder:
            encoded_source = F.pad(encoded_source, (0, int(hop) - remainder))

    encoded = audio_vae.encode(encoded_source.movedim(1, -1))
    if not torch.is_tensor(encoded) or encoded.ndim != audio_template.ndim or encoded.shape[:-1] != audio_template.shape[:-1]:
        raise ValueError("UC_H3LoopSampler audio_vae returned an incompatible audio latent.")
    encoded = encoded.to(dtype=audio_template.dtype, device=audio_template.device)
    target_t = audio_template.shape[-1]
    if encoded.shape[-1] > target_t:
        encoded = encoded[..., :target_t]
    elif encoded.shape[-1] < target_t:
        encoded = F.pad(encoded, (0, target_t - encoded.shape[-1]))
    return encoded.contiguous(), passthrough


def check_core_per_row_masking() -> bool:
    """Check if installed ComfyUI core provides per-row continuous masking."""
    try:
        import comfy.ldm.minimax.model as mm

        return hasattr(mm, "mask_row_values")
    except Exception:
        return False


def check_core_any_index_guides() -> bool:
    """Check if installed ComfyUI core allows keyframe guides at arbitrary indices."""
    try:
        import comfy.ldm.minimax.model as mm

        return hasattr(mm, "PackedLayout")
    except Exception:
        return False


def chunk_noise(noise: Any, index: int) -> Any:
    """Return a unique noise object per chunk with index added to seed.

    Prevents identical noise initialization across chunks which causes motion stutter and seam rewinds.
    """
    if index == 0 or noise is None or not hasattr(noise, "seed"):
        return noise
    n = copy.copy(noise)
    try:
        n.seed = int(noise.seed) + index
    except Exception:
        pass
    return n


def plan_h3_schedule(total_frames: int, window_frames: int = 124, overlap_frames: int = 22, segment_lengths: Optional[Sequence[int]] = None) -> tuple[int, int, list[dict[str, Any]], list[tuple[int, int]]]:
    """Single authoritative scheduler for MiniMax H3 windowed sampling and reference slicing.

    Returns:
        (total_latents, total_audio_latents, window_records, frame_spans)
        where each window_record is a dict:
            {
                'chunk_index': int,
                'v0': int, 'v1': int,
                'a0': int, 'a1': int,
                'carried_v': int, 'carried_a': int,
                'frame_start': int, 'frame_end': int,
            }
        and frame_spans is a list of (start_frame, end_frame) inclusive pixel ranges.
    """
    total_f = h3_snap_frame_count(int(total_frames))
    total_v = h3_frames_to_latents(total_f)
    total_a = h3_frames_to_audio_t(total_f)

    # 1. Determine latent window bounds (v0, v1)
    if segment_lengths:
        if isinstance(segment_lengths, (int, float)):
            segment_lengths = [int(segment_lengths)]
        elif not isinstance(segment_lengths, (list, tuple)):
            try:
                segment_lengths = list(segment_lengths)
            except Exception:
                segment_lengths = [int(segment_lengths)]

        ov_latents = 0
        if overlap_frames > 0:
            raw_ov = h3_frames_to_latents(int(overlap_frames))
            ov_latents = h3_snap_latent_t(raw_ov) if raw_ov >= H3_LATENT_BASE else 0

        raw_windows = []
        curr_f = 0
        for i, seg_f in enumerate(segment_lengths):
            seg_len = int(seg_f)
            start_f = curr_f
            end_f = min(total_f, curr_f + seg_len)
            nominal_v0 = h3_frames_to_latents(start_f) if start_f > 0 else 0
            v1 = min(total_v, h3_frames_to_latents(end_f))

            v0 = nominal_v0
            if i > 0 and ov_latents > 0:
                v0 = max(0, nominal_v0 - ov_latents)

            if v1 > v0:
                raw_windows.append((v0, v1))
            curr_f = end_f
            if curr_f >= total_f:
                break
    else:
        w_frames = max(H3_FRAME_BASE, int(window_frames)) if window_frames > 0 else total_f
        w_latents = min(total_v, h3_snap_latent_t(h3_frames_to_latents(w_frames)))
        if w_latents <= H3_LATENT_BASE or w_latents >= total_v:
            raw_windows = [(0, total_v)]
        else:
            ov_latents = 0
            if overlap_frames > 0:
                raw_ov = h3_frames_to_latents(int(overlap_frames))
                ov_latents = h3_snap_latent_t(raw_ov) if raw_ov >= H3_LATENT_BASE else 0
                ov_latents = min(ov_latents, max(0, w_latents - H3_LATENT_GROUP))

            step = max(H3_LATENT_GROUP, w_latents - ov_latents)
            step = (step // H3_LATENT_GROUP) * H3_LATENT_GROUP
            if step < H3_LATENT_GROUP:
                step = H3_LATENT_GROUP

            raw_windows = []
            start = 0
            while start < total_v:
                end = min(total_v, start + w_latents)
                raw_windows.append((start, end))
                if end >= total_v:
                    break
                start += step
                if start + w_latents > total_v:
                    final_start = max(0, total_v - w_latents)
                    if final_start > raw_windows[-1][0]:
                        raw_windows.append((final_start, total_v))
                    break

    # 2. Build detailed records with exact audio alignment and carry calculations
    window_records = []
    frame_spans = []

    for i, (v0, v1) in enumerate(raw_windows):
        f_start = h3_frame_at_latent(v0)
        f_end = min(total_f, h3_frame_at_latent(v1))

        a0 = h3_audio_idx_at_video_latent(v0, total_v, total_a)
        a1 = h3_audio_idx_at_video_latent(v1, total_v, total_a)

        # Clamped actual tail carry: previous window's true reach minus this window's start
        prev_end = raw_windows[i - 1][1] if i > 0 else 0
        carried_v = min(max(0, prev_end - v0), v1 - v0) if i > 0 else 0
        carried_a = (h3_audio_idx_at_video_latent(v0 + carried_v, total_v, total_a) - a0) if carried_v > 0 else 0

        window_records.append({"chunk_index": i, "v0": v0, "v1": v1, "a0": a0, "a1": a1, "carried_v": carried_v, "carried_a": carried_a, "frame_start": f_start, "frame_end": f_end})
        frame_spans.append((f_start, f_end))

    return total_v, total_a, window_records, frame_spans


def plan_h3_windows(total_frames: int, window_frames: int, overlap_frames: int, segment_lengths: Optional[Sequence[int]] = None) -> list[tuple[int, int]]:
    """Backward compatible wrapper around plan_h3_schedule."""
    _, _, records, _ = plan_h3_schedule(total_frames=total_frames, window_frames=window_frames, overlap_frames=overlap_frames, segment_lengths=segment_lengths)
    return [(r["v0"], r["v1"]) for r in records]


def prepare_chunk_guider(guider: Any, positive_cond: Any, frame0: Optional[int] = None) -> Any:
    """Create isolated clone of guider with swapped positive cond and timeline frame0 offsets."""
    chunk_g = copy.copy(guider)
    chunk_g.original_conds = dict(getattr(guider, "original_conds", {}) or {})

    if frame0 is not None:
        opts = dict(getattr(guider, "model_options", {}) or {})
        t_opts = dict(opts.get("transformer_options", {}))
        # Set both custom and standard H3 control offsets so motion/control models track time correctly
        t_opts["h3_ctrl_frame0"] = int(frame0)
        t_opts["mmh3_control_frame0"] = int(frame0)
        opts["transformer_options"] = t_opts
        chunk_g.model_options = opts

    raw_conds = getattr(guider, "raw_conds", None)
    if raw_conds is None:
        c_dict = getattr(guider, "original_conds", {}) or {}
        raw_conds = (c_dict.get("positive"), c_dict.get("negative"))

    _, negative = raw_conds
    if hasattr(chunk_g, "inner_set_conds") and callable(chunk_g.inner_set_conds):
        chunk_g.inner_set_conds({"positive": positive_cond})
    elif negative is None:
        chunk_g.set_conds(positive_cond)
    else:
        chunk_g.set_conds(positive_cond, negative)
    chunk_g.raw_conds = (positive_cond, negative)
    return chunk_g


def strip_stale_keyframes(cond: Any) -> list[Any]:
    """Strip prior or stale keyframe metadata from conditioning list."""
    if not isinstance(cond, list):
        return cond
    out = []
    for item in cond:
        if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
            d = {k: v for k, v in item[1].items() if k not in ("minimax_keyframes", "minimax_frame_count")}
            out.append([item[0], d])
        else:
            out.append(item)
    return out


def slice_chunk_ref_videos(cond: Any, v0: int, v1: int, a0: int, a1: int, total_v: int) -> Any:
    """Slice full-length MiniMax H3 reference videos (matching total_v) to the active chunk range."""
    if not isinstance(cond, list) or (v0 == 0 and v1 == total_v):
        return cond
    out = []
    for item in cond:
        if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
            refs = item[1].get("minimax_refs")
            if refs and any(blk.get("kind") in ("video", "video_audio") and blk.get("latent_t") == total_v for blk in refs):
                new_refs = []
                for blk in refs:
                    if blk.get("kind") in ("video", "video_audio") and blk.get("latent_t") == total_v:
                        sliced_lat = blk["latent"][:, :, v0:v1]
                        updated = dict(blk, latent=sliced_lat, latent_t=sliced_lat.shape[2])
                        if updated.get("ref_audio_t") and updated.get("audio_latent") is not None:
                            sliced_aud = updated["audio_latent"][..., a0:a1]
                            updated.update(audio_latent=sliced_aud if sliced_aud.shape[-1] else None, ref_audio_t=sliced_aud.shape[-1])
                        info = updated.get("uc_ref_prune")
                        if isinstance(info, dict):
                            keep = info.get("keep")
                            if torch.is_tensor(keep) and keep.ndim == 3 and keep.shape[0] == total_v:
                                sliced_keep = keep[v0:v1].clone()
                                if sliced_keep.numel() > 0 and not sliced_keep.any():
                                    sliced_keep.view(-1)[0] = True
                                updated["uc_ref_prune"] = {**info, "keep": sliced_keep}
                        new_refs.append(updated)
                    else:
                        new_refs.append(blk)
                d = dict(item[1])
                d["minimax_refs"] = new_refs
                out.append([item[0], d])
                continue
        out.append(item)
    return out


def build_carry_noise_mask(sub_v: torch.Tensor, sub_a: Optional[torch.Tensor], carried_v: int, carried_a: int, strength_v: float, strength_a: float, master_mask_v: Optional[torch.Tensor], master_mask_a: Optional[torch.Tensor], v0: int, v1: int, a0: int, a1: int) -> Any:
    """Build nested carry noise mask ensuring previous chunk tail is preserved."""
    vm = torch.ones([sub_v.shape[0], 1] + list(sub_v.shape[2:]), dtype=torch.float32, device=sub_v.device)
    if master_mask_v is not None:
        vm = master_mask_v[:, :, v0:v1].to(dtype=vm.dtype, device=vm.device).clone()

    am = None
    if sub_a is not None:
        am = torch.ones([sub_a.shape[0], 1, sub_a.shape[2], sub_a.shape[3]], dtype=torch.float32, device=sub_a.device)
        if master_mask_a is not None:
            am = master_mask_a[:, :, :, a0:a1].to(dtype=am.dtype, device=am.device).clone()

    if carried_v > 0:
        vm[:, :, :carried_v] = torch.minimum(vm[:, :, :carried_v], torch.full_like(vm[:, :, :carried_v], 1.0 - float(strength_v)))

    if am is not None and carried_a > 0:
        am[:, :, :, :carried_a] = torch.minimum(am[:, :, :, :carried_a], torch.full_like(am[:, :, :, :carried_a], 1.0 - float(strength_a)))

    return NestedTensor([vm, am]) if am is not None else vm


def run_chunk_sampling(noise: Any, guider: Any, sampler: Any, sigmas: torch.Tensor, latent_dict: dict[str, Any], start_step: int = 0, end_step: int = 1000, phase2_sampler: Optional[Any] = None, phase2_guider: Optional[Any] = None, phase2_start_step: int = 0) -> dict[str, Any]:
    """Run one chunk's schedule using SamplerCustomAdvanced and SplitSigmas."""
    start = max(0, int(start_step))
    curr_sigmas = sigmas
    if start > 0:
        if end_step <= start:
            raise ValueError(f"sampling start step ({start}) must be strictly less than end step ({end_step})")
        _, curr_sigmas = SplitSigmas().get_sigmas(curr_sigmas, start)
        if len(curr_sigmas) <= 1:
            raise ValueError(f"sampling start step {start} leaves no sigmas to sample")

    use_phase2 = phase2_sampler is not None and int(phase2_start_step) > 0
    phase2_local = int(phase2_start_step) - start
    effective_end = int(end_step) - start

    cut_points = sorted(p for p in ({phase2_local} if use_phase2 else set()) if 0 < p < effective_end)

    segments = []
    rem = curr_sigmas
    prev = 0
    for p in cut_points:
        seg, rem = SplitSigmas().get_sigmas(rem, p - prev)
        segments.append((prev, seg))
        prev = p
    tail, _ = SplitSigmas().get_sigmas(rem, effective_end - prev)
    segments.append((prev, tail))

    current = latent_dict
    for seg_start, seg_sigmas in segments:
        if len(seg_sigmas) <= 1:
            continue
        seg_sampler = sampler
        seg_guider = guider
        if use_phase2 and seg_start >= phase2_local:
            seg_sampler = phase2_sampler
            seg_guider = phase2_guider if phase2_guider is not None else guider
        _, current = SamplerCustomAdvanced().sample(noise, seg_guider, seg_sampler, seg_sigmas, current)

    return current


def reset_model_caches(guider: Any) -> None:
    """Reset any residual or attention caches attached to the model before sampling a chunk."""
    if guider is None:
        return
    model_patcher = getattr(guider, "model_patcher", None)
    if model_patcher is None:
        model_patcher = getattr(guider, "model", None)
    if model_patcher is None:
        return

    opts = getattr(model_patcher, "model_options", {}) or {}
    to = opts.get("transformer_options", {}) or {}
    patches_replace = to.get("patches_replace", {}) or {}
    dit_patches = patches_replace.get("dit", {}) or {}

    for k, patch_obj in dit_patches.items():
        if hasattr(patch_obj, "reset") and callable(patch_obj.reset):
            try:
                patch_obj.reset()
            except Exception:
                pass


def start_sampling_loop(
    noise: Any,
    guider: Any,
    sampler: Any,
    sigmas: torch.Tensor,
    cond_list: Sequence[Any],
    latent: dict[str, Any],
    chunk_frames: int = 124,
    overlap_frames: int = 22,
    segment_lengths: Optional[Sequence[int]] = None,
    carry_mode: str = "mask",
    overlap_strength_video: float = 1.0,
    overlap_strength_audio: float = 0.9,
    audio_mode: str = "preserve_input",
    sampling_start_step: int = 0,
    sampling_end_step: int = 1000,
    phase2_start_step: int = 0,
    phase2_sampler: Optional[Any] = None,
    phase2_guider: Optional[Any] = None,
    denoise_mask: Optional[torch.Tensor] = None,
    audio_denoise_mask: Optional[torch.Tensor] = None,
    source_audio: Optional[dict[str, Any]] = None,
    audio_vae: Optional[Any] = None,
) -> tuple[dict[str, Any], int, str, Optional[dict[str, Any]]]:
    """Execute looping sampling over an H3 whole-clip AV latent."""
    if not cond_list:
        raise ValueError("start_sampling_loop: conditioning list is empty")

    master_v, master_a = h3_unpack_av(latent, "latent")
    total_v = int(master_v.shape[H3_VIDEO_T_DIM])
    total_a = 0 if master_a is None else int(master_a.shape[H3_AUDIO_T_DIM])
    total_f = h3_latents_to_frames(total_v)

    # Check if target latent is smaller than requested segments/conds and expand it automatically
    needed_frames = 0
    if segment_lengths:
        needed_frames = sum(int(x) for x in segment_lengths)
    elif chunk_frames > 0 and len(cond_list) > 1:
        needed_frames = chunk_frames + max(0, len(cond_list) - 1) * max(1, chunk_frames - overlap_frames)

    if needed_frames > total_f:
        target_f = h3_snap_frame_count(needed_frames)
        target_v = h3_frames_to_latents(target_f)
        target_a = h3_frames_to_audio_t(target_f)
        LOGGER.info(f"UC_H3LoopSampler: expanding master latent from {total_f} frames ({total_v} latents) to {target_f} frames ({target_v} latents) to accommodate all {len(cond_list)} chunks.")
        expanded_v = torch.zeros([master_v.shape[0], master_v.shape[1], target_v, master_v.shape[3], master_v.shape[4]], dtype=master_v.dtype, device=master_v.device)
        expanded_v[:, :, :total_v] = master_v
        master_v = expanded_v
        total_v = target_v
        total_f = target_f

        if master_a is not None and target_a > total_a:
            expanded_a = torch.zeros([master_a.shape[0], master_a.shape[1], master_a.shape[2], target_a], dtype=master_a.dtype, device=master_a.device)
            expanded_a[:, :, :, :total_a] = master_a
            master_a = expanded_a
            total_a = target_a

    passthrough_audio = None
    if source_audio is not None:
        if audio_mode != "preserve_input":
            raise ValueError("UC_H3LoopSampler source_audio requires audio_mode 'preserve_input'.")
        if master_a is None:
            raise ValueError("UC_H3LoopSampler source_audio requires a joint video/audio latent.")
        master_a, passthrough_audio = prepare_h3_source_audio(source_audio, audio_vae, master_a, total_f)

    total_v, total_a, window_records, _ = plan_h3_schedule(total_frames=total_f, window_frames=chunk_frames, overlap_frames=overlap_frames, segment_lengths=segment_lengths)
    num_chunks = len(window_records)

    out_v = master_v.clone()
    out_a = None if master_a is None else master_a.clone()
    in_mask_v, in_mask_a = h3_split_noise_mask(latent)
    if source_audio is not None:
        in_mask_a = torch.zeros([master_a.shape[0], 1, master_a.shape[2], master_a.shape[3]], dtype=torch.float32, device=master_a.device)

    lines = [f"Sampling {num_chunks} chunk(s) over {total_v} latents ({total_f} frames, {total_f / float(H3_FPS):.2f}s), carry mode: {carry_mode}, audio mode: {audio_mode}"]

    for i, w in enumerate(window_records):
        v0, v1 = w["v0"], w["v1"]
        a0, a1 = w["a0"], w["a1"]
        carried_v, carried_a = w["carried_v"], w["carried_a"]

        sub_v = out_v[:, :, v0:v1].clone()
        sub_a = None if out_a is None else out_a[:, :, :, a0:a1].clone()

        chunk_latent = h3_pack_av(latent, sub_v, sub_a)
        if audio_mode == "full_generation":
            # Strip audio carry so model generates audio cleanly without pinning
            if carried_v > 0:
                chunk_latent["noise_mask"] = build_carry_noise_mask(
                    sub_v,
                    sub_a,
                    carried_v,
                    0,  # no carried audio pinning
                    overlap_strength_video,
                    0.0,
                    in_mask_v,
                    in_mask_a,
                    v0,
                    v1,
                    a0,
                    a1,
                )
        elif carried_v > 0:
            chunk_latent["noise_mask"] = build_carry_noise_mask(sub_v, sub_a, carried_v, carried_a, overlap_strength_video, overlap_strength_audio, in_mask_v, in_mask_a, v0, v1, a0, a1)
        elif in_mask_v is not None or in_mask_a is not None:
            vm = in_mask_v[:, :, v0:v1].clone() if in_mask_v is not None else None
            am = in_mask_a[:, :, :, a0:a1].clone() if in_mask_a is not None else None
            if vm is not None and am is not None:
                chunk_latent["noise_mask"] = NestedTensor([vm, am])
            else:
                chunk_latent["noise_mask"] = vm if vm is not None else am

        cond_idx = min(i, len(cond_list) - 1)
        raw_cond = cond_list[cond_idx]
        chunk_cond = slice_chunk_ref_videos(strip_stale_keyframes(raw_cond), v0, v1, a0, a1, total_v)

        frame0 = h3_frame_at_latent(v0)
        chunk_g = prepare_chunk_guider(guider, chunk_cond, frame0=frame0)
        chunk_g2 = None
        if phase2_guider is not None:
            chunk_g2 = prepare_chunk_guider(phase2_guider, chunk_cond, frame0=frame0)

        # Reset any block residual caches so each chunk gets a clean schedule start
        reset_model_caches(chunk_g)
        if chunk_g2 is not None:
            reset_model_caches(chunk_g2)

        # Generate unique noise per chunk to prevent repeated motion loops
        c_noise = chunk_noise(noise, i)

        sampled = run_chunk_sampling(c_noise, chunk_g, sampler, sigmas, chunk_latent, start_step=sampling_start_step, end_step=sampling_end_step, phase2_sampler=phase2_sampler, phase2_guider=chunk_g2, phase2_start_step=phase2_start_step)

        res_v, res_a = h3_unpack_av(sampled, f"chunk_{i}_output")
        out_v[:, :, v0:v1] = res_v.to(out_v.dtype)
        if out_a is not None and res_a is not None:
            out_a[:, :, :, a0:a1] = res_a.to(out_a.dtype)

        lines.append(f"  chunk {i}: prompt {cond_idx}, frames {w['frame_start']}-{w['frame_end']} (latents {v0}-{v1}), carried {carried_v}")

    # Restore clean input audio if audio_mode is 'preserve_input'
    if audio_mode == "preserve_input" and master_a is not None:
        out_a = master_a.clone()

    final_mask = None
    if source_audio is not None:
        final_v_mask = in_mask_v
        if final_v_mask is None:
            final_v_mask = torch.ones([out_v.shape[0], 1] + list(out_v.shape[2:]), dtype=torch.float32, device=out_v.device)
        final_mask = NestedTensor([final_v_mask, in_mask_a])
    final_latent = h3_pack_av(latent, out_v, out_a, noise_mask=final_mask)
    report = "\n".join(lines)
    return final_latent, num_chunks, report, passthrough_audio


def _unwrap_first_scalar(val: Any) -> Any:
    while isinstance(val, list) and len(val) > 0:
        if isinstance(val[0], dict) and "samples" in val[0]:
            return val[0]
        val = val[0]
    return val


def _unwrap_conditioning_list(conditioning: Any) -> list[Any]:
    if isinstance(conditioning, dict) and "conds" in conditioning:
        return list(conditioning["conds"])
    if isinstance(conditioning, list):
        unwrapped = conditioning
        if len(conditioning) == 1 and isinstance(conditioning[0], list):
            if len(conditioning[0]) > 0 and isinstance(conditioning[0][0], list):
                unwrapped = conditioning[0]
        if len(unwrapped) > 0 and isinstance(unwrapped[0], list):
            if len(unwrapped[0]) > 0 and isinstance(unwrapped[0][0], list):
                return list(unwrapped)
            if len(unwrapped[0]) == 2 and isinstance(unwrapped[0][1], dict):
                return [unwrapped]
            return list(unwrapped)
        return [unwrapped]
    return [conditioning]


def _unwrap_latent_list(latent: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def _collect(item: Any) -> None:
        if isinstance(item, dict) and "samples" in item:
            out.append(item)
        elif isinstance(item, list):
            for sub in item:
                _collect(sub)

    _collect(latent)
    return out


def _unwrap_guider_list(guider: Any) -> list[Any]:
    out: list[Any] = []

    def _collect(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, list):
            for sub in item:
                _collect(sub)
        else:
            out.append(item)

    _collect(guider)
    return out


def _extract_positive_cond_from_guider(guider: Any) -> list[Any]:
    raw_conds = getattr(guider, "raw_conds", None)
    if raw_conds is not None and raw_conds[0] is not None:
        return raw_conds[0]
    orig = getattr(guider, "original_conds", None) or {}
    pos = orig.get("positive")
    if not pos:
        return []
    out = []
    for item in pos:
        if isinstance(item, dict):
            emb = item.get("cross_attn")
            extra = {k: v for k, v in item.items() if k not in ("cross_attn", "uuid")}
            out.append([emb, extra])
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append([item[0], dict(item[1])])
    return out


def _unwrap_scalar_or_indexed(val: Any, index: int) -> Any:
    if isinstance(val, list) and len(val) > 0:
        item = val[min(index, len(val) - 1)]
        while isinstance(item, list) and len(item) > 0:
            item = item[0]
        return item
    return val


def _parse_optional_int(val: Any, default: int) -> int:
    return default if val is None else int(val)


def _validate_segment_list_length(items: list[Any], num_segments: int, name: str) -> None:
    if len(items) not in (1, num_segments):
        raise ValueError(f"UC_MiniMaxH3ClipContinuationSampler received {len(items)} {name} item(s), expected 1 or {num_segments} to match segment count.")


def sample_minimax_h3_clip_continuation_chain(noise: Any, guider: Any, sampler: Any, sigmas: Any, latent: Any, tail_frames: int | str | Sequence[int | str] = "22", audio_tail_frames: int | Sequence[int] = 0, reuse: Any = None) -> tuple[list[dict[str, Any]], list[int], list[int], dict[str, Any], dict[str, Any]]:
    """Sample a list of MiniMax H3 segment guiders and latents in one run, chaining each segment's sampled AV latent tail into the next.

    ``reuse`` (MiniMaxH3ClipReuse) loads segments whose inputs are unchanged. Its key must be
    taken from ``active_cond``, which holds the previous segment's actual tail, so a resampled
    segment always forces the segments after it to resample.
    """
    from .model_helpers import apply_minimax_h3_clip_continuation, h3_pixel_frames_for_latent_steps, h3_steps_for_frames

    noise_val = _unwrap_first_scalar(noise)
    sampler_val = _unwrap_first_scalar(sampler)
    sigmas_val = _unwrap_first_scalar(sigmas)
    guider_list = _unwrap_guider_list(guider)
    raw_default_tail = _unwrap_first_scalar(tail_frames)
    default_tail_f = _parse_optional_int(raw_default_tail, 22)
    raw_default_aud = _unwrap_first_scalar(audio_tail_frames)
    default_aud_tail_f = _parse_optional_int(raw_default_aud, 0)

    if not guider_list:
        raise ValueError("UC_MiniMaxH3ClipContinuationSampler requires a 'guider' input (from CFGGuider or BasicGuider).")

    cond_list = [_extract_positive_cond_from_guider(g) for g in guider_list]
    if any(not c for c in cond_list):
        raise ValueError("UC_MiniMaxH3ClipContinuationSampler guider has no positive conditioning.")
    latent_list = _unwrap_latent_list(latent)
    if not latent_list:
        raise ValueError("UC_MiniMaxH3ClipContinuationSampler requires at least one latent_image input.")

    num_segments = max(len(cond_list), len(guider_list), len(latent_list))
    _validate_segment_list_length(guider_list, num_segments, "guider")
    _validate_segment_list_length(cond_list, num_segments, "conditioning")
    _validate_segment_list_length(latent_list, num_segments, "latent_image")
    sampled_latents: list[dict[str, Any]] = []
    trim_leading_list: list[int] = []
    trim_trailing_list: list[int] = []

    for i in range(num_segments):
        base_guider = guider_list[0] if len(guider_list) == 1 else guider_list[i]
        seg_cond = cond_list[0] if len(cond_list) == 1 else cond_list[i]
        raw_lat = latent_list[0] if len(latent_list) == 1 else latent_list[i]
        sub_v, sub_a = h3_unpack_av(raw_lat, f"segment_{i}_latent")
        seg_latent = h3_pack_av(raw_lat, sub_v.clone(), None if sub_a is None else sub_a.clone())

        cond_meta = seg_cond[0][1] if seg_cond and len(seg_cond[0]) > 1 and isinstance(seg_cond[0][1], dict) else {}
        indexed_tail_f = _parse_optional_int(_unwrap_scalar_or_indexed(tail_frames, i), default_tail_f)
        indexed_aud_tail_f = _parse_optional_int(_unwrap_scalar_or_indexed(audio_tail_frames, i), default_aud_tail_f)

        lat_ov = raw_lat.get("uc_overlap_frames", cond_meta.get("uc_overlap_frames"))
        seg_tail_frames = int(lat_ov) if lat_ov is not None else indexed_tail_f
        lat_pad = raw_lat.get("uc_padded_frames", cond_meta.get("uc_padded_frames", 0))
        seg_padded_frames = int(lat_pad if lat_pad is not None else 0)

        if i == 0:
            existing_trim = int(cond_meta.get("minimax_trim_frames", 0))
            active_cond = seg_cond
            trim_i = existing_trim
        elif seg_tail_frames <= 0:
            active_cond = seg_cond
            trim_i = 0
        else:
            prev_sampled = sampled_latents[i - 1]
            active_cond, trim_i = apply_minimax_h3_clip_continuation(seg_cond, seg_latent, tail_frames=seg_tail_frames, audio_tail_frames=indexed_aud_tail_f, continuation_latent=prev_sampled)

        c_noise = chunk_noise(noise_val, i)
        clip_key = reuse.clip_key(i, active_cond, base_guider, seg_latent, sigmas_val, c_noise) if reuse is not None else None
        sampled = reuse.load(clip_key, seg_latent, h3_pack_av) if reuse is not None else None
        if sampled is not None:
            logging.info("[UC H3 Clip Reuse] clip %d/%d reused", i + 1, num_segments)
        else:
            chunk_g = prepare_chunk_guider(base_guider, active_cond)
            reset_model_caches(chunk_g)
            sampled = run_chunk_sampling(c_noise, chunk_g, sampler_val, sigmas_val, seg_latent)
            if reuse is not None:
                reuse.save(clip_key, *h3_unpack_av(sampled, f"sampled_segment_{i}"))
                logging.info("[UC H3 Clip Reuse] clip %d/%d sampled", i + 1, num_segments)
        sampled_latents.append(sampled)
        trim_leading_list.append(int(trim_i))
        trim_trailing_list.append(seg_padded_frames)

    # Assemble combined full-length AV latent by removing the pinned overlap head from segments 1..N-1
    comb_v_parts: list[torch.Tensor] = []
    comb_a_parts: list[torch.Tensor] = []
    cum_frames = 0
    curr_cum_a = 0
    for i, (seg_out, trim_f) in enumerate(zip(sampled_latents, trim_leading_list)):
        sv, sa = h3_unpack_av(seg_out, f"sampled_segment_{i}")
        seg_total_f = h3_pixel_frames_for_latent_steps(int(sv.shape[2]))
        if i == 0 or trim_f <= 0:
            comb_v_parts.append(sv)
            cum_frames += seg_total_f
            if sa is not None:
                comb_a_parts.append(sa)
                curr_cum_a += int(sa.shape[-1])
        else:
            ov_v = h3_steps_for_frames(trim_f)
            if ov_v is None:
                raise ValueError(f"Segment {i} trim_leading_frames ({trim_f}) is not on the MiniMax H3 latent step grid.")
            comb_v_parts.append(sv[:, :, ov_v:] if ov_v < sv.shape[2] else sv[:, :, :0])
            kept_f = max(0, seg_total_f - int(trim_f))
            cum_frames += kept_f
            if sa is not None:
                target_cum_a = round(float(cum_frames) / float(H3_FPS) * float(H3_AUDIO_FPS))
                want_a = max(0, min(int(sa.shape[-1]), target_cum_a - curr_cum_a))
                ov_a = int(sa.shape[-1]) - want_a
                comb_a_parts.append(sa[..., ov_a:] if ov_a < sa.shape[-1] else sa[..., :0])
                curr_cum_a += want_a

    combined_v = torch.cat(comb_v_parts, dim=2) if len(comb_v_parts) > 1 else comb_v_parts[0].clone()
    combined_a = (torch.cat(comb_a_parts, dim=-1) if len(comb_a_parts) > 1 else comb_a_parts[0].clone()) if comb_a_parts else None
    combined_latent = h3_pack_av(sampled_latents[0], combined_v, combined_a)
    last_latent = sampled_latents[-1]
    return sampled_latents, trim_leading_list, trim_trailing_list, combined_latent, last_latent


def _generate_noise_like(target: Any, generator: Optional[torch.Generator] = None) -> Any:
    """Generate Gaussian noise matching target tensor or nested tensor shape and device."""

    def _draw(t: torch.Tensor) -> torch.Tensor:
        if generator is not None:
            gen_device = getattr(generator, "device", None)
            gen_type = getattr(gen_device, "type", str(gen_device)) if gen_device is not None else "cpu"
            if gen_type == "cpu" and t.device.type != "cpu":
                return torch.randn(t.shape, dtype=t.dtype, device="cpu", generator=generator).to(t.device)
            return torch.randn(t.shape, dtype=t.dtype, device=t.device, generator=generator)
        return torch.randn(t.shape, dtype=t.dtype, device=t.device)

    if isinstance(target, NestedTensor):
        return NestedTensor([_draw(t) for t in target.unbind()])
    return _draw(target)


def _blend_renoise(denoised: Any, noise: Any, sigma: float, s_noise: float = 1.0) -> Any:
    """Blend clean endpoint prediction with fresh noise: (1 - sigma) * x0 + sigma * (e * s_noise)."""
    weight_denoised = 1.0 - float(sigma)
    weight_noise = float(sigma) * float(s_noise)
    if isinstance(denoised, NestedTensor):
        d_parts = denoised.unbind()
        n_parts = noise.unbind() if isinstance(noise, NestedTensor) else [noise]
        blended = [d * weight_denoised + n * weight_noise for d, n in zip(d_parts, n_parts)]
        return NestedTensor(blended)
    return denoised * weight_denoised + noise * weight_noise


@torch.no_grad()
def sample_dmad_renoise(model: Any, x: Any, sigmas: torch.Tensor, extra_args: Optional[dict[str, Any]] = None, callback: Optional[Any] = None, disable: Optional[bool] = None, s_noise: float = 1.0, noise_sampler: Optional[Any] = None) -> Any:
    """Few-step re-noise sampler for DMAD/DMD2 distilled models (e.g. 4-step MiniMax H3).

    At each intermediate step:
      1. Evaluates model to predict clean endpoint x0 (denoised).
      2. If next sigma is 0, outputs x0 directly.
      3. Otherwise, discards prior noise and re-noises x0 with fresh Gaussian noise:
         x_{next} = (1 - sigma_{next}) * x0 + sigma_{next} * (noise * s_noise)
    """
    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

    total_steps = len(sigmas) - 1
    if total_steps <= 0:
        return x

    from comfy.utils import model_trange as trange

    s_in = x.new_ones([x.shape[0]]) if hasattr(x, "new_ones") else torch.ones((1, ), device=getattr(x, "device", "cpu"))

    for i in trange(total_steps, disable=disable):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]

        denoised = model(x, sigma * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})

        if float(sigma_next) == 0.0:
            x = denoised
        else:
            if noise_sampler is not None:
                try:
                    e = noise_sampler(sigma, sigma_next)
                except Exception:
                    e = _generate_noise_like(denoised, generator=generator)
            else:
                e = _generate_noise_like(denoised, generator=generator)

            x = _blend_renoise(denoised, e, float(sigma_next), s_noise=s_noise)

    return x


UNIFIED_NOISE_TYPES = (
    "fractal",
    "gaussian",
    "gaussian_backwards",
    "uniform",
    "pyramid-cascade_B",
    "pyramid-interpolated",
    "pyramid-bilinear",
    "pyramid-bicubic",
    "pyramid-nearest",
    "hires-pyramid-bilinear",
    "hires-pyramid-bicubic",
    "hires-pyramid-nearest",
    "brownian",
    "laplacian",
    "studentt",
    "wavelet",
    "perlin",
)
UNIFIED_AUDIO_NOISE_MODES = ("gaussian", "match_video")


def _normalize_unit_variance(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim <= 1:
        return tensor
    dims = tuple(range(1, tensor.ndim))
    mean = tensor.mean(dim=dims, keepdim=True)
    std = tensor.std(dim=dims, unbiased=False, keepdim=True).clamp_min(1e-6)
    return (tensor - mean) / std


def _fractal_noise_2d(shape: tuple[int, ...], generator: torch.Generator, alpha: float = 1.0, k: float = 1.0) -> torch.Tensor:
    if len(shape) < 4 or shape[-2] < 2 or shape[-1] < 2:
        return torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
    h, w = shape[-2], shape[-1]
    lead = math.prod(shape[:-2])
    white = torch.randn((lead, h, w), dtype=torch.float32, device="cpu", generator=generator)
    spec = torch.fft.rfft2(white)
    fy = torch.fft.fftfreq(h, device="cpu").view(h, 1)
    fx = torch.fft.rfftfreq(w, device="cpu").view(1, -1)
    freq = torch.sqrt(fy.square() + fx.square())
    k_eff = max(1e-4, abs(float(k)))
    scale = (k_eff + freq).pow(-0.5 * float(alpha))
    if float(alpha) > 0.0:
        scale[0, 0] = 0.0
    shaped = torch.fft.irfft2(spec * scale.unsqueeze(0), s=(h, w))
    return _normalize_unit_variance(shaped.reshape(shape))


def _pyramid_noise_2d(shape: tuple[int, ...], generator: torch.Generator, discount: float = 0.8, mode: str = "bilinear") -> torch.Tensor:
    if len(shape) < 4 or shape[-2] < 2 or shape[-1] < 2:
        return torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
    h, w = shape[-2], shape[-1]
    lead = math.prod(shape[:-2])
    interp_mode = mode if mode in ("bilinear", "bicubic", "nearest", "nearest-exact") else "bilinear"
    align = False if interp_mode in ("bilinear", "bicubic") else None
    acc = torch.randn((lead, 1, h, w), dtype=torch.float32, device="cpu", generator=generator)
    weight = float(discount)
    cur_h, cur_w = h, w
    for _ in range(8):
        cur_h = cur_h // 2
        cur_w = cur_w // 2
        if cur_h < 2 or cur_w < 2 or abs(weight) < 1e-4:
            break
        octave = torch.randn((lead, 1, cur_h, cur_w), dtype=torch.float32, device="cpu", generator=generator)
        up = F.interpolate(octave, size=(h, w), mode=interp_mode, **({"align_corners": align} if align is not None else {}))
        acc = acc + weight * up
        weight *= float(discount)
    return _normalize_unit_variance(acc.reshape(shape))


def _cascade_b_pyramid_noise_2d(shape: tuple[int, ...], generator: torch.Generator, levels: int = 10, mode: str = "nearest") -> torch.Tensor:
    if len(shape) < 4 or shape[-2] < 2 or shape[-1] < 2:
        return torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
    h, w = shape[-2], shape[-1]
    lead = math.prod(shape[:-2])
    acc = torch.randn((lead, 1, h, w), dtype=torch.float32, device="cpu", generator=generator)
    for i in range(1, max(2, int(levels))):
        cur_h = h // (2**i)
        cur_w = w // (2**i)
        if cur_h <= 1 or cur_w <= 1:
            break
        if (1 <= cur_h <= 16) or (1 <= cur_w <= 16):
            octave = torch.randn((lead, 1, cur_h, cur_w), dtype=torch.float32, device="cpu", generator=generator)
            acc = acc + F.interpolate(octave, size=(h, w), mode=mode) * (0.75**i)
    return _normalize_unit_variance(acc.reshape(shape))


def _hires_pyramid_noise_2d(shape: tuple[int, ...], generator: torch.Generator, discount: float = 0.7, mode: str = "bilinear") -> torch.Tensor:
    if len(shape) < 4 or shape[-2] < 2 or shape[-1] < 2:
        return torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
    h, w = shape[-2], shape[-1]
    lead = math.prod(shape[:-2])
    interp_mode = mode if mode in ("bilinear", "bicubic", "nearest", "nearest-exact") else "bilinear"
    align = False if interp_mode in ("bilinear", "bicubic") else None
    acc = (torch.rand((lead, 1, h, w), dtype=torch.float32, device="cpu", generator=generator) * 2.0 - 1.0) * math.sqrt(3.0)
    # Cap spatial oversampling at 4x to keep 5D video latents memory-safe.
    max_h, max_w = min(h * 4, 512), min(w * 4, 512)
    cur_h, cur_w = h, w
    for i in range(1, 4):
        r = 1.5 + float(torch.rand(1, device="cpu", generator=generator).item())
        cur_h = min(max_h, max(h, int(round(cur_h * r))))
        cur_w = min(max_w, max(w, int(round(cur_w * r))))
        hi = torch.randn((lead, 1, cur_h, cur_w), dtype=torch.float32, device="cpu", generator=generator)
        down = F.interpolate(hi, size=(h, w), mode=interp_mode, **({"align_corners": align} if align is not None else {}))
        acc = acc + down * (float(discount)**i)
    return _normalize_unit_variance(acc.reshape(shape))


def _wavelet_noise_2d(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    """Multi-level 2D Haar wavelet noise in pure PyTorch (zero pywt dependency)."""
    if len(shape) < 4 or shape[-2] < 2 or shape[-1] < 2:
        return torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
    h, w = shape[-2], shape[-1]
    lead = math.prod(shape[:-2])
    # Pad to even dimensions for clean 2D Haar synthesis
    ph = h + (h % 2)
    pw = w + (w % 2)
    ll = torch.randn((lead, ph // 2, pw // 2), dtype=torch.float32, device="cpu", generator=generator)
    lh = torch.randn((lead, ph // 2, pw // 2), dtype=torch.float32, device="cpu", generator=generator) * 0.7
    hl = torch.randn((lead, ph // 2, pw // 2), dtype=torch.float32, device="cpu", generator=generator) * 0.7
    hh = torch.randn((lead, ph // 2, pw // 2), dtype=torch.float32, device="cpu", generator=generator) * 0.5
    # Inverse 2D Haar transform
    out = torch.empty((lead, ph, pw), dtype=torch.float32, device="cpu")
    out[:, 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    out[:, 0::2, 1::2] = (ll - lh + hl - hh) * 0.5
    out[:, 1::2, 0::2] = (ll + lh - hl - hh) * 0.5
    out[:, 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return _normalize_unit_variance(out[:, :h, :w].reshape(shape))


def _brownian_noise(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    from comfy.k_diffusion.sampling import BrownianTreeNoiseSampler

    dummy = torch.empty(shape, dtype=torch.float32, device="cpu")
    sampler = BrownianTreeNoiseSampler(dummy, 0.001, 1.0, seed=int(seed) & 0xFFFFFFFFFFFFFFFF, cpu=True)
    return _normalize_unit_variance(sampler(1.0, 0.001).to(dtype=torch.float32, device="cpu"))


def _perlin_noise_2d(shape: tuple[int, ...], generator: torch.Generator, scale: float = 4.0, octaves: int = 3) -> torch.Tensor:
    if len(shape) < 4 or shape[-2] < 2 or shape[-1] < 2:
        return torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
    h, w = shape[-2], shape[-1]
    lead = math.prod(shape[:-2])
    total = torch.zeros((lead, h, w), dtype=torch.float32, device="cpu")
    base_scale = max(1.0, float(scale))
    num_octaves = max(1, min(6, int(octaves)))
    amp = 1.0
    for octave_idx in range(num_octaves):
        freq = base_scale * (2.0**octave_idx)
        gh = max(2, int(math.ceil(freq)) + 2)
        gw = max(2, int(math.ceil(freq * (w / max(1.0, float(h))))) + 2)
        angles = torch.rand((lead, gh, gw), dtype=torch.float32, device="cpu", generator=generator) * (2.0 * math.pi)
        gx = torch.cos(angles)
        gy = torch.sin(angles)

        ys = torch.linspace(0.0, float(gh - 2), h, device="cpu")
        xs = torch.linspace(0.0, float(gw - 2), w, device="cpu")
        y0 = ys.floor().long().clamp(0, gh - 2)
        x0 = xs.floor().long().clamp(0, gw - 2)
        fy = (ys - y0.float()).view(1, h, 1)
        fx = (xs - x0.float()).view(1, 1, w)

        u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
        v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

        gx00 = gx[:, y0][:, :, x0]
        gy00 = gy[:, y0][:, :, x0]
        gx10 = gx[:, y0][:, :, x0 + 1]
        gy10 = gy[:, y0][:, :, x0 + 1]
        gx01 = gx[:, y0 + 1][:, :, x0]
        gy01 = gy[:, y0 + 1][:, :, x0]
        gx11 = gx[:, y0 + 1][:, :, x0 + 1]
        gy11 = gy[:, y0 + 1][:, :, x0 + 1]

        d00 = gx00 * fx + gy00 * fy
        d10 = gx10 * (fx - 1.0) + gy10 * fy
        d01 = gx01 * fx + gy01 * (fy - 1.0)
        d11 = gx11 * (fx - 1.0) + gy11 * (fy - 1.0)

        nx0 = d00 + u * (d10 - d00)
        nx1 = d01 + u * (d11 - d01)
        total = total + amp * (nx0 + v * (nx1 - nx0))
        amp *= 0.5
    return _normalize_unit_variance(total.reshape(shape))


def _apply_temporal_coherence(noise: torch.Tensor, coherence: float) -> torch.Tensor:
    c = max(0.0, min(0.95, float(coherence)))
    if c <= 0.0 or noise.ndim != 5 or noise.shape[2] <= 1:
        return noise
    blend = math.sqrt(max(0.0, 1.0 - c * c))
    out = noise.clone()
    for t in range(1, out.shape[2]):
        out[:, :, t] = c * out[:, :, t - 1] + blend * out[:, :, t]
    return out


def _draw_unified_noise_tensor(shape: tuple[int, ...], generator: torch.Generator, noise_type: str, params: dict[str, Any], temporal_coherence: float = 0.0, seed: int = 0) -> torch.Tensor:
    kind = str(noise_type or "gaussian").strip()
    if kind == "gaussian":
        out = torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
    elif kind == "gaussian_backwards":
        back_gen = torch.Generator(device="cpu").manual_seed((int(seed) - 1) & 0xFFFFFFFFFFFFFFFF)
        out = _normalize_unit_variance(torch.randn(shape, dtype=torch.float32, device="cpu", generator=back_gen))
    elif kind == "fractal":
        out = _fractal_noise_2d(shape, generator, alpha=float(params.get("alpha", 1.0)), k=float(params.get("k", 1.0)))
    elif kind == "uniform":
        out = (torch.rand(shape, dtype=torch.float32, device="cpu", generator=generator) * 2.0 - 1.0) * math.sqrt(3.0)
    elif kind == "pyramid-cascade_B":
        out = _cascade_b_pyramid_noise_2d(shape, generator)
    elif kind == "pyramid-interpolated":
        out = _hires_pyramid_noise_2d(shape, generator, discount=float(params.get("discount", 0.7)), mode="nearest-exact")
    elif kind == "pyramid-bilinear":
        out = _pyramid_noise_2d(shape, generator, discount=float(params.get("discount", 0.8)), mode="bilinear")
    elif kind == "pyramid-bicubic":
        out = _pyramid_noise_2d(shape, generator, discount=float(params.get("discount", 0.8)), mode="bicubic")
    elif kind == "pyramid-nearest":
        out = _pyramid_noise_2d(shape, generator, discount=float(params.get("discount", 0.8)), mode="nearest")
    elif kind == "hires-pyramid-bilinear":
        out = _hires_pyramid_noise_2d(shape, generator, discount=float(params.get("discount", 0.7)), mode="bilinear")
    elif kind == "hires-pyramid-bicubic":
        out = _hires_pyramid_noise_2d(shape, generator, discount=float(params.get("discount", 0.7)), mode="bicubic")
    elif kind == "hires-pyramid-nearest":
        out = _hires_pyramid_noise_2d(shape, generator, discount=float(params.get("discount", 0.7)), mode="nearest")
    elif kind == "brownian":
        out = _brownian_noise(shape, seed=seed)
    elif kind == "laplacian":
        u = torch.rand(shape, dtype=torch.float32, device="cpu", generator=generator).clamp(1e-6, 1.0 - 1e-6) - 0.5
        out = -torch.sign(u) * torch.log1p(-2.0 * u.abs()) / math.sqrt(2.0)
    elif kind == "studentt":
        df_int = max(3, int(round(float(params.get("df", 3.0)))))
        z = torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
        chi2 = torch.zeros(shape, dtype=torch.float32, device="cpu")
        for _ in range(df_int):
            chi2 = chi2 + torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator).square()
        out = (z / torch.sqrt((chi2 / float(df_int)).clamp_min(1e-6))) * math.sqrt((df_int - 2.0) / float(df_int))
    elif kind == "wavelet":
        out = _wavelet_noise_2d(shape, generator)
    elif kind == "perlin":
        out = _perlin_noise_2d(shape, generator, scale=float(params.get("scale", 4.0)), octaves=int(params.get("octaves", 3)))
    else:
        raise ValueError(f"Unsupported unified noise_type '{noise_type}'.")
    return _apply_temporal_coherence(out, temporal_coherence)


class UnifiedAdvancedNoise:
    """ComfyUI NOISE generator supporting both standard tensors and joint NestedTensor latents (e.g. MiniMax H3, LTX-2)."""

    def __init__(self, seed: int, noise_type: str = "gaussian", params: Optional[dict[str, Any]] = None, audio_noise_mode: str = "gaussian", temporal_coherence: float = 0.0):
        self.seed = int(seed)
        self.noise_type = str(noise_type or "gaussian")
        self.params = dict(params or {})
        self.audio_noise_mode = audio_noise_mode if audio_noise_mode in UNIFIED_AUDIO_NOISE_MODES else "gaussian"
        self.temporal_coherence = max(0.0, min(0.95, float(temporal_coherence)))

    def _generate_for_tensor(self, tensor: torch.Tensor, seed: int, batch_inds: Any, branch_noise_type: str, branch_coherence: float) -> torch.Tensor:
        generator = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        if batch_inds is None:
            return _draw_unified_noise_tensor(tuple(tensor.shape), generator, branch_noise_type, self.params, temporal_coherence=branch_coherence, seed=seed)
        unique_inds = sorted({int(i) for i in batch_inds})
        max_ind = unique_inds[-1]
        per_ind: dict[int, torch.Tensor] = {}
        single_shape = (1, *tuple(tensor.shape)[1:])
        for idx in range(max_ind + 1):
            sample = _draw_unified_noise_tensor(single_shape, generator, branch_noise_type, self.params, temporal_coherence=branch_coherence, seed=(int(seed) + idx))
            if idx in unique_inds:
                per_ind[idx] = sample
        return torch.cat([per_ind[int(i)] for i in batch_inds], dim=0)

    def generate_noise(self, input_latent: dict[str, Any]) -> Any:
        latent_image = input_latent["samples"]
        batch_inds = input_latent.get("batch_index")
        if getattr(latent_image, "is_nested", False) or isinstance(latent_image, NestedTensor):
            tensors = latent_image.unbind()
            noises = []
            for idx, tensor in enumerate(tensors):
                branch_seed = self.seed if idx == 0 else ((self.seed + idx * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
                use_audio_gaussian = idx > 0 and self.audio_noise_mode == "gaussian"
                branch_type = "gaussian" if use_audio_gaussian else self.noise_type
                branch_coherence = 0.0 if use_audio_gaussian else self.temporal_coherence
                noises.append(self._generate_for_tensor(tensor, branch_seed, batch_inds, branch_type, branch_coherence))
            return NestedTensor(noises)
        return self._generate_for_tensor(latent_image, self.seed, batch_inds, self.noise_type, self.temporal_coherence)


def build_unified_advanced_noise(noise_seed: int, noise_type: Any, audio_noise_mode: str = "gaussian", temporal_coherence: float = 0.0) -> UnifiedAdvancedNoise:
    if isinstance(noise_type, dict):
        kind = str(noise_type.get("noise_type") or "gaussian")
        params = {k: v for k, v in noise_type.items() if k != "noise_type"}
    else:
        kind = str(noise_type or "gaussian")
        params = {}
    return UnifiedAdvancedNoise(seed=int(noise_seed), noise_type=kind, params=params, audio_noise_mode=audio_noise_mode, temporal_coherence=temporal_coherence)

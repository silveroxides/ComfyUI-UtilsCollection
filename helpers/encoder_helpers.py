import ast
import hashlib
import logging
import math
import numbers
import operator
import os
import re
import threading
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from enum import Enum
from fractions import Fraction
from pathlib import Path

import comfy
import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import folder_paths
import node_helpers
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.modules.attention import optimized_attention
from comfy.sd1_clip import escape_important, token_weights, unescape_important
from comfy.text_encoders.minimax import token_tags_from_embeds_info
from einops import rearrange
from PIL import Image, ImageOps, ImageSequence

from .helper_functions import atomic_uel_writer, resize_nchw, resolve_contained_path
from .image_helpers import VIDEO_FRAME_TIMESTAMP_FORMATS, format_video_timestamp, parse_video_timestamps
from .minimax_h3_cache_helpers import H3EncoderCache, temporal_cache_settings
from .minimax_h3_guide_helpers import LAYOUT_KEY, build_layout, splice_conditioning
from .minimax_h3_temporal_helpers import encode_temporal_conditioning, fuse_temporal_block, minimax_h3_continuation_frame_pairs, minimax_h3_temporal_frame_pairs

_VISUAL_ENCODER_PATH_LOCK = threading.RLock()
MINIMAX_H3_MEDIA_STRUCTURE = "<<picture>>: <<visual>>"
MINIMAX_H3_VIDEO_LATENT_MODES = ("full video", "pooled", "refined", "off", "even keyframes")
_MINIMAX_H3_MEDIA_KEYWORDS = {"time", "picture", "visual", "shot"}
_MINIMAX_H3_REQUIRED_MEDIA_KEYWORDS = {"picture", "visual"}


def prepare_vae_reference_image(samples, target_size, dimension_multiple, upscale_method="bicubic"):
    """Resize BCHW image samples for VAE encoding with configurable alignment."""
    multiple = int(dimension_multiple)
    if multiple < 4:
        raise ValueError("VAE dimension multiple must be at least 4.")
    height, width = samples.shape[-2:]
    if target_size is None:
        target_width = width
        target_height = height
    else:
        total_pixels = int(target_size)**2
        scale = math.sqrt(total_pixels / (width * height))
        target_width = width * scale
        target_height = height * scale
    aligned_width = max(multiple, round(target_width / multiple) * multiple)
    aligned_height = max(multiple, round(target_height / multiple) * multiple)
    return resize_nchw(samples, aligned_width, aligned_height, upscale_method)


def _resolve_clip_transformer(clip):
    stage = getattr(clip, "cond_stage_model", None)
    if stage is None:
        return None
    if hasattr(stage, "clip") and isinstance(stage.clip, str) and hasattr(stage, stage.clip):
        clip_model = getattr(stage, stage.clip)
    elif hasattr(stage, "clip_model"):
        clip_model = stage.clip_model
    elif hasattr(stage, "clip_d"):
        clip_model = stage.clip_d
    else:
        clip_model = stage
    return getattr(clip_model, "transformer", None)


@contextmanager
def qwen3vl_visual_encoder_path(clip, path: str):
    """Select current grid/DeepStack or pre-d0008a89 flat Qwen3-VL encoding."""
    if path == "grid-deepstack":
        with _VISUAL_ENCODER_PATH_LOCK:
            yield
        return
    if path != "legacy-flat":
        raise ValueError(f"Unsupported visual encoder path: {path}")

    transformer = _resolve_clip_transformer(clip)
    if transformer is None or not hasattr(transformer, "build_image_inputs"):
        raise ValueError("legacy-flat requires a Qwen3-VL text encoder with build_image_inputs support.")

    # Core d0008a89 made Qwen3-VL build grid MRoPE, a visual-position mask,
    # and DeepStack inputs here. Returning empty inputs reproduces the inherited
    # pre-update BaseLlama forward while leaving image preprocessing unchanged.
    with _VISUAL_ENCODER_PATH_LOCK:
        original = transformer.build_image_inputs
        transformer.build_image_inputs = lambda embeds, embeds_info: (None, None, None)
        try:
            logging.warning("Visual fusion is using the pre-d0008a89 legacy flat Qwen3-VL encoder path.")
            yield
        finally:
            transformer.build_image_inputs = original


def _encode_scheduled_with_visual_path(clip, tokens, visual_encoder_path: str, cache=None):
    with qwen3vl_visual_encoder_path(clip, visual_encoder_path):
        if cache is not None:
            return cache.encode_scheduled(clip, tokens, visual_encoder_path, lambda: clip.encode_from_tokens_scheduled(tokens))
        return clip.encode_from_tokens_scheduled(tokens)


def encode_embedding_scaled_bias(clip, text, llama_template=None, **kwargs):
    if clip is None:
        raise RuntimeError("ERROR: clip input is invalid: None\n\nIf the clip is from a checkpoint loader node your checkpoint does not contain a valid clip or text encoder model.")

    if "<" not in text and ">" not in text and "=" not in text:
        tokens = clip.tokenize(text, llama_template=llama_template, **kwargs)
        return clip.encode_from_tokens_scheduled(tokens)

    # Permissive regex for whitespace inside tags
    bias_pattern = re.compile(r"<\s*([^>=]+?)\s*=\s*([0-9.-]+)\s*>")
    split_pattern = re.compile(r"(<\s*[^>=]+?\s*=\s*[0-9.-]+\s*>)")
    segments = split_pattern.split(text)

    clean_text = ""
    biases_to_apply = []

    # Use prefix-only template for measurements to avoid suffix-induced shifts
    prefix_template = "{}"
    if llama_template:
        prefix_template = llama_template.split("{}")[0] + "{}"

    for segment in segments:
        if not segment:
            continue

        match = bias_pattern.fullmatch(segment)
        if match:
            # Count before adding biased segment
            start_count = get_token_count_scaled(clip, clean_text, llama_template=prefix_template)

            bias_text, strength_str = match.groups()
            clean_text += bias_text

            # Count after adding biased segment
            end_count = get_token_count_scaled(clip, clean_text, llama_template=prefix_template)

            if end_count > start_count:
                # BOS is at index 0, so tokens are at indices 1 to count
                start_index = 1 + start_count
                end_index = 1 + end_count
                biases_to_apply.append({"start": start_index, "end": end_index, "strength": float(strength_str)})
        else:
            clean_text += segment

    tokens = clip.tokenize(clean_text, llama_template=llama_template, **kwargs)
    conditioning = clip.encode_from_tokens_scheduled(tokens)

    if not biases_to_apply:
        return conditioning

    # Apply contextual vector scaling directly to each schedule. Pooled output is
    # deliberately unchanged: local token weights do not define a pooled weight.
    new_conditioning = []

    for i in range(len(conditioning)):
        cond, cond_dict = conditioning[i]

        # Directly scale the embeddings for the biased tokens
        new_cond = cond.clone()

        for bias in biases_to_apply:
            strength = bias["strength"]
            start = min(bias["start"], new_cond.shape[1])
            end = min(bias["end"], new_cond.shape[1])

            if start >= end:
                continue

            new_cond[:, start:end, :] *= strength

        new_conditioning.append([new_cond, cond_dict.copy()])

    return new_conditioning


class ImageInputMapping(Enum):
    ZERO_INDEXED_OFFSET = 1
    ONE_INDEXED_OFFSET = 0

    @classmethod
    def get_display_num(cls, num, is_zero_indexed):
        offset = cls.ZERO_INDEXED_OFFSET.value if is_zero_indexed else cls.ONE_INDEXED_OFFSET.value
        return num + offset

    @classmethod
    def get_display_name(cls, num, is_zero_indexed):
        return f"image_input_{cls.get_display_num(num, is_zero_indexed)}"

    @classmethod
    def get_dict_key(cls, num, is_zero_indexed):
        offset = cls.ZERO_INDEXED_OFFSET.value if is_zero_indexed else cls.ONE_INDEXED_OFFSET.value
        return num - offset


_IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\bimage_input_(fusion|\d+)\b", re.IGNORECASE)
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
QWEN_VL_SPATIAL_MERGE_FACTOR = 4


def visual_text_encoder_key(clip) -> str | None:
    """Return the connected encoder's sole token key when it can be identified."""
    stage = getattr(clip, "cond_stage_model", None)
    for owner in (getattr(clip, "tokenizer", None), stage):
        key_name = getattr(owner, "clip_name", None)
        if isinstance(key_name, str):
            return key_name
    # Real ComfyUI CLIP objects declare clip_name. The fallback keeps lightweight
    # test doubles and compatible wrappers detectable without probing a known
    # model inside an unrelated visual-path context.
    if stage is not None:
        return None
    tokenize = getattr(clip, "tokenize", None)
    if tokenize is None:
        return None
    tokens = tokenize("")
    if not isinstance(tokens, dict) or len(tokens) != 1:
        return None
    return next(iter(tokens))


def is_klein_vl_text_encoder(clip) -> bool:
    tokenizer_type = type(getattr(clip, "tokenizer", None))
    return tokenizer_type.__module__ == "comfy.text_encoders.flux" and tokenizer_type.__name__ in {"KleinVLTokenizer", "KleinVLTokenizer8B"}


def is_flux3_text_encoder(clip) -> bool:
    tokenizer = getattr(clip, "tokenizer", None)
    stage = getattr(clip, "cond_stage_model", None)
    return any(cls.__module__ == "comfy.text_encoders.flux" and cls.__name__ in {"Flux3Tokenizer", "Flux3TEModel", "Flux3Qwen3VLModel"} for owner in (tokenizer, stage, getattr(stage, "clip_model", None)) if owner is not None for cls in type(owner).__mro__)


def format_flux3_prompt(prompt, system_prompt=""):
    if system_prompt:
        return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def is_moss_image_text_encoder(clip) -> bool:
    tokenizer = getattr(clip, "tokenizer", None)
    stage = getattr(clip, "cond_stage_model", None)
    return any(cls.__module__ == "comfy.text_encoders.moss_image" and cls.__name__ in {"MOSSImageTokenizer", "MOSSImageTEModel"} for owner in (tokenizer, stage, getattr(stage, "clip_model", None)) if owner is not None for cls in type(owner).__mro__)


def format_moss_image_prompt(prompt, system_prompt=""):
    user_prompt = prompt.strip()
    if system_prompt:
        return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"


MOSS_IMAGE_EDIT_FORMATS: dict[str, tuple[str | None, bool]] = {
    "auto": (None, True),
    "ai-toolkit": ("index_timestep_zero_isolated", True),
    "ai-toolkit (kv_cache off)": ("index_timestep_zero", True),
    "Moss-Image-Edit": ("index_timestep_zero_text_start", False),
}


def resolve_moss_edit_format(edit_format: str | None) -> tuple[str | None, bool]:
    """Return (reference_latents_method, use_vision_tokens) matching ComfyUI Core TextEncodeMOSSImageEdit."""
    key = str(edit_format or "auto").strip()
    return MOSS_IMAGE_EDIT_FORMATS.get(key, (None, True))


def is_qwen_image21_text_encoder(clip) -> bool:
    return any(cls.__module__ == "comfy.text_encoders.qwen_image21" and cls.__name__ == "QwenImage21Tokenizer" for cls in type(getattr(clip, "tokenizer", None)).__mro__)


def prepare_qwen_image21_image(image: torch.Tensor, resolution: int | None = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize image to multiples of 32 for Qwen Image 2.1, returning (rgb_image, vae_image).
    Every 32x32 vision slot covers exactly 2x2 VAE latents (patch size 16x16)."""
    samples = image[:1].movedim(-1, 1)
    target_res = resolution if resolution is not None else 1024
    if target_res <= 0:
        width = round(samples.shape[3] / 32) * 32
        height = round(samples.shape[2] / 32) * 32
    else:
        ratio = samples.shape[3] / samples.shape[2]
        width = round(math.sqrt(target_res * target_res * ratio) / 32) * 32
        height = round(math.sqrt(target_res * target_res / ratio) / 32) * 32
    width, height = max(32, width), max(32, height)
    if (width, height) == (samples.shape[3], samples.shape[2]):
        s = image[:1]
    else:
        s = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
    rgb = s[:, :, :, :3]
    if s.shape[-1] > 3:
        rgb = rgb * s[:, :, :, 3:] + (1.0 - s[:, :, :, 3:])
    return rgb, s


def format_qwen_image21_prompt(prompt, system_prompt):
    system = system_prompt or "Comprehend and analyze the provided prompt."
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def visual_embedding_key(clip, tokens: dict) -> str:
    """Return the source model key required to load saved visual embeddings."""
    source_key = getattr(getattr(clip, "cond_stage_model", None), "clip_name", None)
    if isinstance(source_key, str):
        return source_key
    return next(iter(tokens))


def is_minimax_h3_text_encoder(clip) -> bool:
    return visual_text_encoder_key(clip) == "qwen3vl_32b"


def _token_entries(tokens, key_name: str) -> list:
    try:
        batches = tokens[key_name]
        if len(batches) != 1:
            raise ValueError
        return list(batches[0])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Expected one {key_name} token sequence from the connected encoder.") from exc


def _minimax_h3_text_entries(clip, text: str) -> list:
    if not text:
        return []
    return _token_entries(clip.tokenize(text), "qwen3vl_32b")


def _minimax_h3_visual_token_entries(clip, image) -> list:
    full = _token_entries(clip.tokenize("", images=[image]), "qwen3vl_32b")
    picture_one = _minimax_h3_text_entries(clip, "<Picture 1>: ")
    if len(full) <= len(picture_one):
        raise ValueError("MiniMax H3 tokenizer returned an incomplete picture block.")
    if [item[0] for item in full[:len(picture_one)]] != [item[0] for item in picture_one]:
        raise ValueError("MiniMax H3 tokenizer returned an unexpected picture prefix.")
    visual = full[len(picture_one):]
    if sum(is_image_token(item) for item in visual) != 1:
        raise ValueError("MiniMax H3 picture block must contain exactly one image entry.")
    return visual


def _minimax_h3_visual_token_blocks(clip, images) -> list[list]:
    if not images:
        return []
    entries = _token_entries(clip.tokenize("", images=list(images)), "qwen3vl_32b")
    blocks = []
    for index, entry in enumerate(entries):
        if not is_image_token(entry):
            continue
        if index < 1 or index + 1 >= len(entries):
            raise ValueError("MiniMax H3 tokenizer returned an incomplete visual block.")
        blocks.append(entries[index - 1:index + 2])
    if len(blocks) != len(images):
        raise ValueError(f"MiniMax H3 tokenizer returned {len(blocks)} visual blocks for {len(images)} Pictures.")
    return blocks


def _minimax_h3_visual_entries(clip, image, picture_number: int) -> list:
    """Build one numbered H3 picture block through Core's active tokenizer."""
    return _minimax_h3_text_entries(clip, f"<Picture {picture_number}>: ") + _minimax_h3_visual_token_entries(clip, image)


def _validate_minimax_h3_media_structure(structure):
    if not isinstance(structure, str) or not structure.strip():
        raise ValueError("MiniMax H3 media structure must not be empty.")
    keywords = re.findall(r"<<([^<>]+)>>", structure)
    unknown = sorted(set(keywords) - _MINIMAX_H3_MEDIA_KEYWORDS)
    if unknown:
        raise ValueError(f"Unknown MiniMax H3 media structure keyword: <<{unknown[0]}>>.")
    missing = sorted(_MINIMAX_H3_REQUIRED_MEDIA_KEYWORDS - set(keywords))
    if missing:
        raise ValueError(f"MiniMax H3 media structure is missing <<{missing[0]}>>.")
    if keywords.count("visual") != 1:
        raise ValueError("MiniMax H3 media structure requires exactly one <<visual>>.")
    return structure


def _minimax_h3_timestamped_video_entries(clip, frames, timestamps, timestamp_format):
    timestamps = list(timestamps)
    if frames.shape[0] != len(timestamps):
        raise ValueError("MiniMax H3 video frame and timestamp counts must match.")
    if frames.shape[0] % 2 == 1:
        frames = torch.cat([frames, frames[-1:]], dim=0)
        timestamps.append(timestamps[-1])
    source_entries = _token_entries(clip.tokenize("", minimax_ref_items=[{"type": "video", "data": frames, "timestamps": timestamps}]), "qwen3vl_32b")
    visual_blocks = []
    for index, item in enumerate(source_entries):
        value = item[0]
        if not (isinstance(value, dict) and value.get("type") == "image" and value.get("minimax_video_block", False)):
            continue
        if index == 0 or index + 1 >= len(source_entries) or source_entries[index - 1][0] != 151652 or source_entries[index + 1][0] != 151653:
            raise ValueError("MiniMax H3 tokenizer returned an invalid temporal video block.")
        visual_blocks.append(source_entries[index - 1:index + 2])
    if len(visual_blocks) != frames.shape[0] // 2:
        raise ValueError("MiniMax H3 tokenizer returned an unexpected temporal video block count.")
    entries = _minimax_h3_text_entries(clip, "<Video 1>: ")
    for index, visual in enumerate(visual_blocks):
        timestamp = (timestamps[index * 2] + timestamps[index * 2 + 1]) / 2
        formatted = format_video_timestamp(timestamp, timestamp_format)
        entries.extend(_minimax_h3_text_entries(clip, f"<{formatted}>"))
        entries.extend(visual)
    return entries


def minimax_h3_continuation_anchor_prefix(frame_index: int, picture_index: int) -> str:
    centiseconds = round(Fraction(frame_index, 24) * 100)
    anchor_timestamp = f"{centiseconds // 100:02d}.{centiseconds % 100:02d}s"
    return f"For the target video, at {anchor_timestamp} into the target video, <Picture {picture_index}> is fully referenced. "


def tokenize_minimax_h3_media_prompt(clip, text, pictures, picture_timestamps, timestamp_format, picture_structure, video_frames=None, video_timestamps=(), audio=False, default_single_visual=False, default_video_frames=None, default_video_timestamps=(), continuation_picture=None, continuation_frame_index=None):
    configured_video_frames = () if video_frames is None else video_frames
    effective_picture_timestamps = () if default_single_visual else picture_timestamps
    if len(effective_picture_timestamps) > len(pictures):
        raise ValueError(f"MiniMax H3 media config received {len(effective_picture_timestamps)} timestamps for {len(pictures)} available Pictures.")
    if len(configured_video_frames) != len(video_timestamps):
        raise ValueError("MiniMax H3 configured video frame and timestamp counts must match.")
    entries = []
    visual_blocks = _minimax_h3_visual_token_blocks(clip, pictures)
    for index, visual in enumerate(visual_blocks, start=1):
        if index > len(effective_picture_timestamps):
            entries.extend(_minimax_h3_text_entries(clip, f"<Picture {index}>: "))
            entries.extend(visual)
            continue
        timestamp = effective_picture_timestamps[index - 1]
        expanded = picture_structure.replace("<<time>>", format_video_timestamp(timestamp, timestamp_format))
        expanded = expanded.replace("<<picture>>", f"<Picture {index}>")
        expanded = expanded.replace("<<shot>>", f"[Shot {index}]")
        before, after = expanded.split("<<visual>>")
        entries.extend(_minimax_h3_text_entries(clip, before))
        entries.extend(visual)
        entries.extend(_minimax_h3_text_entries(clip, after))
    if continuation_picture is not None:
        if continuation_frame_index is None:
            raise ValueError("MiniMax H3 continuation Picture requires a target frame index.")
        continuation_blocks = _minimax_h3_visual_token_blocks(clip, [continuation_picture])
        continuation_picture_index = len(visual_blocks) + 1
        entries.extend(_minimax_h3_text_entries(clip, f"<Picture {continuation_picture_index}>: "))
        entries.extend(continuation_blocks[0])
        text = minimax_h3_continuation_anchor_prefix(continuation_frame_index, continuation_picture_index) + text
    if configured_video_frames:
        frames = torch.cat(tuple(configured_video_frames), dim=0)
        entries.extend(_minimax_h3_timestamped_video_entries(clip, frames, video_timestamps, timestamp_format))
    if default_video_frames is not None:
        entries.extend(_minimax_h3_timestamped_video_entries(clip, default_video_frames, default_video_timestamps, timestamp_format))
    audio_count = (1 if audio else 0) if isinstance(audio, bool) else int(audio or 0)
    for audio_index in range(1, audio_count + 1):
        entries.extend(_minimax_h3_text_entries(clip, f"<Audio {audio_index}>: "))
    entries.extend(_minimax_h3_text_entries(clip, text))
    if not entries:
        entries = _token_entries(clip.tokenize(""), "qwen3vl_32b")
    return {"qwen3vl_32b": [entries]}


MINIMAX_H3_TEMPORAL_FUSION_MODES = ("off", "conds_fusion", "token_fusion")


def build_minimax_h3_media_config(
    timestamps,
    timestamp_format="0.0s",
    structure=MINIMAX_H3_MEDIA_STRUCTURE,
    video_fps=2,
    video_latent_mode="even keyframes",
    video_latent_keyframes=4,
    temporal_density=1,
    temporal_fusion_method="consensus",
    video_reference_resolution=256,
    video_latent_fps=2.0,
    refine_steps=100,
    ref_video_size="core",
    ref_token_pruning="off",
    prune_drop_rate=70,
    prune_motion_threshold=5.0,
    prune_detail_threshold=1.0,
    prune_vlm_tokens=True,
    temporal_fusion_mode="off",
    text_blend_config=None,
    visual_fusion_config=None,
):
    if isinstance(timestamp_format, list):
        timestamp_format = timestamp_format[0] if timestamp_format else "0.0s"
    if timestamp_format is None:
        timestamp_format = "0.0s"
    if isinstance(structure, list):
        structure = structure[0] if structure else MINIMAX_H3_MEDIA_STRUCTURE
    if structure is None:
        structure = MINIMAX_H3_MEDIA_STRUCTURE
    default_single_visual = timestamps is None or timestamps == []
    timestamps = [Fraction(0)] if default_single_visual else parse_video_timestamps(timestamps)
    if isinstance(video_fps, list):
        video_fps = video_fps[0] if video_fps else 2
    if video_fps is None:
        video_fps = 2
    if isinstance(video_fps, bool) or not isinstance(video_fps, numbers.Integral):
        raise ValueError("MiniMax H3 video_fps must be an integer from 1 to 24.")
    video_fps = int(video_fps)
    if not 1 <= video_fps <= 24:
        raise ValueError("MiniMax H3 video_fps must be an integer from 1 to 24.")
    if isinstance(video_latent_mode, list):
        video_latent_mode = video_latent_mode[0] if video_latent_mode else "even keyframes"
    if video_latent_mode is None:
        video_latent_mode = "even keyframes"
    if video_latent_mode not in MINIMAX_H3_VIDEO_LATENT_MODES:
        raise ValueError("Unsupported MiniMax H3 video latent mode.")
    if isinstance(video_latent_keyframes, list):
        video_latent_keyframes = video_latent_keyframes[0] if video_latent_keyframes else 4
    if video_latent_keyframes is None:
        video_latent_keyframes = 4
    if isinstance(video_latent_keyframes, bool) or not isinstance(video_latent_keyframes, numbers.Integral):
        raise ValueError("MiniMax H3 video latent keyframes must be an integer from 2 to 213.")
    video_latent_keyframes = int(video_latent_keyframes)
    if not 2 <= video_latent_keyframes <= 213:
        raise ValueError("MiniMax H3 video latent keyframes must be an integer from 2 to 213.")
    if isinstance(video_reference_resolution, list):
        video_reference_resolution = video_reference_resolution[0] if video_reference_resolution else 256
    if video_reference_resolution is None:
        video_reference_resolution = 256
    if isinstance(video_reference_resolution, bool) or not isinstance(video_reference_resolution, numbers.Integral) or video_reference_resolution < 32 or video_reference_resolution % 32:
        raise ValueError("MiniMax H3 video reference resolution must be at least 32, in multiples of 32.")
    video_reference_resolution = int(video_reference_resolution)
    if isinstance(video_latent_fps, list):
        video_latent_fps = video_latent_fps[0] if video_latent_fps else 2.0
    if video_latent_fps is None:
        video_latent_fps = 2.0
    if isinstance(video_latent_fps, bool) or not isinstance(video_latent_fps, (int, float)) or not (0.0 < float(video_latent_fps) <= 24.0):
        raise ValueError("MiniMax H3 video latent fps must be a positive number up to 24.0.")
    video_latent_fps = float(video_latent_fps)
    if isinstance(refine_steps, list):
        refine_steps = refine_steps[0] if refine_steps else 100
    if refine_steps is None:
        refine_steps = 100
    if isinstance(refine_steps, bool) or not isinstance(refine_steps, numbers.Integral) or refine_steps < 1:
        raise ValueError("MiniMax H3 refine steps must be an integer of at least 1.")
    refine_steps = int(refine_steps)
    if timestamp_format not in VIDEO_FRAME_TIMESTAMP_FORMATS:
        raise ValueError(f"Unsupported video timestamp format: {timestamp_format}")
    structure = _validate_minimax_h3_media_structure(structure)
    if isinstance(temporal_density, list):
        temporal_density = temporal_density[0] if temporal_density else 1
    if temporal_density is None:
        temporal_density = 1
    if isinstance(temporal_fusion_method, list):
        temporal_fusion_method = temporal_fusion_method[0] if temporal_fusion_method else "consensus"
    if temporal_fusion_method is None:
        temporal_fusion_method = "consensus"
    if isinstance(temporal_density, bool) or not isinstance(temporal_density, numbers.Integral) or not 1 <= temporal_density <= 24:
        raise ValueError("MiniMax H3 temporal density must be an integer from 1 to 24.")
    if temporal_fusion_method not in ("consensus", "spatial"):
        raise ValueError("Unsupported MiniMax H3 temporal fusion method.")
    if isinstance(ref_video_size, list):
        ref_video_size = ref_video_size[0] if ref_video_size else "core"
    ref_video_size = str(ref_video_size or "core").strip().lower()
    if ref_video_size not in ("core", "match"):
        raise ValueError(f"Unsupported MiniMax H3 reference video size: {ref_video_size}")
    if isinstance(ref_token_pruning, list):
        ref_token_pruning = ref_token_pruning[0] if ref_token_pruning else "off"
    ref_token_pruning = str(ref_token_pruning or "off").strip().lower()
    if ref_token_pruning not in ("off", "adaptive", "fixed_rate", "threshold"):
        raise ValueError(f"Unsupported MiniMax H3 reference token pruning mode: {ref_token_pruning}")
    if isinstance(prune_drop_rate, list):
        prune_drop_rate = prune_drop_rate[0] if prune_drop_rate else 70
    if prune_drop_rate is None:
        prune_drop_rate = 70
    if isinstance(prune_drop_rate, bool) or not isinstance(prune_drop_rate, numbers.Integral) or not 5 <= int(prune_drop_rate) <= 95:
        raise ValueError("MiniMax H3 prune_drop_rate must be an integer percentage from 5 to 95.")
    prune_drop_rate = int(prune_drop_rate)
    if isinstance(prune_motion_threshold, list):
        prune_motion_threshold = prune_motion_threshold[0] if prune_motion_threshold else 5.0
    if prune_motion_threshold is None:
        prune_motion_threshold = 5.0
    prune_motion_threshold = float(prune_motion_threshold)
    if not math.isfinite(prune_motion_threshold) or prune_motion_threshold < 0.0:
        raise ValueError("MiniMax H3 prune_motion_threshold must be a finite number >= 0.")
    if isinstance(prune_detail_threshold, list):
        prune_detail_threshold = prune_detail_threshold[0] if prune_detail_threshold else 1.0
    if prune_detail_threshold is None:
        prune_detail_threshold = 1.0
    prune_detail_threshold = float(prune_detail_threshold)
    if not math.isfinite(prune_detail_threshold) or prune_detail_threshold < 0.0:
        raise ValueError("MiniMax H3 prune_detail_threshold must be a finite number >= 0.")
    if isinstance(prune_vlm_tokens, list):
        prune_vlm_tokens = prune_vlm_tokens[0] if prune_vlm_tokens else True
    if prune_vlm_tokens is None:
        prune_vlm_tokens = True
    prune_vlm_tokens = bool(prune_vlm_tokens)
    if isinstance(temporal_fusion_mode, list):
        temporal_fusion_mode = temporal_fusion_mode[0] if temporal_fusion_mode else "off"
    temporal_fusion_mode = str(temporal_fusion_mode or "off").strip().lower()
    if temporal_fusion_mode in ("disabled", "none", "false"):
        temporal_fusion_mode = "off"
    if temporal_fusion_mode not in MINIMAX_H3_TEMPORAL_FUSION_MODES:
        raise ValueError(f"Unsupported MiniMax H3 temporal fusion mode: {temporal_fusion_mode}")
    if isinstance(text_blend_config, list):
        text_blend_config = text_blend_config[0] if text_blend_config else None
    if text_blend_config is not None:
        if not isinstance(text_blend_config, Mapping):
            raise ValueError("MiniMax H3 text_blend_config must be a mapping.")
        text_blend_config = dict(text_blend_config)
    if isinstance(visual_fusion_config, list):
        visual_fusion_config = visual_fusion_config[0] if visual_fusion_config else None
    if visual_fusion_config is not None:
        if not isinstance(visual_fusion_config, Mapping):
            raise ValueError("MiniMax H3 temporal visual_fusion_config must be a mapping.")
        visual_fusion_config = dict(visual_fusion_config)
    return {
        "schema_version": 3,
        "timestamps_seconds": tuple(timestamps),
        "timestamp_format": timestamp_format,
        "structure": structure,
        "default_single_visual": default_single_visual,
        "video_fps": video_fps,
        "video_latent_mode": video_latent_mode,
        "video_latent_keyframes": video_latent_keyframes,
        "video_reference_resolution": video_reference_resolution,
        "video_latent_fps": video_latent_fps,
        "refine_steps": refine_steps,
        "temporal_density": int(temporal_density),
        "temporal_fusion_method": temporal_fusion_method,
        "ref_video_size": ref_video_size,
        "ref_token_pruning": ref_token_pruning,
        "prune_drop_rate": prune_drop_rate,
        "prune_motion_threshold": prune_motion_threshold,
        "prune_detail_threshold": prune_detail_threshold,
        "prune_vlm_tokens": prune_vlm_tokens,
        "temporal_fusion_mode": temporal_fusion_mode,
        "text_blend_config": text_blend_config,
        "temporal_visual_fusion_config": visual_fusion_config,
    }


def normalize_h3_fusion_method(method, default="conds_fusion"):
    while isinstance(method, list) and len(method) > 0:
        method = method[0]
    if method in (None, ""):
        return default
    if method in ("off", "disabled", "none", "false", "False"):
        return "conds_fusion"
    if method in ("conds_fusion", "token_fusion"):
        return method
    raise ValueError(f"Unsupported MiniMax H3 fusion method: {method}")


def normalize_visual_fusion_method(method, default="conds_fusion"):
    while isinstance(method, list) and len(method) > 0:
        method = method[0]
    if method in (None, ""):
        return default
    if method in ("off", "disabled", "none", "false", "False"):
        return "conds_fusion"
    if method in ("conds_fusion", "token_fusion"):
        return method
    raise ValueError(f"Unsupported visual fusion method: {method}")


_NON_SLICED_DICT_KEYS = frozenset({"media_config", "reference_media", "continuation_media", "audio", "target_audio", "visual_fusion_config", "text_blend_config", "context_config"})


def _get_reference_media_list_len(ref_media) -> int:
    if not isinstance(ref_media, dict):
        return 0
    max_len = 0
    for v in ref_media.values():
        if isinstance(v, (list, tuple)):
            max_len = max(max_len, len(v))
        elif isinstance(v, dict):
            for sub_v in v.values():
                if isinstance(sub_v, (list, tuple)):
                    max_len = max(max_len, len(sub_v))
    return max_len


def is_list_batch_call(args_dict: dict) -> bool:
    for k in (
        "clip",
        "prompt",
        "width",
        "height",
        "length",
        "vlm_resolution",
        "vlm_video_resolution",
        "fusion_method",
        "video_latent_mode",
        "audio_vae",
        "vae",
        "reference_media",
        "video",
        "audio",
        "target_audio",
        "continuation_media",
        "first_frame",
        "last_frame",
        "media_config",
        "context_config",
        "visual_fusion_config",
        "text_blend_config",
        "fusion_images",
        "multiplier",
        "ref_image_size",
        "ref_image_pruning",
        "ref_image_prune_threshold",
        "ref_video_size",
        "audio_merge_mode",
        "token_fusion",
        "temporal_fusion",
        "temporal_token_fusion",
        "enable_caching",
    ):
        if k in args_dict and isinstance(args_dict[k], (list, tuple)):
            return True
    for k, v in args_dict.items():
        if isinstance(k, str) and k.startswith(("reference_image_", "image_")) and isinstance(v, (list, tuple)):
            return True
    for dict_key in ("reference_images", "image_inputs"):
        d = args_dict.get(dict_key)
        if isinstance(d, dict) and any(isinstance(sub_v, (list, tuple)) for sub_v in d.values()):
            return True
    if _get_reference_media_list_len(args_dict.get("reference_media")) > 0:
        return True
    return False


def get_list_batch_size(args_dict: dict) -> int:
    batch_size = 1
    for k, v in args_dict.items():
        if k == "cls":
            continue
        if isinstance(v, (list, tuple)) and len(v) > 0:
            batch_size = max(batch_size, len(v))
        elif isinstance(v, dict) and k not in _NON_SLICED_DICT_KEYS:
            for sub_k, sub_v in v.items():
                if isinstance(sub_v, (list, tuple)) and len(sub_v) > 0:
                    batch_size = max(batch_size, len(sub_v))
    ref_media_len = _get_reference_media_list_len(args_dict.get("reference_media"))
    if ref_media_len > 0:
        batch_size = max(batch_size, ref_media_len)
    return batch_size


def slice_item_inputs(args_dict: dict, index: int) -> dict:
    sliced = {}
    for k, v in args_dict.items():
        if k == "cls":
            continue
        if isinstance(v, (list, tuple)):
            sliced[k] = None if len(v) == 0 else v[min(index, len(v) - 1)]
        elif k == "reference_media" and isinstance(v, dict):
            sliced_ref_media = {}
            for sub_k, sub_v in v.items():
                if isinstance(sub_v, dict):
                    inner_sliced = {}
                    for ik, iv in sub_v.items():
                        if isinstance(iv, (list, tuple)):
                            inner_sliced[ik] = None if len(iv) == 0 else iv[min(index, len(iv) - 1)]
                        else:
                            inner_sliced[ik] = iv
                    sliced_ref_media[sub_k] = inner_sliced
                elif isinstance(sub_v, (list, tuple)):
                    sliced_ref_media[sub_k] = None if len(sub_v) == 0 else sub_v[min(index, len(sub_v) - 1)]
                else:
                    sliced_ref_media[sub_k] = sub_v
            sliced[k] = sliced_ref_media
        elif isinstance(v, dict) and k not in _NON_SLICED_DICT_KEYS:
            sliced_dict = {}
            for sub_k, sub_v in v.items():
                if isinstance(sub_v, (list, tuple)):
                    sliced_dict[sub_k] = None if len(sub_v) == 0 else sub_v[min(index, len(sub_v) - 1)]
                else:
                    sliced_dict[sub_k] = sub_v
            sliced[k] = sliced_dict
        else:
            sliced[k] = v
    return sliced


def _validate_minimax_h3_media_config(media_config, output_frame_count):
    if not isinstance(media_config, dict) or media_config.get("schema_version") != 3:
        raise ValueError("Unsupported MiniMax H3 media config payload.")
    timestamps = list(media_config.get("timestamps_seconds", ()))
    if not timestamps:
        raise ValueError("MiniMax H3 media config requires Picture timestamps.")
    if any(not isinstance(timestamp, Fraction) or timestamp < 0 for timestamp in timestamps):
        raise ValueError("MiniMax H3 media config timestamps must be parsed nonnegative exact seconds.")
    output_duration = Fraction(output_frame_count, 24)
    if any(timestamp > output_duration for timestamp in timestamps):
        raise ValueError(f"MiniMax H3 Picture timestamps must not exceed output duration {float(output_duration):.3f}s.")
    video_fps = media_config.get("video_fps")
    if isinstance(video_fps, bool) or not isinstance(video_fps, numbers.Integral) or not 1 <= video_fps <= 24:
        raise ValueError("MiniMax H3 media config requires video_fps from 1 to 24.")
    video_latent_mode = media_config.get("video_latent_mode", "even keyframes")
    if video_latent_mode not in MINIMAX_H3_VIDEO_LATENT_MODES:
        raise ValueError("MiniMax H3 media config has an unsupported video latent mode.")
    video_latent_keyframes = media_config.get("video_latent_keyframes", 4)
    if isinstance(video_latent_keyframes, bool) or not isinstance(video_latent_keyframes, numbers.Integral) or not 2 <= video_latent_keyframes <= 213:
        raise ValueError("MiniMax H3 media config requires video_latent_keyframes from 2 to 213.")
    video_reference_resolution = media_config.get("video_reference_resolution", 256)
    if isinstance(video_reference_resolution, bool) or not isinstance(video_reference_resolution, numbers.Integral) or video_reference_resolution < 32 or video_reference_resolution % 32:
        raise ValueError("MiniMax H3 media config requires video_reference_resolution of at least 32, in multiples of 32.")
    video_latent_fps = media_config.get("video_latent_fps", 2.0)
    if isinstance(video_latent_fps, bool) or not isinstance(video_latent_fps, (int, float)) or not (0.0 < float(video_latent_fps) <= 24.0):
        raise ValueError("MiniMax H3 media config requires video_latent_fps to be a positive number up to 24.0.")
    refine_steps = media_config.get("refine_steps", 100)
    if isinstance(refine_steps, bool) or not isinstance(refine_steps, numbers.Integral) or refine_steps < 1:
        raise ValueError("MiniMax H3 media config requires refine_steps to be an integer of at least 1.")
    timestamp_format = media_config.get("timestamp_format")
    if timestamp_format not in VIDEO_FRAME_TIMESTAMP_FORMATS:
        raise ValueError("MiniMax H3 media config has an unsupported timestamp format.")
    structure = _validate_minimax_h3_media_structure(media_config.get("structure"))
    return (timestamps, timestamp_format, structure, bool(media_config.get("default_single_visual", False)), int(video_fps), video_latent_mode, int(video_latent_keyframes))


def _validate_minimax_h3_audio_input(audio, audio_vae):
    if audio is None:
        return None, None, None
    while isinstance(audio_vae, (tuple, list)) and len(audio_vae) > 0:
        audio_vae = audio_vae[0]
    if audio_vae is None:
        raise ValueError("MiniMax H3 requires audio_vae when audio is provided.")
    if not isinstance(audio, Mapping) or not torch.is_tensor(audio.get("waveform")):
        raise ValueError("MiniMax H3 audio must contain a waveform tensor.")
    waveform = audio["waveform"]
    sample_rate = audio.get("sample_rate")
    if waveform.ndim != 3 or waveform.shape[0] < 1 or waveform.shape[-1] < 1 or not torch.isfinite(waveform).all() or not isinstance(sample_rate, (int, float)) or sample_rate <= 0:
        raise ValueError("MiniMax H3 audio requires a finite [batch, channels, samples] waveform and positive sample rate.")
    return audio_vae, waveform, sample_rate


def _unpack_minimax_h3_audio_tracks(audio, audio_vae) -> list[dict]:
    """Split a single or batched [B, C, N] audio Mapping into unpadded single-track dicts."""
    if audio is None:
        return []
    _, waveform, sample_rate = _validate_minimax_h3_audio_input(audio, audio_vae)
    batch_size = int(waveform.shape[0])
    lengths = audio.get("uc_audio_lengths")
    use_lengths = (isinstance(lengths, (list, tuple)) and len(lengths) == batch_size and all(isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= waveform.shape[-1] for n in lengths) and max(lengths) == waveform.shape[-1])
    return [{"waveform": waveform[idx:idx + 1, :, :(lengths[idx] if use_lengths else waveform.shape[-1])], "sample_rate": sample_rate} for idx in range(batch_size)]


def _encode_minimax_h3_audio_reference(audio, audio_vae, cache=None):
    if audio is None:
        return None
    audio_vae, waveform, sample_rate = _validate_minimax_h3_audio_input(audio, audio_vae)
    target_rate = getattr(audio_vae, "audio_sample_rate", 32000)
    if sample_rate != target_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_rate)
    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)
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
    return {"kind": "audio", "ref_audio_t": latent.shape[-1], "audio_latent": latent}


def validate_minimax_h3_clip_continuation_media(media) -> torch.Tensor | None:
    """Return saved 24-fps RGB continuation frames with a strict wire contract."""
    if not isinstance(media, dict):
        raise ValueError("MiniMax H3 Clip Continuation media must be a dictionary.")
    if media.get("format_version") != 1 or media.get("frame_rate") != 24:
        raise ValueError("MiniMax H3 Clip Continuation media must use format version 1 at 24 fps.")
    frames = media.get("frames")
    if frames is None:
        return None
    if not torch.is_tensor(frames) or frames.ndim != 4 or frames.shape[0] < 5 or min(frames.shape[1:3]) < 1 or frames.shape[3] < 3 or not torch.is_floating_point(frames) or not torch.isfinite(frames).all():
        raise ValueError("MiniMax H3 Clip Continuation media must contain finite BHWC RGB frames.")
    return frames[..., :3]


def prepare_minimax_h3_clip_continuation_frames(media, maximum_frames: int) -> torch.Tensor | None:
    """Return an index-preserving saved tail that fits the target video."""
    frames = validate_minimax_h3_clip_continuation_media(media)
    if frames is None:
        return None
    if frames.shape[0] > maximum_frames:
        raise ValueError("MiniMax H3 Clip Continuation tail frames cannot exceed the target frame count.")
    return frames


def prepare_minimax_h3_continuation_fusion_video(continuation_frames, video_frames, video_fps):
    """Keep reference times; supply saved interior frames as temporal alternatives."""
    tail = continuation_frames
    if tail.shape[1:3] != video_frames.shape[1:3]:
        tail = comfy.utils.common_upscale(tail.movedim(-1, 1), video_frames.shape[2], video_frames.shape[1], "lanczos", "disabled").movedim(1, -1)
    pool = torch.cat((video_frames, tail), dim=0)
    indices, pairs = minimax_h3_continuation_frame_pairs(video_frames.shape[0], tail.shape[0], minimax_h3_video_sample_indices(video_frames.shape[0], video_fps))
    canonical = [index if index < video_frames.shape[0] else video_frames.shape[0] + index for index in indices]
    return pool[canonical], [Fraction(index, 24) for index in indices], pool, pairs


def minimax_h3_qwen_video_samples(continuation_frames: torch.Tensor | None, video_frames: torch.Tensor | None, video_fps: int, merge_mode: str = "replace") -> tuple[torch.Tensor | None, list[Fraction]]:
    """Return one chronological Qwen Video stream with an interior continuation head."""
    samples, timestamps = [], []
    offset = Fraction(0)
    if merge_mode not in ("replace", "prepend", "temporal fusion"):
        raise ValueError("Unsupported MiniMax H3 continuation video merge mode.")
    if merge_mode == "temporal fusion" and continuation_frames is not None and video_frames is not None:
        return prepare_minimax_h3_continuation_fusion_video(continuation_frames, video_frames, video_fps)[:2]
    if continuation_frames is not None:
        indices = minimax_h3_video_sample_indices(continuation_frames.shape[0], video_fps)
        if indices:
            samples.append(continuation_frames[indices])
            timestamps.extend(Fraction(index, 24) for index in indices)
        offset = Fraction(continuation_frames.shape[0], 24)
    if video_frames is not None:
        if continuation_frames is not None and continuation_frames.shape[1:3] != video_frames.shape[1:3]:
            raise ValueError("MiniMax H3 Clip Continuation and Video frames must have matching geometry.")
        video_start = continuation_frames.shape[0] if continuation_frames is not None and merge_mode == "replace" else 0
        remaining_video = video_frames[video_start:]
        indices = minimax_h3_video_sample_indices(remaining_video.shape[0], video_fps)
        if indices:
            samples.append(remaining_video[indices])
        timestamps.extend(offset + Fraction(index, 24) for index in indices)
    if not samples:
        return None, []
    return torch.cat(samples, dim=0), timestamps


def tokenize_minimax_h3_prompt(clip, text: str, images) -> dict:
    """Replace internal visual-slot sentinels with H3 picture token entries."""
    segments = text.split(VISION_BLOCK)
    marker_count = len(segments) - 1
    if marker_count > len(images):
        raise ValueError("MiniMax H3 prompt contains more visual slots than supplied images.")
    entries = []
    for index, segment in enumerate(segments):
        entries.extend(_minimax_h3_text_entries(clip, segment))
        if index < marker_count:
            entries.extend(_minimax_h3_visual_entries(clip, images[index], index + 1))
    if not entries:
        entries = _token_entries(clip.tokenize(""), "qwen3vl_32b")
    return {"qwen3vl_32b": [entries]}


def format_minimax_h3_prompt(prompt: str, system_prompt: str) -> str:
    """Keep an implicit prefix picture before all raw H3 prompt text."""
    leading_slots = ""
    while prompt.startswith(VISION_BLOCK):
        leading_slots += VISION_BLOCK
        prompt = prompt[len(VISION_BLOCK):]
    text = f"{system_prompt}\n{prompt}" if system_prompt else prompt
    return leading_slots + text


def minimax_h3_frame_count(length: int) -> int:
    """Snap a requested H3 frame count to Core's 17k+5 temporal grid."""
    frame_count = max(5, int(length))
    while frame_count % 17 != 5:
        frame_count += 1
    return frame_count


def resolve_minimax_h3_length(length, prompt: str | None = None, default_frames: int = 124) -> int:
    """Resolve explicit H3 length or auto-detect total frames from a timestamped prompt when length <= 0."""
    raw = int(length or 0)
    if raw > 0:
        return minimax_h3_frame_count(raw)
    if prompt:
        from .minimax_h3_timeline_helpers import H3_FPS, parse_h3_timeline_prompt

        parsed = parse_h3_timeline_prompt(prompt)
        if parsed is not None and parsed.get("max_end_seconds", 0.0) > 0.0:
            return minimax_h3_frame_count(max(22, int(round(parsed["max_end_seconds"] * H3_FPS))))
    return minimax_h3_frame_count(default_frames)


def _extract_uc_segment_meta(*sources) -> tuple[int | None, int | None]:
    ov = None
    pad = None
    for src in sources:
        if src is None:
            continue
        if ov is None:
            if hasattr(src, "_uc_overlap_frames"):
                ov = int(getattr(src, "_uc_overlap_frames"))
            elif isinstance(src, Mapping) and "_uc_overlap_frames" in src:
                ov = int(src["_uc_overlap_frames"])
        if pad is None:
            if hasattr(src, "_uc_padded_frames"):
                pad = int(getattr(src, "_uc_padded_frames"))
            elif isinstance(src, Mapping) and "_uc_padded_frames" in src:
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


def prepare_minimax_h3_frame(image: torch.Tensor, width: int, height: int, crop: str) -> torch.Tensor:
    """Prepare one BHWC image using the same geometry operation as Core H3."""
    if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Each MiniMax H3 visual source must contain exactly one image.")
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, int(width), int(height), "lanczos", crop)
    return samples.movedim(1, -1)


def minimax_h3_reference_size(image_width: int, image_height: int, generation_width: int, generation_height: int, ref_image_size: str) -> tuple[int, int]:
    """Match Core MiniMax H3 image-reference sizing and canvas alignment."""
    image_width = int(image_width)
    image_height = int(image_height)
    if image_width < 1 or image_height < 1:
        raise ValueError("MiniMax H3 reference images must have non-zero dimensions.")
    if ref_image_size == "match":
        scale = min(1.0, math.sqrt((int(generation_width) * int(generation_height)) / (image_width * image_height)))
    elif ref_image_size == "max":
        scale = min(1.0, 2048 / min(image_width, image_height))
    else:
        raise ValueError(f"Unsupported MiniMax H3 reference image size: {ref_image_size}")
    target_width = max(32, round(image_width * scale / 32) * 32)
    target_height = max(32, round(image_height * scale / 32) * 32)
    return target_width, target_height


def prepare_minimax_h3_reference_image(image: torch.Tensor, width: int, height: int, ref_image_size: str) -> torch.Tensor:
    """Prepare the shared Qwen/VAE pixels for one H3 image reference."""
    if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Each MiniMax H3 visual source must contain exactly one image.")
    target_width, target_height = minimax_h3_reference_size(image.shape[2], image.shape[1], width, height, ref_image_size)
    return prepare_minimax_h3_frame(image, target_width, target_height, "disabled")


def _minimax_h3_reference_video_frame_count(video: torch.Tensor, maximum_frames: int) -> int:
    if not torch.is_tensor(video) or video.ndim != 4 or video.shape[0] < 1 or video.shape[1] < 1 or video.shape[2] < 1 or video.shape[3] < 3 or not torch.isfinite(video).all():
        raise ValueError("MiniMax H3 video must be a finite BHWC frame batch with at least three channels.")
    frame_count = min(video.shape[0], int(maximum_frames))
    if frame_count < 5:
        raise ValueError("MiniMax H3 reference video needs at least 5 frames (~0.2s at 24 fps).")
    while frame_count % 17 != 5:
        frame_count -= 1
    return frame_count


def minimax_h3_reference_video_size(source_width: int, source_height: int, generation_width: int | None = None, generation_height: int | None = None) -> tuple[int, int]:
    """Match output pixel budget when provided, otherwise Core's 768p canvas, aligned to 32."""
    source_width = int(source_width)
    source_height = int(source_height)
    if generation_width is not None and generation_height is not None:
        scale = min(1.0, math.sqrt((int(generation_width) * int(generation_height)) / (source_width * source_height)))
        return max(32, round(source_width * scale / 32) * 32), max(32, round(source_height * scale / 32) * 32)
    ratio = source_width / source_height
    if ratio >= 1.0:
        target_width, target_height = 768 * ratio, 768
    else:
        target_width, target_height = 768, 768 / ratio
    if target_width * target_height > 768 * 1344:
        scale = math.sqrt((768 * 1344) / (target_width * target_height))
        target_width *= scale
        target_height *= scale
    target_width = max(32, round(target_width / 32) * 32)
    target_height = max(32, round(target_height / 32) * 32)
    if source_width * source_height < target_width * target_height:
        target_width = max(32, round(source_width / 32) * 32)
        target_height = max(32, round(source_height / 32) * 32)
    return target_width, target_height


def _encode_minimax_h3_video_frames(frames: torch.Tensor, vae, cache=None) -> dict:
    if vae is None:
        raise ValueError("MiniMax H3 video requires the video VAE input.")
    frame_count, target_height, target_width = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    try:
        latent = vae.encode(frames) if cache is None else cache.encode_vae(vae, frames, media="video")
    except torch.OutOfMemoryError:
        # Reduced temporal chunking fallback:
        # Split frames temporally into valid H3 sub-clips, encode chunks sequentially to bound peak memory,
        # then concatenate latents along the temporal axis (dim=2 / -3) like LatentConcat
        if frame_count > 22:
            k = (frame_count - 5) // 17
            k1 = max(1, k // 2)
            split_idx = 5 + 17 * k1
            logging.warning("[UtilsCollection MiniMax H3] Video VAE OOM encoding %d frames; falling back to 2-chunk temporal split at frame %d.", frame_count, split_idx)
            c1 = frames[:split_idx]
            c2 = frames[split_idx - 5:]
            lat1 = vae.encode(c1) if cache is None else cache.encode_vae(vae, c1, media="video")
            lat2 = vae.encode(c2) if cache is None else cache.encode_vae(vae, c2, media="video")
            latent = torch.cat([lat1, lat2[:, :, 2:]], dim=2)
        else:
            raise
    if not torch.is_tensor(latent) or latent.ndim < 5:
        raise ValueError("MiniMax H3 video VAE returned an invalid latent.")
    return {"kind": "video", "latent_t": latent.shape[2], "latent_h": target_height // 16, "latent_w": target_width // 16, "ref_audio_t": 0, "latent": latent, "audio_latent": None}


def prepare_minimax_h3_reference_video(video: torch.Tensor, vae, maximum_frames: int, encode_reference: bool = True, cache=None, generation_width: int | None = None, generation_height: int | None = None) -> tuple[torch.Tensor, dict | None]:
    """Prepare one 24-fps H3 reference video, matching output resolution when provided."""
    frame_count = _minimax_h3_reference_video_frame_count(video, maximum_frames)
    if encode_reference and vae is None:
        raise ValueError("MiniMax H3 video requires the video VAE input.")
    source_height, source_width = video.shape[1:3]
    target_width, target_height = minimax_h3_reference_video_size(source_width, source_height, generation_width, generation_height)
    samples = video[:frame_count, ..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, target_width, target_height, "lanczos", "disabled")
    frames = samples.movedim(1, -1)
    if not encode_reference:
        return frames, None
    return frames, _encode_minimax_h3_video_frames(frames, vae, cache=cache)


def _minimax_h3_equivalent_square_pool_shape(latent: torch.Tensor, equivalent_resolution: int, latent_frames: int | None) -> tuple[int, int, int]:
    """Calculate target latent shape using equivalent-square area, aligning spatial axes to even numbers."""
    frames, height, width = latent.shape[2:]
    target_latent_side = float(equivalent_resolution) / 16.0
    scale = min(1.0, math.sqrt((target_latent_side * target_latent_side) / (height * width)))
    target_height = max(2, min(height, int(round(height * scale / 2)) * 2))
    target_width = max(2, min(width, int(round(width * scale / 2)) * 2))
    target_frames = frames if latent_frames is None else min(frames, max(1, int(latent_frames)))
    return target_frames, target_height, target_width


def prepare_minimax_h3_positioned_video_keyframes(video: torch.Tensor, vae, maximum_frames: int, width: int, height: int, keyframe_count: int, cache=None) -> list[dict]:
    """Encode one complete H3 video and retain evenly positioned temporal chunks."""
    frame_count = _minimax_h3_reference_video_frame_count(video, maximum_frames)
    if vae is None:
        raise ValueError("MiniMax H3 even Video keyframes require the video VAE input.")
    samples = video[:frame_count, ..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, int(width), int(height), "lanczos", "center")
    pixels = samples.movedim(1, -1)
    latent = vae.encode(pixels) if cache is None else cache.encode_vae(vae, pixels, media="video")
    if not torch.is_tensor(latent) or latent.ndim < 5:
        raise ValueError("MiniMax H3 video VAE returned an invalid latent.")
    full_chunk_count = (frame_count - 5) // 17
    expected_latent_t = full_chunk_count * 5 + 2
    if latent.shape[2] != expected_latent_t:
        raise ValueError(f"MiniMax H3 video VAE returned an unexpected temporal length: expected {expected_latent_t}, received {latent.shape[2]}.")
    expected_spatial = (int(height) // 16, int(width) // 16)
    if latent.shape[3:5] != expected_spatial:
        raise ValueError(f"MiniMax H3 video VAE returned an unexpected spatial shape: expected {expected_spatial}, received {tuple(latent.shape[3:5])}.")
    available = full_chunk_count + 1
    selected = min(int(keyframe_count), available)
    if available == 1:
        chunk_indices = [0]
    else:
        chunk_indices = [(index * (available - 1) + (selected - 1) // 2) // (selected - 1) for index in range(selected)]
    if len(set(chunk_indices)) != len(chunk_indices):
        raise ValueError("MiniMax H3 even Video keyframe selection produced duplicate points.")
    keyframes = []
    for chunk_index in chunk_indices:
        latent_start = chunk_index * 5
        latent_stop = latent_start + (2 if chunk_index == full_chunk_count else 5)
        keyframes.append({"resolved_frame_index": chunk_index * 17, "latent": latent[:, :, latent_start:latent_stop].clone()})
    return keyframes


def align_minimax_h3_continuation_keyframes(keyframes: list[dict], tail_frames: int, merge_mode: str) -> list[dict]:
    """Use the same target positions as the continuation Qwen video stream."""
    if merge_mode == "replace":
        return [keyframe for keyframe in keyframes if keyframe["resolved_frame_index"] >= tail_frames]
    if merge_mode == "prepend":
        return [{**keyframe, "resolved_frame_index": keyframe["resolved_frame_index"] + tail_frames} for keyframe in keyframes]
    raise ValueError("MiniMax H3 continuation video merge mode must be replace or prepend.")


def minimax_h3_video_sample_indices(frame_count: int, video_fps: int) -> list[int]:
    """Select nearest 24 fps source positions at a uniform presentation rate."""
    if frame_count < 1:
        return []
    indices = []
    sample_index = 0
    while True:
        source_index = (sample_index * 24 + video_fps // 2) // video_fps
        if source_index >= frame_count:
            break
        if not indices or source_index != indices[-1]:
            indices.append(source_index)
        sample_index += 1
    return indices


def prepare_image_placeholder_prompt(prompt: str, image_count: int, fusion_active: bool, context: str) -> tuple[str, tuple[int, ...]]:
    """Normalize custom image placeholders without leaving invalid names as text."""
    matches = list(_IMAGE_PLACEHOLDER_PATTERN.finditer(prompt))

    if fusion_active:
        if any(tag in prompt for tag in ("<|image_pad|>", "<|image|>", "<|vision_start|>")):
            if matches:
                logging.warning("%s: native visual tokens already exist; stripped %d image_input placeholder(s).", context, len(matches))
            return _IMAGE_PLACEHOLDER_PATTERN.sub("", prompt), ()

        chosen = next((match for match in matches if match.group(1).lower() == "fusion"), None)
        if chosen is None:
            chosen = next((match for match in matches if match.group(1) == "1"), None)

        if chosen is None:
            if matches:
                logging.warning("%s: fusion accepts image_input_fusion or image_input_1; stripped %d unsupported placeholder(s).", context, len(matches))
            logging.warning("%s: no fusion placeholder found; prepended the fused visual slot.", context)
            return VISION_BLOCK + _IMAGE_PLACEHOLDER_PATTERN.sub("", prompt), ()

        if chosen.group(1).lower() == "1":
            logging.warning("%s: treating image_input_1 as image_input_fusion.", context)
        if len(matches) > 1:
            logging.warning("%s: fusion uses one visual slot; stripped %d additional image_input placeholder(s).", context, len(matches) - 1)

        def replace_fusion(match):
            return VISION_BLOCK if match.start() == chosen.start() else ""

        return _IMAGE_PLACEHOLDER_PATTERN.sub(replace_fusion, prompt), ()

    valid_numbers = []
    removed = []

    def validate_numbered(match):
        suffix = match.group(1).lower()
        if suffix == "fusion":
            removed.append(match.group(0))
            return ""
        number = int(suffix)
        if number < 1 or number > image_count:
            removed.append(match.group(0))
            return ""
        valid_numbers.append(number)
        return VISION_BLOCK

    rewritten = _IMAGE_PLACEHOLDER_PATTERN.sub(validate_numbered, prompt)
    if removed:
        logging.warning("%s: stripped unavailable or fusion-only placeholder(s): %s.", context, ", ".join(removed))
    return rewritten, tuple(valid_numbers)


def _token_value(token):
    return token[0] if isinstance(token, tuple) and token else token


def is_image_token(t):
    val = _token_value(t)

    if isinstance(val, dict) and (val.get("type") == "image" or "data" in val):
        return True

    if isinstance(val, numbers.Integral) and val in (151655, 248056, 262144):  # Qwen & Gemma image pad IDs
        return True

    return False


_QWEN_IM_START, _QWEN_USER, _QWEN_NL, _QWEN_IM_END = 151644, 872, 198, 151645


def _token_id(token):
    value = _token_value(token)
    return int(value) if isinstance(value, numbers.Integral) else None


def _released_qwen3vl_prefix_end(token_list, expanded_length: int) -> int:
    """Mirror released Core's Qwen3-VL prefix slice for Krea2 and Mage Flow."""
    template_end = -1
    count_im_start = 0
    ids = [_token_id(token) for token in token_list]
    for index, token_id in enumerate(ids):
        if token_id == _QWEN_IM_START and count_im_start < 2:
            template_end = index
            count_im_start += 1

    if template_end < 0:
        raise ValueError("Could not locate the Qwen3-VL template prefix marker used by released Core.")
    if expanded_length > template_end + 3:
        if ids[template_end + 1:template_end + 3] == [_QWEN_USER, _QWEN_NL]:
            template_end += 3
    return template_end


def _qwen_image21_prefix_end(token_list):
    starts = [index for index, token in enumerate(token_list) if _token_id(token) == _QWEN_IM_START]
    return starts[1] if len(starts) > 1 else 0


def _qwen3vl_resized_dimensions(height: int, width: int, min_pixels=3136, max_pixels=12845056) -> tuple[int, int]:
    """Replicate released Core's Qwen3-VL resize arithmetic locally."""
    patch_size = 16
    merge_size = 2
    factor = patch_size * merge_size
    resized_height = round(height / factor) * factor
    resized_width = round(width / factor) * factor

    if resized_height * resized_width > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        resized_height = max(factor, math.floor(height / beta / factor) * factor)
        resized_width = max(factor, math.floor(width / beta / factor) * factor)
    elif resized_height * resized_width < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        resized_height = math.ceil(height * beta / factor) * factor
        resized_width = math.ceil(width * beta / factor) * factor

    return resized_height, resized_width


VLM_RESOLUTION_MIN = 256
VLM_RESOLUTION_MAX = 4096
VLM_RESOLUTION_STEP = 32
_LEGACY_VLM_RESOLUTION_PRESETS = {"Fast (384)": 384, "Balanced (512)": 512, "Detailed (768)": 768, "Large (1024)": 1024, "X-Large (1280)": 1280, "XX-Large (1536)": 1536}


def resolve_vlm_resolution(value) -> int | None:
    """Return a valid equivalent-square side length, or None for Original."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in _LEGACY_VLM_RESOLUTION_PRESETS:
            return _LEGACY_VLM_RESOLUTION_PRESETS[stripped]
        if stripped == "Original":
            return None
    try:
        resolution = int(value)
    except (TypeError, ValueError):
        logging.warning("[UtilsCollection] Invalid VLM resolution %r; ignoring.", value)
        return None
    if resolution < VLM_RESOLUTION_MIN or resolution > VLM_RESOLUTION_MAX:
        logging.warning("[UtilsCollection] VLM resolution %d is outside [%d, %d]; ignoring.", resolution, VLM_RESOLUTION_MIN, VLM_RESOLUTION_MAX)
        return None
    return round(resolution / VLM_RESOLUTION_STEP) * VLM_RESOLUTION_STEP


def vlm_target_dimensions(height: int, width: int, resolution: int) -> tuple[int, int]:
    """Fit an aspect-preserving target area and align both axes to Qwen's 32px grid."""
    if height < 1 or width < 1:
        raise ValueError("VLM image dimensions must be positive.")
    scale = math.sqrt((resolution * resolution) / (height * width))
    target_height = max(VLM_RESOLUTION_STEP, round(height * scale / VLM_RESOLUTION_STEP) * VLM_RESOLUTION_STEP)
    target_width = max(VLM_RESOLUTION_STEP, round(width * scale / VLM_RESOLUTION_STEP) * VLM_RESOLUTION_STEP)
    return target_height, target_width


def prepare_vlm_image(image: torch.Tensor, resolution) -> torch.Tensor:
    """Resize a BHWC VLM image to a numeric target, or preserve it for Original."""
    if not torch.is_tensor(image) or image.ndim != 4:
        raise ValueError("VLM image must have shape [batch, height, width, channels].")
    target = resolve_vlm_resolution(resolution)
    if target is None:
        return image
    height, width = image.shape[1:3]
    target_height, target_width = vlm_target_dimensions(height, width, target)
    samples = image.movedim(-1, 1)
    return resize_nchw(samples, target_width, target_height, "bicubic").movedim(1, -1)


def prepare_minimax_h3_vlm_video_frames(frames: torch.Tensor, resolution) -> torch.Tensor:
    """Apply the Qwen3-VL resolution to a chronological BHWC frame batch."""
    prepared = [prepare_vlm_image(frames[index:index + 1], resolution) for index in range(frames.shape[0])]
    return torch.cat(prepared, dim=0)


def vlm_resolution_samples(image: torch.Tensor, resolution, sample_count: int, sample_offset: int = 32) -> list[int | None]:
    """Build distinct alternating VLM grids without crossing the supported lower bound."""
    count = int(sample_count)
    if count < 1 or count > 15 or count % 2 == 0:
        raise ValueError("VLM resolution samples must be an odd integer from 1 to 15.")
    offset = int(sample_offset)
    if offset < VLM_RESOLUTION_STEP or offset > 512 or offset % VLM_RESOLUTION_STEP:
        raise ValueError("VLM resolution sample offset must be a multiple of 32 from 32 to 512.")
    base = resolve_vlm_resolution(resolution)
    if base is None or count == 1:
        return [base]

    lower_slots = math.ceil((count - 1) / 2)
    base = max(base, VLM_RESOLUTION_MIN + lower_slots * offset)
    base = min(base, VLM_RESOLUTION_MAX)
    height, width = image.shape[1:3]
    samples = []
    grids = set()

    def append_if_distinct(candidate):
        if candidate < VLM_RESOLUTION_MIN or candidate > VLM_RESOLUTION_MAX:
            return
        target_height, target_width = vlm_target_dimensions(height, width, candidate)
        grid = _qwen3vl_resized_dimensions(target_height, target_width)
        if grid in grids:
            return
        grids.add(grid)
        samples.append(candidate)

    append_if_distinct(base)
    radius = 1
    while len(samples) < count and (base - radius * offset >= VLM_RESOLUTION_MIN or base + radius * offset <= VLM_RESOLUTION_MAX):
        append_if_distinct(base - radius * offset)
        if len(samples) < count:
            append_if_distinct(base + radius * offset)
        radius += 1
    return samples


def _qwen3vl_image_span(token) -> int | None:
    value = _token_value(token)
    if not isinstance(value, dict) or (value.get("type") != "image" and "data" not in value):
        return None
    image = value.get("data")
    if not torch.is_tensor(image) or image.ndim != 4:
        return None
    height, width = image.shape[1:3]
    resized_height, resized_width = _qwen3vl_resized_dimensions(height, width, *value.get("h3_image_pixel_limits", (3136, 12845056)))
    return (resized_height // 16) * (resized_width // 16) // 4


def _conditioning_token_span(token, allow_literal_image_token: bool = False) -> int | None:
    if is_image_token(token):
        image_span = _qwen3vl_image_span(token)
        if image_span is not None:
            return image_span
        if allow_literal_image_token and isinstance(_token_value(token), numbers.Integral):
            return 1
        return None
    value = _token_value(token)
    if not torch.is_tensor(value):
        return 1
    if value.ndim < 1 or value.shape[-1] < 1:
        return None
    return value.numel() // value.shape[-1]


def qwen3vl_visual_grid(image) -> tuple[int, int]:
    """Return the exact post-patch, post-merge Qwen visual token grid."""
    if not torch.is_tensor(image) or image.ndim != 4:
        raise ValueError("Visual token layout error: processed image must have shape [batch, height, width, channels].")
    resized_height, resized_width = _qwen3vl_resized_dimensions(*image.shape[1:3])
    return resized_height // 32, resized_width // 32


def visual_fusion_grid(image, visual_length: int, legacy_flat: bool = False) -> tuple[int, int]:
    """Describe the usable visual layout without inventing legacy spatial coordinates."""
    if visual_length < 1:
        raise ValueError("Visual token layout error: visual range must contain at least one token.")
    if legacy_flat:
        return 1, visual_length
    grid = qwen3vl_visual_grid(image)
    if grid[0] * grid[1] != visual_length:
        height, width = _qwen3vl_resized_dimensions(*image.shape[1:3], 65536, 16777216)
        grid = height // 32, width // 32
    if grid[0] * grid[1] != visual_length:
        raise ValueError(f"Visual token layout error: grid {grid} does not match range length {visual_length}.")
    return grid


def build_token_to_conditioning_map(token_list, cond_tensor, embedding_key=None, qwen_image21=False, keep_rows=None) -> list[tuple[int, int]]:
    """Map raw tokenizer entries to conditioning spans, validating all inferred lengths.

    Contract: when Qwen3-VL vision tokens are pruned, callers must forward cond_dict['uc_ref_prune_text_rows'] as keep_rows so compressed conditioning lengths map via exact prefix sums instead of falling through to Core's Qwen3-VL prefix heuristic.
    """
    cond_len = cond_tensor.shape[1]
    payload_backed_klein = embedding_key in {"qwen3_4b", "qwen3_8b"} and any(_qwen3vl_image_span(token) is not None for token in token_list)
    exact_spans = [_conditioning_token_span(token, allow_literal_image_token=payload_backed_klein) for token in token_list]
    if not all(span is not None for span in exact_spans):
        raise ValueError("Cannot derive token positions because an image token has no usable Qwen3-VL tensor payload.")

    total_length = sum(exact_spans)
    if keep_rows is not None and torch.is_tensor(keep_rows):
        rows = keep_rows.reshape(-1).bool()
        kept_len = int(rows.sum().item())
        if rows.numel() != total_length or kept_len != cond_len:
            raise ValueError(f"Pruned conditioning keep_rows does not match expanded/conditioning lengths (keep_rows={rows.numel()}, kept={kept_len}, conditioning_length={cond_len}, expanded_length={total_length}).")
        prefix_sum = [0] + rows.to(dtype=torch.int64, device="cpu").cumsum(0).tolist()
        mapping = []
        cursor = 0
        for span in exact_spans:
            next_cursor = cursor + span
            mapping.append((prefix_sum[cursor], prefix_sum[next_cursor]))
            cursor = next_cursor
        return mapping
    klein_tail_padding = payload_backed_klein and total_length < cond_len and cond_len == 512
    if qwen_image21:
        prefix_len = _qwen_image21_prefix_end(token_list)
        text_only_len = sum(exact_spans[i] for i in range(prefix_len, len(token_list)) if not is_image_token(token_list[i]))
        if cond_len == text_only_len:
            token_spans = [0 if is_image_token(token_list[i]) else exact_spans[i] for i in range(prefix_len, len(token_list))]
            expected_length = text_only_len
        else:
            token_spans = exact_spans[prefix_len:]
            expected_length = sum(token_spans)
    elif total_length == cond_len or klein_tail_padding:
        prefix_len = 0
    else:
        try:
            prefix_len = _released_qwen3vl_prefix_end(token_list, total_length)
        except ValueError as error:
            raise ValueError(f"Released Core's Qwen3-VL prefix rule cannot explain the returned conditioning length; refusing to guess a visual range (conditioning_length={cond_len}, expanded_length={total_length}).") from error
    if any(is_image_token(token) for token in token_list[:prefix_len]):
        raise ValueError("Released Core's Qwen3-VL prefix slice crosses a visual token; mapping is unsafe.")

    if not qwen_image21:
        token_spans = exact_spans[prefix_len:]
        expected_length = sum(token_spans)
    if expected_length != cond_len and not klein_tail_padding:
        image_details = [(index, exact_spans[index]) for index, token in enumerate(token_list) if is_image_token(token)]
        nearby_ids = [_token_id(token) for token in token_list[max(0, prefix_len - 3):prefix_len + 4]]
        raise ValueError(f"Released Core's Qwen3-VL prefix rule does not match the returned conditioning length; refusing to guess a visual range (conditioning_length={cond_len}, expected_length={expected_length}, expanded_length={total_length}, prefix_end={prefix_len}, image_spans={image_details}, nearby_token_ids={nearby_ids}).")

    mapping = []
    current = 0
    retained_index = 0
    for index, token in enumerate(token_list):
        if index < prefix_len:
            mapping.append((-1, -1))
            continue
        size = token_spans[retained_index]
        retained_index += 1
        mapping.append((current, current + size))
        current += size
    if current != cond_len and not klein_tail_padding:
        raise ValueError(f"Token mapping ended at {current}, expected conditioning length {cond_len}.")
    return mapping


_FORMULA_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
_FORMULA_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _formula_min(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not torch.is_tensor(a):
            a = torch.as_tensor(a, device=b.device, dtype=b.dtype)
        if not torch.is_tensor(b):
            b = torch.as_tensor(b, device=a.device, dtype=a.dtype)
        return torch.minimum(a, b)
    return min(a, b)


def _formula_max(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not torch.is_tensor(a):
            a = torch.as_tensor(a, device=b.device, dtype=b.dtype)
        if not torch.is_tensor(b):
            b = torch.as_tensor(b, device=a.device, dtype=a.dtype)
        return torch.maximum(a, b)
    return max(a, b)


_FORMULA_FUNCTIONS = {"abs": abs, "min": _formula_min, "max": _formula_max, "clamp": torch.clamp}


def evaluate_tensor_expression(expression: str, variables: dict):
    """Evaluate the documented tensor-expression grammar without Python eval."""
    try:
        root = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc.msg}") from exc

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"Unknown expression variable: {node.id}")
            return variables[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _FORMULA_BINOPS:
            return _FORMULA_BINOPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _FORMULA_UNARYOPS:
            return _FORMULA_UNARYOPS[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORMULA_FUNCTIONS:
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in expressions.")
            return _FORMULA_FUNCTIONS[node.func.id](*(visit(arg) for arg in node.args))
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    result = visit(root)
    if torch.is_tensor(result) and not torch.isfinite(result).all():
        raise ValueError("Expression produced NaN or infinite values.")
    return result


def evaluate_formula(expression: str, processed_images: dict) -> torch.Tensor:
    try:
        result = evaluate_tensor_expression(expression, processed_images)
        if not torch.is_tensor(result):
            reference = next(iter(processed_images.values()), None)
            if reference is None:
                raise ValueError("A visual formula requires at least one image variable.")
            result = torch.full_like(reference, float(result))
        return torch.clamp(result, 0.0, 1.0)
    except Exception as e:
        raise RuntimeError(f"Error evaluating visual math expression '{expression}': {e}") from e


def evaluate_conditioning_formula(expression: str, sequence_tensors: dict, pooled_tensors: dict, padding_method: str = "zero-pad") -> tuple:
    # Preprocess classic weighting syntax inside math expression to math scaling
    # e.g., (image_input_1:10) -> (image_input_1 * 10)
    expression = re.sub(r"\(\s*([a-zA-Z0-9_]+)\s*:\s*([0-9.-]+)\s*\)", r"(\1 * \2)", expression)

    # Determine max sequence length across all tensors
    max_len = max(tensor.shape[1] for tensor in sequence_tensors.values())

    # Pad/interpolate all tensors to match max length exactly
    aligned_sequence_tensors = {}
    for name, tensor in sequence_tensors.items():
        if tensor.shape[1] < max_len:
            if padding_method == "interpolate":
                tensor_perm = tensor.permute(0, 2, 1)
                tensor_interp = F.interpolate(tensor_perm, size=max_len, mode="linear", align_corners=False)
                tensor = tensor_interp.permute(0, 2, 1)
            else:  # zero-pad
                pad_size = max_len - tensor.shape[1]
                padding = torch.zeros((tensor.shape[0], pad_size, tensor.shape[2]), device=tensor.device, dtype=tensor.dtype)
                tensor = torch.cat([tensor, padding], dim=1)
        # Cast the padded tensor to the target device via Comfy's non-blocking, aimdo-aware pipeline
        aligned_sequence_tensors[name] = comfy.model_management.cast_to_device(tensor, tensor.device, tensor.dtype)

    try:
        C_blended = evaluate_tensor_expression(expression, aligned_sequence_tensors)
        P_blended = None
        if any(v is not None for v in pooled_tensors.values()):
            pooled_variables = {name: tensor for name, tensor in pooled_tensors.items() if tensor is not None}
            missing = set(aligned_sequence_tensors) - set(pooled_variables)
            if missing:
                raise ValueError(f"Formula references conditioning sources without pooled outputs: {sorted(missing)}")
            P_blended = evaluate_tensor_expression(expression, pooled_variables)
        if not torch.is_tensor(C_blended) or C_blended.ndim != 3:
            raise ValueError("Conditioning formula must produce a [batch, tokens, channels] tensor.")
        return C_blended, P_blended
    except Exception as e:
        raise RuntimeError(f"Error evaluating conditioning math expression '{expression}': {e}") from e


def reconstruct_2d_grid(N: int) -> tuple:
    """
    Determines the closest 2D grid dimensions (H, W) for N tokens.
    """
    root = int(math.sqrt(N))
    if root * root == N:
        return root, root
    for w in range(root, 0, -1):
        if N % w == 0:
            return N // w, w
    return N, 1


SPATIAL_FUSION_METHODS = {"spatial-checkerboard", "spatial-block-interleave", "spatial-dither-random"}
VISUAL_FUSION_METHODS = SPATIAL_FUSION_METHODS | {"linear"}


def _spatial_perturbation_seed(seed: int) -> int:
    payload = f"utils-collection-spatial-perturbation:{seed}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _perturb_spatial_assignments(mask: torch.Tensor, amount: float, seed: int) -> torch.Tensor:
    """Exchange differently labelled cells without changing any source count."""
    if amount <= 0.0 or mask.numel() < 2:
        return mask

    flat = mask.flatten().clone()
    requested_pairs = int(flat.numel() * amount) // 2
    if requested_pairs < 1:
        return mask

    generator = torch.Generator(device=flat.device).manual_seed(_spatial_perturbation_seed(seed))
    randomized = torch.randperm(flat.numel(), generator=generator, device=flat.device).tolist()
    labels = flat.tolist()
    buckets = {}
    for index in randomized:
        buckets.setdefault(labels[index], []).append(index)

    changed_pairs = 0
    while changed_pairs < requested_pairs:
        available = [label for label, indices in buckets.items() if indices]
        if len(available) < 2:
            break
        available.sort(key=lambda label: (-len(buckets[label]), label))
        first_label, second_label = available[:2]
        first_index = buckets[first_label].pop()
        second_index = buckets[second_label].pop()
        first_value = flat[first_index].clone()
        flat[first_index] = flat[second_index]
        flat[second_index] = first_value
        changed_pairs += 1
    return flat.reshape(mask.shape)


def _cleanup_primary_pairs(mask: torch.Tensor) -> torch.Tensor:
    """Swap complementary primary islands and holes while preserving source counts."""
    h, w = mask.shape
    primary = mask.eq(0)
    padded = F.pad(primary, (1, 1, 1, 1))
    neighbors = torch.stack([padded[row:row + h, column:column + w] for row in range(3) for column in range(3) if (row, column) != (1, 1)])
    isolated = (primary & ~neighbors.any(dim=0)).flatten().nonzero().flatten()
    holes = (~primary & neighbors.all(dim=0)).flatten().nonzero().flatten()
    pair_count = min(isolated.numel(), holes.numel())
    if pair_count == 0:
        return mask

    flat = mask.flatten().clone()
    island_indices = isolated[:pair_count]
    hole_indices = holes[:pair_count]
    hole_values = flat[hole_indices].clone()
    flat[hole_indices] = flat[island_indices]
    flat[island_indices] = hole_values
    return flat.reshape(mask.shape)


def _validate_spatial_fusion_mask(N, num_sources, method, block_size, dither_ratio, seed, grid_shape, dither_secondary_pattern, spatial_perturbation):
    if N < 0:
        raise ValueError("Visual token count cannot be negative.")
    if num_sources < 1:
        raise ValueError("Visual fusion requires at least one source.")
    if method not in SPATIAL_FUSION_METHODS:
        raise ValueError(f"Unsupported spatial fusion method: {method}")
    if method == "spatial-block-interleave" and block_size < 1:
        raise ValueError("Visual block size must be at least 1.")
    if method == "spatial-dither-random" and not 0.0 <= dither_ratio <= 1.0:
        raise ValueError("Dither ratio must be between 0.0 and 1.0.")
    if not 0.0 <= spatial_perturbation <= 1.0:
        raise ValueError("Spatial perturbation must be between 0.0 and 1.0.")
    if not 0 <= seed <= 0xFFFFFFFFFFFFFFFF:
        raise ValueError("Visual fusion seed must be between 0 and 18446744073709551615.")
    if num_sources == 1:
        return None

    h, w = grid_shape if grid_shape is not None else reconstruct_2d_grid(N)
    if h < 1 or w < 1 or h * w != N:
        raise ValueError(f"Visual token layout error: grid {grid_shape} does not contain {N} tokens.")
    if method == "spatial-dither-random":
        if dither_secondary_pattern not in {"checkerboard", "block-interleave", "dither-random-reverse", "dither-random-forward"}:
            raise ValueError(f"Unsupported dither secondary pattern: {dither_secondary_pattern}")
        if block_size < 1:
            raise ValueError("Visual block size must be at least 1.")
    return h, w


def generate_spatial_fusion_mask(N: int, num_sources: int, method: str, block_size: int = 2, dither_ratio: float = 0.5, device: str = "cpu", seed: int = 0, grid_shape=None, dither_secondary_pattern: str = "checkerboard", dither_mask_cleanup: bool = False, spatial_perturbation: float = 0.0) -> torch.Tensor:
    """Generate a seeded token-to-source mapping after validating its parameters."""
    grid = _validate_spatial_fusion_mask(N, num_sources, method, block_size, dither_ratio, seed, grid_shape, dither_secondary_pattern, spatial_perturbation)
    if num_sources == 1:
        return torch.zeros(N, dtype=torch.long, device=device)
    h, w = grid
    rows = torch.arange(h, device=device).unsqueeze(1)
    columns = torch.arange(w, device=device).unsqueeze(0)

    if method == "spatial-checkerboard":
        mask = (rows + columns) % num_sources
    elif method == "spatial-block-interleave":
        mask = (rows // block_size + columns // block_size) % num_sources
    else:
        generator = torch.Generator(device=device).manual_seed(seed)
        if dither_secondary_pattern == "dither-random-reverse":
            mask = torch.full((N, ), num_sources - 1, dtype=torch.long, device=device)
            for base_source in range(num_sources - 2, -1, -1):
                random = torch.rand(N, generator=generator, device=device)
                mask = torch.where(random < dither_ratio, base_source, mask)
            mask = mask.reshape(h, w)
        elif dither_secondary_pattern == "dither-random-forward":
            mask = torch.zeros(N, dtype=torch.long, device=device)
            for secondary_source in range(1, num_sources):
                random = torch.rand(N, generator=generator, device=device)
                mask = torch.where(random < dither_ratio, mask, secondary_source)
            mask = mask.reshape(h, w)
        else:
            random = torch.rand(N, generator=generator, device=device)
            if dither_secondary_pattern == "block-interleave":
                secondary = rows // block_size + columns // block_size
            else:
                secondary = rows + columns
            other_sources = 1 + (secondary % (num_sources - 1)).flatten()
            mask = torch.where(random < dither_ratio, 0, other_sources).reshape(h, w)

    mask = _perturb_spatial_assignments(mask, spatial_perturbation, seed)
    if method == "spatial-dither-random" and dither_mask_cleanup and 0.0 < dither_ratio < 1.0:
        mask = _cleanup_primary_pairs(mask)
    return mask.flatten()


def _visual_fusion_mask(config, grid_shape, num_sources, mask_device, output_device, mask_cache):
    method = config.get("visual_fusion_method", "spatial-checkerboard")
    block_size = config.get("visual_block_size", 2)
    dither_ratio = config.get("dither_ratio", 0.5)
    seed = config.get("seed", 0)
    secondary = config.get("dither_secondary_pattern", "checkerboard")
    cleanup = config.get("dither_mask_cleanup", False)
    perturbation = config.get("spatial_perturbation", 0.0)
    key = (tuple(grid_shape), num_sources, method, secondary, cleanup, perturbation, block_size, dither_ratio, seed)
    if key not in mask_cache:
        mask_cache[key] = generate_spatial_fusion_mask(grid_shape[0] * grid_shape[1], num_sources, method, block_size, dither_ratio, mask_device, seed, grid_shape, secondary, cleanup, perturbation)
    return mask_cache[key].to(output_device)


def _align_visual_sources(sources, grids, canonical_grid, compute_float):
    canonical_length = canonical_grid[0] * canonical_grid[1]
    aligned = []
    for source, grid in zip(sources, grids):
        value = source.to(dtype=torch.float32) if compute_float else source
        if grid != canonical_grid:
            value = F.interpolate(value.reshape(grid[0], grid[1], -1).permute(2, 0, 1)[None], size=canonical_grid, mode="nearest")[0].permute(1, 2, 0).reshape(canonical_length, -1)
        aligned.append(value)
    return torch.stack(aligned, dim=1)


def _baseline_visual_weights(visual_fusion_config, canonical_grid, source_count, mask_device, output_device, mask_cache):
    method = visual_fusion_config.get("visual_fusion_method", "spatial-checkerboard")
    length = canonical_grid[0] * canonical_grid[1]
    if method == "linear":
        return torch.full((length, source_count), 1.0 / source_count, device=output_device, dtype=torch.float32)
    mask = _visual_fusion_mask(visual_fusion_config, canonical_grid, source_count, mask_device, output_device, mask_cache)
    return F.one_hot(mask, num_classes=source_count).to(dtype=torch.float32)


def fuse_visual_token_sources(sources, visual_fusion_config, mask_device, mask_cache=None, expected_length=None, source_grids=None, *, weights_override=None, return_weights=False, cache=None):
    if not sources:
        raise ValueError("Visual fusion requires at least one visual token source.")

    method = visual_fusion_config.get("visual_fusion_method", "spatial-checkerboard")
    if method not in VISUAL_FUSION_METHODS:
        raise ValueError(f"Unsupported visual fusion method: {method}")
    if any(source.ndim != 2 for source in sources):
        raise ValueError("Visual fusion sources must have shape [tokens, dimensions].")
    if any(source.shape[1] != sources[0].shape[1] for source in sources[1:]):
        raise ValueError("Visual fusion sources must have matching embedding dimensions.")
    if any(source.device != sources[0].device for source in sources[1:]):
        raise ValueError("Visual fusion sources must be on the same device.")
    if source_grids is None or len(source_grids) != len(sources):
        raise ValueError("Visual token layout error: every fusion source requires an explicit grid.")
    grids = [tuple(grid) for grid in source_grids]
    for source, grid in zip(sources, grids):
        if len(grid) != 2 or grid[0] < 1 or grid[1] < 1 or grid[0] * grid[1] != source.shape[0]:
            raise ValueError(f"Visual token layout error: grid {grid} is inconsistent with {source.shape[0]} tokens.")
    canonical_grid = grids[0]
    canonical_length = canonical_grid[0] * canonical_grid[1]
    if expected_length is not None and canonical_length != expected_length:
        raise ValueError(f"Visual token layout mismatch: expected {expected_length} tokens, received canonical grid {canonical_grid}.")

    if weights_override is None and method != "linear":
        _validate_spatial_fusion_mask(
            canonical_length,
            len(sources),
            method,
            visual_fusion_config.get("visual_block_size", 2),
            visual_fusion_config.get("dither_ratio", 0.5),
            visual_fusion_config.get("seed", 0),
            canonical_grid,
            visual_fusion_config.get("dither_secondary_pattern", "checkerboard"),
            visual_fusion_config.get("spatial_perturbation", 0.0),
        )

    output_dtype = sources[0].dtype
    stacked = _align_visual_sources(sources, grids, canonical_grid, method == "linear")
    if mask_cache is None:
        mask_cache = {}
    if weights_override is None:
        baseline = _baseline_visual_weights(visual_fusion_config, canonical_grid, len(sources), mask_device, stacked.device, mask_cache)
        weights = baseline
    else:
        weights = weights_override.to(device=stacked.device, dtype=torch.float32)
        if weights.shape != stacked.shape[:2]:
            raise ValueError("Visual fusion weights do not match the aligned visual grid.")

    fused = (stacked.to(dtype=torch.float32) * weights[:, :, None]).sum(dim=1)
    fused = fused.to(dtype=output_dtype)
    return (fused, weights) if return_weights else fused


def fuse_deepstack_layers(deepstack_tensors, visual_fusion_config, device, mask_cache, expected_length, source_grids, cache=None):
    active_keys = sorted(deepstack_tensors)
    if not active_keys:
        return None

    num_layers = len(deepstack_tensors[active_keys[0]])
    if any(len(deepstack_tensors[key]) != num_layers for key in active_keys[1:]):
        raise ValueError("Visual fusion sources produced different DeepStack layer counts.")

    blended = []
    for layer in range(num_layers):
        sources = [deepstack_tensors[key][layer].to(device=device) for key in active_keys]
        blended.append(fuse_visual_token_sources(sources, visual_fusion_config, device, mask_cache, expected_length, source_grids, cache=cache))
    return blended


def _active_clip_model(clip):
    stage = clip.cond_stage_model
    model_name = getattr(stage, "clip", None)
    model = getattr(stage, model_name, None) if isinstance(model_name, str) else None
    if model is None:
        model = getattr(stage, "clip_model", None) or getattr(stage, "clip_d", None) or stage
    if not hasattr(model, "process_tokens") or not hasattr(model, "transformer"):
        raise ValueError("TokenFusion requires a Core multimodal text encoder with process_tokens support.")
    return model


def _token_rows_for_process(tokens):
    key = next(iter(tokens))
    return [[entry[0] for entry in batch] for batch in tokens[key]]


def _encode_preprocessed_clip_model(clip_model, embeds, attention_mask, num_tokens, embeds_info, cache=None, visual_encoder_path="grid-deepstack", hooks=None):
    if cache is not None:
        return cache.encode_preprocessed(clip_model, embeds, attention_mask, num_tokens, embeds_info, visual_encoder_path, hooks, lambda: _encode_preprocessed_clip_model(clip_model, embeds, attention_mask, num_tokens, embeds_info))
    attention_mask_model = attention_mask if clip_model.enable_attention_masks else None
    if isinstance(clip_model.layer, list):
        intermediate_output = clip_model.layer
    elif clip_model.layer == "all":
        intermediate_output = "all"
    else:
        intermediate_output = clip_model.layer_idx
    outputs = clip_model.transformer(None, attention_mask_model, embeds=embeds, num_tokens=num_tokens, intermediate_output=intermediate_output, final_layer_norm_intermediate=clip_model.layer_norm_hidden_state, dtype=torch.float32, embeds_info=embeds_info)
    conditioning = outputs[0].float() if clip_model.layer == "last" else outputs[1].float()
    if clip_model.zero_out_masked:
        conditioning *= attention_mask.unsqueeze(-1).float()
    pooled = None
    if len(outputs) >= 3:
        if not clip_model.return_projected_pooled and len(outputs) >= 4 and outputs[3] is not None:
            pooled = outputs[3].float()
        elif outputs[2] is not None:
            pooled = outputs[2].float()
    metadata = {"pooled_output": pooled}
    if clip_model.return_attention_masks:
        metadata["attention_mask"] = attention_mask
    minimax_tags = getattr(clip_model.transformer, "last_token_tags", None)
    if getattr(clip_model.transformer, "model_type", None) == "qwen3vl_32b":
        if conditioning.ndim != 3:
            raise ValueError("MiniMax H3 TokenFusion requires a three-dimensional conditioning tensor.")
        minimax_tags = token_tags_from_embeds_info(conditioning.shape[1], embeds_info)
    if minimax_tags is not None:
        metadata["minimax_token_tags"] = minimax_tags
    return conditioning.to(comfy.model_management.intermediate_device()), metadata


def _normalize_token_fused_conditioning(clip, tokens, conditioning, metadata, embeds_info=None):
    """Apply outer text-encoder shaping normally performed after the inner Qwen encode."""
    key = next(iter(tokens))
    if is_qwen_image21_text_encoder(clip):
        if not tokens.get("keep_vision", False):
            raise ValueError("Qwen-Image-2.1 visual fusion requires keep_vision=True; VAE-reference fusion is not supported yet.")
        token_list = tokens[key][0]
        prefix_end = _qwen_image21_prefix_end(token_list)
        image_sizes = iter(entry["size"] for entry in (embeds_info or []) if entry["type"] == "image")
        prefix_length = prefix_end
        for token in token_list[:prefix_end]:
            if is_image_token(token):
                prefix_length += next(image_sizes) - 1
        conditioning = conditioning[:, prefix_length:]
        metadata = metadata.copy()
        metadata.pop("image_slots", None)
        attention_mask = metadata.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask[:, prefix_length:]
            if attention_mask.sum() == torch.numel(attention_mask):
                metadata.pop("attention_mask", None)
            else:
                metadata["attention_mask"] = attention_mask
        return conditioning, metadata
    if is_flux3_text_encoder(clip) or is_klein_vl_text_encoder(clip):
        if conditioning.ndim == 4:
            conditioning = conditioning.movedim(1, 2).flatten(2)
        return conditioning, metadata
    if key != "qwen3vl_4b" or conditioning.ndim != 4:
        return conditioning, metadata

    token_pairs = tokens[key][0]
    template_end = -1
    im_start_count = 0
    for index, value in enumerate(token_pairs):
        token = value[0]
        if not torch.is_tensor(token) and isinstance(token, numbers.Integral):
            if token == 151644 and im_start_count < 2:
                template_end = index
                im_start_count += 1
    if conditioning.shape[2] > template_end + 3:
        if token_pairs[template_end + 1][0] == 872 and token_pairs[template_end + 2][0] == 198:
            template_end += 3
    conditioning = conditioning[:, :, template_end:]
    batch, layers, sequence, hidden = conditioning.shape
    conditioning = conditioning.permute(0, 2, 1, 3).reshape(batch, sequence, layers * hidden)
    attention_mask = metadata.get("attention_mask")
    if torch.is_tensor(attention_mask):
        attention_mask = attention_mask[:, template_end:]
        if attention_mask.sum() == torch.numel(attention_mask):
            metadata.pop("attention_mask", None)
        else:
            metadata["attention_mask"] = attention_mask
    return conditioning, metadata


def _extract_visual_grid(entry) -> tuple[object, tuple[int, int]]:
    extra = entry.get("extra")
    grid = extra.get("grid") if isinstance(extra, dict) else extra
    values = grid.reshape(-1).tolist() if torch.is_tensor(grid) else list(grid or [])
    if len(values) < 3:
        raise ValueError("TokenFusion source is missing exact visual grid metadata.")
    return grid, (int(values[-2]) // 2, int(values[-1]) // 2)


def _prepare_fused_visual_inputs(clip_model, token_sources, visual_fusion_config, device, source_grids=None, visual_indices=None):
    processed = [clip_model.process_tokens(_token_rows_for_process(tokens), device) for tokens in token_sources]
    if any(len(value[3]) == 0 for value in processed):
        raise ValueError("TokenFusion source produced no multimodal metadata.")
    visual_indices = visual_indices or [0] * len(processed)
    image_entries = []
    for value, visual_index in zip(processed, visual_indices):
        images = [entry for entry in value[3] if entry.get("type") == "image"]
        if not 0 <= visual_index < len(images):
            raise ValueError("TokenFusion could not locate the requested visual source.")
        image_entries.append(images[visual_index])

    if source_grids is None:
        source_grids = [_extract_visual_grid(entry)[1] for entry in image_entries]

    canonical_embeds, attention_mask, num_tokens, canonical_info = processed[0]
    canonical_entry = image_entries[0]
    start = canonical_entry["index"]
    size = canonical_entry["size"]
    sources = []
    for (embeds, _, _, _), entry in zip(processed, image_entries):
        source_start = entry["index"]
        source_size = entry["size"]
        if embeds.shape[-1] != canonical_embeds.shape[-1]:
            raise ValueError("TokenFusion sources produced incompatible embedding dimensions.")
        sources.append(embeds[0, source_start:source_start + source_size].to(device))

    mask_cache = {}
    fused = fuse_visual_token_sources(sources, visual_fusion_config, device, mask_cache, size, source_grids)
    fused_embeds = canonical_embeds.clone()
    fused_embeds[0, start:start + size] = fused
    fused_info = [dict(entry) for entry in canonical_info]
    canonical_position = next(index for index, entry in enumerate(fused_info) if entry.get("type") == "image" and entry.get("index") == start)
    fused_entry = dict(fused_info[canonical_position])
    canonical_extra = fused_entry.get("extra")
    if isinstance(canonical_extra, dict) or canonical_extra is None:
        fused_entry["extra"] = dict(canonical_extra or {})
        deepstacks = {index: (entry.get("extra") if isinstance(entry.get("extra"), dict) else {}).get("deepstack") for index, entry in enumerate(image_entries)}
        if all(deepstacks.values()):
            fused_entry["extra"]["deepstack"] = fuse_deepstack_layers(deepstacks, visual_fusion_config, device, mask_cache, size, source_grids)
    fused_info[canonical_position] = fused_entry
    return fused_embeds, attention_mask, num_tokens, fused_info, fused


def encode_token_fused_visual_sources(clip, token_sources, visual_fusion_config, source_grids=None, visual_indices=None, visual_encoder_path="grid-deepstack"):
    """Fuse pre-transformer visual tokens, then run one language encode per CLIP schedule."""
    if not token_sources:
        raise ValueError("TokenFusion requires at least one token source.")
    clip.cond_stage_model.reset_clip_options()
    if clip.layer_idx is not None:
        clip.cond_stage_model.set_clip_options({"layer": clip.layer_idx})
    clip.load_model(token_sources[0])
    device = clip.patcher.load_device
    clip.cond_stage_model.set_clip_options({"execution_device": device})
    clip_model = _active_clip_model(clip)

    def encode_once():
        prepared = _prepare_fused_visual_inputs(clip_model, token_sources, visual_fusion_config, device, source_grids, visual_indices)
        embeds, attention_mask, num_tokens, embeds_info, fused = prepared
        with qwen3vl_visual_encoder_path(clip, visual_encoder_path):
            conditioning, metadata = _encode_preprocessed_clip_model(clip_model, embeds, attention_mask, num_tokens, embeds_info)
            conditioning, metadata = _normalize_token_fused_conditioning(clip, token_sources[0], conditioning, metadata, embeds_info)
        return conditioning, metadata, embeds, embeds_info, fused

    schedules = None
    hooks = clip.patcher.forced_hooks
    if hooks is not None and clip.use_clip_schedule:
        schedules = hooks.get_hooks_for_clip_schedule()
    output = []
    last_prepared = None
    with comfy.model_management.cuda_device_context(device):
        if schedules is None:
            conditioning, metadata, *last_prepared = encode_once()
            clip.add_hooks_to_dict(metadata)
            output.append([conditioning, metadata])
        else:
            hooks.reset()
            clip.patcher.patch_hooks(None)
            for time_range, scheduled_hooks in schedules:
                for hook, keyframe in scheduled_hooks:
                    hook.hook_keyframe._current_keyframe = keyframe
                clip.patcher.patch_hooks(hooks)
                conditioning, metadata, *last_prepared = encode_once()
                metadata["clip_start_percent"] = time_range[0]
                metadata["clip_end_percent"] = time_range[1]
                clip.add_hooks_to_dict(metadata)
                output.append([conditioning, metadata])
            hooks.reset()
    if visual_fusion_config.get("save_blended_embeds", False):
        embeds, embeds_info, fused = last_prepared
        image_entry = next(entry for entry in embeds_info if entry.get("type") == "image")
        start = image_entry["index"]
        block = torch.cat([embeds[:, start - 1:start], fused[None], embeds[:, start + image_entry["size"]:start + image_entry["size"] + 1]], dim=1)
        save_blended_visual_embeddings([block[batch].detach() for batch in range(block.shape[0])], visual_fusion_config, next(iter(token_sources[0])))
    fused_tokens = last_prepared[2].shape[0] if last_prepared else 0
    logging.info("TokenFusion visual-token fusion complete: fused %d visual sources into 1 block (%d visual tokens), then ran %d conditioning encode%s.", len(token_sources), fused_tokens, len(output), "s" if len(output) != 1 else "")
    return output


def encode_token_fused_visual_slots(clip, canonical_tokens, slot_sources, visual_fusion_config, visual_encoder_path="grid-deepstack", cache=None, export_slot_keeps: Mapping[int, Sequence[torch.Tensor | None]] | None = None):
    """Fuse one or more canonical visual slots before one transformer encode."""
    clip.cond_stage_model.reset_clip_options()
    if clip.layer_idx is not None:
        clip.cond_stage_model.set_clip_options({"layer": clip.layer_idx})
    clip.load_model(canonical_tokens)
    device = clip.patcher.load_device
    clip.cond_stage_model.set_clip_options({"execution_device": device})
    clip_model = _active_clip_model(clip)

    def encode_once():
        canonical = clip_model.process_tokens(_token_rows_for_process(canonical_tokens), device)
        embeds, attention_mask, num_tokens, info = canonical
        fused_embeds = embeds.clone()
        fused_info = [dict(entry) for entry in info]
        canonical_images = [entry for entry in fused_info if entry.get("type") == "image"]
        saved_blocks = []
        for visual_index, alternative_tokens in slot_sources:
            if not 0 <= visual_index < len(canonical_images):
                raise ValueError("TokenFusion could not locate the canonical MiniMax picture slot.")
            canonical_entry = canonical_images[visual_index]
            alternatives = [clip_model.process_tokens(_token_rows_for_process(tokens), device) for tokens in alternative_tokens]
            selected = [canonical_entry]
            selected_embeds = [embeds]
            for value in alternatives:
                images = [entry for entry in value[3] if entry.get("type") == "image"]
                if not 0 <= visual_index < len(images):
                    raise ValueError("TokenFusion branch changed the MiniMax picture layout.")
                selected.append(images[visual_index])
                selected_embeds.append(value[0])
            grids = []
            sources = []
            for source_embeds, entry in zip(selected_embeds, selected):
                extra = entry.get("extra")
                grid = extra.get("grid") if isinstance(extra, dict) else extra
                values = grid.reshape(-1).tolist() if torch.is_tensor(grid) else list(grid or [])
                if len(values) < 3:
                    raise ValueError("TokenFusion MiniMax source is missing visual grid metadata.")
                grids.append((int(values[-2]) // 2, int(values[-1]) // 2))
                start = entry["index"]
                sources.append(source_embeds[0, start:start + entry["size"]].to(device))
            start = canonical_entry["index"]
            size = canonical_entry["size"]
            mask_cache = {}
            fused = fuse_visual_token_sources(sources, visual_fusion_config, device, mask_cache, size, grids, cache=cache)
            fused_embeds[0, start:start + size] = fused
            replacement = dict(canonical_entry)
            canonical_extra = replacement.get("extra")
            if isinstance(canonical_extra, dict) or canonical_extra is None:
                replacement["extra"] = dict(canonical_extra or {})
                deepstacks = {index: (entry.get("extra") if isinstance(entry.get("extra"), dict) else {}).get("deepstack") for index, entry in enumerate(selected)}
                if all(deepstacks.values()):
                    replacement["extra"]["deepstack"] = fuse_deepstack_layers(deepstacks, visual_fusion_config, device, mask_cache, size, grids, cache=cache)
            position = next(index for index, entry in enumerate(fused_info) if entry is canonical_entry)
            fused_info[position] = replacement
            canonical_images[visual_index] = replacement
            saved_blocks.append((start, size, fused, visual_index, grids[0]))
        with qwen3vl_visual_encoder_path(clip, visual_encoder_path):
            conditioning, metadata = _encode_preprocessed_clip_model(clip_model, fused_embeds, attention_mask, num_tokens, fused_info, **({"cache": cache, "visual_encoder_path": visual_encoder_path, "hooks": clip.patcher.forced_hooks} if cache is not None else {}))
            conditioning, metadata = _normalize_token_fused_conditioning(clip, canonical_tokens, conditioning, metadata, fused_info)
            if next(iter(canonical_tokens)) == "qwen3vl_32b":
                if conditioning.ndim != 3:
                    raise ValueError("MiniMax H3 TokenFusion requires a three-dimensional conditioning tensor.")
                metadata["minimax_token_tags"] = token_tags_from_embeds_info(conditioning.shape[1], fused_info)
                logging.info("MiniMax H3 TokenFusion metadata rebuilt: conditioning=%s tags=%s embeds=%s pictures=%s", tuple(conditioning.shape), tuple(metadata["minimax_token_tags"].shape), tuple(fused_embeds.shape), [(entry["index"], entry["size"]) for entry in fused_info if entry.get("type") == "image"])
        return conditioning, metadata, fused_embeds, saved_blocks

    hooks = clip.patcher.forced_hooks
    schedules = hooks.get_hooks_for_clip_schedule() if hooks is not None and clip.use_clip_schedule else None
    output = []
    last_payload = None
    with comfy.model_management.cuda_device_context(device):
        if schedules is None:
            conditioning, metadata, *last_payload = encode_once()
            clip.add_hooks_to_dict(metadata)
            output.append([conditioning, metadata])
        else:
            hooks.reset()
            clip.patcher.patch_hooks(None)
            for time_range, scheduled_hooks in schedules:
                for hook, keyframe in scheduled_hooks:
                    hook.hook_keyframe._current_keyframe = keyframe
                clip.patcher.patch_hooks(hooks)
                conditioning, metadata, *last_payload = encode_once()
                metadata["clip_start_percent"], metadata["clip_end_percent"] = time_range
                clip.add_hooks_to_dict(metadata)
                output.append([conditioning, metadata])
            hooks.reset()
    if visual_fusion_config.get("save_blended_embeds", False) and last_payload:
        fused_embeds, saved_blocks = last_payload
        for output_index, (start, size, fused, slot_vis_idx, slot_grid) in enumerate(saved_blocks):
            config = visual_fusion_config
            if output_index:
                config = dict(config)
                stem, suffix = os.path.splitext(config.get("save_path", "blended_visual_embeds"))
                config["save_path"] = f"{stem}_{output_index + 1}{suffix}"
            interior = fused
            prune_info = None
            if export_slot_keeps and slot_vis_idx in export_slot_keeps:
                from .minimax_h3_reference_media_helpers import combine_vlm_image_keep_masks

                keep_1d = combine_vlm_image_keep_masks(export_slot_keeps[slot_vis_idx], slot_grid)
                if keep_1d is not None:
                    if int(keep_1d.numel()) != int(interior.shape[0]):
                        raise ValueError(f"Pruned visual export mask length {keep_1d.numel()} does not match slot length {interior.shape[0]}.")
                    prune_info = (int(interior.shape[0]), int(keep_1d.sum().item()))
                    interior = interior[keep_1d.to(device=interior.device)]
            block = torch.cat([fused_embeds[:, start - 1:start], interior[None], fused_embeds[:, start + size:start + size + 1]], dim=1)
            save_blended_visual_embeddings([block[batch].detach() for batch in range(block.shape[0])], config, next(iter(canonical_tokens)), **({"prune_info": prune_info} if prune_info is not None else {}))
    completed_blocks = last_payload[1] if last_payload else []
    summary = ", ".join(f"Picture {visual_index + 1}: {len(alternatives) + 1} sources -> {block[1]} tokens" for (visual_index, alternatives), block in zip(slot_sources, completed_blocks))
    logging.info("TokenFusion visual-token fusion complete: %s, then ran %d conditioning encode%s.", summary or "no Picture slots", len(output), "s" if len(output) != 1 else "")
    return output


def encode_token_fused_text(clip, text, images, visual_fusion_config, tokenize_source, visual_encoder_path="grid-deepstack"):
    clean_text = text
    biases = []
    if "(" in text and ")" in text:
        clean_text = ""
        for segment, strength in _contextual_token_weights(text):
            start_tokens = tokenize_source(clean_text, images[0])
            key = next(iter(start_tokens))
            start = len(start_tokens[key][0])
            clean_text += segment
            end_tokens = tokenize_source(clean_text, images[0])
            end = len(end_tokens[key][0])
            if strength != 1.0 and end > start:
                if not math.isfinite(strength):
                    raise ValueError("Contextual prompt weights must be finite.")
                biases.append((start, end, float(strength)))
    token_sources = [tokenize_source(clean_text, image) for image in images]
    conditioning = encode_token_fused_visual_sources(clip, token_sources, visual_fusion_config, visual_encoder_path=visual_encoder_path)
    if biases:
        token_list = token_sources[0][next(iter(token_sources[0]))][0]
        for tensor, _ in conditioning:
            mapping = build_token_to_conditioning_map(token_list, tensor, qwen_image21=is_qwen_image21_text_encoder(clip))
            for start_token, end_token, strength in biases:
                if start_token >= len(mapping):
                    continue
                start = mapping[start_token][0]
                end = mapping[min(end_token - 1, len(mapping) - 1)][1]
                if 0 <= start < end:
                    tensor[:, start:end, :] *= strength
    return conditioning, token_sources


def execute_token_fusion_visual_conditioning(clip, prompt, images, visual_fusion_config, vlm_resolution, system_prompt=None, multiplier=1.0, skip_template=True):
    processed = [prepare_vlm_image(image, vlm_resolution) for image in images]
    prepared_prompt, _ = prepare_image_placeholder_prompt(prompt, image_count=len(processed), fusion_active=True, context="TokenFusion")
    if not any(tag in prepared_prompt for tag in ("<|image_pad|>", "<|image|>", "<|vision_start|>")):
        prepared_prompt = VISION_BLOCK + prepared_prompt
    minimax_h3 = is_minimax_h3_text_encoder(clip)
    if is_qwen_image21_text_encoder(clip):
        full_prompt = format_qwen_image21_prompt(prepared_prompt, system_prompt)
    elif is_flux3_text_encoder(clip):
        full_prompt = format_flux3_prompt(prepared_prompt, system_prompt)
    elif is_moss_image_text_encoder(clip):
        full_prompt = format_moss_image_prompt(prepared_prompt, system_prompt)
    elif system_prompt is None:
        full_prompt = prepared_prompt
    elif minimax_h3:
        full_prompt = format_minimax_h3_prompt(prepared_prompt, system_prompt)
    else:
        full_prompt = f"<|im_start|>user\n<|im_end|>\n<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prepared_prompt}<|im_end|>\n<|im_start|>assistant\n"

    def tokenize_source(text, image):
        if minimax_h3:
            return tokenize_minimax_h3_prompt(clip, text, [image])
        kwargs = {"skip_template": True} if skip_template else {}
        if is_qwen_image21_text_encoder(clip):
            kwargs["keep_vision"] = True
        return clip.tokenize(text, images=[image], **kwargs)

    conditioning, token_sources = encode_token_fused_text(clip, full_prompt, processed, visual_fusion_config, tokenize_source, visual_fusion_config.get("visual_encoder_path", "grid-deepstack"))
    if multiplier != 1.0:
        for tensor, metadata in conditioning:
            tensor *= multiplier
            pooled = metadata.get("pooled_output")
            if pooled is not None:
                metadata["pooled_output"] = pooled * multiplier
    return conditioning, token_sources


# =====================================================================
# Visual embedding exports contain one complete prompt-reloadable visual block:
# the native vision-start input vector, expanded visual input vectors, and the
# native vision-end input vector. They never contain template or prompt text.
def save_blended_visual_embeddings(blended_vis_all_batches: list, visual_fusion_config: dict, embedding_key: str = "qwen3vl_8b", prune_info: tuple[int, int] | None = None) -> None:
    """
    Saves complete visual prompt blocks as standalone Core embeddings.

    The input blocks contain vision-start, expanded visual rows, and vision-end.
    They contain no surrounding prompt or template text. Core's `embedding:`
    loader receives the contiguous block under the active VLM embedding key.

    Parameters:
        blended_vis_all_batches: List of 2D torch.Tensor representing the
                                   visual blocks across the execution batches.
        visual_fusion_config: Dictionary containing target path options.
        embedding_key: The string identifier (e.g., 'qwen3vl_8b' or 'krea2_vlm')
                       required by the model checkpoint reader.
    """

    if not blended_vis_all_batches:
        raise ValueError("[save_blended_visual_embeddings] Cannot save empty visual token list.")

    # Stack batches into [B, max_vis_len, D] and move to CPU in float32 precision
    stacked_vis = torch.stack(blended_vis_all_batches, dim=0).to(device="cpu", dtype=torch.float32)

    # Squeeze batch dimension if B == 1 to keep it as a standard 2D embedding tensor
    if stacked_vis.shape[0] == 1:
        stacked_vis = stacked_vis.squeeze(0)

    save_name = visual_fusion_config.get("save_path", "blended_visual_embeds").strip()
    if not save_name.endswith(".safetensors"):
        save_name += ".safetensors"

    embed_paths = folder_paths.get_folder_paths("embeddings")
    if not embed_paths:
        raise ValueError("No ComfyUI embeddings directory is configured.")
    embeddings_dir = embed_paths[0]
    full_save_path = resolve_embedding_output_path(embeddings_dir, save_name)

    # State dict must contain exactly one layer matching the VLM's dynamic embedding_key
    state_dict = {embedding_key: stacked_vis.contiguous()}
    save_uel_embedding_safetensors(full_save_path, state_dict)
    prune_suffix = ""
    if prune_info is not None:
        from .minimax_h3_reference_media_helpers import _format_prune_delta

        prune_suffix = f" (VLM pruned visual tokens {_format_prune_delta(prune_info[0], prune_info[1])})"
    logging.info(f"[UC_VisualFusionConfig] Saved visual prompt block as {embedding_key} embedding to: {full_save_path}{prune_suffix}")


def save_uel_embedding_safetensors(target_path: str, state_dict: Mapping[str, torch.Tensor]) -> None:
    """Atomically write embedding tensors using UnifiedEfficientLoader batch saving."""
    with atomic_uel_writer(target_path) as writer:
        writer.write_batch([(k, v.contiguous()) for k, v in state_dict.items()])


def _visual_token_embedding_blocks(clip, tokens, device: str, cache=None) -> list[dict]:
    """Return validated Qwen image and MiniMax H3 video visual blocks."""
    if cache is not None:
        clip.load_model(tokens)
    cond_stage = clip.cond_stage_model
    clip_model = getattr(cond_stage, cond_stage.clip)
    key_name = next(iter(tokens))
    token_batches = tokens[key_name]
    tokens_only = [[token[0] for token in batch] for batch in token_batches]
    embeds, _, _, embeds_info = clip_model.process_tokens(tokens_only, device)
    visual_entries = [entry for entry in embeds_info if entry["type"] == "image"]
    image_positions = [index for index, token in enumerate(tokens_only[0]) if isinstance(token, dict) and token.get("type") == "image"]
    if len(image_positions) != len(visual_entries):
        raise ValueError("Visual embedding export could not map image placeholders to expanded visual spans.")

    blocks = []
    for visual_index, visual in enumerate(visual_entries):
        placeholder = image_positions[visual_index]
        if placeholder == 0 or placeholder + 1 >= len(tokens_only[0]):
            raise ValueError("Visual embedding export found an unframed image placeholder.")
        if (tokens_only[0][placeholder - 1], tokens_only[0][placeholder + 1]) not in {(151652, 151653), (248053, 248054)}:
            raise ValueError("Visual embedding export requires Qwen vision-start and vision-end tokens.")

        start = visual["index"]
        end = start + visual["size"]
        if start <= 0 or end >= embeds.shape[1]:
            raise ValueError("Visual embedding export found an incomplete expanded visual block.")
        extra = visual.get("extra")
        grid_val = extra.get("grid") if isinstance(extra, dict) else extra
        patch_grid = None
        if grid_val is not None:
            vals = grid_val.reshape(-1).tolist() if torch.is_tensor(grid_val) else (list(grid_val) if isinstance(grid_val, (list, tuple)) else [])
            if len(vals) >= 3:
                patch_grid = (int(vals[-2]), int(vals[-1]))
        blocks.append({"interior": embeds[:, start:end, :], "block": embeds[:, start - 1:end + 1, :], "is_video": bool(isinstance(tokens_only[0][placeholder], dict) and tokens_only[0][placeholder].get("minimax_video_block", False)), "grid": patch_grid})
    return blocks


def _raw_visual_token_embeddings(clip, tokens, device: str, visual_index: int = 0) -> torch.Tensor:
    """Return one expanded visual input-embedding span from a source sequence."""
    blocks = _visual_token_embedding_blocks(clip, tokens, device)
    if not 0 <= visual_index < len(blocks):
        raise ValueError("Visual embedding export could not locate the requested visual token span.")
    return blocks[visual_index]["interior"]


def save_source_visual_embeddings(clip, tokens, visual_fusion_config: dict, embedding_key: str, device: str, visual_indices: list[int] | None = None, include_video_blocks: bool = False, combine_video_blocks: bool = False, output_index_offset: int = 0, cache=None, vlm_specs: list[tuple[str, int, list[int] | None]] | None = None, vlm_keeps: list[torch.Tensor | None] | None = None) -> None:
    """Save selected unfused image blocks and, optionally, one MiniMax H3 video sequence."""
    blocks = _visual_token_embedding_blocks(clip, tokens, device, cache=cache)
    block_keeps: list[torch.Tensor | None] = [None] * len(blocks)
    if vlm_specs is not None and vlm_keeps is not None and any(k is not None for k in vlm_keeps):
        if any(b.get("grid") is None for b in blocks):
            raise ValueError("Pruned visual embedding export requires Qwen3-VL visual grid metadata.")
        from .minimax_h3_reference_media_helpers import compute_vlm_vision_block_keeps

        block_keeps, _ = compute_vlm_vision_block_keeps(vlm_specs, vlm_keeps, [b["grid"] for b in blocks])

    def _slice_block(visual_index: int) -> tuple[torch.Tensor, tuple[int, int] | None]:
        blk = blocks[visual_index]
        keep_1d = block_keeps[visual_index] if visual_index < len(block_keeps) else None
        if keep_1d is None:
            return blk["block"], None
        interior = blk["interior"]
        if int(keep_1d.numel()) != int(interior.shape[1]):
            raise ValueError(f"Pruned visual export mask length {keep_1d.numel()} does not match block length {interior.shape[1]}.")
        kept = interior[:, keep_1d.to(device=interior.device, dtype=torch.bool), :]
        return torch.cat([blk["block"][:, :1, :], kept, blk["block"][:, -1:, :]], dim=1), (int(interior.shape[1]), int(keep_1d.sum().item()))

    indices = [0] if visual_indices is None else list(visual_indices)
    if include_video_blocks:
        indices.extend(index for index, block in enumerate(blocks) if block["is_video"] and index not in indices)
    if combine_video_blocks:
        video_indices = [index for index in indices if blocks[index]["is_video"]]
        if not video_indices:
            return
        config = visual_fusion_config
        if output_index_offset:
            config = dict(visual_fusion_config)
            save_name = config.get("save_path", "blended_visual_embeds")
            stem, suffix = os.path.splitext(save_name)
            config["save_path"] = f"{stem}_{output_index_offset + 1}{suffix}"
        sliced_video = [_slice_block(index) for index in video_indices]
        any_pruned = any(info is not None for _, info in sliced_video)
        prune_info = None
        if any_pruned:
            total_in = sum(int(blocks[idx]["interior"].shape[1]) if info is None else info[0] for idx, (_, info) in zip(video_indices, sliced_video))
            total_kept = sum(int(blocks[idx]["interior"].shape[1]) if info is None else info[1] for idx, (_, info) in zip(video_indices, sliced_video))
            prune_info = (total_in, total_kept)
        batch_count = sliced_video[0][0].shape[0]
        save_blended_visual_embeddings([torch.cat([blk_t[batch] for blk_t, _ in sliced_video], dim=0).detach() for batch in range(batch_count)], config, embedding_key, **({"prune_info": prune_info} if prune_info is not None else {}))
        return
    for output_index, visual_index in enumerate(indices):
        if not 0 <= visual_index < len(blocks):
            raise ValueError("Visual embedding export could not locate the requested visual block.")
        visual_block, prune_info = _slice_block(visual_index)
        config = visual_fusion_config
        saved_index = output_index + output_index_offset
        if saved_index:
            config = dict(visual_fusion_config)
            save_name = config.get("save_path", "blended_visual_embeds")
            stem, suffix = os.path.splitext(save_name)
            config["save_path"] = f"{stem}_{saved_index + 1}{suffix}"
        save_blended_visual_embeddings([visual_block[batch].detach() for batch in range(visual_block.shape[0])], config, embedding_key, **({"prune_info": prune_info} if prune_info is not None else {}))


def resolve_embedding_output_path(embeddings_dir: str, file_name: str) -> str:
    """Resolve a relative output name and prove that it remains below embeddings_dir."""
    if not file_name or not file_name.strip():
        raise ValueError("Embedding file name cannot be empty.")
    relative = Path(file_name.strip())
    if relative.is_absolute():
        raise ValueError("Embedding file name must be relative to the embeddings directory.")
    root = Path(embeddings_dir).resolve()
    target = (root / relative).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError("Embedding output path escapes the embeddings directory.") from exc
    return str(target)


def evaluate_conditioning_consensus_blend(sequence_tensors: dict, pooled_tensors: dict, visual_fusion_config: dict = None, device: str = "cpu", visual_ranges: dict = None, embedding_key: str = "qwen3vl_8b", clip=None, tokens_dict: dict = None, visual_indices: dict = None, mask_cache: dict = None, visual_grids: dict = None, cache=None, export_source_keeps: Sequence[torch.Tensor | None] | None = None) -> tuple:
    """
    Decoupled blending engine focused entirely on isolated visual token spatial fusion.
    Saves the exact isolated visual tensor used in the fused conditioning when
    save_blended_embeds is configured.
    """

    if visual_fusion_config is None:
        visual_fusion_config = {"visual_fusion_method": "spatial-checkerboard", "visual_block_size": 2, "dither_ratio": 0.5, "seed": 0}

    visual_method = visual_fusion_config.get("visual_fusion_method", "spatial-checkerboard")
    if visual_method not in VISUAL_FUSION_METHODS:
        raise ValueError(f"Unsupported visual fusion method: {visual_method}")
    if visual_ranges is None:
        raise ValueError("Visual token ranges are required for visual fusion.")
    if visual_grids is None:
        raise ValueError("Visual token layout error: visual grids are required for fusion.")
    if mask_cache is None:
        mask_cache = {}

    active_keys = sorted(list(sequence_tensors.keys()))
    tensors_list = [sequence_tensors[k] for k in active_keys]
    if not tensors_list:
        return None, None

    B = tensors_list[0].shape[0]
    if any(key not in visual_grids for key in active_keys):
        raise ValueError("Visual token layout error: every fusion source requires a grid.")
    source_grids = [visual_grids[key] for key in active_keys]
    expected_visual_length = source_grids[0][0] * source_grids[0][1]
    if expected_visual_length <= 0 or any(visual_ranges.get(key, (0, 0)) == (0, 0) for key in active_keys):
        raise ValueError("Every visual fusion source must have a valid visual token range.")

    raw_visual_blocks = None
    if visual_fusion_config.get("save_blended_embeds", False):
        if clip is None or tokens_dict is None:
            raise ValueError("Saving visual embeddings requires the text encoder and source tokens.")
        raw_visual_blocks = []
        for key in active_keys:
            blocks = _visual_token_embedding_blocks(clip, tokens_dict[key], device, cache=cache)
            visual_index = (visual_indices or {}).get(key, 0)
            if not 0 <= visual_index < len(blocks):
                raise ValueError("Visual embedding export could not locate the requested fused visual block.")
            raw_visual_blocks.append(blocks[visual_index])

    C_blended_list = []
    for b in range(B):
        batch_tensors_dict = {k: sequence_tensors[k][b].to(device=device) for k in active_keys}
        ref_key = active_keys[0]

        prefixes = {}
        visuals = {}
        suffixes = {}

        for k in active_keys:
            t = batch_tensors_dict[k]
            v_start, v_end = visual_ranges[k]
            prefixes[k] = t[:v_start, :]
            visuals[k] = t[v_start:v_end, :]
            suffixes[k] = t[v_end:, :]

        sources = [visuals[key] for key in active_keys]
        blended_vis_2d = fuse_visual_token_sources(sources, visual_fusion_config, device, mask_cache, expected_visual_length, source_grids, cache=cache)
        # Surrounding text (prefixes & suffixes) are kept 100% pure from the reference pass
        blended_prefix = prefixes[ref_key]
        blended_suffix = suffixes[ref_key]

        # Stitch segments back together
        C_blended_list.append(torch.cat([blended_prefix, blended_vis_2d, blended_suffix], dim=0))

    C_blended = torch.stack(C_blended_list, dim=0).to(dtype=tensors_list[0].dtype, device=tensors_list[0].device)

    if visual_fusion_config.get("save_blended_embeds", False):
        reference_block = raw_visual_blocks[0]["block"]
        if any(source["block"].shape != reference_block.shape or not torch.equal(source["block"][:, :1, :], reference_block[:, :1, :]) or not torch.equal(source["block"][:, -1:, :], reference_block[:, -1:, :]) for source in raw_visual_blocks[1:]):
            raise ValueError("Visual embedding export requires matching Qwen vision block boundaries.")
        keep_1d = None
        prune_info = None
        if export_source_keeps:
            from .minimax_h3_reference_media_helpers import combine_vlm_image_keep_masks

            raw_grid = raw_visual_blocks[0].get("grid")
            export_grid = (raw_grid[0] // 2, raw_grid[1] // 2) if raw_grid is not None and (raw_grid[0] // 2) * (raw_grid[1] // 2) == expected_visual_length else source_grids[0]
            keep_1d = combine_vlm_image_keep_masks(export_source_keeps, export_grid)
            if keep_1d is not None:
                if int(keep_1d.numel()) != int(expected_visual_length):
                    raise ValueError(f"Pruned visual export mask length {keep_1d.numel()} does not match fused block length {expected_visual_length}.")
                prune_info = (int(expected_visual_length), int(keep_1d.sum().item()))
        exported_batches = []
        for batch in range(reference_block.shape[0]):
            fused_interior = fuse_visual_token_sources([source["interior"][batch] for source in raw_visual_blocks], visual_fusion_config, device, mask_cache, expected_visual_length, source_grids, cache=cache)
            if keep_1d is not None:
                fused_interior = fused_interior[keep_1d.to(device=fused_interior.device)]
            exported_batches.append(torch.cat([reference_block[batch, :1, :], fused_interior, reference_block[batch, -1:, :]], dim=0).detach())
        save_blended_visual_embeddings(
            exported_batches,
            visual_fusion_config,
            embedding_key,
            **({
                "prune_info": prune_info
            } if prune_info is not None else {}),
        )

    # Pooled output is kept pure from reference pass since text is identical
    ref_key = active_keys[0]
    P_blended = pooled_tensors.get(ref_key, None)

    return C_blended, P_blended


POWER_BLEND_PRESET = {"method": "consensus", "type": "median", "align": "similarity", "alignment_threshold": 0.9, "thresh": 0.75, "alpha": 8.0, "beta": 0.0, "norm": True, "scale": 1.0, "dsc": True, "soft_comfort": False}

CONSENSUS_BLEND_PRESETS = {
    "baseline": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 2.0,
        "thresh": 0.0,
        "beta": 0.0,
        "scale": 1.0,
        "norm": False,
        "dsc": False,
        "soft_comfort": False
    },
    "high_clarity": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 3.0,
        "thresh": 0.3,
        "beta": 0.0,
        "scale": 1.0,
        "norm": False,
        "dsc": False,
        "soft_comfort": False
    },
    "smooth": {
        "method": "consensus",
        "type": "mean",
        "align": "similarity",
        "alpha": 1.5,
        "thresh": 0.0,
        "beta": 0.0,
        "scale": 1.0,
        "norm": False,
        "dsc": False,
        "soft_comfort": False
    },
    "varied_merge": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 2.0,
        "thresh": 0.0,
        "beta": 0.0,
        "scale": 0.7,
        "norm": True,
        "dsc": False,
        "soft_comfort": False
    },
    "diverse_concept": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 2.0,
        "thresh": 0.0,
        "beta": 1.0,
        "scale": 0.7,
        "norm": True,
        "dsc": False,
        "soft_comfort": False
    },
    "high_diversity_concept": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 2.0,
        "thresh": 0.0,
        "beta": 2.0,
        "scale": 0.7,
        "norm": True,
        "dsc": False,
        "soft_comfort": False
    },
    "dsc_baseline": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 2.0,
        "thresh": 0.0,
        "beta": 0.0,
        "scale": 1.0,
        "norm": False,
        "dsc": True,
        "soft_comfort": True
    },
    "dsc_high_clarity": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 4.0,
        "thresh": 0.3,
        "beta": 0.0,
        "scale": 1.0,
        "norm": False,
        "dsc": True,
        "soft_comfort": True
    },
    "dsc_smooth": {
        "method": "consensus",
        "type": "mean",
        "align": "similarity",
        "alpha": 1.0,
        "thresh": 0.0,
        "beta": 0.0,
        "scale": 1.0,
        "norm": False,
        "dsc": True,
        "soft_comfort": True
    },
    "dsc_varied_merge": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 2.5,
        "thresh": 0.0,
        "beta": 0.0,
        "scale": 0.7,
        "norm": True,
        "dsc": True,
        "soft_comfort": True
    },
    "dsc_diverse_concept": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 2.0,
        "thresh": 0.0,
        "beta": 1.5,
        "scale": 0.7,
        "norm": True,
        "dsc": True,
        "soft_comfort": True
    },
    "dsc_high_diversity_concept": {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alpha": 2.0,
        "thresh": 0.0,
        "beta": 3.0,
        "scale": 0.7,
        "norm": True,
        "dsc": True,
        "soft_comfort": True
    },
    "power_blend": POWER_BLEND_PRESET,
}


def resolve_consensus_blend_settings(blend_config):
    if not isinstance(blend_config, dict):
        raise ValueError("Consensus configuration must be a TEXT_BLEND_CONFIG value.")
    preset = blend_config.get("blend_preset", "baseline")
    settings = {
        "blend_preset": preset,
        "blend_method": blend_config.get("blend_method", "consensus"),
        "consensus_type": blend_config.get("consensus_type", "median"),
        "alignment_method": blend_config.get("alignment_method", "similarity"),
        "alignment_threshold": float(blend_config.get("alignment_threshold", 0.4)),
        "similarity_threshold": float(blend_config.get("similarity_threshold", 0.0)),
        "power_alpha": float(blend_config.get("power_alpha", 2.0)),
        "diversity_beta": float(blend_config.get("diversity_beta", 0.0)),
        "rescale_norm": bool(blend_config.get("rescale_norm", True)),
        "global_scale": float(blend_config.get("global_scale", 1.0)),
        "dynamic_similarity_contrast": False,
        "soft_comfort_bandpass": False,
        "position_weight": float(blend_config.get("position_weight", 0.0)),
        "preserve_common_prefix": bool(blend_config.get("preserve_common_prefix", False)),
    }
    if not 0.0 <= settings["position_weight"] <= 1.0:
        raise ValueError("Position weight must be between 0.0 and 1.0.")
    if preset in CONSENSUS_BLEND_PRESETS:
        selected = CONSENSUS_BLEND_PRESETS[preset]
        settings.update(
            blend_method=selected["method"],
            consensus_type=selected["type"],
            alignment_method=selected["align"],
            alignment_threshold=float(selected.get("alignment_threshold", settings["alignment_threshold"])),
            similarity_threshold=float(selected["thresh"]),
            power_alpha=float(selected["alpha"]),
            diversity_beta=float(selected["beta"]),
            rescale_norm=bool(selected["norm"]),
            dynamic_similarity_contrast=bool(selected.get("dsc", False)),
            soft_comfort_bandpass=bool(selected.get("soft_comfort", False)),
        )
        if settings["global_scale"] == 1.0:
            settings["global_scale"] = float(selected["scale"])
    elif preset == "custom":
        settings["dynamic_similarity_contrast"] = bool(blend_config.get("dynamic_similarity_contrast", False))
        settings["soft_comfort_bandpass"] = bool(blend_config.get("soft_comfort_bandpass", False))
    elif preset != "off":
        raise ValueError(f"Unsupported consensus blend preset: {preset}")
    return settings


def _common_conditioning_prefix_length(tensors, rtol=1e-5, atol=1e-6):
    """Return the longest leading token span numerically shared by every [tokens, dims] tensor."""
    if not tensors:
        return 0
    limit = min(tensor.shape[0] for tensor in tensors)
    if limit == 0:
        return 0
    reference = tensors[0][:limit]
    common = torch.ones(limit, dtype=torch.bool, device=reference.device)
    for tensor in tensors[1:]:
        common &= torch.isclose(reference, tensor[:limit], rtol=rtol, atol=atol).all(dim=-1)
    mismatch = (~common).nonzero(as_tuple=False)
    return int(mismatch[0].item()) if mismatch.numel() else limit


def _position_biased_similarity_scores(similarities, position_weight):
    """Blend cosine scores with a narrowing Gaussian over normalized sequence positions."""
    weight = float(position_weight)
    if weight <= 0.0:
        return similarities
    n_ref, n_source = similarities.shape
    ref_positions = torch.linspace(0.0, 1.0, n_ref, device=similarities.device, dtype=torch.float32)
    source_positions = torch.linspace(0.0, 1.0, n_source, device=similarities.device, dtype=torch.float32)
    distance = ref_positions[:, None] - source_positions[None, :]
    sigma = max(1.0 - min(weight, 1.0), 1.0 / max(n_ref, n_source, 1))
    affinity = torch.exp(-0.5 * (distance / sigma)**2).to(similarities)
    return similarities * (1.0 - weight) + affinity * weight


def blend_text_vectors(sequence_tensors: dict, blend_config: dict, pooled_tensors: dict = None, device=None, compute_dtype=None) -> tuple:
    """
    Consensus-Weighted Blending math engine for language space sequences and pooled embeddings.
    Used ONLY post-encoder inside UC_ConditioningConsensusBlend.
    """
    active_keys = sorted(list(sequence_tensors.keys()))
    if not active_keys:
        raise ValueError("At least one sequence tensor is required.")
    tensors_list = [sequence_tensors[k] for k in active_keys]
    if any(t.ndim != 3 for t in tensors_list):
        raise ValueError("Every sequence tensor must have [batch, tokens, channels] shape.")
    if len({(t.shape[0], t.shape[2]) for t in tensors_list}) != 1:
        raise ValueError("All sequence tensors must have matching batch and channel dimensions.")
    if device is None:
        device = tensors_list[0].device
    if compute_dtype is None:
        compute_dtype = tensors_list[0].dtype

    B = tensors_list[0].shape[0]
    D = tensors_list[0].shape[2]

    settings = resolve_consensus_blend_settings(blend_config)
    blend_preset = settings["blend_preset"]
    if blend_preset == "off":
        first_pooled = pooled_tensors.get(active_keys[0]) if pooled_tensors else None
        return tensors_list[0], first_pooled
    blend_method = settings["blend_method"]
    consensus_type = settings["consensus_type"]
    alignment_method = settings["alignment_method"]
    alignment_threshold = settings["alignment_threshold"]
    similarity_threshold = settings["similarity_threshold"]
    power_alpha = settings["power_alpha"]
    diversity_beta = settings["diversity_beta"]
    rescale_norm = settings["rescale_norm"]
    global_scale = settings["global_scale"]
    dsc_enabled = settings["dynamic_similarity_contrast"]
    soft_comfort_enabled = settings["soft_comfort_bandpass"]
    position_weight = settings["position_weight"]
    preserve_common_prefix = settings["preserve_common_prefix"]

    C_blended_list = []
    for b in range(B):
        batch_tensors = [comfy.model_management.cast_to_device(t[b], device, compute_dtype) for t in tensors_list]
        prefix_length = _common_conditioning_prefix_length(batch_tensors) if preserve_common_prefix else 0
        preserved_prefix = batch_tensors[0][:prefix_length]
        if prefix_length:
            batch_tensors = [tensor[prefix_length:] for tensor in batch_tensors]
        if all(tensor.shape[0] == 0 for tensor in batch_tensors):
            C_blended_list.append(preserved_prefix)
            continue

        if blend_method == "linear":
            max_len = max(t.shape[0] for t in batch_tensors)
            padded = []
            for t in batch_tensors:
                if t.shape[0] < max_len:
                    padding = t.new_zeros((max_len - t.shape[0], D))
                    t = torch.cat([t, padding], dim=0)
                padded.append(t)
            stacked = torch.stack(padded, dim=0)
            merged_seq = torch.mean(stacked, dim=0)
            if global_scale != 1.0:
                merged_seq *= global_scale
            C_blended_list.append(torch.cat([preserved_prefix, merged_seq], dim=0))
            continue

        if alignment_method == "similarity":
            ref_idx = max(range(len(batch_tensors)), key=lambda idx: batch_tensors[idx].shape[0])
            ref_tensor = batch_tensors[ref_idx]
            N_ref = ref_tensor.shape[0]

            ref_norm = torch.nn.functional.normalize(ref_tensor, p=2, dim=1)
            aligned_groups = [[] for _ in range(N_ref)]

            for idx, t in enumerate(batch_tensors):
                N_k = t.shape[0]
                if idx == ref_idx:
                    for i in range(N_ref):
                        aligned_groups[i].append(t[i])
                    continue

                t_norm = torch.nn.functional.normalize(t, p=2, dim=1)
                sim_matrix = torch.mm(ref_norm, t_norm.t())

                matched_tk_idx = [-1] * N_ref
                sim_matrix_tmp = sim_matrix.clone()
                if position_weight > 0.0:
                    sim_matrix_tmp = _position_biased_similarity_scores(sim_matrix_tmp, position_weight)
                    sim_matrix_tmp = sim_matrix_tmp.masked_fill(sim_matrix < alignment_threshold, -100.0)

                for _ in range(min(N_ref, N_k)):
                    flat_idx = torch.argmax(sim_matrix_tmp)
                    max_val = sim_matrix_tmp.flatten()[flat_idx].item()

                    if (position_weight == 0.0 and max_val < alignment_threshold) or max_val <= -100.0:
                        break

                    r_idx = flat_idx // N_k
                    c_idx = flat_idx % N_k

                    matched_tk_idx[r_idx.item()] = c_idx.item()

                    sim_matrix_tmp[r_idx, :] = -100.0
                    sim_matrix_tmp[:, c_idx] = -100.0

                for r_idx in range(N_ref):
                    matched_c = matched_tk_idx[r_idx]
                    if matched_c != -1:
                        aligned_groups[r_idx].append(t[matched_c])

            merged_seq = ref_tensor.new_zeros((N_ref, D))
            for r_idx in range(N_ref):
                row_tensors = aligned_groups[r_idx]
                if not row_tensors:
                    continue
                stacked = torch.stack(row_tensors, dim=0)

                if consensus_type == "median":
                    consensus = torch.median(stacked, dim=0).values
                else:
                    consensus = torch.mean(stacked, dim=0)

                stacked_norm = torch.nn.functional.normalize(stacked, p=2, dim=1, eps=1e-8)
                consensus_norm = torch.nn.functional.normalize(consensus, p=2, dim=0, eps=1e-8)
                similarities = torch.mv(stacked_norm, consensus_norm)

                if dsc_enabled:
                    min_sim = similarities.min()
                    max_sim = similarities.max()
                    if max_sim > min_sim:
                        stretched_sims = 0.7 + 0.3 * (similarities - min_sim) / (max_sim - min_sim + 1e-8)
                    else:
                        stretched_sims = similarities
                else:
                    stretched_sims = similarities

                row_weights = torch.zeros_like(similarities)
                mask = similarities >= similarity_threshold

                if mask.any():
                    if diversity_beta > 0.0:
                        distance_base = 1.5 if soft_comfort_enabled else 1.001
                        safe_sims = stretched_sims[mask].clamp(min=0.0, max=1.0)
                        row_weights[mask] = torch.pow(safe_sims, power_alpha) * torch.pow((distance_base - safe_sims).clamp(min=0.0), diversity_beta)
                    else:
                        row_weights[mask] = torch.pow(stretched_sims[mask].clamp(min=0.0), power_alpha)
                    w_sum = row_weights.sum()
                    if w_sum > 0:
                        row_weights /= w_sum
                    else:
                        row_weights = torch.ones_like(similarities) / len(similarities)
                else:
                    row_weights = torch.ones_like(similarities) / len(similarities)

                merged_vec = (stacked * row_weights.unsqueeze(1)).sum(dim=0)

                if rescale_norm:
                    avg_norm = torch.norm(stacked, p=2, dim=1).mean()
                    merged_norm = torch.norm(merged_vec, p=2)
                    if merged_norm > 0:
                        merged_vec = (merged_vec / merged_norm) * avg_norm

                if global_scale != 1.0:
                    merged_vec *= global_scale
                merged_seq[r_idx] = merged_vec
            C_blended_list.append(torch.cat([preserved_prefix, merged_seq], dim=0))
        else:
            # Index-Based Sequential Matching
            max_len = max(t.shape[0] for t in batch_tensors)
            merged_seq = batch_tensors[0].new_zeros((max_len, D))
            for i in range(max_len):
                row_tensors = []
                for t in batch_tensors:
                    if t.shape[0] > i:
                        row_tensors.append(t[i])
                if not row_tensors:
                    continue
                stacked = torch.stack(row_tensors, dim=0)

                if consensus_type == "median":
                    consensus = torch.median(stacked, dim=0).values
                else:
                    consensus = torch.mean(stacked, dim=0)

                stacked_norm = torch.nn.functional.normalize(stacked, p=2, dim=1, eps=1e-8)
                consensus_norm = torch.nn.functional.normalize(consensus, p=2, dim=0, eps=1e-8)
                similarities = torch.mv(stacked_norm, consensus_norm)

                row_weights = torch.zeros_like(similarities)
                mask = similarities >= similarity_threshold

                if mask.any():
                    if diversity_beta > 0.0:
                        safe_sims = similarities[mask].clamp(min=0.0, max=1.0)
                        row_weights[mask] = torch.pow(safe_sims, power_alpha) * torch.pow((1.001 - safe_sims).clamp(min=0.0), diversity_beta)
                    else:
                        row_weights[mask] = torch.pow(similarities[mask].clamp(min=0.0), power_alpha)
                    w_sum = row_weights.sum()
                    if w_sum > 0:
                        row_weights /= w_sum
                    else:
                        row_weights = torch.ones_like(similarities) / len(similarities)
                else:
                    row_weights = torch.ones_like(similarities) / len(similarities)

                merged_vec = (stacked * row_weights.unsqueeze(1)).sum(dim=0)

                if rescale_norm:
                    avg_norm = torch.norm(stacked, p=2, dim=1).mean()
                    merged_norm = torch.norm(merged_vec, p=2)
                    if merged_norm > 0:
                        merged_vec = (merged_vec / merged_norm) * avg_norm

                if global_scale != 1.0:
                    merged_vec *= global_scale
                merged_seq[i] = merged_vec
            C_blended_list.append(torch.cat([preserved_prefix, merged_seq], dim=0))

    C_blended = comfy.model_management.cast_to_device(torch.stack(C_blended_list, dim=0), tensors_list[0].device, tensors_list[0].dtype)

    # Blend metadata pooled outputs
    P_blended = None
    if pooled_tensors and any(p is not None for p in pooled_tensors.values()):
        pooled_list_active = [pooled_tensors[k] for k in active_keys if pooled_tensors.get(k) is not None]
        pooled_reference = pooled_list_active[0]
        P_blended_batches = []
        for b in range(B):
            stacked_p = torch.stack([comfy.model_management.cast_to_device(pooled[b], device, compute_dtype) for pooled in pooled_list_active])
            if consensus_type == "median":
                consensus_p = torch.median(stacked_p, dim=0).values
            else:
                consensus_p = torch.mean(stacked_p, dim=0)

            if blend_method == "linear":
                merged_p = torch.mean(stacked_p, dim=0) * global_scale
                P_blended_batches.append(merged_p)
                continue

            stacked_p_norm = torch.nn.functional.normalize(stacked_p, p=2, dim=1, eps=1e-8)
            consensus_p_norm = torch.nn.functional.normalize(consensus_p, p=2, dim=0, eps=1e-8)
            similarities_p = torch.mv(stacked_p_norm, consensus_p_norm)

            weights_p = torch.zeros_like(similarities_p)
            mask_p = similarities_p >= similarity_threshold

            if mask_p.any():
                if diversity_beta > 0.0:
                    safe_sims = similarities_p[mask_p].clamp(min=0.0, max=1.0)
                    weights_p[mask_p] = torch.pow(safe_sims, power_alpha) * torch.pow((1.001 - safe_sims).clamp(min=0.0), diversity_beta)
                else:
                    weights_p[mask_p] = torch.pow(similarities_p[mask_p].clamp(min=0.0), power_alpha)
                w_sum_p = weights_p.sum()
                if w_sum_p > 0:
                    weights_p /= w_sum_p
                else:
                    weights_p = torch.ones_like(similarities_p) / len(similarities_p)
            else:
                weights_p = torch.ones_like(similarities_p) / len(similarities_p)

            merged_p = (stacked_p * weights_p.unsqueeze(1)).sum(dim=0)

            if rescale_norm:
                avg_norm_p = torch.norm(stacked_p, p=2, dim=1).mean()
                merged_p_norm = torch.norm(merged_p, p=2)
                if merged_p_norm > 0:
                    merged_p = (merged_p / merged_p_norm) * avg_norm_p

            if global_scale != 1.0:
                merged_p *= global_scale
            P_blended_batches.append(merged_p)
        P_blended = comfy.model_management.cast_to_device(torch.stack(P_blended_batches, dim=0), pooled_reference.device, pooled_reference.dtype)

    return C_blended, P_blended


def find_visual_token_range(tokens, cond_tensor, legacy_krea_spatial=False, minimax_token_tags=None, minimax_visual_index=None, qwen_image21=False) -> tuple:
    key_name = next(iter(tokens.keys()))
    token_list = tokens[key_name][0]
    if not any(is_image_token(token) for token in token_list):
        return 0, 0

    if minimax_token_tags is not None:
        if not torch.is_tensor(minimax_token_tags) or minimax_token_tags.ndim != 1 or minimax_token_tags.numel() != cond_tensor.shape[1]:
            raise ValueError("MiniMax H3 modality tags do not match the conditioning sequence length.")
        visual_positions = torch.nonzero(minimax_token_tags == 0).flatten().tolist()
        visual_blocks = []
        for position in visual_positions:
            if not visual_blocks or position != visual_blocks[-1][-1] + 1:
                visual_blocks.append([position])
            else:
                visual_blocks[-1].append(position)
        image_count = sum(is_image_token(token) for token in token_list)
        if len(visual_blocks) != image_count or any(len(block) < 3 for block in visual_blocks):
            raise ValueError("MiniMax H3 modality tags do not match the numbered visual blocks.")
        if minimax_visual_index is None:
            if len(visual_blocks) != 1:
                raise ValueError("MiniMax H3 visual fusion requires a selected visual block.")
            visual_block = visual_blocks[0]
        else:
            try:
                visual_block = visual_blocks[minimax_visual_index]
            except (IndexError, TypeError) as exc:
                raise ValueError("MiniMax H3 visual fusion selected an unavailable visual block.") from exc
        return visual_block[0] + 1, visual_block[-1]

    if legacy_krea_spatial and cond_tensor.shape[-1] == 12 * 2560:
        image_indices = [index for index, token in enumerate(token_list) if is_image_token(token)]
        if len(image_indices) != 1:
            raise ValueError("Legacy Krea2 spatial mapping requires exactly one image per encoder pass.")
        text_count = len(token_list) - 1
        visual_length = cond_tensor.shape[1] - text_count
        if visual_length <= 0:
            raise ValueError("Legacy Krea2 spatial mapping produced a non-positive visual span.")
        visual_start = image_indices[0]
        visual_end = visual_start + visual_length
        trailing_text = len(token_list) - image_indices[0] - 1
        if visual_end + trailing_text != cond_tensor.shape[1]:
            raise ValueError("Legacy Krea2 spatial mapping does not cover the conditioning sequence.")
        return visual_start, visual_end

    mapping = build_token_to_conditioning_map(token_list, cond_tensor, embedding_key=key_name, qwen_image21=qwen_image21)
    for i, t in enumerate(token_list):
        if is_image_token(t):
            return mapping[i][0], mapping[i][1]

    return 0, 0


def build_context_attention_bias(tokens: dict | None, cond_tensor: torch.Tensor, image_strength: float = 1.0, visual_ranges: dict | tuple | list | None = None) -> torch.Tensor | None:
    """Build additive context attention logit bias for visual tokens (e.g. MOSS-Image).

    Scales how much the diffusion model attends to the visual tokens encoded for reference image(s).
    image_strength == 1.0 returns None (no bias attached; standard attention).
    image_strength > 1.0 applies positive log-bias math.log(strength) to visual tokens.
    0.0 < image_strength < 1.0 applies negative log-bias to visual tokens.
    image_strength <= 0.0 applies a large negative logit bias (-100.0) so visual tokens are ignored.
    Text tokens always receive 0.0 logit bias.
    """
    if image_strength == 1.0:
        return None
    if not torch.is_tensor(cond_tensor) or cond_tensor.ndim < 2:
        return None

    seq_len = cond_tensor.shape[1]
    weight = math.log(max(image_strength, 1e-6)) if image_strength > 0.0 else -100.0

    # 1. Try raw token inspection matching ComfyUI Core's nodes_moss_image.py pattern
    if tokens and isinstance(tokens, dict):
        for key, batches in tokens.items():
            if not isinstance(batches, list) or not batches:
                continue
            key_rows: list[list[float]] = []
            key_has_image = False
            grid_failed = False
            for batch_idx, token_list in enumerate(batches):
                if not isinstance(token_list, (list, tuple)):
                    continue
                bias: list[float] = []
                batch_has_image = False
                for t in token_list:
                    if isinstance(t, (tuple, list)) and len(t) > 0 and isinstance(t[0], dict) and "data" in t[0]:
                        batch_has_image = True
                        try:
                            import comfy.text_encoders.qwen_vl

                            _, grid = comfy.text_encoders.qwen_vl.process_qwen2vl_images(t[0]["data"], patch_size=16)
                            if grid is None or getattr(grid, "ndim", 0) < 2 or grid.shape[0] < 1 or grid.shape[1] < 3:
                                raise ValueError(f"Malformed Qwen2VL image grid shape: {getattr(grid, 'shape', None)}")
                            token_count = int(grid[0, 1] * grid[0, 2]) // QWEN_VL_SPATIAL_MERGE_FACTOR
                            if token_count <= 0:
                                raise ValueError(f"Invalid Qwen2VL image token count: {token_count}")
                            bias.extend([weight] * token_count)
                        except Exception as exc:
                            logging.warning("build_context_attention_bias: malformed Qwen2VL image grid for key=%s batch=%d (%s); falling back to visual_ranges.", key, batch_idx, exc)
                            grid_failed = True
                            break
                    else:
                        bias.append(0.0)
                if grid_failed:
                    break
                if len(bias) == seq_len:
                    if batch_has_image:
                        key_has_image = True
                    key_rows.append(bias)
            if not grid_failed and key_has_image and key_rows:
                return torch.tensor(key_rows, dtype=torch.float32, device="cpu")

    # 2. Fallback to mapped visual ranges
    ranges = []
    if isinstance(visual_ranges, dict):
        ranges = list(visual_ranges.values())
    elif isinstance(visual_ranges, (list, tuple)):
        if len(visual_ranges) == 2 and isinstance(visual_ranges[0], int) and isinstance(visual_ranges[1], int):
            ranges = [visual_ranges]
        else:
            ranges = list(visual_ranges)

    if ranges:
        bias_tensor = torch.zeros((1, seq_len), dtype=torch.float32, device="cpu")
        has_range = False
        for r in ranges:
            if isinstance(r, (tuple, list)) and len(r) == 2:
                start, end = int(r[0]), int(r[1])
                if 0 <= start < end <= seq_len:
                    bias_tensor[:, start:end] = weight
                    has_range = True
        if has_range:
            return bias_tensor

    return None


def encode_embedding_classical_scaled_bias(clip, text, llama_template=None, visual_encoder_path="grid-deepstack", tokenize_callback=None, encode_callback=None, cache=None, **kwargs):
    if clip is None:
        raise RuntimeError("ERROR: clip input is invalid: None\n\nIf the clip is from a checkpoint loader node your checkpoint does not contain a valid clip or text encoder model.")

    def tokenize(value):
        if tokenize_callback is not None:
            return tokenize_callback(value)
        if is_qwen_image21_text_encoder(clip):
            return clip.tokenize(value, llama_template=llama_template, **{"keep_vision": True, **kwargs})
        return clip.tokenize(value, llama_template=llama_template, **kwargs)

    if "(" not in text or ")" not in text:
        tokens = tokenize(text)
        return encode_callback(tokens) if encode_callback is not None else _encode_scheduled_with_visual_path(clip, tokens, visual_encoder_path, cache=cache)

    clean_text = ""
    biases_to_apply = []
    for segment, strength in _contextual_token_weights(text):
        start_tokens = tokenize(clean_text)
        key_name = next(iter(start_tokens.keys()))
        start_count = len(start_tokens[key_name][0])
        clean_text += segment
        end_tokens = tokenize(clean_text)
        end_count = len(end_tokens[key_name][0])
        if strength != 1.0 and end_count > start_count:
            if not math.isfinite(strength):
                raise ValueError("Contextual prompt weights must be finite.")
            biases_to_apply.append({"start": start_count, "end": end_count, "strength": float(strength)})

    tokens = tokenize(clean_text)
    conditioning = encode_callback(tokens) if encode_callback is not None else _encode_scheduled_with_visual_path(clip, tokens, visual_encoder_path, cache=cache)

    if not biases_to_apply:
        return conditioning

    # Apply contextual vector scaling directly to each schedule. This is a
    # custom operation for modern encoders that disable Core prompt weights.
    new_conditioning = []

    for i in range(len(conditioning)):
        cond, cond_dict = conditioning[i]
        new_cond = cond.clone()

        key_name = next(iter(tokens.keys()))
        token_list = tokens[key_name][0]
        keep_rows = cond_dict.get("uc_ref_prune_text_rows") if isinstance(cond_dict, dict) else None
        mapping = build_token_to_conditioning_map(token_list, new_cond, qwen_image21=is_qwen_image21_text_encoder(clip), keep_rows=keep_rows)

        # Scale embeddings using mapped ranges
        for bias in biases_to_apply:
            strength = bias["strength"]

            # Map token indices to embedding indices
            t_start = bias["start"]
            t_end = bias["end"]

            if t_start >= len(mapping):
                continue

            start = mapping[t_start][0]
            end = mapping[min(t_end - 1, len(mapping) - 1)][1]

            if start < 0 or start >= end:
                continue

            new_cond[:, start:end, :] *= strength

        new_conditioning.append([new_cond, cond_dict.copy()])

    return new_conditioning


def strip_contextual_weight_syntax(text: str) -> str:
    """Return the exact clean text consumed by contextual vector scaling."""
    if "(" not in text or ")" not in text:
        return text
    return "".join(segment for segment, _ in _contextual_token_weights(text))


def _contextual_token_weights(text: str):
    """Parse weights with the same backslash escaping contract as Core's tokenizer."""
    return [(unescape_important(segment), weight) for segment, weight in token_weights(escape_important(text), 1.0)]


def load_vlm_image_tensor(path_str):
    if not path_str:
        return None
    normalized_path = resolve_contained_path(path_str, label="image_path")

    if not os.path.isfile(normalized_path):
        raise FileNotFoundError(f"Invalid image path: {path_str} (resolved to: {normalized_path})")

    img = node_helpers.pillow(Image.open, normalized_path)
    for i in ImageSequence.Iterator(img):
        i = node_helpers.pillow(ImageOps.exif_transpose, i)
        if i.mode == "I":
            i = i.point(lambda x: x * (1 / 65535))
        image = i.convert("RGB")
        image_np = np.array(image).astype(np.float32) / 255.0
        return torch.from_numpy(image_np)[
            None,
        ]  # Returns [1, H, W, C]


def krea2_user_content_span(ids):
    best_start, best_end = None, None
    for i in range(len(ids) - 2):
        if ids[i] == _QWEN_IM_START and ids[i + 1] == _QWEN_USER and ids[i + 2] == _QWEN_NL:
            start = i + 3
            end = start
            while end < len(ids) and ids[end] != _QWEN_IM_END:
                end += 1
            if end > start:  # prioritize non-empty block
                best_start, best_end = start, end
    if best_start is not None:
        return best_start, best_end
    for i in range(len(ids) - 2):
        if ids[i] == _QWEN_IM_START and ids[i + 1] == _QWEN_USER and ids[i + 2] == _QWEN_NL:
            start = i + 3
            end = start
            while end < len(ids) and ids[end] != _QWEN_IM_END:
                end += 1
            return start, end
    return None, None


def extract_and_flatten_images(image_inputs) -> tuple:
    """
    Extracts individual images from batched image tensors within the image_inputs dict.
    Returns:
        - raw_images: Dict mapping sequential index to a single image tensor of shape [1, H, W, C]
        - flat_images: List of individual image tensors
        - is_zero_indexed: Boolean indicating if the original keys started at 0
    """
    is_zero_indexed = False
    if image_inputs is not None:
        for k in image_inputs.keys():
            digits = re.findall(r"\d+", k)
            if digits and int(digits[0]) == 0:
                is_zero_indexed = True
                break

    flat_images = []
    if image_inputs is not None:
        # Sort keys numerically by their suffix to ensure correct sequential order
        def get_num(k):
            digits = re.findall(r"\d+", k)
            return int(digits[0]) if digits else 0

        sorted_keys = sorted(image_inputs.keys(), key=get_num)

        for k in sorted_keys:
            v = image_inputs[k]
            if v is not None:
                if isinstance(v, torch.Tensor) and len(v.shape) == 4:
                    # Shape is [B, H, W, C]. Slice into B individual tensors of [1, H, W, C]
                    for i in range(v.shape[0]):
                        flat_images.append(v[i:i + 1])
                elif isinstance(v, list):
                    # Handle lists of tensors if passed
                    for item in v:
                        if isinstance(item, torch.Tensor) and len(item.shape) == 4:
                            for i in range(item.shape[0]):
                                flat_images.append(item[i:i + 1])
                        elif isinstance(item, torch.Tensor):
                            flat_images.append(item)
                else:
                    flat_images.append(v)

    start_idx = 0 if is_zero_indexed else 1
    raw_images = {}
    for idx, img in enumerate(flat_images):
        raw_images[start_idx + idx] = img

    return raw_images, flat_images, is_zero_indexed


def extract_image_socket_batches(image_inputs) -> list[tuple[int, list]]:
    """Expand image batches while retaining each numbered input socket."""
    if not image_inputs:
        return []

    def socket_number(name):
        digits = re.findall(r"\d+", name)
        return int(digits[0]) if digits else 0

    socket_batches = []
    for name in sorted(image_inputs, key=socket_number):
        value = image_inputs[name]
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        expanded = []
        for tensor in values:
            if not torch.is_tensor(tensor) or tensor.ndim != 4:
                raise ValueError("Every visual input must be a BHWC IMAGE tensor.")
            expanded.extend(tensor[index:index + 1] for index in range(tensor.shape[0]))
        if expanded:
            socket_batches.append((socket_number(name), expanded))
    return socket_batches


def build_visual_consensus_batch_lanes(image_inputs):
    """Keep visual sources and index-aligned execution batches as separate axes."""
    if not image_inputs:
        return [], []

    sockets = [images for _, images in extract_image_socket_batches(image_inputs)]

    if not sockets:
        return [], []

    # A batch in the only connected socket is explicitly equivalent to the
    # same images connected as separate visual sources.
    if len(sockets) == 1:
        return [sockets[0]], list(sockets[0])

    non_singleton_lengths = {len(socket) for socket in sockets if len(socket) > 1}
    if len(non_singleton_lengths) > 1:
        lengths = ", ".join(str(len(socket)) for socket in sockets)
        raise ValueError(f"Visual input batch lengths must match or be 1 (got {lengths}).")

    lane_count = next(iter(non_singleton_lengths), 1)
    lanes = [[socket[0] if len(socket) == 1 else socket[lane] for socket in sockets] for lane in range(lane_count)]
    reference_images = [image for socket in sockets for image in socket]
    return lanes, reference_images


def blend_complete_conditionings(conditionings, blend_config):
    """Apply the same complete-conditioning contract as UC_ConditioningConsensusBlend."""
    if not conditionings:
        raise ValueError("Consensus requires at least one complete conditioning.")
    if len(conditionings) == 1:
        return conditionings[0]

    schedule_lengths = {len(conditioning) for conditioning in conditionings}
    if len(schedule_lengths) != 1:
        raise ValueError("All conditioning samples must have the same schedule length.")

    device = comfy.model_management.get_torch_device()
    compute_dtype = comfy.model_management.intermediate_dtype()
    blended = []
    for schedule_index in range(next(iter(schedule_lengths))):
        entries = [conditioning[schedule_index] for conditioning in conditionings]
        slots = [entry[1].get("image_slots") for entry in entries]
        if any(value is not None for value in slots):
            if any(value != slots[0] for value in slots[1:]) or len({entry[0].shape[1] for entry in entries}) != 1:
                raise ValueError("Consensus requires matching image_slots and sequence lengths; incompatible reference layouts cannot be blended.")
        sequence_tensors = {chr(97 + index): entry[0] for index, entry in enumerate(entries)}
        pooled_tensors = {chr(97 + index): entry[1].get("pooled_output") for index, entry in enumerate(entries)}
        tensor, pooled = blend_text_vectors(sequence_tensors, blend_config, pooled_tensors=pooled_tensors, device=device, compute_dtype=compute_dtype)

        layout_keys = {"attention_mask", "attention_mask_img_shape", "embeds_info", "minimax_token_tags", "pooled_output", "image_slots"}
        metadata_items = [entry[1] for entry in entries]
        common_keys = set.intersection(*(set(metadata) for metadata in metadata_items)) - layout_keys
        metadata = {}
        if slots[0] is not None:
            metadata["image_slots"] = list(slots[0])
        for key in common_keys:
            values = [item[key] for item in metadata_items]
            first = values[0]
            if torch.is_tensor(first):
                if all(torch.is_tensor(value) and value.shape == first.shape and torch.equal(value, first) for value in values[1:]):
                    metadata[key] = first
            elif all(value is first for value in values[1:]):
                metadata[key] = first
            elif isinstance(first, (str, int, float, bool, type(None))) and all(value == first for value in values[1:]):
                metadata[key] = first
        if pooled is not None:
            metadata["pooled_output"] = pooled
        reference_entry = max(entries, key=lambda entry: entry[0].shape[1])
        minimax_tags = reference_entry[1].get("minimax_token_tags")
        if minimax_tags is not None:
            if not torch.is_tensor(minimax_tags) or minimax_tags.numel() != tensor.shape[1]:
                raise ValueError("MiniMax H3 modality tags do not match the consensus sequence length.")
            metadata["minimax_token_tags"] = minimax_tags
        blended.append([tensor, metadata])
    return blended


def batch_complete_conditionings(conditionings):
    """Combine independent execution lanes without treating them as consensus samples."""
    if not conditionings:
        raise ValueError("At least one completed conditioning batch lane is required.")
    if len(conditionings) == 1:
        return conditionings[0]
    schedule_lengths = {len(conditioning) for conditioning in conditionings}
    if len(schedule_lengths) != 1:
        raise ValueError("All conditioning batch lanes must have the same schedule length.")

    batched = []
    for schedule_index in range(next(iter(schedule_lengths))):
        entries = [conditioning[schedule_index] for conditioning in conditionings]
        tensors = [entry[0] for entry in entries]
        if any(tensor.shape[1:] != tensors[0].shape[1:] for tensor in tensors[1:]):
            raise ValueError("Visual batch lanes produced incompatible conditioning shapes.")
        metadata_items = [entry[1] for entry in entries]
        metadata = {}
        common_keys = set.intersection(*(set(item) for item in metadata_items))
        for key in common_keys:
            values = [item[key] for item in metadata_items]
            first = values[0]
            if torch.is_tensor(first):
                if all(torch.is_tensor(value) and value.shape[1:] == first.shape[1:] for value in values[1:]):
                    metadata[key] = torch.cat(values, dim=0)
            elif all(value is first for value in values[1:]):
                metadata[key] = first
            elif isinstance(first, (str, int, float, bool, type(None))) and all(value == first for value in values[1:]):
                metadata[key] = first
        batched.append([torch.cat(tensors, dim=0), metadata])
    return batched


def _format_advanced_visual_consensus_prompt(prompt, system_prompt, qwen_image21=False, flux3=False, moss_image=False):
    if qwen_image21:
        return format_qwen_image21_prompt(prompt, system_prompt)
    if flux3:
        return format_flux3_prompt(prompt, system_prompt)
    if moss_image:
        return format_moss_image_prompt(prompt, system_prompt)
    if system_prompt:
        return f"<|im_start|>user\n<|im_end|>\n<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return f"<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def _encode_visual_consensus_source(clip, source_image, resolution, prompt, visual_encoder_path):
    processed = prepare_vlm_image(source_image, resolution)
    minimax_h3 = is_minimax_h3_text_encoder(clip)
    tokenize_callback = None
    encode_kwargs = {"images": [processed], "skip_template": True}
    if minimax_h3:
        tokenize_callback = lambda text: tokenize_minimax_h3_prompt(clip, text, [processed])
        encode_kwargs = {}
    conditioning = encode_embedding_classical_scaled_bias(clip, prompt, visual_encoder_path=visual_encoder_path, tokenize_callback=tokenize_callback, **encode_kwargs)
    if len(conditioning) != 1:
        raise ValueError("Visual consensus encoding requires one schedule entry.")
    tensor, metadata = conditioning[0]
    tokens = tokenize_minimax_h3_prompt(clip, prompt, [processed]) if minimax_h3 else clip.tokenize(prompt, images=[processed], skip_template=True, **({"keep_vision": True} if is_qwen_image21_text_encoder(clip) else {}))
    visual_range = find_visual_token_range(tokens, tensor, legacy_krea_spatial=visual_encoder_path == "legacy-flat", minimax_token_tags=metadata.get("minimax_token_tags"), qwen_image21=is_qwen_image21_text_encoder(clip))
    return {"conditioning": [[tensor, metadata]], "tensor": tensor, "metadata": metadata, "pooled": metadata.get("pooled_output"), "tokens": tokens, "visual_range": visual_range, "grid": visual_fusion_grid(processed, visual_range[1] - visual_range[0], visual_encoder_path == "legacy-flat"), "image": processed}


def _tokenize_visual_consensus_source(clip, source_image, resolution, prompt):
    processed = prepare_vlm_image(source_image, resolution)
    tokens = tokenize_minimax_h3_prompt(clip, prompt, [processed]) if is_minimax_h3_text_encoder(clip) else clip.tokenize(prompt, images=[processed], skip_template=True, **({"keep_vision": True} if is_qwen_image21_text_encoder(clip) else {}))
    return tokens


def _spatially_fuse_visual_consensus_sources(branches, visual_config, clip, allow_export, cache=None, export_source_keeps: Sequence[torch.Tensor | None] | None = None):
    keys = [chr(97 + index) for index in range(len(branches))]
    config = dict(visual_config)
    config["save_blended_embeds"] = bool(allow_export and config.get("save_blended_embeds", False))
    tensor, pooled = evaluate_conditioning_consensus_blend(
        {
            key: branch["tensor"]
            for key, branch in zip(keys, branches)
        },
        {
            key: branch["pooled"]
            for key, branch in zip(keys, branches) if branch["pooled"] is not None
        },
        visual_fusion_config=config,
        device=comfy.model_management.get_torch_device(),
        visual_ranges={
            key: branch["visual_range"]
            for key, branch in zip(keys, branches)
        },
        embedding_key=next(iter(branches[0]["tokens"])),
        clip=clip,
        tokens_dict={
            key: branch["tokens"]
            for key, branch in zip(keys, branches)
        },
        visual_indices={
            key: branch.get("raw_visual_index", 0)
            for key, branch in zip(keys, branches)
        },
        mask_cache={},
        visual_grids={
            key: branch["grid"]
            for key, branch in zip(keys, branches)
        },
        cache=cache,
        **({
            "export_source_keeps": export_source_keeps
        } if export_source_keeps else {}),
    )
    metadata = branches[0]["metadata"].copy()
    attention_mask = metadata.get("attention_mask")
    if torch.is_tensor(attention_mask) and attention_mask.shape[-1] != tensor.shape[1]:
        metadata.pop("attention_mask", None)
        metadata.pop("attention_mask_img_shape", None)
    if pooled is not None:
        metadata["pooled_output"] = pooled
    minimax_tags = metadata.get("minimax_token_tags")
    if minimax_tags is not None and (not torch.is_tensor(minimax_tags) or minimax_tags.numel() != tensor.shape[1]):
        raise ValueError("MiniMax H3 modality tags do not match the spatially fused sequence length.")
    return [[tensor, metadata]]


def execute_minimax_h3_vlm_guide(conditioning, clip, image, timestamp, vlm_resolution=384, cache=None, enable_caching="all"):
    if not is_minimax_h3_text_encoder(clip):
        raise ValueError("MiniMax H3 VLM Guide requires the qwen3vl_32b text encoder.")
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("MiniMax H3 guide timestamp must be finite nonnegative seconds.")
    if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError("MiniMax H3 VLM Guide requires exactly one BHWC image.")
    if cache is None:
        with H3EncoderCache(enable_caching) as invocation:
            return execute_minimax_h3_vlm_guide(conditioning, clip, image, timestamp, vlm_resolution, cache=invocation, enable_caching=enable_caching)
    clip = cache.prepare_clip(clip)
    guide = _encode_minimax_h3_image_guide(clip, image, timestamp, vlm_resolution, cache)
    return splice_conditioning(conditioning, guide)


def resolve_minimax_h3_frame_index(frame_index: int, conditioning=None, latent=None, fps: float = 24.0) -> float:
    """Resolve a zero-based frame index (0 is first, 1 is second, -1 is last) to timestamp seconds."""
    if isinstance(frame_index, bool) or not isinstance(frame_index, numbers.Integral):
        raise ValueError("MiniMax H3 frame index must be an integer.")
    frame_index = int(frame_index)

    frame_count = None
    if latent is not None:
        from .model_helpers import h3_pixel_frames_for_latent_steps, h3_video_from_latent

        video = h3_video_from_latent(latent)
        frame_count = h3_pixel_frames_for_latent_steps(video.shape[2])
    elif isinstance(conditioning, (tuple, list)) and conditioning and isinstance(conditioning[0], (tuple, list)) and len(conditioning[0]) > 1 and isinstance(conditioning[0][1], dict):
        frame_count = conditioning[0][1].get("minimax_frame_count")

    if frame_index < 0:
        if frame_count is None:
            raise ValueError(f"Negative frame index ({frame_index}) requires video frame count; connect latent or use conditioning with minimax_frame_count metadata.")
        resolved_frame = frame_count + frame_index
        if resolved_frame < 0:
            raise ValueError(f"Negative frame index ({frame_index}) is outside the video's {frame_count} frames.")
    else:
        resolved_frame = frame_index
        if frame_count is not None and resolved_frame >= frame_count:
            raise ValueError(f"Frame index ({frame_index}) is outside the video's {frame_count} frames.")

    return float(resolved_frame) / float(fps)


def execute_minimax_h3_vlm_frame_guide(conditioning, clip, image, frame_index, latent=None, vlm_resolution=384, cache=None, enable_caching="all"):
    timestamp = resolve_minimax_h3_frame_index(frame_index, conditioning=conditioning, latent=latent)
    return execute_minimax_h3_vlm_guide(conditioning, clip, image, timestamp, vlm_resolution=vlm_resolution, cache=cache, enable_caching=enable_caching)


def _encode_minimax_h3_image_guide(clip, image, timestamp, vlm_resolution, cache):
    prepared = prepare_vlm_image(image, vlm_resolution)
    entries = _minimax_h3_text_entries(clip, f"<{timestamp:.1f} seconds>")
    entries += _minimax_h3_visual_token_entries(clip, prepared)
    return _encode_minimax_h3_section(clip, {"qwen3vl_32b": [entries]}, "grid-deepstack", cache=cache, section_kind="guide", section_id="guide")


def encode_minimax_h3_ref_vlm(clip, media_type, media, vlm_resolution=384, reference_number=17):
    if not is_minimax_h3_text_encoder(clip):
        raise ValueError("MiniMax H3 Ref VLM requires the qwen3vl_32b text encoder.")
    if isinstance(reference_number, bool) or not isinstance(reference_number, numbers.Integral) or reference_number < 17:
        raise ValueError("MiniMax H3 Ref Qwen reference number must be at least 17.")
    with H3EncoderCache("disabled") as invocation:
        clip = invocation.prepare_clip(clip)
        if media_type == "image":
            prepared = prepare_vlm_image(media, vlm_resolution)
            entries = _minimax_h3_text_entries(clip, f"<Picture {reference_number}>: ")
            entries += _minimax_h3_visual_token_entries(clip, prepared)
            sections = _encode_minimax_h3_section(clip, {"qwen3vl_32b": [entries]}, "grid-deepstack", cache=invocation, section_kind="image", section_id="ref_vlm")
        elif media_type == "video":
            indices = list(range(0, media.shape[0], 12))
            frames = prepare_minimax_h3_vlm_video_frames(media[indices], vlm_resolution)
            tokens = clip.tokenize("", minimax_ref_items=[{"type": "video", "data": frames, "timestamps": [Fraction(index, 24) for index in indices]}])
            entries = _token_entries(tokens, "qwen3vl_32b")
            label = _minimax_h3_text_entries(clip, "<Video 1>: ")
            if [entry[0] for entry in entries[:len(label)]] != [entry[0] for entry in label]:
                raise ValueError("MiniMax H3 tokenizer returned an unexpected video prefix.")
            numbered = _minimax_h3_text_entries(clip, f"<Video {reference_number}>: ")
            numbered += entries[len(label):]
            sections = _encode_minimax_h3_section(clip, {"qwen3vl_32b": [numbered]}, "grid-deepstack", cache=invocation, section_kind="video", section_id="ref_vlm")
        else:
            raise ValueError("MiniMax H3 Ref VLM media must be image or video.")
    if len(sections) != 1:
        raise ValueError("MiniMax H3 Ref VLM requires one CLIP conditioning schedule.")
    embedding, metadata = sections[0]
    return embedding, metadata.get("minimax_token_tags")


def fuse_minimax_h3_ref_vlm_images(clip, images, vlm_resolution=384, reference_number=17):
    fused = None
    tags = None
    output_dtype = None
    for index, image in enumerate(images):
        embedding, image_tags = encode_minimax_h3_ref_vlm(clip, "image", image.unsqueeze(0), vlm_resolution, reference_number)
        if not torch.is_tensor(embedding) or not torch.is_tensor(image_tags):
            raise ValueError("MiniMax H3 Ref Qwen encoding must return embeddings and token tags.")
        if fused is None:
            output_dtype = embedding.dtype
            fused = embedding.detach().to(device="cpu", dtype=torch.float32).clone() if images.shape[0] > 1 else embedding
            tags = image_tags.detach().cpu().clone() if images.shape[0] > 1 else image_tags
        else:
            if embedding.shape != fused.shape or not torch.equal(image_tags.cpu(), tags):
                raise ValueError("MiniMax H3 Ref images must produce matching Qwen token layouts for fusion.")
            fused.lerp_(embedding.to(device="cpu", dtype=torch.float32), 1.0 / (index + 1))
    return fused.to(output_dtype), tags


def _encode_minimax_h3_section(clip, tokens, visual_path, cache, *, section_kind, section_id):
    return cache.encode_scheduled(clip, tokens, visual_path, lambda: _encode_scheduled_with_visual_path(clip, tokens, visual_path), section_kind=section_kind, section_id=section_id)


def _minimax_h3_stage0_prepare(item: dict, cache) -> dict:
    clip = item.get("clip")
    vae = item.get("vae")
    audio_vae = item.get("audio_vae")
    while isinstance(clip, (tuple, list)):
        clip = clip[0] if len(clip) > 0 else None
    while isinstance(vae, (tuple, list)):
        vae = vae[0] if len(vae) > 0 else None
    while isinstance(audio_vae, (tuple, list)):
        audio_vae = audio_vae[0] if len(audio_vae) > 0 else None
    width = item.get("width")
    height = item.get("height")
    length = item.get("length")
    first_frame = item.get("first_frame")
    last_frame = item.get("last_frame")
    reference_images = item.get("reference_images")
    fusion_images = item.get("fusion_images")
    visual_fusion_config = item.get("visual_fusion_config")
    multiplier = 1.0 if item.get("multiplier") is None else item.get("multiplier")
    ref_image_size = "match" if item.get("ref_image_size") is None else item.get("ref_image_size")
    media_config = item.get("media_config")
    while isinstance(media_config, (tuple, list)):
        media_config = media_config[0] if len(media_config) > 0 else None
    ref_video_size = (media_config or {}).get("ref_video_size") or item.get("ref_video_size") or "core"
    vlm_resolution = 384 if item.get("vlm_resolution") is None else item.get("vlm_resolution")
    vlm_video_resolution = 384 if item.get("vlm_video_resolution") is None else item.get("vlm_video_resolution")
    video = item.get("video")
    continuation_media = item.get("continuation_media")
    audio = item.get("audio")
    token_fusion = bool(item.get("token_fusion", False))

    _, flat_references, _ = extract_and_flatten_images(reference_images)
    _, flat_fusion_images, _ = extract_and_flatten_images(fusion_images)
    fusion_socket_batches = extract_image_socket_batches(fusion_images)

    explicit_tf = bool(item.get("temporal_fusion", False))
    raw_cfg_tf_mode = (media_config or {}).get("temporal_fusion_mode", "off") if isinstance(media_config, Mapping) else "off"
    cfg_tf_mode = str(raw_cfg_tf_mode or "off").strip().lower()
    if cfg_tf_mode in ("disabled", "none", "false"):
        cfg_tf_mode = "off"
    if cfg_tf_mode not in MINIMAX_H3_TEMPORAL_FUSION_MODES:
        raise ValueError(f"Unsupported MiniMax H3 temporal fusion mode: {cfg_tf_mode}")
    temporal_fusion = explicit_tf or (cfg_tf_mode != "off")
    temporal_token_fusion = bool(item.get("temporal_token_fusion", False)) if explicit_tf else (cfg_tf_mode == "token_fusion")
    cfg_text_blend = (media_config or {}).get("text_blend_config") if isinstance(media_config, Mapping) else None
    text_blend_config = item.get("text_blend_config") if item.get("text_blend_config") is not None else cfg_text_blend
    cfg_temp_vis = (media_config or {}).get("temporal_visual_fusion_config") if isinstance(media_config, Mapping) else None
    if cfg_temp_vis is not None:
        if not isinstance(cfg_temp_vis, Mapping):
            raise ValueError("MiniMax H3 temporal visual_fusion_config must be a mapping.")
        temporal_visual_config = dict(cfg_temp_vis)
    elif explicit_tf and not flat_fusion_images and visual_fusion_config is not None:
        temporal_visual_config = dict(visual_fusion_config)
    else:
        temporal_visual_config = {}
    keyframe_mode = first_frame is not None or last_frame is not None
    cont_media_type = continuation_media.get("media_type", "video+audio") if isinstance(continuation_media, Mapping) else "video+audio"
    if continuation_media is not None and cont_media_type != "audio only" and first_frame is not None:
        raise ValueError("MiniMax H3 Clip Continuation uses its saved tail frame 0. Disconnect first_frame.")
    if keyframe_mode and flat_references:
        raise ValueError("MiniMax H3 frame inputs cannot be combined with native reference images.")
    if keyframe_mode and video is not None:
        raise ValueError("MiniMax H3 frame inputs cannot be used with reference video.")
    native_reference_mode = bool(flat_references)
    if native_reference_mode and ref_image_size not in ("match", "max", "none"):
        raise ValueError(f"Unsupported MiniMax H3 reference image size: {ref_image_size}")

    config = dict(visual_fusion_config or {})
    visual_method = config.get("visual_fusion_method", "off")
    fusion_active = visual_method != "off" and bool(flat_fusion_images)
    base_vlm_count = (1 if first_frame is not None else 0) + (1 if last_frame is not None else 0) + len(flat_references)
    if fusion_active and keyframe_mode:
        if any(socket_number < 1 or socket_number > base_vlm_count for socket_number, _ in fusion_socket_batches):
            raise ValueError("MiniMax H3 frame fusion has a fusion image without a matching picture slot.")

    frame_vae_enabled = ref_image_size != "none"
    visual_sources = []
    if first_frame is not None:
        visual_sources.append(("first frame", first_frame))
    if last_frame is not None:
        visual_sources.append(("last frame", last_frame))
    visual_sources.extend((f"reference image {index}", image) for index, image in enumerate(flat_references, start=1))
    visual_sources.extend((f"fusion image {index}", image) for index, image in enumerate(flat_fusion_images, start=1))
    for label, image in visual_sources:
        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1 or image.shape[1] < 1 or image.shape[2] < 1 or image.shape[3] < 3:
            received = tuple(image.shape) if torch.is_tensor(image) else type(image).__name__
            raise ValueError(f"MiniMax H3 {label} must contain exactly one BHWC image with at least three channels (got {received}).")

    clip = cache.prepare_clip(clip)

    resolved_length = resolve_minimax_h3_length(length, prompt=item.get("prompt")) if int(length or 0) <= 0 else length
    latent, frame_count = minimax_h3_empty_av_latent(width, height, resolved_length)
    seg_ov, seg_pad = _extract_uc_segment_meta(length, video, audio)
    if seg_ov is not None:
        latent["uc_overlap_frames"] = seg_ov
    if seg_pad is not None:
        latent["uc_padded_frames"] = seg_pad
    picture_timestamps = []
    media_timestamp_format = None
    picture_structure = None
    default_single_visual = False
    video_fps = 2
    video_latent_mode = None
    video_latent_keyframes = 4
    video_reference_resolution = 256
    video_latent_fps = 2.0
    refine_steps = 100
    if media_config is not None:
        (picture_timestamps, media_timestamp_format, picture_structure, default_single_visual, video_fps, video_latent_mode, video_latent_keyframes) = _validate_minimax_h3_media_config(media_config, frame_count)
        video_reference_resolution = media_config.get("video_reference_resolution", 256)
        video_latent_fps = float(media_config.get("video_latent_fps", 2.0))
        refine_steps = int(media_config.get("refine_steps", 100))
    video_frames = None
    resolved_video_latent_mode = "off" if video_latent_mode is None else video_latent_mode
    video_encode_ref = False
    if video is not None:
        if resolved_video_latent_mode == "even keyframes" and frame_vae_enabled and flat_references:
            raise ValueError("MiniMax H3 even Video keyframes with native reference images require ref_image_size none.")
        if ref_video_size not in ("core", "match"):
            raise ValueError(f"Unsupported MiniMax H3 reference video size: {ref_video_size}")
        video_encode_ref = resolved_video_latent_mode in ("full video", "pooled", "refined")
        video_frames, _ = prepare_minimax_h3_reference_video(
            video,
            vae,
            frame_count,
            encode_reference=False,
            cache=cache,
            generation_width=width if ref_video_size == "match" else None,
            generation_height=height if ref_video_size == "match" else None,
        )
        if video_encode_ref and vae is None:
            raise ValueError("MiniMax H3 video requires the video VAE input.")
        if resolved_video_latent_mode == "even keyframes" and vae is None:
            raise ValueError("MiniMax H3 even Video keyframes require the video VAE input.")

    continuation_has_latent = isinstance(continuation_media, Mapping) and continuation_media.get("latent") is not None
    continuation_frames = prepare_minimax_h3_clip_continuation_frames(continuation_media, frame_count) if (continuation_media is not None and not continuation_has_latent and cont_media_type != "audio only") else None
    if continuation_frames is not None and vae is None:
        raise ValueError("MiniMax H3 Clip Continuation requires a video VAE.")

    audio_merge_mode = str(item.get("audio_merge_mode") or "replace").strip().lower()
    if audio_merge_mode not in ("replace", "keep_reference"):
        raise ValueError(f"Unsupported MiniMax H3 continuation audio merge mode: {audio_merge_mode!r}")
    continuation_audio = continuation_media.get("audio") if (continuation_media is not None and not continuation_has_latent and cont_media_type != "video only") else None
    active_audio_tracks = _unpack_minimax_h3_audio_tracks(audio, audio_vae)
    if active_audio_tracks and continuation_media is not None and audio_merge_mode == "replace":
        merge_mode = continuation_media.get("video_merge_mode", "replace")
        cont_audio = continuation_media.get("audio") if cont_media_type != "video only" else None
        cont_latent_audio_steps = 0
        if continuation_has_latent and cont_media_type != "video only" and cont_audio is None:
            from .model_helpers import h3_audio_tail_from_latent, h3_streams_from_latent

            cont_latent = continuation_media.get("latent")
            if len(h3_streams_from_latent(cont_latent)) >= 2:
                requested_tail = int(continuation_media.get("tail_frames", 22) or 22)
                if requested_tail > 0:
                    _, cont_latent_audio_steps, _ = h3_audio_tail_from_latent(cont_latent, requested_tail)
        if merge_mode == "replace" and (cont_audio is not None or cont_latent_audio_steps > 0):
            trimmed_tracks = []
            for track in active_audio_tracks:
                sample_rate = track["sample_rate"]
                if continuation_frames is not None:
                    tail_samples = round(continuation_frames.shape[0] * sample_rate / 24)
                elif isinstance(cont_audio, Mapping) and torch.is_tensor(cont_audio.get("waveform")):
                    cont_sr = cont_audio.get("sample_rate")
                    raw_samples = int(cont_audio["waveform"].shape[-1])
                    if isinstance(cont_sr, (int, float)) and not isinstance(cont_sr, bool) and cont_sr > 0 and cont_sr != sample_rate:
                        tail_samples = round(raw_samples * (float(sample_rate) / float(cont_sr)))
                    else:
                        tail_samples = raw_samples
                elif cont_latent_audio_steps > 0:
                    tail_samples = round((cont_latent_audio_steps / 40.0) * sample_rate)
                else:
                    tail_samples = 0
                wave = track["waveform"]
                if wave.shape[-1] > tail_samples:
                    trimmed_tracks.append({"waveform": wave[..., tail_samples:], "sample_rate": sample_rate})
            active_audio_tracks = trimmed_tracks
    _validate_minimax_h3_audio_input(continuation_audio, audio_vae)
    active_audio = active_audio_tracks[0] if active_audio_tracks else None
    active_audio_count = len(active_audio_tracks)
    has_active_audio = active_audio_count > 0

    prepared_first = prepare_minimax_h3_frame(first_frame, width, height, "disabled") if first_frame is not None and frame_vae_enabled else None
    prepared_last = prepare_minimax_h3_frame(last_frame, width, height, "center") if last_frame is not None and frame_vae_enabled else None
    prepared_continuation_tail = comfy.utils.common_upscale(continuation_frames[..., :3].movedim(-1, 1), int(width), int(height), "lanczos", "disabled").movedim(1, -1) if continuation_frames is not None else None
    prepared_references = [prepare_minimax_h3_reference_image(image, width, height, ref_image_size) for image in flat_references] if native_reference_mode and frame_vae_enabled else []

    ref_token_pruning = str((media_config or {}).get("ref_token_pruning", "off") or "off").strip().lower()
    prune_drop_rate = float((media_config or {}).get("prune_drop_rate", 70)) / 100.0
    prune_motion_threshold = float((media_config or {}).get("prune_motion_threshold", 5.0))
    prune_detail_threshold = float((media_config or {}).get("prune_detail_threshold", 1.0))
    prune_vlm_tokens = bool((media_config or {}).get("prune_vlm_tokens", True))
    ref_image_pruning = str(item.get("ref_image_pruning") or "off").strip().lower()
    ref_image_prune_threshold = 1.5 if item.get("ref_image_prune_threshold") is None else float(item.get("ref_image_prune_threshold"))
    from .minimax_h3_reference_media_helpers import H3_REF_IMAGE_PRUNE_MODES, compute_h3_reference_prune_masks

    if ref_image_pruning not in H3_REF_IMAGE_PRUNE_MODES:
        raise ValueError(f"Unsupported MiniMax H3 reference image pruning mode: {ref_image_pruning!r}")
    img_prune_latent = ref_image_pruning in ("prune_latent", "prune_both")
    img_prune_vlm = ref_image_pruning in ("prune_vlm", "prune_both")

    vid_prune_latent = ref_token_pruning != "off" and video_encode_ref and video_frames is not None
    vid_prune_vlm = ref_token_pruning != "off" and prune_vlm_tokens and video_frames is not None
    vid_prune_active = vid_prune_latent or vid_prune_vlm
    vid_prune_mask = None
    img_sources = prepared_references if prepared_references else (flat_references if native_reference_mode else [])
    has_latent_img_refs = bool(prepared_references) and native_reference_mode
    img_prune_masks = [None] * len(img_sources)
    img_vlm_keeps = [None] * len(img_sources)
    img_prune_jobs = []
    for idx, src_img in enumerate(img_sources):
        need_latent_mask = img_prune_latent and has_latent_img_refs and idx < len(prepared_references)
        if need_latent_mask or img_prune_vlm:
            img_prune_jobs.append((idx, src_img[0] if src_img.ndim == 4 else src_img, need_latent_mask))

    score_fusion_vlm = img_prune_vlm and bool(flat_fusion_images) and not (native_reference_mode and visual_method == "off") and not (fusion_active and keyframe_mode) and (bool(config.get("save_blended_embeds", False)) or not fusion_active)
    fusion_vlm_keeps = [None] * len(flat_fusion_images)
    fusion_prune_jobs = [(idx, src_img[0] if src_img.ndim == 4 else src_img) for idx, src_img in enumerate(flat_fusion_images)] if score_fusion_vlm else []

    if vid_prune_active or img_prune_jobs or fusion_prune_jobs:
        from concurrent.futures import ThreadPoolExecutor

        workers = max(1, min(3, int(vid_prune_active) + len(img_prune_jobs) + len(fusion_prune_jobs)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="uc_h3_ref_prune") as pool:
            vid_fut = pool.submit(compute_h3_reference_prune_masks, video_frames, "video", ref_token_pruning, prune_drop_rate, prune_vlm_tokens, motion_threshold=prune_motion_threshold, detail_threshold=prune_detail_threshold) if vid_prune_active else None
            img_futs = [(idx, need_latent_mask, pool.submit(compute_h3_reference_prune_masks, frames, "image", "threshold", 0.70, img_prune_vlm, detail_threshold=ref_image_prune_threshold)) for idx, frames, need_latent_mask in img_prune_jobs]
            fusion_futs = [(idx, pool.submit(compute_h3_reference_prune_masks, frames, "image", "threshold", 0.70, True, detail_threshold=ref_image_prune_threshold)) for idx, frames in fusion_prune_jobs]
            if vid_fut is not None:
                vid_prune_mask = vid_fut.result()
            for idx, need_latent_mask, fut in img_futs:
                res = fut.result()
                if need_latent_mask:
                    img_prune_masks[idx] = res
                if img_prune_vlm:
                    img_vlm_keeps[idx] = res.vlm_keep
            for idx, fut in fusion_futs:
                fusion_vlm_keeps[idx] = fut.result().vlm_keep

    base_vlm_images = []
    if first_frame is not None:
        base_vlm_images.append(prepare_vlm_image(first_frame, vlm_resolution))
    if last_frame is not None:
        base_vlm_images.append(prepare_vlm_image(last_frame, vlm_resolution))
    base_vlm_images.extend(prepare_vlm_image(image, vlm_resolution) for image in flat_references)
    continuation_picture = prepare_vlm_image(continuation_frames[:1], vlm_resolution) if continuation_frames is not None else None
    fusion_vlm_images = [prepare_vlm_image(image, vlm_resolution) for image in flat_fusion_images]
    if native_reference_mode and visual_method == "off":
        fusion_vlm_images = []

    visual_encoder_path = config.get("visual_encoder_path", "grid-deepstack")
    actual_prompt = item.get("prompt") or ""
    if not (token_fusion and fusion_active):
        actual_prompt = strip_contextual_weight_syntax(actual_prompt)
    prompt_for_length = actual_prompt
    if continuation_frames is not None:
        if fusion_active and (keyframe_mode or native_reference_mode):
            anchor_pic_index = len(base_vlm_images) + 1
        elif fusion_active:
            anchor_pic_index = len(base_vlm_images) + 2
        else:
            anchor_pic_index = len(base_vlm_images) + len(fusion_vlm_images) + 1
        prompt_for_length = minimax_h3_continuation_anchor_prefix(0, anchor_pic_index) + actual_prompt

    prompt_entries = _minimax_h3_text_entries(clip, prompt_for_length)
    prompt_spans = [_conditioning_token_span(entry) for entry in prompt_entries]
    if any(span is None for span in prompt_spans):
        raise ValueError("MiniMax H3 prompt contains an unsupported embedding span.")
    prompt_length = sum(prompt_spans)

    return {
        "clip": clip,
        "vae": vae,
        "audio_vae": audio_vae,
        "width": width,
        "height": height,
        "video": video,
        "resolved_video_latent_mode": resolved_video_latent_mode,
        "video_encode_ref": video_encode_ref,
        "video_latent_keyframes": video_latent_keyframes,
        "video_reference_resolution": video_reference_resolution,
        "video_latent_fps": video_latent_fps,
        "refine_steps": refine_steps,
        "prepared_first": prepared_first,
        "prepared_last": prepared_last,
        "prepared_continuation_tail": prepared_continuation_tail,
        "prepared_references": prepared_references,
        "active_audio": active_audio,
        "active_audio_tracks": active_audio_tracks,
        "active_audio_count": active_audio_count,
        "continuation_audio": continuation_audio,
        "has_active_audio": has_active_audio,
        "keyframes": [],
        "references": [],
        "ref_prune_masks_by_id": {},
        "vid_prune_latent": vid_prune_latent,
        "ref_token_pruning": ref_token_pruning if vid_prune_active else "off",
        "prune_drop_rate": prune_drop_rate,
        "prune_motion_threshold": prune_motion_threshold,
        "prune_detail_threshold": prune_detail_threshold,
        "vid_prune_mask": vid_prune_mask,
        "img_prune_masks": img_prune_masks,
        "img_vlm_keeps": img_vlm_keeps,
        "fusion_vlm_keeps": fusion_vlm_keeps,
        "prune_vlm_tokens": vid_prune_vlm or (img_prune_vlm and (bool(img_sources) or score_fusion_vlm)),
        "first_frame_present": first_frame is not None,
        "last_frame_present": last_frame is not None,
        "video_frames": video_frames,
        "base_vlm_images": base_vlm_images,
        "fusion_vlm_images": fusion_vlm_images,
        "continuation_picture": continuation_picture,
        "continuation_frames": continuation_frames,
        "continuation_has_latent": continuation_has_latent,
        "latent": latent,
        "frame_count": frame_count,
        "seg_ov": seg_ov,
        "seg_pad": seg_pad,
        "config": config,
        "visual_method": visual_method,
        "fusion_active": fusion_active,
        "visual_encoder_path": visual_encoder_path,
        "actual_prompt": actual_prompt,
        "prompt_length": prompt_length,
        "keyframe_mode": keyframe_mode,
        "native_reference_mode": native_reference_mode,
        "fusion_socket_batches": fusion_socket_batches,
        "multiplier": multiplier,
        "video_fps": video_fps,
        "vlm_video_resolution": vlm_video_resolution,
        "media_config": media_config,
        "temporal_fusion": temporal_fusion,
        "temporal_token_fusion": temporal_token_fusion,
        "text_blend_config": text_blend_config,
        "temporal_visual_config": temporal_visual_config,
        "token_fusion": token_fusion,
        "audio_reference": None,
        "picture_timestamps": picture_timestamps,
        "media_timestamp_format": media_timestamp_format,
        "picture_structure": picture_structure,
        "default_single_visual": default_single_visual,
    }


def _minimax_h3_stage2_vae(item: dict, stage1_res: dict, cache) -> None:
    vae = stage1_res["vae"]
    width = stage1_res["width"]
    height = stage1_res["height"]
    frame_count = stage1_res["frame_count"]
    video = stage1_res["video"]
    video_frames = stage1_res["video_frames"]
    resolved_video_latent_mode = stage1_res["resolved_video_latent_mode"]
    video_encode_ref = stage1_res["video_encode_ref"]
    video_latent_keyframes = stage1_res["video_latent_keyframes"]
    video_reference_resolution = stage1_res["video_reference_resolution"]
    video_latent_fps = stage1_res["video_latent_fps"]
    refine_steps = stage1_res["refine_steps"]
    media_config = stage1_res["media_config"]
    continuation_media = item.get("continuation_media")
    continuation_frames = stage1_res["continuation_frames"]
    prepared_continuation_tail = stage1_res["prepared_continuation_tail"]
    prepared_first = stage1_res["prepared_first"]
    prepared_last = stage1_res["prepared_last"]
    prepared_references = stage1_res["prepared_references"]
    native_reference_mode = stage1_res["native_reference_mode"]

    video_reference = None
    positioned_video_keyframes = []
    if video is not None:
        if video_encode_ref and video_frames is not None:
            video_reference = _encode_minimax_h3_video_frames(video_frames, vae, cache=cache)
            if resolved_video_latent_mode in ("pooled", "refined"):
                from .model_helpers import _refine_minimax_h3_visual_latent

                source_latent_t = video_reference["latent"].shape[2]
                target_latent_frames = max(1, min(source_latent_t, round(source_latent_t * (video_latent_fps / 24.0)))) if "video_latent_fps" in (media_config or {}) else min(source_latent_t, max(1, video_latent_keyframes))
                target_shape = _minimax_h3_equivalent_square_pool_shape(video_reference["latent"], video_reference_resolution, target_latent_frames)
                if target_shape == tuple(video_reference["latent"].shape[2:]):
                    pooled_latent = video_reference["latent"].clone()
                else:
                    pooled_latent = F.adaptive_avg_pool3d(video_reference["latent"].to(torch.float32), target_shape).to(video_reference["latent"].dtype)
                final_latent = _refine_minimax_h3_visual_latent(video_reference["latent"], pooled_latent, refine_steps) if resolved_video_latent_mode == "refined" else pooled_latent
                video_reference = {**video_reference, "latent": final_latent, "latent_t": final_latent.shape[2], "latent_h": final_latent.shape[3], "latent_w": final_latent.shape[4]}
        elif resolved_video_latent_mode == "even keyframes":
            positioned_video_keyframes = prepare_minimax_h3_positioned_video_keyframes(video, vae, frame_count, width, height, video_latent_keyframes, cache=cache)

    keyframes = []
    if prepared_continuation_tail is not None:
        from .model_helpers import h3_pixel_frames_for_latent_steps, h3_step_offsets

        enc_tail = cache.encode_vae(vae, prepared_continuation_tail, media="video")
        steps = int(enc_tail.shape[2])
        if h3_pixel_frames_for_latent_steps(steps) == continuation_frames.shape[0]:
            offsets = h3_step_offsets(steps)
            for p, k in zip(offsets, range(steps)):
                keyframes.append({"resolved_frame_index": p, "latent": enc_tail[:, :, k:k + 1]})
        else:
            first_enc = cache.encode_vae(vae, prepared_continuation_tail[:1])
            last_enc = cache.encode_vae(vae, prepare_minimax_h3_frame(continuation_frames[-1:], width, height, "center"))
            keyframes.append({"resolved_frame_index": 0, "latent": first_enc})
            keyframes.append({"resolved_frame_index": continuation_frames.shape[0] - 1, "latent": last_enc})
    if prepared_first is not None:
        keyframes.append({"resolved_frame_index": 0, "latent": cache.encode_vae(vae, prepared_first)})
    if prepared_last is not None:
        keyframes.append({"resolved_frame_index": frame_count - 1, "latent": cache.encode_vae(vae, prepared_last)})
    references = [{"kind": "image", "latent_h": image.shape[1] // 16, "latent_w": image.shape[2] // 16, "latent": cache.encode_vae(vae, image)} for image in prepared_references] if native_reference_mode else []
    if video_reference is not None:
        references.append(video_reference)

    if positioned_video_keyframes:
        if continuation_frames is not None:
            merge_mode = continuation_media.get("video_merge_mode", "replace") if continuation_media is not None else "replace"
            if merge_mode in ("replace", "prepend"):
                positioned_video_keyframes = align_minimax_h3_continuation_keyframes(positioned_video_keyframes, continuation_frames.shape[0], merge_mode)
        keyframes.extend(positioned_video_keyframes)
        keyframes.sort(key=lambda keyframe: keyframe["resolved_frame_index"])

    ref_prune_masks_by_id = {}
    vid_prune_mask = stage1_res.get("vid_prune_mask")
    if stage1_res.get("vid_prune_latent") and vid_prune_mask is not None and video_reference is not None:
        from .minimax_h3_reference_media_helpers import retarget_h3_prune_masks_for_latent

        ref_prune_masks_by_id[id(video_reference)] = retarget_h3_prune_masks_for_latent(
            vid_prune_mask,
            video_reference["latent"],
            mode=stage1_res["ref_token_pruning"],
            drop_rate=stage1_res["prune_drop_rate"],
            motion_threshold=stage1_res["prune_motion_threshold"],
            detail_threshold=stage1_res["prune_detail_threshold"],
        )
    for idx, mask_res in enumerate(stage1_res.get("img_prune_masks") or []):
        if mask_res is not None and idx < len(references) and references[idx].get("kind") == "image":
            ref_prune_masks_by_id[id(references[idx])] = mask_res

    stage1_res["keyframes"] = keyframes
    stage1_res["references"] = references
    stage1_res["ref_prune_masks_by_id"] = ref_prune_masks_by_id


def _minimax_h3_stage3_audio_vae(item: dict, stage1_res: dict, cache) -> None:
    continuation_media = item.get("continuation_media")
    audio_vae = stage1_res["audio_vae"]
    continuation_frames = stage1_res["continuation_frames"]
    active_audio_tracks = stage1_res.get("active_audio_tracks") or ([stage1_res["active_audio"]] if stage1_res.get("active_audio") is not None else [])
    continuation_audio = stage1_res["continuation_audio"]

    audio_references = [_encode_minimax_h3_audio_reference(track, audio_vae, cache=cache) for track in active_audio_tracks]
    audio_references = [ref for ref in audio_references if ref is not None]
    stage1_res["audio_reference"] = audio_references[0] if audio_references else None
    continuation_audio_reference = _encode_minimax_h3_audio_reference(continuation_audio, audio_vae, cache=cache)
    stage1_res["references"].extend(audio_references)
    if continuation_audio_reference is not None:
        span_frames = continuation_frames.shape[0] if continuation_frames is not None else int(continuation_media.get("tail_frames", 22))
        end_coord = round((5.0 / 3.0) * float(span_frames))
        end_frame = end_coord / (5.0 / 3.0)
        rt = int(continuation_audio_reference["audio_latent"].shape[-1])
        stage1_res["keyframes"].append({"resolved_frame_index": end_frame - rt / (5.0 / 3.0), "audio_latent": continuation_audio_reference["audio_latent"]})
        stage1_res["keyframes"].sort(key=lambda keyframe: keyframe["resolved_frame_index"])


def _minimax_h3_stage3_clip(item: dict, stage1_res: dict, cache):
    context_config = item.get("context_config")
    while isinstance(context_config, (tuple, list)):
        context_config = context_config[0] if len(context_config) > 0 else None
    if isinstance(context_config, Mapping) and context_config.get("enabled", True):
        ctx_len = int(context_config.get("context_length", 124))
        ctx_ov = int(context_config.get("context_overlap", 5))
        frame_count = int(stage1_res["frame_count"])
        seg_lengths = context_config.get("segment_lengths")
        if frame_count > ctx_len or (seg_lengths and len(seg_lengths) > 1):
            from .minimax_h3_timeline_helpers import slice_h3_timeline_prompt_for_windows

            raw_prompt = item.get("prompt") or ""
            window_prompts, window_meta = slice_h3_timeline_prompt_for_windows(
                raw_prompt,
                total_frames=frame_count,
                context_length=ctx_len,
                context_overlap=ctx_ov,
                mode="clip_continuation" if seg_lengths else "context_windows",
                rezero_timestamps=bool(context_config.get("rezero_timestamps", True)),
                preserve_subject_anchors=bool(context_config.get("preserve_subject_anchors", True)),
                segment_lengths=seg_lengths,
                min_segment_overlap_seconds=float(context_config.get("min_segment_overlap_seconds", 0.25)),
                tail_frames=context_config.get("tail_frames"),
                trim_trailing_frames=context_config.get("trim_trailing_frames"),
                prune_summary_prose=bool(context_config.get("prune_summary_prose", False)),
                straddling_speech_mode=str(context_config.get("straddling_speech_mode", "split_by_words") or "split_by_words"),
            )
            if len(window_prompts) > 1:
                clip = stage1_res["clip"]
                keep_weights = bool(stage1_res.get("token_fusion") and stage1_res.get("fusion_active"))
                has_cont_frames = stage1_res.get("continuation_frames") is not None
                fusion_active = bool(stage1_res.get("fusion_active"))
                if fusion_active and (stage1_res.get("keyframe_mode") or stage1_res.get("native_reference_mode")):
                    anchor_pic_index = len(stage1_res.get("base_vlm_images") or ()) + 1
                elif fusion_active:
                    anchor_pic_index = len(stage1_res.get("base_vlm_images") or ()) + 2
                else:
                    anchor_pic_index = len(stage1_res.get("base_vlm_images") or ()) + len(stage1_res.get("fusion_vlm_images") or ()) + 1
                combined = []
                for w_raw_prompt, w_info in zip(window_prompts, window_meta):
                    is_first_win = int(w_info["window_index"]) == 0
                    w_item = dict(item, prompt=w_raw_prompt)
                    if not is_first_win:
                        w_item["continuation_media"] = None
                    w_actual = w_raw_prompt if keep_weights else strip_contextual_weight_syntax(w_raw_prompt)
                    w_prompt_for_length = (minimax_h3_continuation_anchor_prefix(0, anchor_pic_index) + w_actual) if (has_cont_frames and is_first_win) else w_actual
                    w_entries = _minimax_h3_text_entries(clip, w_prompt_for_length)
                    w_spans = [_conditioning_token_span(entry) for entry in w_entries]
                    w_len = sum(w_spans) if all(span is not None for span in w_spans) else stage1_res["prompt_length"]
                    w_stage1 = dict(
                        stage1_res,
                        actual_prompt=w_actual,
                        prompt_length=w_len,
                        continuation_frames=stage1_res.get("continuation_frames") if is_first_win else None,
                        continuation_picture=stage1_res.get("continuation_picture") if is_first_win else None,
                    )
                    w_cond = _minimax_h3_stage3_clip_single(w_item, w_stage1, cache)
                    w_cond = node_helpers.conditioning_set_values(
                        w_cond,
                        {
                            "minimax_context_window_bounds": (int(w_info["start_latent"]), int(w_info["end_latent"])),
                            "minimax_context_window_index": int(w_info["window_index"]),
                        },
                    )
                    combined.extend(w_cond)
                return combined
    return _minimax_h3_stage3_clip_single(item, stage1_res, cache)


def _minimax_h3_stage3_clip_single(item: dict, stage1_res: dict, cache):
    clip = stage1_res["clip"]
    config = stage1_res["config"]
    visual_encoder_path = stage1_res["visual_encoder_path"]
    actual_prompt = stage1_res["actual_prompt"]
    prompt_length = stage1_res["prompt_length"]
    video_frames = stage1_res["video_frames"]
    base_vlm_images = stage1_res["base_vlm_images"]
    fusion_vlm_images = stage1_res["fusion_vlm_images"]
    continuation_frames = stage1_res["continuation_frames"]
    continuation_picture = stage1_res["continuation_picture"]
    continuation_media = item.get("continuation_media")
    video_fps = stage1_res["video_fps"]
    vlm_video_resolution = stage1_res["vlm_video_resolution"]
    media_config = stage1_res["media_config"]
    temporal_fusion = stage1_res["temporal_fusion"]
    temporal_token_fusion = stage1_res["temporal_token_fusion"]
    text_blend_config = stage1_res["text_blend_config"]
    temporal_visual_config = stage1_res.get("temporal_visual_config") or {}
    token_fusion = stage1_res["token_fusion"]
    fusion_active = stage1_res["fusion_active"]
    keyframe_mode = stage1_res["keyframe_mode"]
    native_reference_mode = stage1_res["native_reference_mode"]
    fusion_socket_batches = stage1_res["fusion_socket_batches"]
    has_active_audio = bool(stage1_res["has_active_audio"]) if "has_active_audio" in stage1_res else (stage1_res.get("audio_reference") is not None)
    active_audio_count = int(stage1_res.get("active_audio_count", 1 if has_active_audio else 0))
    multiplier = stage1_res["multiplier"]
    picture_timestamps = stage1_res["picture_timestamps"]
    media_timestamp_format = stage1_res["media_timestamp_format"]
    picture_structure = stage1_res["picture_structure"]
    default_single_visual = stage1_res["default_single_visual"]

    continuation_temporal = continuation_frames is not None and video_frames is not None and continuation_media.get("video_merge_mode", "replace") == "temporal fusion"
    continuation_fusion_video = prepare_minimax_h3_continuation_fusion_video(continuation_frames, video_frames, video_fps) if continuation_temporal else None

    def tokenize_presentation(text, images):
        continuation_temporal_frames = continuation_fusion_video[0] if continuation_fusion_video is not None else None
        continuation_video_frames = None
        continuation_video_timestamps = []
        if continuation_temporal_frames is not None:
            continuation_video_frames = prepare_minimax_h3_vlm_video_frames(continuation_temporal_frames, vlm_video_resolution)
            continuation_video_timestamps = continuation_fusion_video[1]
        elif continuation_frames is not None:
            continuation_video_frames, continuation_video_timestamps = minimax_h3_qwen_video_samples(continuation_frames, video_frames, video_fps, continuation_media.get("video_merge_mode", "replace"))
            if continuation_video_frames is not None:
                continuation_video_frames = prepare_minimax_h3_vlm_video_frames(continuation_video_frames, vlm_video_resolution)
        if media_config is not None:
            presentation_images = images
            default_video_frames = None
            default_video_timestamps = []
            if continuation_video_frames is not None:
                default_video_frames = continuation_video_frames
                default_video_timestamps = continuation_video_timestamps
            elif video_frames is not None:
                sample_indices = minimax_h3_video_sample_indices(video_frames.shape[0], video_fps)
                default_video_frames = prepare_minimax_h3_vlm_video_frames(video_frames[sample_indices], vlm_video_resolution)
                default_video_timestamps = [Fraction(index, 24) for index in sample_indices]
            return tokenize_minimax_h3_media_prompt(
                clip,
                text,
                presentation_images,
                picture_timestamps,
                media_timestamp_format,
                picture_structure,
                audio=active_audio_count,
                default_single_visual=default_single_visual,
                default_video_frames=default_video_frames,
                default_video_timestamps=default_video_timestamps,
                continuation_picture=continuation_picture,
                continuation_frame_index=(0 if continuation_frames is not None else None),
            )
        if continuation_frames is not None:
            return tokenize_minimax_h3_media_prompt(clip, text, images, (), "0.00s", MINIMAX_H3_MEDIA_STRUCTURE, audio=active_audio_count, default_video_frames=continuation_video_frames, default_video_timestamps=continuation_video_timestamps, continuation_picture=continuation_picture, continuation_frame_index=0)
        if video_frames is not None or has_active_audio:
            reference_items = [{"type": "image", "data": image} for image in images]
            if video_frames is not None:
                sample_indices = list(range(0, video_frames.shape[0], 12))
                reference_items.append({"type": "video", "data": prepare_minimax_h3_vlm_video_frames(video_frames[sample_indices], vlm_video_resolution), "timestamps": [Fraction(index, 24) for index in sample_indices]})
            for _ in range(active_audio_count):
                reference_items.append({"type": "audio"})
            return clip.tokenize(text, minimax_ref_items=reference_items)
        if native_reference_mode:
            return clip.tokenize(text, minimax_ref_items=[{"type": "image", "data": image} for image in images])
        return clip.tokenize(text, images=images)

    temporal_encode = None
    if (temporal_fusion or continuation_temporal) and video_frames is not None:
        temporal_config = media_config or {}
        density = 1 if continuation_temporal else temporal_config.get("temporal_density", 1)
        method = "consensus" if continuation_temporal else temporal_config.get("temporal_fusion_method", "consensus")
        if isinstance(density, bool) or not isinstance(density, numbers.Integral) or not 1 <= density <= 24:
            raise ValueError("MiniMax H3 temporal density must be an integer from 1 to 24.")
        if method not in ("consensus", "spatial"):
            raise ValueError("Unsupported MiniMax H3 temporal fusion method.")
        default_consensus = {"blend_preset": "custom", "alignment_method": "index", "consensus_type": "median", "power_alpha": 2.0, "diversity_beta": 0.0, "rescale_norm": True, "global_scale": 1.0}
        settings = resolve_consensus_blend_settings(default_consensus if text_blend_config is None else text_blend_config)
        temporal_visual_method = temporal_visual_config.get("visual_fusion_method", "off")
        enabled = settings["blend_preset"] != "off" if method == "consensus" else temporal_visual_method != "off"
        if continuation_temporal or (density > 1 and enabled):
            indices = minimax_h3_video_sample_indices(video_frames.shape[0], video_fps) if media_config is not None else list(range(0, video_frames.shape[0], 12))
            frame_pairs = continuation_fusion_video[3] if continuation_temporal else minimax_h3_temporal_frame_pairs(video_frames.shape[0], indices, int(density))
            pair_frames = continuation_fusion_video[2] if continuation_temporal else video_frames

            def fuse_video_block(sources, grids, deepstack):

                def compute():
                    return fuse_temporal_block(sources, method, settings, temporal_visual_config, grids, spatial_fuse_callback=fuse_visual_token_sources, position_score_callback=_position_biased_similarity_scores, deepstack_layers=deepstack)

                if len(sources) == 1 or temporal_token_fusion:
                    return compute()
                return cache.get_or_compute("encoded_section", {"sources": sources, "grids": grids, "deepstack": deepstack, "method": method, "settings": temporal_cache_settings(method, settings, temporal_visual_config), "section": "temporal_post_qwen", "device": str(sources[0].device)}, compute)

            def temporal_encode(tokens, encode_tokens_callback=None):
                return encode_temporal_conditioning(
                    clip,
                    tokens,
                    frame_pairs,
                    lambda pair: prepare_minimax_h3_vlm_video_frames(pair_frames[list(pair)], vlm_video_resolution),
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

    if fusion_active and temporal_encode is not None and visual_encoder_path != "grid-deepstack":
        raise ValueError("MiniMax H3 simultaneous Picture fusion and Video temporal fusion requires the grid-deepstack visual encoder path.")

    ref_prune_masks_by_id = stage1_res.get("ref_prune_masks_by_id") or {}
    vid_prune_mask = stage1_res.get("vid_prune_mask")
    img_vlm_keeps = stage1_res.get("img_vlm_keeps") or []
    fusion_vlm_keeps = stage1_res.get("fusion_vlm_keeps") or []
    vlm_prune_enabled = bool(stage1_res.get("prune_vlm_tokens")) and continuation_frames is None
    vid_refs = [r for r in stage1_res.get("references") or [] if r.get("kind") in ("video", "video_audio")]
    vid_v_entry = vid_prune_mask if vid_prune_mask is not None else (ref_prune_masks_by_id.get(id(vid_refs[0])) if vid_refs else None)
    vid_vlm_keep = vid_v_entry.vlm_keep if (vlm_prune_enabled and vid_v_entry is not None) else None

    def encode_picture_slots(tokens, slots, slot_keeps=None):

        def encode(lane_tokens):
            return encode_token_fused_visual_slots(clip, lane_tokens, slots, config, visual_encoder_path, cache=cache, **({"export_slot_keeps": slot_keeps} if slot_keeps else {}))

        return temporal_encode(tokens, encode) if temporal_encode is not None else encode(tokens)

    video_export_tokens = None
    video_export_offset = 0
    video_export_img_count = 0

    if fusion_active and (keyframe_mode or native_reference_mode):
        export_slot_keeps: dict[int, list[torch.Tensor | None]] = {}
        if keyframe_mode:
            fusion_slot_batches = [(socket_number - 1, socket_images) for socket_number, socket_images in fusion_socket_batches]
        elif len(base_vlm_images) == 1:
            fusion_slot_batches = [(0, fusion_vlm_images)]
            if vlm_prune_enabled and config.get("save_blended_embeds", False) and img_vlm_keeps and fusion_vlm_keeps:
                export_slot_keeps[0] = [img_vlm_keeps[0], *fusion_vlm_keeps]
        elif len(fusion_socket_batches) == 1 and fusion_socket_batches[0][0] == 1 and len(fusion_socket_batches[0][1]) == 1:
            fusion_slot_batches = [(index, fusion_socket_batches[0][1]) for index in range(len(base_vlm_images))]
            if vlm_prune_enabled and config.get("save_blended_embeds", False) and len(img_vlm_keeps) >= len(base_vlm_images) and fusion_vlm_keeps:
                export_slot_keeps = {index: [img_vlm_keeps[index], fusion_vlm_keeps[0]] for index in range(len(base_vlm_images))}
        else:
            fusion_slot_batches = [(index, [image]) for index, image in enumerate(fusion_vlm_images[:len(base_vlm_images)])]
            if vlm_prune_enabled and config.get("save_blended_embeds", False):
                paired_count = min(len(base_vlm_images), len(fusion_vlm_images), len(img_vlm_keeps), len(fusion_vlm_keeps))
                export_slot_keeps = {index: [img_vlm_keeps[index], fusion_vlm_keeps[index]] for index in range(paired_count)}

        tokenize_callback = lambda text: tokenize_presentation(text, base_vlm_images)
        if token_fusion:
            canonical_tokens = tokenize_callback(actual_prompt)
            slot_sources = []
            for visual_index, socket_images in fusion_slot_batches:
                alternatives = []
                for fusion_image in socket_images:
                    branch_images = list(base_vlm_images)
                    branch_images[visual_index] = fusion_image
                    alternatives.append(tokenize_presentation(actual_prompt, branch_images))
                slot_sources.append((visual_index, alternatives))
            conditioning = encode_picture_slots(canonical_tokens, slot_sources, slot_keeps=export_slot_keeps)
            video_export_tokens = canonical_tokens
            video_export_offset = len(slot_sources)
            video_export_img_count = len(base_vlm_images)
        else:
            raw_prompt = item.get("prompt") or ""
            conditioning = encode_embedding_classical_scaled_bias(clip, raw_prompt, tokenize_callback=tokenize_callback, visual_encoder_path=visual_encoder_path, encode_callback=temporal_encode, cache=cache)
            if len(conditioning) != 1:
                raise ValueError("MiniMax H3 visual conditioning requires one schedule entry.")
            base_tensor, base_metadata = conditioning[0]
            base_tokens = tokenize_callback(actual_prompt)
            fused_tensor = base_tensor.clone()
            for slot_out_idx, (visual_index, socket_images) in enumerate(fusion_slot_batches):
                branches = []
                branch_sources = [(base_vlm_images[visual_index], base_tensor, base_metadata, base_tokens)]
                for fusion_image in socket_images:
                    branch_images = list(base_vlm_images)
                    branch_images[visual_index] = fusion_image
                    branch_callback = lambda text, images=branch_images: tokenize_presentation(text, images)
                    branch_conditioning = encode_embedding_classical_scaled_bias(clip, raw_prompt, tokenize_callback=branch_callback, visual_encoder_path=visual_encoder_path, encode_callback=temporal_encode, cache=cache)
                    if len(branch_conditioning) != 1:
                        raise ValueError("MiniMax H3 visual fusion requires one conditioning schedule entry.")
                    branch_tensor, branch_metadata = branch_conditioning[0]
                    branch_sources.append((fusion_image, branch_tensor, branch_metadata, branch_callback(actual_prompt)))
                for image, tensor, metadata, tokens in branch_sources:
                    visual_range = find_visual_token_range(tokens, tensor, legacy_krea_spatial=visual_encoder_path == "legacy-flat", minimax_token_tags=metadata.get("minimax_token_tags"), minimax_visual_index=visual_index)
                    if visual_range == (0, 0):
                        raise ValueError(f"Could not locate MiniMax H3 picture {visual_index + 1} for fusion.")
                    branches.append({"tensor": tensor, "pooled": metadata.get("pooled_output"), "metadata": metadata, "tokens": tokens, "visual_range": visual_range, "grid": visual_fusion_grid(image, visual_range[1] - visual_range[0], visual_encoder_path == "legacy-flat"), "raw_visual_index": visual_index})
                slot_config = config
                if slot_out_idx and config.get("save_blended_embeds", False):
                    slot_config = dict(config)
                    stem, suffix = os.path.splitext(slot_config.get("save_path", "blended_visual_embeds"))
                    slot_config["save_path"] = f"{stem}_{slot_out_idx + 1}{suffix}"
                slot_conditioning = _spatially_fuse_visual_consensus_sources(branches, slot_config, clip, allow_export=True, cache=cache, export_source_keeps=export_slot_keeps.get(visual_index))
                slot_tensor = slot_conditioning[0][0]
                base_range = branches[0]["visual_range"]
                fused_tensor[:, base_range[0]:base_range[1], :] = slot_tensor[:, base_range[0]:base_range[1], :]
            conditioning = [[fused_tensor, base_metadata]]
        if video_frames is not None and video_export_tokens is None:
            video_export_tokens = tokenize_callback(actual_prompt)
            video_export_offset = len(fusion_slot_batches)
            video_export_img_count = len(base_vlm_images)
    elif fusion_active:
        standalone_keeps = list(fusion_vlm_keeps) if (vlm_prune_enabled and config.get("save_blended_embeds", False) and fusion_vlm_keeps) else None
        if token_fusion:
            canonical_images = [*base_vlm_images, fusion_vlm_images[0]]
            canonical_tokens = tokenize_presentation(actual_prompt, canonical_images)
            visual_index = len(canonical_images) - 1
            alternatives = [tokenize_presentation(actual_prompt, [*base_vlm_images, image]) for image in fusion_vlm_images[1:]]
            conditioning = encode_picture_slots(canonical_tokens, [(visual_index, alternatives)], slot_keeps={visual_index: standalone_keeps} if standalone_keeps else None)
            video_export_tokens = canonical_tokens
            video_export_offset = 1
            video_export_img_count = len(canonical_images)
        else:
            raw_prompt = item.get("prompt") or ""
            branches = []
            for index, image in enumerate(fusion_vlm_images):
                branch_images = [*base_vlm_images, image]
                tokenize_callback = lambda text, images=branch_images: tokenize_presentation(text, images)
                cond = encode_embedding_classical_scaled_bias(clip, raw_prompt, tokenize_callback=tokenize_callback, visual_encoder_path=visual_encoder_path, encode_callback=temporal_encode, cache=cache)
                if len(cond) != 1:
                    raise ValueError("MiniMax H3 visual fusion requires one conditioning schedule entry.")
                tensor, metadata = cond[0]
                tokens = tokenize_callback(actual_prompt)
                visual_range = find_visual_token_range(tokens, tensor, legacy_krea_spatial=visual_encoder_path == "legacy-flat", minimax_token_tags=metadata.get("minimax_token_tags"), minimax_visual_index=len(branch_images) - 1)
                if visual_range == (0, 0):
                    raise ValueError(f"Could not locate the MiniMax H3 visual span for fusion image {index + 1}.")
                branches.append({"tensor": tensor, "pooled": metadata.get("pooled_output"), "metadata": metadata, "tokens": tokens, "visual_range": visual_range, "grid": visual_fusion_grid(image, visual_range[1] - visual_range[0], visual_encoder_path == "legacy-flat"), "raw_visual_index": len(branch_images) - 1})
            conditioning = _spatially_fuse_visual_consensus_sources(branches, config, clip, allow_export=True, cache=cache, export_source_keeps=standalone_keeps)
        if video_frames is not None and video_export_tokens is None:
            video_export_tokens = tokenize_presentation(actual_prompt, [*base_vlm_images, fusion_vlm_images[0]])
            video_export_offset = 1
            video_export_img_count = len(base_vlm_images) + 1
    else:
        presentation_images = [*base_vlm_images, *fusion_vlm_images]
        tokenize_callback = lambda text: tokenize_presentation(text, presentation_images)
        raw_prompt = item.get("prompt") or ""
        active_encode_cb = temporal_encode
        vlm_specs: list[tuple[str, int, list[int] | None]] = []
        vlm_keeps: list[torch.Tensor | None] = []
        if vlm_prune_enabled and (vid_vlm_keep is not None or any(k is not None for k in img_vlm_keeps) or any(k is not None for k in fusion_vlm_keeps)):
            non_kf_keeps = [*img_vlm_keeps, *fusion_vlm_keeps]
            kf_prefix = int(bool(stage1_res.get("first_frame_present"))) + int(bool(stage1_res.get("last_frame_present")))
            for img_idx in range(len(presentation_images)):
                vlm_specs.append(("image", 1, None))
                ref_pos = img_idx - kf_prefix
                vlm_keeps.append(non_kf_keeps[ref_pos] if 0 <= ref_pos < len(non_kf_keeps) else None)
            if video_frames is not None:
                sampled_v = minimax_h3_video_sample_indices(video_frames.shape[0], video_fps)
                vlm_specs.append(("video", int(video_frames.shape[0]), list(sampled_v)))
                vlm_keeps.append(vid_vlm_keep)
        export_prune_kwargs = {"vlm_specs": vlm_specs, "vlm_keeps": vlm_keeps} if any(k is not None for k in vlm_keeps) else {}
        if active_encode_cb is None and export_prune_kwargs:
            from .minimax_h3_reference_media_helpers import qwen3vl_vision_token_prune_scope, slice_pruned_minimax_token_tags

            prune_section_inputs = {
                "uc_vlm_prune_keeps": [None if k is None else k.bool().cpu() for k in vlm_keeps],
                "uc_vlm_prune_specs": [(k, n, None if s is None else list(s)) for k, n, s in vlm_specs],
            }

            def active_encode_cb(tokens, encode_tokens_callback=None):

                def _compute():
                    prune_state: dict = {}
                    with qwen3vl_visual_encoder_path(clip, "grid-deepstack"), qwen3vl_vision_token_prune_scope(clip, vlm_specs, vlm_keeps, prune_state):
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

        conditioning = encode_embedding_classical_scaled_bias(clip, raw_prompt, tokenize_callback=tokenize_callback, visual_encoder_path="grid-deepstack", encode_callback=active_encode_cb, cache=cache)
        if len(conditioning) != 1 and not (temporal_fusion or continuation_temporal):
            raise ValueError("MiniMax H3 visual conditioning requires one schedule entry.")
        if config.get("save_blended_embeds", False) and presentation_images:
            tokens = tokenize_callback(actual_prompt)
            save_source_visual_embeddings(clip, tokens, config, visual_embedding_key(clip, tokens), comfy.model_management.get_torch_device(), list(range(len(presentation_images))), cache=cache, **export_prune_kwargs)
        if config.get("save_blended_embeds", False) and video_frames is not None:
            tokens = tokenize_callback(actual_prompt)
            save_source_visual_embeddings(clip, tokens, config, visual_embedding_key(clip, tokens), comfy.model_management.get_torch_device(), [], include_video_blocks=True, combine_video_blocks=config.get("combine_video_embeds", True), output_index_offset=len(presentation_images), cache=cache, **export_prune_kwargs)

    if config.get("save_blended_embeds", False) and video_export_tokens is not None and video_frames is not None:
        vid_export_kwargs = {}
        if vid_vlm_keep is not None:
            sampled_v = minimax_h3_video_sample_indices(video_frames.shape[0], video_fps)
            vid_export_kwargs = {
                "vlm_specs": [*([("image", 1, None)] * video_export_img_count), ("video", int(video_frames.shape[0]), list(sampled_v))],
                "vlm_keeps": [*([None] * video_export_img_count), vid_vlm_keep],
            }
        save_source_visual_embeddings(clip, video_export_tokens, config, visual_embedding_key(clip, video_export_tokens), comfy.model_management.get_torch_device(), [], include_video_blocks=True, combine_video_blocks=config.get("combine_video_embeds", True), output_index_offset=video_export_offset, cache=cache, **vid_export_kwargs)

    layout_conditioning = []
    for tensor, metadata in conditioning:
        tags = metadata.get("minimax_token_tags")
        text_rows = metadata.get("uc_ref_prune_text_rows")
        if torch.is_tensor(tags) and tags.ndim == 1 and tags.numel() != tensor.shape[1] and torch.is_tensor(text_rows) and text_rows.numel() == tags.numel() and int(text_rows.sum().item()) == tensor.shape[1]:
            tags = tags[text_rows.to(device=tags.device, dtype=torch.bool)]
            metadata = metadata.copy()
            metadata["minimax_token_tags"] = tags
        if not torch.is_tensor(tags) or tags.numel() != tensor.shape[1]:
            raise ValueError(f"MiniMax H3 modality tags do not match the conditioning sequence length: conditioning={tuple(tensor.shape)}, tags={tuple(tags.shape) if torch.is_tensor(tags) else type(tags).__name__}, metadata_keys={sorted(metadata)}.")
        metadata = metadata.copy()
        empty_padding = not actual_prompt and not base_vlm_images and not fusion_vlm_images and video_frames is None and continuation_frames is None and not has_active_audio
        boundary = 0 if empty_padding else tensor.shape[1] - prompt_length
        metadata[LAYOUT_KEY] = build_layout(tensor, tags, boundary)
        layout_conditioning.append([tensor, metadata])
    conditioning = layout_conditioning

    if multiplier != 1.0:
        scaled = []
        for tensor, metadata in conditioning:
            metadata = metadata.copy()
            pooled = metadata.get("pooled_output")
            if pooled is not None:
                metadata["pooled_output"] = pooled * multiplier
            scaled.append([tensor * multiplier, metadata])
        conditioning = scaled

    return conditioning


def _package_minimax_h3_entry_stage4(item: dict, stage1_res: dict, conditioning, cache=None):
    """Package per-window conditioning metadata and reference blocks without sharing window-0 VLM prune masks across multi-window context entries."""
    keyframes = stage1_res["keyframes"]
    references = stage1_res["references"]
    ref_prune_masks_by_id = stage1_res.get("ref_prune_masks_by_id") or {}
    keep_by_id = {ref_id: mask_entry.keep.bool().cpu().clone() for ref_id, mask_entry in ref_prune_masks_by_id.items() if mask_entry is not None}
    frame_count = stage1_res["frame_count"]
    continuation_frames = stage1_res["continuation_frames"]
    continuation_has_latent = stage1_res["continuation_has_latent"]
    continuation_media = item.get("continuation_media")
    seg_ov = stage1_res["seg_ov"]
    seg_pad = stage1_res["seg_pad"]
    latent = stage1_res["latent"]
    vae = item.get("vae")
    audio_vae = item.get("audio_vae")

    metadata = {}
    if keyframes:
        metadata["minimax_keyframes"] = keyframes
        metadata["minimax_frame_count"] = frame_count
    if continuation_frames is not None:
        metadata["minimax_trim_frames"] = int(continuation_frames.shape[0])
    if seg_ov is not None:
        metadata["uc_overlap_frames"] = seg_ov
    if seg_pad is not None:
        metadata["uc_padded_frames"] = seg_pad
    if metadata:
        conditioning = node_helpers.conditioning_set_values(conditioning, metadata)
    if references and conditioning:
        packaged_cond = []
        for entry in conditioning:
            tensor = entry[0]
            cond_dict = dict(entry[1]) if len(entry) > 1 and isinstance(entry[1], dict) else {}
            entry_text_rows = cond_dict.get("uc_ref_prune_text_rows")
            entry_vlm_stats = cond_dict.get("uc_ref_prune_vlm_stats")
            if keep_by_id or entry_text_rows is not None:
                tagged_refs = []
                any_tagged = False
                for ref_blk in references:
                    keep_mask = keep_by_id.get(id(ref_blk))
                    if keep_mask is not None:
                        blk = dict(ref_blk)
                        blk["uc_ref_prune"] = {"keep": keep_mask, "text_rows": entry_text_rows, "vlm_stats": entry_vlm_stats}
                        tagged_refs.append(blk)
                        any_tagged = True
                    else:
                        tagged_refs.append(ref_blk)
                if not any_tagged and entry_text_rows is not None:
                    for idx, ref_blk in enumerate(tagged_refs):
                        if ref_blk.get("kind") in ("image", "video", "video_audio"):
                            blk = dict(ref_blk)
                            blk["uc_ref_prune"] = {"keep": None, "text_rows": entry_text_rows, "vlm_stats": entry_vlm_stats}
                            tagged_refs[idx] = blk
                            break
                cond_dict["minimax_refs"] = tagged_refs
            else:
                cond_dict["minimax_refs"] = references
            packaged_cond.append([tensor, cond_dict, *entry[2:]])
        conditioning = packaged_cond
    if continuation_has_latent:
        from .model_helpers import apply_minimax_h3_clip_continuation

        conditioning, _ = apply_minimax_h3_clip_continuation(conditioning, latent, tail_frames=int(continuation_media.get("tail_frames", 22)), audio_tail_frames=0, continuation_media=continuation_media, vae=vae, audio_vae=audio_vae, cache=cache)

    cond_meta = conditioning[0][1] if conditioning and len(conditioning[0]) > 1 and isinstance(conditioning[0][1], dict) else {}
    if keep_by_id or any(isinstance(e[1], Mapping) and e[1].get("uc_ref_prune_text_rows") is not None for e in (conditioning or ()) if len(e) > 1):
        from .minimax_h3_reference_media_helpers import log_h3_encoder_token_pruning

        log_h3_encoder_token_pruning(cond_meta.get("minimax_refs") or references, conditioning)
    trim_frames = int(cond_meta.get("minimax_trim_frames", cond_meta.get("uc_overlap_frames", latent.get("uc_overlap_frames", 0) if isinstance(latent, dict) else 0)))
    return conditioning, latent, trim_frames


def execute_batch_minimax_h3_image_to_video(items: list[dict], enable_caching="all") -> tuple[list, list, list]:
    """Execute MiniMax H3 encoding across a list of entries in strictly type-ordered stages.

    Stages:
      0. CPU validation, frame resizing, and PyAV reference prune masks for entries 0..N-1
      1. All CLIP VLM encoding for entries 0..N-1 (25.8 GB Qwen3-VL loaded once first)
      2. All Image/Video VAE encoding for entries 0..N-1 (VAE remains loaded once)
      3. All Audio VAE encoding for entries 0..N-1 strictly last (Audio VAE loaded once)
      4. Assembly & Packaging in exact original order [0..N-1]
    """
    if not items:
        return [], [], []
    for item in items:
        clip = item.get("clip")
        while isinstance(clip, (tuple, list)) and len(clip) > 0:
            clip = clip[0]
        if not is_minimax_h3_text_encoder(clip):
            raise ValueError("Advanced MiniMax H3 Image to Video requires the qwen3vl_32b text encoder.")

    with H3EncoderCache(enable_caching) as cache:
        stage_results = []
        for item in items:
            comfy.model_management.throw_exception_if_processing_interrupted()
            stage_results.append(_minimax_h3_stage0_prepare(item, cache))

        if len(items) > 1:
            first_ctx = items[0].get("context_config")
            if isinstance(first_ctx, Mapping) and first_ctx.get("enabled", True):
                ctx_len = int(first_ctx.get("context_length", 124))
                if all(int(res["frame_count"]) <= ctx_len for res in stage_results):
                    logging.warning(
                        "[UC MiniMax H3] Received a %d-item list with context_config active (context_length=%d), but every item is <= %d frames. "
                        "Context windows will be skipped. For automatic Context Windows, connect Context Patcher directly to the Encoder without Timeline Window Splitter.",
                        len(items),
                        ctx_len,
                        ctx_len,
                    )

        # STAGE 1: CLIP across all entries sequentially first (25.8 GB dynamic VBAR model runs before non-dynamic VAEs)
        clip_results = []
        for i, item in enumerate(items):
            comfy.model_management.throw_exception_if_processing_interrupted()
            clip_results.append(_minimax_h3_stage3_clip(item, stage_results[i], cache))

        # STAGE 2: Image/Video VAE across all entries sequentially
        for i, item in enumerate(items):
            comfy.model_management.throw_exception_if_processing_interrupted()
            _minimax_h3_stage2_vae(item, stage_results[i], cache)

        # STAGE 3: Audio VAE across all entries sequentially strictly last
        for i, item in enumerate(items):
            comfy.model_management.throw_exception_if_processing_interrupted()
            _minimax_h3_stage3_audio_vae(item, stage_results[i], cache)

        # STAGE 4: Assemble & package outputs in original list order [0 .. N-1]
        all_conds = []
        all_latents = []
        all_trim_frames = []
        for i, item in enumerate(items):
            comfy.model_management.throw_exception_if_processing_interrupted()
            cond, lat, trim = _package_minimax_h3_entry_stage4(item, stage_results[i], clip_results[i], cache=cache)
            all_conds.append(cond)
            all_latents.append(lat)
            all_trim_frames.append(trim)

        return all_conds, all_latents, all_trim_frames


def execute_advanced_minimax_h3_image_to_video(
    clip,
    vae,
    prompt,
    width,
    height,
    length,
    first_frame=None,
    last_frame=None,
    reference_images=None,
    fusion_images=None,
    visual_fusion_config=None,
    multiplier=1.0,
    ref_image_size="match",
    ref_image_pruning="off",
    ref_image_prune_threshold=1.5,
    ref_video_size="core",
    vlm_resolution=384,
    vlm_video_resolution=384,
    media_config=None,
    context_config=None,
    video=None,
    continuation_media=None,
    audio=None,
    audio_vae=None,
    audio_merge_mode="replace",
    token_fusion=False,
    temporal_fusion=False,
    temporal_token_fusion=False,
    text_blend_config=None,
    cache=None,
    enable_caching="all",
):
    """Build coordinated Qwen conditioning, H3 image controls, and AV latent."""
    item = {
        "clip": clip,
        "vae": vae,
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": length,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "reference_images": reference_images,
        "fusion_images": fusion_images,
        "visual_fusion_config": visual_fusion_config,
        "multiplier": multiplier,
        "ref_image_size": ref_image_size,
        "ref_image_pruning": ref_image_pruning,
        "ref_image_prune_threshold": ref_image_prune_threshold,
        "ref_video_size": ref_video_size,
        "vlm_resolution": vlm_resolution,
        "vlm_video_resolution": vlm_video_resolution,
        "media_config": media_config,
        "context_config": context_config,
        "video": video,
        "continuation_media": continuation_media,
        "audio": audio,
        "audio_vae": audio_vae,
        "audio_merge_mode": audio_merge_mode,
        "token_fusion": token_fusion,
        "temporal_fusion": temporal_fusion,
        "temporal_token_fusion": temporal_token_fusion,
        "text_blend_config": text_blend_config,
    }
    while isinstance(clip, (tuple, list)) and len(clip) > 0:
        clip = clip[0]
    if not is_minimax_h3_text_encoder(clip):
        raise ValueError("Advanced MiniMax H3 Image to Video requires the qwen3vl_32b text encoder.")
    if cache is not None:
        prep = _minimax_h3_stage0_prepare(item, cache)
        cond = _minimax_h3_stage3_clip(item, prep, cache)
        _minimax_h3_stage2_vae(item, prep, cache)
        _minimax_h3_stage3_audio_vae(item, prep, cache)
        conditioning, latent, _ = _package_minimax_h3_entry_stage4(item, prep, cond, cache=cache)
        return conditioning, latent

    all_conds, all_latents, _ = execute_batch_minimax_h3_image_to_video([item], enable_caching=enable_caching)
    return all_conds[0], all_latents[0]


def execute_advanced_visual_consensus(clip, prompt, system_prompt, vlm_resolution, image_inputs, joint_config, vae_resolution, ref_latent_mode, vae, multiplier, vae_dimension_multiple, apply_reference_latents, token_fusion=False, semantic_anchor=False, image_strength=1.0):
    """Run spatial fusion per resolution, then consensus over complete outputs."""
    if not isinstance(joint_config, dict):
        raise ValueError("Connect a Visual Consensus Configuration.")

    qwen_image21 = is_qwen_image21_text_encoder(clip)
    flux3 = is_flux3_text_encoder(clip)
    moss_image = is_moss_image_text_encoder(clip)
    minimax_h3 = is_minimax_h3_text_encoder(clip)
    if minimax_h3 and ref_latent_mode != "off":
        raise ValueError("MiniMax H3 reference latents require Core's MiniMax H3 reference conditioning node; set ref_latent_mode to off.")

    lanes, reference_images = build_visual_consensus_batch_lanes(image_inputs)
    if not lanes:
        clean_prompt, _ = prepare_image_placeholder_prompt(prompt, 0, False, "Advanced Visual Consensus Encoder")
        formatted_prompt = format_minimax_h3_prompt(clean_prompt, system_prompt) if minimax_h3 else _format_advanced_visual_consensus_prompt(clean_prompt, system_prompt, qwen_image21, flux3, moss_image)
        conditioning = encode_embedding_classical_scaled_bias(clip, formatted_prompt, skip_template=True)
        return _scale_and_attach_visual_consensus_references(clip, conditioning, reference_images, vae_resolution, ref_latent_mode, vae, multiplier, vae_dimension_multiple, apply_reference_latents, image_strength)

    spatial_enabled = bool(joint_config.get("enable_spatial_fusion", True))
    consensus_enabled = bool(joint_config.get("enable_consensus", True))
    if minimax_h3 and not consensus_enabled and len(lanes) > 1:
        raise ValueError("MiniMax H3 supports batch size 1; enable consensus or provide one batch lane.")
    visual_config = dict(joint_config["visual"])
    consensus_config = dict(joint_config["consensus"])
    visual_encoder_path = visual_config.get("visual_encoder_path", "grid-deepstack")

    image_count = max(len(lane) for lane in lanes)
    prepared_prompt, _ = prepare_image_placeholder_prompt(prompt, image_count, spatial_enabled or consensus_enabled, "Advanced Visual Consensus Encoder")
    if not any(marker in prepared_prompt for marker in ("<|image_pad|>", "<|image|>", "<|vision_start|>")):
        prepared_prompt = (VISION_BLOCK * image_count) + prepared_prompt
    if semantic_anchor and not minimax_h3:
        segments = prepared_prompt.split(VISION_BLOCK)
        anchored_prompt = [segments[0]]
        for index, segment in enumerate(segments[1:], start=1):
            marker = f"Picture {index}: {VISION_BLOCK}" if moss_image else f"<Picture {index}>: {VISION_BLOCK}"
            anchored_prompt.extend((marker, segment))
        prepared_prompt = "".join(anchored_prompt)
    full_prompt = format_minimax_h3_prompt(prepared_prompt, system_prompt) if minimax_h3 else _format_advanced_visual_consensus_prompt(prepared_prompt, system_prompt, qwen_image21, flux3, moss_image)

    if consensus_enabled:
        requested_samples = int(consensus_config.get("resolution_samples", 1))
        if requested_samples < 1 or requested_samples > 15 or requested_samples % 2 == 0:
            raise ValueError("Resolution samples must be an odd integer from 1 to 15.")
        effective_samples = requested_samples
    else:
        effective_samples = 1
    if consensus_enabled and effective_samples > 1 and resolve_vlm_resolution(vlm_resolution) is None:
        raise ValueError("Original VLM resolution cannot construct adjacent resolution samples; set resolution_samples to 1 or select a numeric VLM resolution.")

    completed_conditionings = []
    base_conditioning = None
    export_pending = True
    sample_tokens = None
    sample_range = None
    for lane in lanes:
        targets = vlm_resolution_samples(lane[0], vlm_resolution, effective_samples, consensus_config.get("sample_offset", VLM_RESOLUTION_STEP))
        if len(targets) < effective_samples:
            raise ValueError(f"Could not construct {effective_samples} distinct adjacent VLM resolution samples for this batch lane.")
        for target in targets:
            sources = lane if spatial_enabled or consensus_enabled else lane[:1]
            if spatial_enabled and token_fusion:
                token_sources = [_tokenize_visual_consensus_source(clip, source, target, full_prompt) for source in sources]
                if sample_tokens is None and token_sources:
                    sample_tokens = token_sources[0]
                token_fusion_config = dict(visual_config)
                token_fusion_config["save_blended_embeds"] = bool(export_pending and token_fusion_config.get("save_blended_embeds", False))
                completed = encode_token_fused_visual_sources(clip, token_sources, token_fusion_config, visual_encoder_path=visual_encoder_path)
                export_pending = False
                completed_conditionings.append(completed)
                if base_conditioning is None:
                    base_conditioning = completed
                continue
            branches = [_encode_visual_consensus_source(clip, source, target, full_prompt, visual_encoder_path) for source in sources]
            if sample_tokens is None and branches:
                sample_tokens = branches[0].get("tokens")
                sample_range = branches[0].get("visual_range")
            if spatial_enabled:
                completed = _spatially_fuse_visual_consensus_sources(branches, visual_config, clip, export_pending)
                export_pending = False
                completed_conditionings.append(completed)
                if base_conditioning is None:
                    base_conditioning = completed
            else:
                source_conditionings = [branch["conditioning"] for branch in branches]
                completed_conditionings.extend(source_conditionings)
                if base_conditioning is None:
                    base_conditioning = source_conditionings[0]

    conditioning = blend_complete_conditionings(completed_conditionings, consensus_config) if consensus_enabled else batch_complete_conditionings(completed_conditionings)
    return _scale_and_attach_visual_consensus_references(clip, conditioning, reference_images, vae_resolution, ref_latent_mode, vae, multiplier, vae_dimension_multiple, apply_reference_latents, image_strength, sample_tokens, sample_range)


def _scale_and_attach_visual_consensus_references(clip, conditioning, reference_images, vae_resolution, ref_latent_mode, vae, multiplier, vae_dimension_multiple, apply_reference_latents, image_strength=1.0, tokens=None, visual_ranges=None):
    if multiplier != 1.0:
        conditioning = [[tensor * multiplier, {**metadata, **({"pooled_output": metadata["pooled_output"] * multiplier} if metadata.get("pooled_output") is not None else {})}] for tensor, metadata in conditioning]

    if image_strength != 1.0 and reference_images:
        for item in conditioning:
            c_tensor = item[0]
            c_meta = item[1]
            ctx_bias = build_context_attention_bias(tokens, c_tensor, image_strength=image_strength, visual_ranges=visual_ranges)
            if ctx_bias is not None:
                c_meta["context_attention_bias"] = ctx_bias

    ref_latents = []
    if vae is not None and ref_latent_mode != "off":
        target = None if int(vae_resolution) <= 0 else int(vae_resolution)
        for image in reference_images:
            if "single" in ref_latent_mode and ref_latents:
                break
            if is_qwen_image21_text_encoder(clip):
                _, s_vae = prepare_qwen_image21_image(image, 0 if target is None else target)
                ref_latents.append(vae.encode(s_vae))
            else:
                prepared = prepare_vae_reference_image(image.movedim(-1, 1), target, vae_dimension_multiple)
                ref_latents.append(vae.encode(prepared.movedim(1, -1)[..., :3]))
    return apply_reference_latents(clip, conditioning, ref_latents, ref_latent_mode)


def resolve_reference_latent_output(ref_latents: list | None) -> dict | None:
    """Consolidates encoded reference latent dictionaries or tensors for node output."""
    if not ref_latents:
        return None

    def _extract_samples(entry):
        if isinstance(entry, Mapping) and "samples" in entry:
            return entry["samples"]
        if torch.is_tensor(entry):
            return entry
        return None

    samples_list = [_extract_samples(l) for l in ref_latents]
    valid_samples = [s for s in samples_list if s is not None]
    if not valid_samples:
        return ref_latents[0] if isinstance(ref_latents[0], Mapping) else None

    if len(valid_samples) == 1:
        return {"samples": valid_samples[0]}

    first = valid_samples[0]
    if all(s.shape[1:] == first.shape[1:] for s in valid_samples[1:]):
        return {"samples": torch.cat(valid_samples, dim=0)}
    return {"samples": first}


def krea2_token_ids(clip, text):
    tok = clip.tokenize(text)
    key = next(iter(tok))
    return [t[0] if isinstance(t, tuple) else t for t in tok[key][0]]


def find_subsequence(seq, sub, lo, hi):
    out = []
    n = len(sub)
    if n == 0:
        return out
    for i in range(lo, hi - n + 1):
        if seq[i:i + n] == sub:
            out.append(i)
    return out


def krea2_attn_forward_weight(self, x, freqs=None, mask=None, transformer_options={}):

    q, k, v, gate = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
    q = rearrange(q, "B L (H D) -> B H L D", H=self.heads)
    k = rearrange(k, "B L (H D) -> B H L D", H=self.kvheads)
    v = rearrange(v, "B L (H D) -> B H L D", H=self.kvheads)

    weights = transformer_options.get("krea2_token_weights")
    q, k = self.qknorm(q, k)
    if freqs is not None:
        q, k = apply_rope(q, k, freqs)
    if self.kvheads != self.heads:
        rep = self.heads // self.kvheads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    bias = None
    if weights and any(kb != 0.0 for _, kb in weights):
        bias = q.new_zeros(1, 1, 1, k.shape[2])
        for pos, kb in weights:
            if kb != 0.0 and pos < bias.shape[-1]:
                bias[..., pos] = kb
    if bias is not None:
        if mask is None:
            mask = bias
        else:
            if mask.dtype == torch.bool:
                additive_mask = torch.zeros(mask.shape, device=mask.device, dtype=q.dtype)
                additive_mask.masked_fill_(~mask, -torch.finfo(q.dtype).max)
            else:
                additive_mask = mask.to(dtype=q.dtype)
            mask = additive_mask + bias.to(device=mask.device, dtype=q.dtype)
    out = optimized_attention(q, k, v, self.heads, mask=mask, skip_reshape=True, transformer_options=transformer_options)
    return self.wo(out * torch.sigmoid(gate))


def prepare_krea2_edit_reference_latent(image: torch.Tensor, vae, target_width: int, target_height: int, fit_mode: str = "fit") -> torch.Tensor:
    """Pre-sample pixel fitting and VAE encoding for Krea2 reference images.

    Pre-fits source image to target canvas in pixel space before VAE encoding.
    Running at node execution time prevents mid-sampler VAE execution and DiT
    VRAM eviction.
    """
    if not torch.is_tensor(image) or image.ndim != 4:
        raise ValueError("Source image must be a 4D BHWC tensor.")
    if vae is None:
        raise ValueError("VAE is required to encode source image to latent.")

    px_h = int(target_height)
    px_w = int(target_width)
    img = image.movedim(-1, 1)  # B,H,W,C -> B,C,H,W
    ih, iw = img.shape[-2:]

    if fit_mode == "fit":
        sc = min(px_h / ih, px_w / iw)
        crop_tol = 0.08
        if ih * sc >= px_h * (1 - crop_tol) and iw * sc >= px_w * (1 - crop_tol):
            s = max(px_h / ih, px_w / iw)
            ch, cw = min(ih, int(round(px_h / s))), min(iw, int(round(px_w / s)))
            y0, x0 = (ih - ch) // 2, (iw - cw) // 2
            img = img[..., y0:y0 + ch, x0:x0 + cw]
            nh, nw = px_h, px_w
        else:
            nh = min(max(16, int(ih * sc) // 16 * 16), max(16, px_h // 16 * 16))
            nw = min(max(16, int(iw * sc) // 16 * 16), max(16, px_w // 16 * 16))
            ch2 = min(ih, max(1, int(round(nh / sc))))
            cw2 = min(iw, max(1, int(round(nw / sc))))
            y0, x0 = (ih - ch2) // 2, (iw - cw2) // 2
            img = img[..., y0:y0 + ch2, x0:x0 + cw2]
        img = F.interpolate(img.float(), size=(nh, nw), mode="bicubic", antialias=True)
        return vae.encode(img.movedim(1, -1)[..., :3].clamp(0, 1))

    s = max(px_h / ih, px_w / iw)
    ch, cw = min(ih, int(round(px_h / s))), min(iw, int(round(px_w / s)))
    y0, x0 = (ih - ch) // 2, (iw - cw) // 2
    img = img[..., y0:y0 + ch, x0:x0 + cw]
    img = F.interpolate(img.float(), size=(px_h, px_w), mode="bicubic", antialias=True)
    return vae.encode(img.movedim(1, -1)[..., :3].clamp(0, 1))

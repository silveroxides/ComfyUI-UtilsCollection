"""Model-scoped patch helpers for diffusion-model cache nodes."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import inspect
import logging
import math
import os
import re
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

import comfy.ldm.common_dit
import comfy.lora
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.ideogram4 import model as ideogram4_model
from comfy.ldm.krea2 import model as krea2_model

from .minimax_h3_timeline_helpers import MINIMAX_H3_CONTEXT_CONFIG_TYPE as MINIMAX_H3_CONTEXT_CONFIG_TYPE
from .minimax_h3_timeline_helpers import h3_frames_to_video_latents, h3_snap_frame_count

try:
    from comfy.ldm.moss_image import model as moss_image_model
except ImportError:
    moss_image_model = None
import comfy.ldm.modules.attention
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.patcher_extension
import comfy.utils
import folder_paths
from comfy.ldm.minimax import model as minimax_model
from comfy.text_encoders.minimax import process_video_block, token_tags_from_embeds_info

from .helper_functions import read_uel_safetensors_dict

MINIMAX_H3_CACHE_OWNER_KEY = "utilscollection_minimax_h3_cache"
MINIMAX_H3_PDD_OWNER_KEY = "utilscollection_minimax_h3_pdd_acc"
UNIFIED_ATTENTION_OWNER_KEY = "utilscollection_unified_attention"
MINIMAX_H3_RADIAL_WRAPPER_KEY = "utilscollection_minimax_h3_radial"
MINIMAX_H3_RADIAL_STATE_KEY = "utilscollection_minimax_h3_radial_state"
MINIMAX_H3_SLA_WRAPPER_KEY = "utilscollection_minimax_h3_sla"
MINIMAX_H3_SLA_STATE_KEY = "utilscollection_minimax_h3_sla_state"
MINIMAX_H3_SLA_SAMPLING_SCOPE_KEY = "utilscollection_minimax_h3_sla_sampling_scope"
MINIMAX_H3_SOL_WRAPPER_KEY = "utilscollection_minimax_h3_sol"
MINIMAX_H3_SOL_STATE_KEY = "utilscollection_minimax_h3_sol_state"
MINIMAX_H3_SOL_SAMPLING_SCOPE_KEY = "utilscollection_minimax_h3_sol_sampling_scope"
SPARK_ATTN_CALLBACK_KEY = "utilscollection_spark_attn"
SPARK_ATTN_HEAD_DIM = 128
SPARK_ATTN_BLOCK_SIZE = 64
SPARK_ATTN_PRODUCER_CHUNK = 4096
MINIMAX_H3_PROJECTION_FOLDER = "clip_projections"
MINIMAX_H3_PROJECTED_KEY = "qwen3vl_32b"
MINIMAX_H3_PROJECTION_PATCH_KEY = "utilscollection_minimax_h3_projection"
MINIMAX_H3_SOURCE_KEYS = {"qwen3vl_4b", "qwen3vl_8b"}
MINIMAX_H3_PAD_TOKEN = 151643
MINIMAX_H3_VISION_START = 151652
MINIMAX_H3_VISION_END = 151653
IDEOGRAM4_DEBANNER_WRAPPER_KEY = "utilscollection_ideogram4_debanner"
IDEOGRAM4_DEBANNER_STATE_KEY = "utilscollection_ideogram4_debanner_state"
IDEOGRAM4_DEBANNER_BUNDLE = Path(__file__).resolve().parent.parent / "models" / "ideogram4_correction_v1.safetensors"
KREA2_NAG_DIFFUSION_WRAPPER_KEY = "utilscollection_krea2_nag_diffusion"
KREA2_NAG_CALC_COND_WRAPPER_KEY = "utilscollection_krea2_nag_calc_cond"
KREA2_NAG_PREDICT_NOISE_WRAPPER_KEY = "utilscollection_krea2_nag_predict_noise"
KREA2_NAG_STATE_KEY = "utilscollection_krea2_nag_state"
KREA2_NAG_NEG_CONTEXT_KEY = "utilscollection_krea2_nag_neg_context"
KREA2_NAG_CFG_SCALE_KEY = "utilscollection_krea2_nag_cfg_scale"
KREA2_NAG_ATTN_STEP_KEY = "utilscollection_krea2_nag_attn_step"
KREA2_EDIT_OWNER_KEY = "utilscollection_krea2_edit"
KREA2_EDIT_OUTER_SAMPLE_WRAPPER_KEY = "utilscollection_krea2_edit_outer_sample"
KREA2_EDIT_ROPE_POSITIONS = ("aligned (trained)", "beside (right of target)", "bag of features")
KREA2_EDIT_BOOST_MODES = ("Fast / Key Scaling (FlashAttention)", "Exact / Logit Bias")
MOSS_IMAGE_EDIT_DIFFUSION_WRAPPER_KEY = "utilscollection_moss_image_edit_diffusion"
MOSS_IMAGE_EDIT_OUTER_SAMPLE_WRAPPER_KEY = "utilscollection_moss_image_edit_outer_sample"
MOSS_IMAGE_EDIT_ROPE_MODES = ("spatial_aligned", "reference_axis")
MOSS_IMAGE_EDIT_PRESETS: dict[str, dict[str, Any]] = {
    "balanced_edit": {
        "rope_mode": "spatial_aligned",
        "ref_kv_scale": 1.0,
        "structure_scale": 1.0,
        "structure_end_sigma": 0.35,
        "lowpass_kernel": 5,
        "uncond_ref_anchor": 0.35,
        "noise_anchor": 0.25,
        "end_percent": 0.95
    },
    "preserve_structure": {
        "rope_mode": "spatial_aligned",
        "ref_kv_scale": 1.15,
        "structure_scale": 1.35,
        "structure_end_sigma": 0.20,
        "lowpass_kernel": 3,
        "uncond_ref_anchor": 0.55,
        "noise_anchor": 0.40,
        "end_percent": 1.0
    },
    "subject_reference": {
        "rope_mode": "reference_axis",
        "ref_kv_scale": 1.10,
        "structure_scale": 0.0,
        "structure_end_sigma": 0.60,
        "lowpass_kernel": 7,
        "uncond_ref_anchor": 0.0,
        "noise_anchor": 0.0,
        "end_percent": 0.92
    },
    "style_reference": {
        "rope_mode": "reference_axis",
        "ref_kv_scale": 0.85,
        "structure_scale": 0.0,
        "structure_end_sigma": 0.70,
        "lowpass_kernel": 9,
        "uncond_ref_anchor": 0.0,
        "noise_anchor": 0.0,
        "end_percent": 0.85
    },
    "inpaint_only": {
        "rope_mode": "spatial_aligned",
        "ref_kv_scale": 0.95,
        "structure_scale": 0.25,
        "structure_end_sigma": 0.50,
        "lowpass_kernel": 5,
        "uncond_ref_anchor": 0.20,
        "noise_anchor": 0.15,
        "end_percent": 1.0
    },
}


def _register_minimax_h3_projection_folder() -> None:
    path = os.path.join(folder_paths.models_dir, MINIMAX_H3_PROJECTION_FOLDER)
    if MINIMAX_H3_PROJECTION_FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[MINIMAX_H3_PROJECTION_FOLDER] = ([path], {".safetensors"})
    else:
        folder_paths.add_model_folder_path(MINIMAX_H3_PROJECTION_FOLDER, path)


_register_minimax_h3_projection_folder()


def list_minimax_h3_projections() -> list[str]:
    return [name for name in folder_paths.get_filename_list(MINIMAX_H3_PROJECTION_FOLDER) if name.lower().endswith(".safetensors")]


def _projection_scalar(data: dict[str, Any], metadata: dict[str, str], key: str) -> int:
    value = metadata.get(key, data.get(key))
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"Projection {key} must contain one value.")
        value = value.item()
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Projection is missing a valid {key} value.") from exc


def load_minimax_h3_projection(name: str) -> tuple[dict[str, torch.Tensor], int]:
    if not name.lower().endswith(".safetensors"):
        raise ValueError("MiniMax H3 projections must use the .safetensors format.")
    path = folder_paths.get_full_path_or_raise(MINIMAX_H3_PROJECTION_FOLDER, name)
    data, metadata = read_uel_safetensors_dict(path)
    required = ("mean_in", "std_in", "mean_out", "std_out")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Projection is missing required tensors: {', '.join(missing)}.")
    tap = _projection_scalar(data, metadata, "tap")
    return data, tap


def _projection_layers(data: dict[str, torch.Tensor]) -> list[int]:
    layers = set()
    for key in data:
        if not key.startswith("mlp."):
            continue
        parts = key.split(".")
        if len(parts) != 3 or parts[2] not in {"weight", "bias"}:
            raise ValueError(f"Unsupported projection tensor: {key}.")
        try:
            layers.add(int(parts[1]))
        except ValueError as exc:
            raise ValueError(f"Unsupported projection tensor: {key}.") from exc
    return sorted(layers)


class MiniMaxH3ProjectionModel(torch.nn.Module):

    def __init__(self, data: dict[str, torch.Tensor], tap: int):
        super().__init__()
        self.tap = tap
        for key in ("mean_in", "std_in", "mean_out", "std_out"):
            value = data[key]
            if value.ndim != 1 or not torch.is_floating_point(value):
                raise ValueError(f"Projection {key} must be a floating-point vector.")
            self.register_buffer(key, value.float())
        d_in = self.mean_in.shape[0]
        d_out = self.mean_out.shape[0]
        if self.std_in.shape != self.mean_in.shape or self.std_out.shape != self.mean_out.shape:
            raise ValueError("Projection mean and standard-deviation shapes must match.")
        if torch.any(self.std_in == 0) or torch.any(self.std_out == 0):
            raise ValueError("Projection standard deviations must be nonzero.")

        weight = data.get("W")
        if weight is not None:
            if weight.ndim != 2 or tuple(weight.shape) != (d_in, d_out):
                raise ValueError(f"Projection W must have shape [{d_in}, {d_out}].")
            self.linear_weight = torch.nn.Parameter(weight.float())
        else:
            self.register_parameter("linear_weight", None)

        residual_layers = []
        previous_out = d_in
        layer_indices = _projection_layers(data)
        for position, index in enumerate(layer_indices):
            weight_key = f"mlp.{index}.weight"
            bias_key = f"mlp.{index}.bias"
            if weight_key not in data:
                raise ValueError(f"Projection residual layer {index} has no weight.")
            residual_weight = data[weight_key]
            if residual_weight.ndim != 2 or residual_weight.shape[1] != previous_out:
                raise ValueError(f"Projection residual layer {index} has incompatible dimensions.")
            linear = torch.nn.Linear(residual_weight.shape[1], residual_weight.shape[0], bias=bias_key in data, dtype=residual_weight.dtype)
            linear.weight = torch.nn.Parameter(residual_weight)
            if bias_key in data:
                bias = data[bias_key]
                if bias.ndim != 1 or bias.shape[0] != residual_weight.shape[0]:
                    raise ValueError(f"Projection residual layer {index} has an incompatible bias.")
                linear.bias = torch.nn.Parameter(bias)
            residual_layers.append(linear)
            if position < len(layer_indices) - 1:
                residual_layers.append(torch.nn.GELU())
            previous_out = residual_weight.shape[0]
        if residual_layers and previous_out != d_out:
            raise ValueError(f"Projection residual output must have {d_out} dimensions.")
        self.residual = torch.nn.Sequential(*residual_layers) if residual_layers else None
        if self.linear_weight is None and self.residual is None:
            raise ValueError("Projection requires a linear matrix or residual network.")

        sink = data.get("sink_out")
        if sink is not None:
            if sink.ndim != 1 or sink.shape[0] != d_out:
                raise ValueError(f"Projection sink_out must have {d_out} values.")
            self.register_buffer("sink_out", sink.float())
        else:
            self.register_buffer("sink_out", None)
        self.device = torch.device("cpu")

    @property
    def input_dimensions(self) -> int:
        return self.mean_in.shape[0]

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden.float()
        if hidden.shape[-1] != self.input_dimensions:
            raise ValueError(f"Connected encoder produces {hidden.shape[-1]} dimensions, but projection expects {self.input_dimensions}.")
        normalized = (hidden - self.mean_in) / self.std_in
        projected = normalized @ self.linear_weight if self.linear_weight is not None else None
        if self.residual is not None:
            residual_dtype = self.residual[0].weight.dtype
            residual = self.residual(normalized.to(residual_dtype)).float()
            projected = residual if projected is None else projected + residual
        output = projected * self.std_out + self.mean_out
        if self.sink_out is not None and output.shape[1] > 0:
            output[:, 0] = self.sink_out
        return output


class _MiniMaxH3ProjectedTokenizer:
    clip_name = MINIMAX_H3_PROJECTED_KEY

    def __init__(self, source_tokenizer: Any, source_key: str):
        self.source_tokenizer = source_tokenizer
        self.source_key = source_key
        self.raw_tokenizer = getattr(source_tokenizer, source_key)

    def _text_entries(self, text: str) -> list[tuple]:
        if not text:
            return []
        batches = self.raw_tokenizer.tokenize_with_weights(text, return_word_ids=False, disable_weights=True)
        if len(batches) != 1:
            raise ValueError("MiniMax H3 projected text exceeds the supported prompt length.")
        return list(batches[0])

    @staticmethod
    def _vision_entry(data: torch.Tensor, video_block: bool = False) -> dict[str, Any]:
        entry = {"type": "image", "data": data, "original_type": "image"}
        if video_block:
            entry["minimax_video_block"] = True
        return entry

    def tokenize_with_weights(self, text: str, return_word_ids: bool = False, images: list = [], minimax_ref_items=None, **_kwargs) -> dict[str, list[list[tuple]]]:
        entries = []

        def add_text(value: str) -> None:
            entries.extend(self._text_entries(value))

        def add_vision(data: torch.Tensor, video_block: bool = False) -> None:
            entries.append((MINIMAX_H3_VISION_START, 1.0))
            entries.append((self._vision_entry(data, video_block), 1.0))
            entries.append((MINIMAX_H3_VISION_END, 1.0))

        if minimax_ref_items:
            counters = {"image": 0, "audio": 0, "video": 0}
            for item in minimax_ref_items:
                kind = item["type"]
                if kind not in counters:
                    raise ValueError(f"Unsupported MiniMax H3 reference type: {kind}.")
                counters[kind] += 1
                if kind == "image":
                    add_text(f"<Picture {counters[kind]}>: ")
                    add_vision(item["data"])
                elif kind == "audio":
                    add_text(f"<Audio {counters[kind]}>: ")
                else:
                    frames = item["data"]
                    timestamps = item.get("timestamps")
                    if timestamps is None:
                        timestamps = [index / 2.0 for index in range(frames.shape[0])]
                    else:
                        timestamps = list(timestamps)
                    if frames.shape[0] % 2:
                        frames = torch.cat([frames, frames[-1:]], dim=0)
                        timestamps.append(timestamps[-1])
                    add_text(f"<Video {counters[kind]}>: ")
                    for index in range(0, frames.shape[0], 2):
                        midpoint = (timestamps[index] + timestamps[index + 1]) / 2.0
                        add_text(f"<{float(midpoint):.1f} seconds>")
                        add_vision(frames[index:index + 2], video_block=True)
        else:
            for index, image in enumerate(images, start=1):
                add_text(f"<Picture {index}>: ")
                add_vision(image)
        add_text(text)
        if not entries:
            entries.append((MINIMAX_H3_PAD_TOKEN, 1.0))
        if return_word_ids:
            entries = [entry + (0, ) for entry in entries]
        return {MINIMAX_H3_PROJECTED_KEY: [entries]}


class MiniMaxH3ProjectedCLIP:

    def __init__(self, base: Any, projection_name: str, projection_model: MiniMaxH3ProjectionModel | None = None, projection_patcher: Any = None, original_methods: tuple[Callable, Callable] | None = None):
        source_key = getattr(base.cond_stage_model, "clip_name", None)
        if source_key not in MINIMAX_H3_SOURCE_KEYS:
            raise ValueError("MiniMax H3 projection requires a Qwen3-VL 4B or 8B text encoder.")
        source_model = getattr(base.cond_stage_model, getattr(base.cond_stage_model, "clip", ""), None)
        if type(source_model).__module__ != "comfy.text_encoders.qwen3vl":
            raise ValueError("MiniMax H3 projection requires the generic Qwen3-VL wrapper. Load the 4B or 8B encoder with CLIP type minimax.")
        if projection_model is None:
            data, tap = load_minimax_h3_projection(projection_name)
            projection_model = MiniMaxH3ProjectionModel(data, tap)
        self._base = base
        self._projection_name = projection_name
        self._projection_model = projection_model
        self._source_key = source_key
        self._capture = {}
        self.tokenizer = _MiniMaxH3ProjectedTokenizer(base.tokenizer, source_key)
        self._base.clip_layer(projection_model.tap)

        if projection_patcher is None:
            offload_device = comfy.model_management.text_encoder_offload_device()
            projection_model.to(offload_device)
            projection_model.device = offload_device
            projection_patcher = comfy.model_patcher.CoreModelPatcher(projection_model, load_device=base.patcher.load_device, offload_device=offload_device)
        self._projection_patcher = projection_patcher
        self._install_encoder_patches(original_methods)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _install_encoder_patches(self, original_methods: tuple[Callable, Callable] | None) -> None:
        owner_name = self._base.cond_stage_model.clip
        submodel = getattr(self._base.cond_stage_model, owner_name)
        transformer = submodel.transformer
        prefix = f"{owner_name}.transformer"
        if original_methods is None:
            original_preprocess = self._base.patcher.get_model_object(f"{prefix}.preprocess_embed")
            original_forward = self._base.patcher.get_model_object(f"{prefix}.forward")
        else:
            original_preprocess, original_forward = original_methods
        self._original_methods = (original_preprocess, original_forward)

        def preprocess_embed(current, embed, device):
            if embed.get("type") == "image" and embed.get("minimax_video_block", False):
                flattened, grid = process_video_block(embed["data"])
                merged, deepstack = current.visual(flattened.to(device, dtype=torch.float32), grid)
                return merged, {"grid": grid, "deepstack": deepstack}
            return original_preprocess(embed, device)

        def forward(_current, *args, **kwargs):
            if self._capture.get("active"):
                embeds_info = kwargs.get("embeds_info", [])
                embeds = kwargs.get("embeds")
                if embeds is not None:
                    self._capture["tags"] = token_tags_from_embeds_info(embeds.shape[1], embeds_info)
            return original_forward(*args, **kwargs)

        self._cache_owned_methods = {f"{prefix}.preprocess_embed": types.MethodType(preprocess_embed, transformer), f"{prefix}.forward": types.MethodType(forward, transformer)}
        for path, method in self._cache_owned_methods.items():
            self._base.patcher.add_object_patch(path, method)

    def h3_cache_identity(self):
        return {"base": self._base, "model": self._projection_model, "patcher": self._projection_patcher, "name": self._projection_name, "source": self._source_key, "tap": self._projection_model.tap, "original_methods": self._original_methods, "owned_methods": self._cache_owned_methods}

    def clone(self):
        return MiniMaxH3ProjectedCLIP(self._base.clone(), self._projection_name, projection_model=self._projection_model, projection_patcher=self._projection_patcher.clone(), original_methods=self._original_methods)

    def tokenize(self, text: str, return_word_ids: bool = False, **kwargs):
        return self.tokenizer.tokenize_with_weights(text, return_word_ids, **kwargs)

    def _source_tokens(self, tokens: dict) -> dict:
        try:
            batches = tokens[MINIMAX_H3_PROJECTED_KEY]
        except (KeyError, TypeError) as exc:
            raise ValueError("Projected MiniMax H3 CLIP requires qwen3vl_32b tokens.") from exc
        return {self._source_key: batches}

    def _capture_encode(self, function: Callable, tokens: dict):
        self._capture.clear()
        self._capture["active"] = True
        try:
            output = function(self._source_tokens(tokens))
            tags = self._capture.get("tags")
        finally:
            self._capture.clear()
        if not torch.is_tensor(tags):
            raise RuntimeError("Projected MiniMax H3 encoder did not produce modality tags.")
        return output, tags

    def _project(self, hidden: torch.Tensor) -> torch.Tensor:
        comfy.model_management.load_models_gpu([self._projection_patcher])
        device = self._projection_patcher.load_device
        with comfy.model_management.cuda_device_context(device):
            projected = self._projection_model(hidden.to(device))
        return projected.to(comfy.model_management.intermediate_device())

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        output, tags = self._capture_encode(lambda source: self._base.encode_from_tokens(source, return_pooled=True, return_dict=True), tokens)
        output["cond"] = self._project(output["cond"])
        output["minimax_token_tags"] = tags
        if return_dict:
            return output
        pooled = output.get("pooled_output")
        if return_pooled:
            return output["cond"], pooled
        return output["cond"]

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict={}, show_pbar=True):
        conditioning, tags = self._capture_encode(lambda source: self._base.encode_from_tokens_scheduled(source, unprojected=unprojected, add_dict=add_dict, show_pbar=show_pbar), tokens)
        projected = []
        for hidden, metadata in conditioning:
            metadata = metadata.copy()
            metadata["minimax_token_tags"] = tags
            projected.append([self._project(hidden), metadata])
        return projected


def patch_minimax_h3_clip_projection(clip: Any, projection_name: str) -> MiniMaxH3ProjectedCLIP:
    return MiniMaxH3ProjectedCLIP(clip.clone(), projection_name)


PDD_VIDEO_SHIFT = 12.0
PDD_AUDIO_SHIFT = 3.0
PDD_KNOT_TOLERANCE = 1e-4
PDD_DEFAULT_PARTITIONS = {5: (8, 8, 8, 4, 4), 6: (8, 8, 4, 4, 4, 4), 7: (8, 4, 4, 4, 4, 4, 4)}
PDD_HEAD_KEYS = ("proj_out.weight", "proj_out.bias", "audio_proj_out.weight", "audio_proj_out.bias")
PDD_WRAPPER_KEY = "utilscollection_minimax_h3_pdd_acc"
PDD_ADDITIONAL_MODEL_KEY = "utilscollection_minimax_h3_pdd_heads"
PDD_FINAL_FORWARD_PATH = "diffusion_model.final_layer.forward"
PDD_BASIS_DIR = Path(__file__).resolve().parent / "assets" / "minimax_h3_pdd"


def shifted_pdd_sigma(shift: float, t):
    return shift * t / (1.0 + (shift - 1.0) * t)


def pdd_fine_sigmas(shift: float, num_steps: int) -> tuple[float, ...]:
    times = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    values = shifted_pdd_sigma(shift, times)
    values[0] = 1.0
    values[-1] = 0.0
    return tuple(float(value) for value in values)


def resolve_pdd_partition(num_steps: int, nfe: int, partition_text: str = "", trained_block: int = 4) -> tuple[int, ...]:
    text = (partition_text or "").strip()
    if text:
        try:
            sizes = tuple(int(part) for part in text.replace(" ", "").split(",") if part)
        except ValueError as exc:
            raise ValueError(f"partition '{partition_text}' is not a comma-separated integer list") from exc
        if any(size < 1 for size in sizes) or sum(sizes) != num_steps:
            raise ValueError(f"partition {sizes} must contain positive block sizes summing to {num_steps}; received {sum(sizes)}")
    elif num_steps % nfe == 0:
        sizes = (num_steps // nfe, ) * nfe
    elif nfe in PDD_DEFAULT_PARTITIONS and sum(PDD_DEFAULT_PARTITIONS[nfe]) == num_steps:
        sizes = PDD_DEFAULT_PARTITIONS[nfe]
    else:
        raise ValueError(f"nfe {nfe} does not divide the {num_steps}-step PDD grid and has no default partition")
    allowed = (trained_block, 2 * trained_block)
    invalid = sorted({size for size in sizes if size not in allowed})
    if invalid:
        raise ValueError(f"partition {sizes} contains block sizes {invalid} outside the trained envelope {allowed}")
    return sizes


def pdd_partition_starts(sizes: tuple[int, ...]) -> tuple[int, ...]:
    starts = []
    offset = 0
    for size in sizes:
        starts.append(offset)
        offset += size
    return tuple(starts)


def pdd_block_boundaries(num_steps: int, sizes: tuple[int, ...]) -> tuple[float, ...]:
    fine = pdd_fine_sigmas(PDD_VIDEO_SHIFT, num_steps)
    return tuple(fine[start] for start in pdd_partition_starts(sizes)) + (0.0, )


def fuse_pdd_heads(bank_weight: torch.Tensor, bank_bias: torch.Tensor, fine: tuple[float, ...], sizes: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    intervals = [fine[index] - fine[index + 1] for index in range(bank_weight.shape[0])]
    weights = bank_weight.to(torch.float64)
    biases = bank_bias.to(torch.float64)
    fused_weights = []
    fused_biases = []
    for start, size in zip(pdd_partition_starts(sizes), sizes):
        indices = range(start, start + size)
        span = sum(intervals[index] for index in indices)
        fused_weights.append(sum((intervals[index] / span) * weights[index] for index in indices).to(torch.float32))
        fused_biases.append(sum((intervals[index] / span) * biases[index] for index in indices).to(torch.float32))
    return torch.stack(fused_weights).contiguous(), torch.stack(fused_biases).contiguous()


def select_pdd_block(sigma: float, bounds: tuple[float, ...], on_off_grid: str) -> int:
    count = len(bounds) - 1
    for index in range(count):
        if abs(sigma - bounds[index]) <= PDD_KNOT_TOLERANCE:
            return index
    if abs(sigma - bounds[-1]) <= PDD_KNOT_TOLERANCE:
        return count - 1
    if on_off_grid == "error":
        expected = ", ".join(f"{value:.6f}" for value in bounds)
        raise ValueError(f"MiniMax H3 PDD evaluated at sigma {sigma:.6f}, outside trained boundaries [{expected}]. Use this node's SIGMAS output with a sampler that evaluates only those boundaries.")
    if sigma >= bounds[0]:
        return 0
    for index in range(count):
        if sigma > bounds[index + 1]:
            return index
    return count - 1


def convert_pdd_lora(state_dict: dict[str, torch.Tensor], alpha: float) -> tuple[dict[str, torch.Tensor], set[str]]:
    converted = {}
    consumed = set()

    def take(key):
        consumed.add(key)
        return state_dict[key]

    def emit(destination, down, up, alpha_value):
        converted[f"{destination}.lora_A.weight"] = down.contiguous()
        converted[f"{destination}.lora_B.weight"] = up.contiguous()
        converted[f"{destination}.alpha"] = torch.tensor(float(alpha_value))

    def convert_qkv(source, destination):
        parts = [(take(f"{source}.attn.to_{name}.lora_down"), take(f"{source}.attn.to_{name}.lora_up")) for name in ("q", "k", "v")]
        rank = parts[0][0].shape[0]
        output = parts[0][1].shape[0]
        down = torch.cat([part[0] for part in parts], dim=0)
        up = torch.zeros(output * 3, rank * 3, dtype=parts[0][1].dtype)
        for index, (_, value) in enumerate(parts):
            up[index * output:(index + 1) * output, index * rank:(index + 1) * rank] = value
        emit(f"{destination}.attn.qkv_proj", down, up, alpha * 3.0)

    def convert_linear(source, destination, half_swap=False):
        down = take(f"{source}.lora_down")
        up = take(f"{source}.lora_up")
        if half_swap:
            midpoint = up.shape[0] // 2
            up = torch.cat((up[midpoint:], up[:midpoint]), dim=0)
        emit(destination, down, up, alpha)

    trunk_blocks = sorted({int(match.group(1)) for key in state_dict if (match := re.match(r"transformer_blocks\.(\d+)\.", key))})
    refiner_blocks = sorted({int(match.group(1)) for key in state_dict if (match := re.match(r"token_refiner\.refiner_blocks\.(\d+)\.", key))})
    for index in trunk_blocks:
        source = f"transformer_blocks.{index}"
        destination = f"diffusion_model.blocks.{index}"
        convert_qkv(source, destination)
        convert_linear(f"{source}.attn.to_out.0", f"{destination}.attn.out_proj")
        convert_linear(f"{source}.ff.net.0.proj", f"{destination}.mlp.fc1", True)
        convert_linear(f"{source}.ff.net.2", f"{destination}.mlp.fc2")
        if f"{source}.adaln_proj.linear.lora_down" in state_dict:
            convert_linear(f"{source}.adaln_proj.linear", f"{destination}.adaln_proj.linear")
    for index in refiner_blocks:
        source = f"token_refiner.refiner_blocks.{index}"
        destination = f"diffusion_model.token_refiner.blocks.{index}"
        convert_qkv(source, destination)
        convert_linear(f"{source}.attn.to_out.0", f"{destination}.attn.out_proj")
        convert_linear(f"{source}.ff.net.0.proj", f"{destination}.mlp.fc1", True)
        convert_linear(f"{source}.ff.net.2", f"{destination}.mlp.fc2")
    return converted, set(state_dict) - consumed


def split_pdd_state_dict(state_dict: dict[str, torch.Tensor], metadata: dict[str, str] | None, filename: str):
    metadata = metadata or {}
    config = {"num_steps": int(metadata.get("pdd_num_steps", 32)), "block_size": int(metadata.get("pdd_block_size", 4)), "alpha": float(metadata.get("lora_alpha", 64.0))}
    missing = [key for key in PDD_HEAD_KEYS if key not in state_dict]
    if missing:
        raise ValueError(f"{filename} is missing PDD head tensors: {missing}")
    heads = tuple(state_dict.pop(key) for key in PDD_HEAD_KEYS)
    video_weight, video_bias, audio_weight, audio_bias = heads
    steps = config["num_steps"]
    valid = video_weight.ndim == 3 and video_bias.shape == video_weight.shape[:2] and audio_weight.ndim == 3 and audio_bias.shape == audio_weight.shape[:2] and video_weight.shape[0] == steps and audio_weight.shape[0] == steps
    if not valid:
        raise ValueError(f"{filename} has invalid PDD head shapes: video {list(video_weight.shape)}, video bias {list(video_bias.shape)}, audio {list(audio_weight.shape)}, audio bias {list(audio_bias.shape)}")
    if any(key.startswith("diffusion_model.") for key in state_dict):
        invalid = [key for key in state_dict if not (key.startswith("diffusion_model.") and key.endswith((".lora_A.weight", ".lora_B.weight", ".alpha")))]
        if invalid:
            raise ValueError(f"{filename} contains unexpected converted keys: {invalid[:4]}")
        config["source_format"] = "converted"
        lora_state = dict(state_dict)
    else:
        config["source_format"] = "original"
        lora_state, leftovers = convert_pdd_lora(state_dict, config["alpha"])
        if leftovers:
            raise ValueError(f"{filename} contains unrecognized keys: {sorted(leftovers)[:4]}")
    return lora_state, heads, config


def pdd_table_sha(table: torch.Tensor) -> str:
    value = table.detach().to(torch.float32).contiguous().cpu()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()[:16]


def rebase_pdd_adaln(lora_state: dict[str, torch.Tensor], center: torch.Tensor, basis: torch.Tensor) -> tuple[dict[str, torch.Tensor], int]:
    rebased = dict(lora_state)
    center64 = center.to(torch.float64)
    basis64 = basis.to(torch.float64)
    count = 0
    for key in list(rebased):
        if not key.endswith(".adaln_proj.linear.lora_A.weight"):
            continue
        module = key[:-len(".lora_A.weight")]
        down = rebased.pop(f"{module}.lora_A.weight").to(torch.float64)
        up = rebased.pop(f"{module}.lora_B.weight").to(torch.float64)
        alpha = rebased.pop(f"{module}.alpha", None)
        scale = float(alpha) / down.shape[0] if alpha is not None else 1.0
        rebased[f"{module}.diff"] = (scale * (up @ (down @ basis64))).to(torch.float32).contiguous()
        rebased[f"{module}.diff_b"] = (scale * (up @ (down @ center64))).to(torch.float32).contiguous()
        count += 1
    return rebased, count


def rebase_pdd_for_pruned_model(model: Any, lora_state: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], str]:
    diffusion_model = model.get_model_object("diffusion_model")
    if not diffusion_model.use_adaln_curves:
        return lora_state, ""
    if not any(key.endswith(".adaln_proj.linear.lora_A.weight") for key in lora_state):
        return lora_state, "pruned model without dense AdalN LoRA modules"
    table = diffusion_model.adaln_t_table.detach().to(torch.float32).cpu()
    candidates = []
    for path in sorted(PDD_BASIS_DIR.glob("basis_*.safetensors")):
        data, _ = read_uel_safetensors_dict(path)
        candidates.append(path.name)
        basis_table = data["adaln_t_table"]
        if basis_table.shape == table.shape and torch.allclose(basis_table, table, atol=1e-6):
            trunk = path.stem.removeprefix("basis_")
            rebased, count = rebase_pdd_adaln(lora_state, data["c"], data["V"])
            return rebased, f"rebased {count} AdalN modules onto {trunk} curve basis"
    raise ValueError(f"MiniMax H3 PDD cannot match this pruned model's AdalN table ({list(table.shape)}, sha {pdd_table_sha(table)}) against {candidates}")


class MiniMaxH3PDDHeadBank(torch.nn.Module):

    def __init__(self, video_weight: torch.Tensor, video_bias: torch.Tensor, audio_weight: torch.Tensor, audio_bias: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("video_weight", video_weight)
        self.register_buffer("video_bias", video_bias)
        self.register_buffer("audio_weight", audio_weight)
        self.register_buffer("audio_bias", audio_bias)

    def project(self, video: torch.Tensor, audio: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.video_weight.device != video.device or self.audio_weight.device != audio.device:
            raise RuntimeError("MiniMax H3 PDD head bank was not loaded beside the diffusion model by Core.")
        return F.linear(video, self.video_weight[block], self.video_bias[block]), F.linear(audio, self.audio_weight[block], self.audio_bias[block])


class MiniMaxH3PDDExecutionState:

    def __init__(self) -> None:
        self.sigma = contextvars.ContextVar("utilscollection_minimax_h3_pdd_sigma", default=None)


def make_pdd_diffusion_wrapper(state: MiniMaxH3PDDExecutionState):

    def pdd_diffusion_wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        options = transformer_options or {}
        diffusion_model = executor.class_obj
        video_shift = float(options.get("minimax_h3_sigma_shift_video", getattr(diffusion_model, "sigma_shift_video", PDD_VIDEO_SHIFT)))
        audio_shift = float(options.get("minimax_h3_sigma_shift_audio", getattr(diffusion_model, "sigma_shift_audio", PDD_AUDIO_SHIFT)))
        if not (math.isclose(video_shift, PDD_VIDEO_SHIFT, abs_tol=1e-6) and math.isclose(audio_shift, PDD_AUDIO_SHIFT, abs_tol=1e-6)):
            raise ValueError(f"MiniMax H3 PDD requires SigmaShift 12.0/3.0; received {video_shift}/{audio_shift}.")
        payload = kwargs.get("minimax_payload") or {}
        audio_scale = float(payload.get("audio_scale", PDD_VIDEO_SHIFT / PDD_AUDIO_SHIFT))
        if not math.isclose(audio_scale, PDD_VIDEO_SHIFT / PDD_AUDIO_SHIFT, abs_tol=1e-6):
            raise ValueError(f"MiniMax H3 PDD requires audio_scale {PDD_VIDEO_SHIFT / PDD_AUDIO_SHIFT}; received {audio_scale}.")
        token = state.sigma.set(float(timestep.flatten()[0]) / 1000.0)
        try:
            return executor(x, timestep, context, options, **kwargs)
        finally:
            state.sigma.reset(token)

    return pdd_diffusion_wrapper


def make_pdd_final_forward(final_layer: Any, head_bank: MiniMaxH3PDDHeadBank, state: MiniMaxH3PDDExecutionState, bounds: tuple[float, ...], on_off_grid: str, strength: float):

    def pdd_final_forward(self, x, t_emb, video_seg, audio_seg):
        sigma = state.sigma.get()
        if sigma is None:
            raise RuntimeError("MiniMax H3 PDD final layer ran outside its Core diffusion wrapper.")
        block = select_pdd_block(sigma, bounds, on_off_grid)
        shift, scale = self.adaln_proj(t_emb)

        def modulate(segment):
            start, stop, row = segment
            return (self.norm(x[start:stop]) * (1.0 + minimax_model._mod_row(scale, row, scale.dtype)) + minimax_model._mod_row(shift, row, shift.dtype)).to(torch.float32)

        video_hidden = modulate(video_seg)
        audio_hidden = modulate(audio_seg)
        video, audio = head_bank.project(video_hidden, audio_hidden, block)
        if strength != 1.0:
            native_video = self.video_out(video_hidden)
            native_audio = self.audio_out(audio_hidden)
            video = native_video + (video - native_video) * strength
            audio = native_audio + (audio - native_audio) * strength
        return video, audio

    return types.MethodType(pdd_final_forward, final_layer)


def patch_minimax_h3_pdd_model(model: Any, pdd_lora: str, nfe: int, partition: str, lora_strength: float, head_strength: float, on_off_grid: str) -> tuple[Any, torch.Tensor]:
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError("MiniMax H3 PDD requires a MiniMax H3 diffusion model.")
    model_options = getattr(model, "model_options", {})
    if model_options.get(MINIMAX_H3_PDD_OWNER_KEY):
        raise ValueError("MiniMax H3 PDD is already applied to this model.")
    if PDD_FINAL_FORWARD_PATH in getattr(model, "object_patches", {}):
        raise ValueError("MiniMax H3 PDD will not replace an existing final-layer object patch.")

    path = folder_paths.get_full_path_or_raise("loras", pdd_lora)
    state_dict, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    lora_state, heads, config = split_pdd_state_dict(state_dict, metadata, pdd_lora)
    sizes = resolve_pdd_partition(config["num_steps"], int(nfe), partition, config["block_size"])
    lora_state, curve_note = rebase_pdd_for_pruned_model(model, lora_state)
    expected_keys = sum(key.endswith((".lora_A.weight", ".diff", ".diff_b")) for key in lora_state)
    loaded = comfy.lora.load_lora(lora_state, comfy.lora.model_lora_keys_unet(model.model, {}), log_missing=False)

    patched = model.clone()
    applied = patched.add_patches(loaded, lora_strength)
    if len(applied) != expected_keys:
        raise ValueError(f"MiniMax H3 PDD matched {len(applied)}/{expected_keys} patch keys; verify that PDD and diffusion-model trunks match.")
    final_layer = patched.get_model_object("diffusion_model.final_layer")
    video_weight, video_bias, audio_weight, audio_bias = heads
    if tuple(final_layer.video_out.weight.shape) != tuple(video_weight.shape[1:]):
        raise ValueError("PDD video head shape does not match this MiniMax H3 model.")
    if tuple(final_layer.audio_out.weight.shape) != tuple(audio_weight.shape[1:]):
        raise ValueError("PDD audio head shape does not match this MiniMax H3 model.")

    video_fine = pdd_fine_sigmas(PDD_VIDEO_SHIFT, config["num_steps"])
    audio_fine = pdd_fine_sigmas(PDD_AUDIO_SHIFT, config["num_steps"])
    fused_video_weight, fused_video_bias = fuse_pdd_heads(video_weight, video_bias, video_fine, sizes)
    fused_audio_weight, fused_audio_bias = fuse_pdd_heads(audio_weight, audio_bias, audio_fine, sizes)
    head_bank = MiniMaxH3PDDHeadBank(fused_video_weight, fused_video_bias, fused_audio_weight, fused_audio_bias)
    head_patcher = comfy.model_patcher.ModelPatcher(head_bank, load_device=patched.load_device, offload_device=patched.offload_device)
    patched.set_additional_models(PDD_ADDITIONAL_MODEL_KEY, [head_patcher])

    bounds = pdd_block_boundaries(config["num_steps"], sizes)
    execution_state = MiniMaxH3PDDExecutionState()
    patched.add_object_patch(PDD_FINAL_FORWARD_PATH, make_pdd_final_forward(final_layer, head_bank, execution_state, bounds, on_off_grid, head_strength))
    wrapper_type = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    patched.remove_wrappers_with_key(wrapper_type, PDD_WRAPPER_KEY)
    patched.add_wrapper_with_key(wrapper_type, PDD_WRAPPER_KEY, make_pdd_diffusion_wrapper(execution_state))
    patched.model_options[MINIMAX_H3_PDD_OWNER_KEY] = True
    if curve_note:
        logging.info("MiniMax H3 PDD: %s", curve_note)
    return patched, torch.tensor(bounds, dtype=torch.float32)


# Cache heuristic adapted from ComfyUI-MiniMaxH3-Cache by lihaoyun6:
# https://github.com/lihaoyun6/ComfyUI-MiniMaxH3-Cache (GPL-3.0).
def _extract_window_key(args: dict[str, Any]) -> Any:
    transformer_options = args.get("transformer_options", {})
    context_window = transformer_options.get("context_window")
    win_part = None
    if context_window is not None:
        index_list = getattr(context_window, "index_list", None)
        if index_list and len(index_list) >= 2:
            win_part = (int(index_list[0]), int(index_list[-1]))
        elif index_list:
            win_part = tuple(int(x) for x in index_list)
        else:
            win_part = id(context_window)
    tile_part = transformer_options.get("uc_spatial_tile")
    cond_part = tuple(transformer_options.get("cond_or_uncond", ()))
    if win_part is None and tile_part is None and not cond_part:
        return None
    if tile_part is None:
        return (win_part, cond_part)
    return (win_part, tile_part, cond_part)


class _MiniMaxH3WindowState:
    """Isolated step and residual state for one context window or whole clip."""

    def __init__(self) -> None:
        self.residual_buffer: torch.Tensor | None = None
        self.cache_valid = False
        self.previous_feature_signature: torch.Tensor | None = None
        self.layout_signature: tuple[Any, ...] | None = None
        self.last_seen_timestep: float | None = None
        self.step_counter = 0
        self.accumulated_relative_l1 = 0.0
        self.consecutive_skips = 0
        self.cached_at_sigma: float | None = None
        self.last_warmup_phase: bool | None = None

    def invalidate_residual(self) -> None:
        self.cache_valid = False
        self.residual_buffer = None
        self.previous_feature_signature = None
        self.accumulated_relative_l1 = 0.0
        self.consecutive_skips = 0
        self.cached_at_sigma = None

    def reset(self) -> None:
        self.invalidate_residual()
        self.layout_signature = None
        self.last_seen_timestep = None
        self.step_counter = 0
        self.last_warmup_phase = None


def _format_h3_win_tag(window_key: Any) -> str:
    if not window_key or window_key[0] is None:
        return ""
    wp = window_key[0]
    if isinstance(wp, tuple) and len(wp) >= 2:
        return f" [window {wp[0]}..{wp[1]}]"
    if isinstance(wp, tuple) and len(wp) == 1:
        return f" [window {wp[0]}]"
    return f" [window {wp}]"


class MiniMaxH3Cache:
    """Reuse the residual produced by the complete MiniMax H3 block stack."""

    def __init__(self, reuse_threshold: float, start_percent: float, end_percent: float, max_steps: int, device: str, verbose: bool) -> None:
        self.reuse_threshold = reuse_threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.max_steps = max_steps
        self.device = device
        self.verbose = verbose
        self.total_steps = 1
        self._window_states: dict[Any, _MiniMaxH3WindowState] = {}
        self._active_window_key: Any = None
        self.reset()

    def _get_window_state(self, key: Any) -> _MiniMaxH3WindowState:
        self._active_window_key = key
        if key not in self._window_states:
            self._window_states[key] = _MiniMaxH3WindowState()
        return self._window_states[key]

    @property
    def _active_state(self) -> _MiniMaxH3WindowState:
        key = self._active_window_key
        if key not in self._window_states:
            self._window_states[key] = _MiniMaxH3WindowState()
        return self._window_states[key]

    @property
    def cached_residual(self) -> torch.Tensor | None:
        s = self._active_state
        return s.residual_buffer if s.cache_valid else None

    @cached_residual.setter
    def cached_residual(self, val: torch.Tensor | None) -> None:
        self._active_state.residual_buffer = val
        self._active_state.cache_valid = val is not None

    @property
    def _residual_buffer(self) -> torch.Tensor | None:
        return self._active_state.residual_buffer

    @_residual_buffer.setter
    def _residual_buffer(self, val: torch.Tensor | None) -> None:
        self._active_state.residual_buffer = val

    @property
    def _cache_valid(self) -> bool:
        return self._active_state.cache_valid

    @_cache_valid.setter
    def _cache_valid(self, val: bool) -> None:
        self._active_state.cache_valid = val

    @property
    def previous_feature_signature(self) -> torch.Tensor | None:
        return self._active_state.previous_feature_signature

    @previous_feature_signature.setter
    def previous_feature_signature(self, val: torch.Tensor | None) -> None:
        self._active_state.previous_feature_signature = val

    @property
    def layout_signature(self) -> tuple[Any, ...] | None:
        return self._active_state.layout_signature

    @layout_signature.setter
    def layout_signature(self, val: tuple[Any, ...] | None) -> None:
        self._active_state.layout_signature = val

    @property
    def last_seen_timestep(self) -> float | None:
        return self._active_state.last_seen_timestep

    @last_seen_timestep.setter
    def last_seen_timestep(self, val: float | None) -> None:
        self._active_state.last_seen_timestep = val

    @property
    def step_counter(self) -> int:
        return self._active_state.step_counter

    @step_counter.setter
    def step_counter(self, val: int) -> None:
        self._active_state.step_counter = val

    @property
    def accumulated_relative_l1(self) -> float:
        return self._active_state.accumulated_relative_l1

    @accumulated_relative_l1.setter
    def accumulated_relative_l1(self, val: float) -> None:
        self._active_state.accumulated_relative_l1 = val

    @property
    def consecutive_skips(self) -> int:
        return self._active_state.consecutive_skips

    @consecutive_skips.setter
    def consecutive_skips(self, val: int) -> None:
        self._active_state.consecutive_skips = val

    def reset(self) -> None:
        self._window_states.clear()
        self._active_window_key = None
        self.run_count = 0
        self.skip_count = 0

    def begin(self, total_steps: int) -> None:
        self.reset()
        self.total_steps = max(1, total_steps)

    def finish(self) -> None:
        if self.verbose and self.run_count + self.skip_count:
            total = self.run_count + self.skip_count
            speedup = total / max(1, self.run_count)
            win_count = max(1, len(self._window_states))
            logging.info("[UtilsCollection MiniMax H3 Cache] Skipped %s/%s block-stack executions (%.2fx theoretical block-stack speedup across %s window(s)).", self.skip_count, total, speedup, win_count)
        self.reset()

    @staticmethod
    def _feature_signature(hidden_states: torch.Tensor, cache_ranges: tuple[tuple[int, int], ...]) -> torch.Tensor:
        max_dim = min(64, hidden_states.shape[-1])
        signatures = []
        for start, end in cache_ranges:
            length = end - start
            if length <= 0:
                continue
            stride = max(1, length // 100)
            sampled = hidden_states[start:end:stride, :max_dim]
            signatures.append(sampled.detach().abs().mean(dim=-1))

        if not signatures:
            stride = max(1, hidden_states.shape[0] // 100)
            sampled = hidden_states[::stride, :max_dim]
            return sampled.detach().abs().mean(dim=-1).float().cpu()
        return torch.cat(signatures).float().cpu()

    @staticmethod
    def _timestep_value(timestep: Any) -> float | None:
        if isinstance(timestep, torch.Tensor):
            if timestep.numel() == 0:
                return None
            return float(timestep.detach().flatten()[0].item())
        if isinstance(timestep, (int, float)):
            return float(timestep)
        return None

    @staticmethod
    def _target_rows(hidden_states: torch.Tensor, cache_ranges: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
        # Only the audio and video rows reach the final layer, so only they need a residual.
        length = hidden_states.shape[0]
        rows = tuple((start, min(end, length)) for start, end in cache_ranges if start < min(end, length))
        return rows or ((0, length), )

    def _residual_device(self, hidden_states: torch.Tensor) -> torch.device:
        if self.device == "cuda":
            if hidden_states.device.type != "cuda":
                raise ValueError("MiniMax H3 cache device is set to cuda, but the model is not running on CUDA.")
            return hidden_states.device
        if self.device == "cpu":
            return torch.device("cpu")
        try:
            free_mem = comfy.model_management.get_free_memory(hidden_states.device)
        except Exception as exc:
            logging.warning("[UtilsCollection MiniMax H3 Cache] Failed to query free memory on %s (%s); keeping residual buffer on device.", hidden_states.device, exc)
            return hidden_states.device
        return torch.device("cpu") if free_mem < 2 * 1024**3 else hidden_states.device

    def _residual_storage(self, state: _MiniMaxH3WindowState, hidden_states: torch.Tensor, rows: tuple[tuple[int, int], ...]) -> torch.Tensor:
        shape = (sum(end - start for start, end in rows), *hidden_states.shape[1:])
        device = self._residual_device(hidden_states)
        buffer = state.residual_buffer
        if buffer is not None and tuple(buffer.shape) == shape and buffer.dtype == hidden_states.dtype and buffer.device == device:
            return buffer
        state.residual_buffer = buffer = None
        try:
            buffer = torch.empty(shape, dtype=hidden_states.dtype, device=device)
        except torch.OutOfMemoryError:
            if self.device == "cuda":
                raise
            logging.warning("[UtilsCollection MiniMax H3 Cache] OOM allocating residual buffer %s on %s; falling back to CPU.", shape, device)
            buffer = torch.empty(shape, dtype=hidden_states.dtype, device="cpu")
        state.residual_buffer = buffer
        return buffer

    def _run_and_cache(self, state: _MiniMaxH3WindowState, args: dict[str, Any], original_block: Callable[[dict[str, Any]], dict[str, Any]], hidden_states: torch.Tensor, rows: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        # Core blocks add into their input in place, so the baseline is copied out first.
        # It goes straight into the residual buffer, which then becomes output - baseline in place.
        state.cache_valid = False
        buffer = self._residual_storage(state, hidden_states, rows)
        offset = 0
        for start, end in rows:
            buffer[offset:offset + end - start].copy_(hidden_states[start:end].detach())
            offset += end - start
        result = original_block(args)
        output = result["img"].detach()
        offset = 0
        for start, end in rows:
            residual = buffer[offset:offset + end - start]
            torch.sub(output[start:end].to(buffer.device), residual, out=residual)
            offset += end - start
        state.cache_valid = True
        state.accumulated_relative_l1 = 0.0
        return result

    def _apply_residual(self, hidden_states: torch.Tensor, state: _MiniMaxH3WindowState, rows: tuple[tuple[int, int], ...]) -> torch.Tensor:
        residual = state.residual_buffer if state.cache_valid else None
        if residual is None:
            return hidden_states
        output = hidden_states.clone()
        offset = 0
        for start, end in rows:
            output[start:end] += residual[offset:offset + end - start].to(device=output.device, dtype=output.dtype, non_blocking=True)
            offset += end - start
        return output

    def __call__(self, args: dict[str, Any], extra_options: dict[str, Any]) -> dict[str, Any]:
        original_block = extra_options["original_block"]
        hidden_states = args["img"]
        window_key = _extract_window_key(args)
        state = self._get_window_state(window_key)

        cache_ranges = tuple(tuple(pair) for pair in args.get("cache_ranges", ()))
        current_layout = (tuple(hidden_states.shape), hidden_states.dtype, hidden_states.device, args.get("block_count"), cache_ranges)
        rows = self._target_rows(hidden_states, cache_ranges)
        current_signature = None

        if state.layout_signature is None:
            state.layout_signature = current_layout
        elif state.layout_signature != current_layout:
            state.reset()
            state.layout_signature = current_layout

        warmup_phase = bool((args.get("transformer_options") or {}).get("uc_h3_sequential_warmup", False))
        if state.last_warmup_phase is not None and state.last_warmup_phase != warmup_phase:
            state.invalidate_residual()
        state.last_warmup_phase = warmup_phase

        timestep = self._timestep_value(args.get("timestep"))
        if timestep is None:
            return original_block(args)
        if state.last_seen_timestep is not None and timestep > state.last_seen_timestep + 1e-4:
            # Non-monotonic sigma jump (e.g. Core sequential warmup moving to next window without a context_window tag)
            state.reset()
            state.layout_signature = current_layout
            state.last_warmup_phase = warmup_phase
        if state.last_seen_timestep != timestep:
            state.last_seen_timestep = timestep
            state.step_counter += 1

        progress = state.step_counter / self.total_steps
        in_cache_range = self.start_percent <= progress <= self.end_percent
        skip_reason = "initial step"

        if state.cache_valid and state.residual_buffer is not None and state.previous_feature_signature is not None:
            current_signature = self._feature_signature(hidden_states, cache_ranges)
            current_float = current_signature.float()
            previous_float = state.previous_feature_signature.float()
            difference = (current_float - previous_float).abs().mean().item()
            denominator = previous_float.abs().mean().item() + 1e-6
            state.accumulated_relative_l1 += difference / denominator

            below_threshold = state.accumulated_relative_l1 < self.reuse_threshold
            below_skip_limit = state.consecutive_skips < self.max_steps
            if below_threshold and below_skip_limit and in_cache_range:
                self.skip_count += 1
                state.consecutive_skips += 1
                if self.verbose:
                    win_tag = _format_h3_win_tag(window_key)
                    logging.info("[UtilsCollection MiniMax H3 Cache%s] Step %s SKIP (relative L1 %.4f < %.4f).", win_tag, state.step_counter, state.accumulated_relative_l1, self.reuse_threshold)
                return {"img": self._apply_residual(hidden_states, state, rows)}

            reasons = []
            if not below_threshold:
                reasons.append("threshold reached")
            if not below_skip_limit:
                reasons.append("maximum consecutive skips reached")
            if not in_cache_range:
                reasons.append("outside cache range")
            skip_reason = ", ".join(reasons)

        if self.verbose:
            win_tag = _format_h3_win_tag(window_key)
            logging.info("[UtilsCollection MiniMax H3 Cache%s] Step %s RUN (%s).", win_tag, state.step_counter, skip_reason)

        self.run_count += 1
        state.consecutive_skips = 0
        state.cache_valid = False
        state.previous_feature_signature = current_signature if current_signature is not None else self._feature_signature(hidden_states, cache_ranges)

        return self._run_and_cache(state, args, original_block, hidden_states, rows)


class MiniMaxH3SamplingScope:
    """Give one cache object an exact outer-sampling lifecycle."""

    def __init__(self, cache: MiniMaxH3Cache) -> None:
        self.cache = cache

    def __call__(self, sample_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        sigmas = kwargs.get("sigmas")
        if sigmas is None and len(args) > 3:
            sigmas = args[3]
        if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or len(sigmas) < 2:
            self.cache.reset()
            raise ValueError("MiniMax H3 cache could not read the sampler sigma schedule.")

        self.cache.begin(len(sigmas) - 1)
        try:
            return sample_fn(*args, **kwargs)
        finally:
            self.cache.finish()


def minimax_h3_block_loop_run_blocks(self: minimax_model.MiniMaxH3Model, h: torch.Tensor, t_emb: torch.Tensor, mod_segments: list[tuple[int, int, Any]], layout: Any, transformer_options: dict[str, Any]) -> torch.Tensor:
    """Core ``_run_blocks`` behind one model-patchable ``("dit", "block_loop", 0)`` boundary.

    Core ``_forward`` stays in charge of masks, PDD grids and the final layer; only the block stack is wrapped.
    """

    run_core_blocks = type(self)._run_blocks
    block_loop = transformer_options.get("patches_replace", {}).get("dit", {}).get(("block_loop", 0))
    if block_loop is None:
        return run_core_blocks(self, h, t_emb, mod_segments, layout, transformer_options)

    def block_loop_wrapper(block_args: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"img": run_core_blocks(self, block_args["img"], block_args["t_emb"], block_args["mod_segments"], block_args["layout"], block_args["transformer_options"])}

    target_ranges = tuple((start, end, kind) for start, end, kind in layout.segments if kind in ("audio", "video"))
    block_args = {
        "img": h,
        # The sampler sigma; the caches use it to detect step changes and as noise level.
        "timestep": transformer_options.get("sigmas"),
        "t_emb": t_emb,
        "mod_segments": mod_segments,
        "layout": layout,
        "transformer_options": transformer_options,
        "cache_ranges": tuple((start, end) for start, end, _ in target_ranges),
        "target_ranges": target_ranges,
        "block_count": len(self.blocks),
    }
    return block_loop(block_args, {"original_block": block_loop_wrapper})["img"]


def _install_minimax_h3_block_loop(patched_model: Any, diffusion_model: Any, cache: Any) -> None:
    if not callable(getattr(type(diffusion_model), "_run_blocks", None)):
        raise ValueError("MiniMax H3 Cache needs MiniMaxH3Model._run_blocks from ComfyUI core (2026-11-10 or newer); update ComfyUI.")
    patched_model.add_object_patch("diffusion_model._run_blocks", types.MethodType(minimax_h3_block_loop_run_blocks, diffusion_model))
    patched_model.set_model_patch_replace(cache, "dit", "block_loop", 0)


def patch_minimax_h3_cache_model(model: Any, reuse_threshold: float, start_percent: float, end_percent: float, max_steps: int, device: str, verbose: bool) -> Any:
    """Return a cloned patcher with a reversible H3 block-loop cache."""

    if start_percent > end_percent:
        raise ValueError("Cache start percent must not exceed end percent.")

    patched_model = model.clone()
    diffusion_model = patched_model.model.diffusion_model
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError(f"MiniMax H3 Cache requires a MiniMax H3 diffusion model; received {diffusion_model.__class__.__name__}.")

    cache = MiniMaxH3Cache(reuse_threshold=reuse_threshold, start_percent=start_percent, end_percent=end_percent, max_steps=max_steps, device=device, verbose=verbose)
    if hasattr(patched_model, "model_options"):
        patched_model.model_options[MINIMAX_H3_CACHE_OWNER_KEY] = True
    _install_minimax_h3_block_loop(patched_model, diffusion_model, cache)
    patched_model.add_wrapper(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MiniMaxH3SamplingScope(cache))
    return patched_model


DIFFUSION_CACHE_PRESETS = {
    "balanced": {
        "composition_cutoff": 0.75,
        "detail_protection": 0.15,
        "base_threshold": 0.05,
        "max_noise_span": 0.20
    },
    "high_fidelity": {
        "composition_cutoff": 0.65,
        "detail_protection": 0.25,
        "base_threshold": 0.03,
        "max_noise_span": 0.12
    },
    "high_speed": {
        "composition_cutoff": 0.85,
        "detail_protection": 0.10,
        "base_threshold": 0.08,
        "max_noise_span": 0.30
    },
}


class MiniMaxH3DiffusionCache(MiniMaxH3Cache):
    """Reuse MiniMax H3 block residual anchored to physical diffusion noise phases."""

    def __init__(self, preset: str = "balanced", composition_cutoff: float = 0.75, detail_protection: float = 0.15, drift_tolerance: float = 1.0, max_noise_span: float = 0.20, device: str = "auto", verbose: bool = False) -> None:
        self.preset = preset
        self.device = device
        self.verbose = verbose
        self.drift_tolerance = max(0.01, float(drift_tolerance))

        if preset in DIFFUSION_CACHE_PRESETS:
            cfg = DIFFUSION_CACHE_PRESETS[preset]
            self.composition_cutoff = float(cfg["composition_cutoff"])
            self.detail_protection = float(cfg["detail_protection"])
            self.reuse_threshold = float(cfg["base_threshold"]) * self.drift_tolerance
            self.max_noise_span = float(cfg["max_noise_span"])
        else:
            self.composition_cutoff = float(composition_cutoff)
            self.detail_protection = float(detail_protection)
            self.reuse_threshold = 0.05 * self.drift_tolerance
            self.max_noise_span = float(max_noise_span)

        self.start_percent = 0.0
        self.end_percent = 1.0
        self.max_steps = 100
        self.sigmas: torch.Tensor | None = None
        self.sigma_max: float = 1.0
        self.sigma_min: float = 0.0
        self.total_steps: int = 1
        self._window_states: dict[Any, _MiniMaxH3WindowState] = {}
        self._active_window_key: Any = None
        self.reset()

    def reset(self) -> None:
        super().reset()

    def begin(self, schedule: Any) -> None:
        self.reset()
        if isinstance(schedule, torch.Tensor) and schedule.ndim == 1 and len(schedule) >= 2:
            self.sigmas = schedule.detach().cpu().float()
            self.total_steps = len(schedule) - 1
            self.sigma_max = float(self.sigmas[0].item())
            self.sigma_min = float(self.sigmas[-1].item())
        elif isinstance(schedule, (int, float)):
            self.total_steps = max(1, int(schedule))
            self.sigmas = None
            self.sigma_max = 1.0
            self.sigma_min = 0.0
        else:
            self.total_steps = 1
            self.sigmas = None
            self.sigma_max = 1.0
            self.sigma_min = 0.0

    @property
    def cached_at_sigma(self) -> float | None:
        return self._active_state.cached_at_sigma

    @cached_at_sigma.setter
    def cached_at_sigma(self, val: float | None) -> None:
        self._active_state.cached_at_sigma = val

    def finish(self) -> None:
        if self.verbose and self.run_count + self.skip_count:
            total = self.run_count + self.skip_count
            speedup = total / max(1, self.run_count)
            win_count = max(1, len(self._window_states))
            logging.info("[UtilsCollection MiniMax H3 Diffusion Cache] Skipped %s/%s block-stack executions (%.2fx speedup across %s window(s)).", self.skip_count, total, speedup, win_count)
        self.reset()

    def _normalize_sigma(self, timestep: float) -> float:
        if self.sigmas is not None:
            return _normalize_sigma(timestep, sigma_min=self.sigma_min, sigma_max=self.sigma_max)
        return _normalize_sigma(timestep)

    def __call__(self, args: dict[str, Any], extra_options: dict[str, Any]) -> dict[str, Any]:
        original_block = extra_options["original_block"]
        hidden_states = args["img"]
        window_key = _extract_window_key(args)
        state = self._get_window_state(window_key)

        cache_ranges = tuple(tuple(pair) for pair in args.get("cache_ranges", ()))
        current_layout = (tuple(hidden_states.shape), hidden_states.dtype, hidden_states.device, args.get("block_count"), cache_ranges)
        rows = self._target_rows(hidden_states, cache_ranges)
        current_signature = None

        if state.layout_signature is None:
            state.layout_signature = current_layout
        elif state.layout_signature != current_layout:
            state.reset()
            state.layout_signature = current_layout

        warmup_phase = bool((args.get("transformer_options") or {}).get("uc_h3_sequential_warmup", False))
        if state.last_warmup_phase is not None and state.last_warmup_phase != warmup_phase:
            state.invalidate_residual()
        state.last_warmup_phase = warmup_phase

        timestep = self._timestep_value(args.get("timestep"))
        if timestep is None:
            return original_block(args)
        if state.last_seen_timestep is not None and timestep > state.last_seen_timestep + 1e-4:
            # Non-monotonic sigma jump (e.g. Core sequential warmup moving to next window without a context_window tag)
            state.reset()
            state.layout_signature = current_layout
            state.last_warmup_phase = warmup_phase
        if state.last_seen_timestep != timestep:
            state.last_seen_timestep = timestep
            state.step_counter += 1

        normalized_noise = self._normalize_sigma(timestep)
        in_cache_phase = self.detail_protection <= normalized_noise <= self.composition_cutoff
        skip_reason = "initial step"
        noise_delta = 0.0

        if state.cache_valid and state.residual_buffer is not None and state.previous_feature_signature is not None:
            current_signature = self._feature_signature(hidden_states, cache_ranges)
            current_float = current_signature.float()
            previous_float = state.previous_feature_signature.float()
            difference = (current_float - previous_float).abs().mean().item()
            denominator = previous_float.abs().mean().item() + 1e-6
            state.accumulated_relative_l1 += difference / denominator

            cached_sigma = state.cached_at_sigma if state.cached_at_sigma is not None else normalized_noise
            noise_delta = abs(cached_sigma - normalized_noise)
            within_noise_budget = noise_delta <= self.max_noise_span
            below_threshold = state.accumulated_relative_l1 < self.reuse_threshold

            if in_cache_phase and within_noise_budget and below_threshold:
                self.skip_count += 1
                state.consecutive_skips += 1
                if self.verbose:
                    win_tag = _format_h3_win_tag(window_key)
                    logging.info("[UtilsCollection MiniMax H3 Diffusion Cache%s] Step %s (noise %.3f) SKIP (relative L1 %.4f < %.4f, delta noise %.3f <= %.3f).", win_tag, state.step_counter, normalized_noise, state.accumulated_relative_l1, self.reuse_threshold, noise_delta, self.max_noise_span)
                return {"img": self._apply_residual(hidden_states, state, rows)}

            reasons = []
            if not in_cache_phase:
                if normalized_noise > self.composition_cutoff:
                    reasons.append(f"macro composition phase (noise {normalized_noise:.3f} > {self.composition_cutoff:.3f})")
                else:
                    reasons.append(f"micro detail phase (noise {normalized_noise:.3f} < {self.detail_protection:.3f})")
            if not within_noise_budget:
                reasons.append(f"max noise span reached (delta {noise_delta:.3f} > {self.max_noise_span:.3f})")
            if not below_threshold:
                reasons.append(f"drift threshold reached (L1 {state.accumulated_relative_l1:.4f} >= {self.reuse_threshold:.4f})")
            skip_reason = ", ".join(reasons)

        if self.verbose:
            win_tag = _format_h3_win_tag(window_key)
            logging.info("[UtilsCollection MiniMax H3 Diffusion Cache%s] Step %s (noise %.3f) RUN (%s).", win_tag, state.step_counter, normalized_noise, skip_reason)

        self.run_count += 1
        state.consecutive_skips = 0
        state.cache_valid = False
        state.cached_at_sigma = normalized_noise
        state.previous_feature_signature = current_signature if current_signature is not None else self._feature_signature(hidden_states, cache_ranges)

        return self._run_and_cache(state, args, original_block, hidden_states, rows)


class MiniMaxH3DiffusionSamplingScope:
    """Give one diffusion cache object an exact outer-sampling lifecycle."""

    def __init__(self, cache: MiniMaxH3DiffusionCache) -> None:
        self.cache = cache

    def __call__(self, sample_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        sigmas = kwargs.get("sigmas")
        if sigmas is None and len(args) > 3:
            sigmas = args[3]
        if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or len(sigmas) < 2:
            self.cache.reset()
            raise ValueError("MiniMax H3 Diffusion Cache could not read the sampler sigma schedule.")

        self.cache.begin(sigmas)
        try:
            return sample_fn(*args, **kwargs)
        finally:
            self.cache.finish()


def patch_minimax_h3_diffusion_cache_model(model: Any, preset: str = "balanced", composition_cutoff: float = 0.75, detail_protection: float = 0.15, drift_tolerance: float = 1.0, max_noise_span: float = 0.20, device: str = "auto", verbose: bool = False) -> Any:
    """Return a cloned patcher with a physical diffusion-aware H3 block-loop cache."""

    if preset == "custom" and composition_cutoff < detail_protection:
        raise ValueError(f"Composition cutoff noise level ({composition_cutoff}) must be greater than or equal to detail protection level ({detail_protection}).")

    if getattr(model, "model_options", {}).get(MINIMAX_H3_CACHE_OWNER_KEY):
        raise ValueError("MiniMax H3 Diffusion Cache cannot be combined with another MiniMax H3 Cache.")

    patched_model = model.clone()
    diffusion_model = patched_model.model.diffusion_model
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError(f"MiniMax H3 Diffusion Cache requires a MiniMax H3 diffusion model; received {diffusion_model.__class__.__name__}.")

    cache = MiniMaxH3DiffusionCache(preset=preset, composition_cutoff=composition_cutoff, detail_protection=detail_protection, drift_tolerance=drift_tolerance, max_noise_span=max_noise_span, device=device, verbose=verbose)
    if hasattr(patched_model, "model_options"):
        patched_model.model_options[MINIMAX_H3_CACHE_OWNER_KEY] = True
    _install_minimax_h3_block_loop(patched_model, diffusion_model, cache)
    patched_model.add_wrapper(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MiniMaxH3DiffusionSamplingScope(cache))
    return patched_model


@dataclass(frozen=True, slots=True)
class MiniMaxH3RadialAttentionConfig:
    dense_blocks: int = 1
    dense_start_steps: int = 1
    dense_end_steps: int = 1
    block_size: int = 128
    decay_factor: float = 0.2
    allow_compile: bool = False

    def validate(self) -> MiniMaxH3RadialAttentionConfig:
        if self.dense_blocks < 0:
            raise ValueError("Dense block count must be zero or greater.")
        if self.dense_start_steps < 0 or self.dense_end_steps < 0:
            raise ValueError("Dense step counts must be zero or greater.")
        if self.block_size not in (64, 128):
            raise ValueError("MiniMax H3 Radial block size must be 64 or 128.")
        if not math.isfinite(self.decay_factor) or not 0.0 <= self.decay_factor <= 1.0:
            raise ValueError("MiniMax H3 Radial decay factor must be finite and in [0, 1].")
        if not isinstance(self.allow_compile, bool):
            raise TypeError("MiniMax H3 Radial allow_compile must be a boolean.")
        return self


@dataclass(frozen=True)
class MiniMaxH3SlaAttentionConfig:
    sparsity: float = 0.9
    block_size: int = 32
    dense_tail_steps: int = 1
    protect_reference_media: str = "Light"
    dense_backend: str = "comfy_kitchen"
    minimum_sequence_length: int = 8192
    dense_steps: str = "0"
    protect_audio: bool = True
    disable_fp16_accumulation: bool = True
    stabilize_routing: bool = False

    def validate(self) -> MiniMaxH3SlaAttentionConfig:
        if not math.isfinite(self.sparsity) or not 0.0 <= self.sparsity <= 0.95:
            raise ValueError("MiniMax H3 SLA sparsity must be finite and in [0, 0.95].")
        if self.block_size not in (32, 64, 128):
            raise ValueError("MiniMax H3 SLA block size must be 32, 64, or 128.")
        if self.minimum_sequence_length < 0:
            raise ValueError("MiniMax H3 SLA minimum sequence length must be zero or greater.")
        if self.dense_tail_steps < 0:
            raise ValueError("MiniMax H3 SLA dense tail steps must be zero or greater.")
        for value, label in ((self.protect_audio, "audio protection"), (self.disable_fp16_accumulation, "FP16/BF16 accumulation control"), (self.stabilize_routing, "routing stabilization")):
            if not isinstance(value, bool):
                raise TypeError(f"MiniMax H3 SLA {label} must be a boolean.")
        if self.protect_reference_media not in SLA_REFERENCE_PROTECTION_MODES:
            raise ValueError("MiniMax H3 SLA reference-media protection must be Off, Light, or Heavy Enforcement.")
        if self.dense_backend not in SLA_DENSE_BACKENDS:
            raise ValueError("Choose a supported MiniMax H3 SLA dense backend.")
        _ = self.dense_step_set
        return self

    @cached_property
    def dense_step_set(self) -> frozenset[int]:
        return _parse_h3_sla_dense_steps(self.dense_steps)


H3_TEXT_AND_AUDIO_SEGMENT_KINDS = ("text", "cond_audio", "ref_audio", "audio")
SOL_SINK_CONDITIONING_MODES = ("exact_kv_and_rows", "text_and_audio", "exact_kv", "off")


@dataclass(frozen=True)
class MiniMaxH3SolAttentionConfig:
    tau: float = 1.3
    block_size: int = 64
    start_percent: float = 0.0
    end_percent: float = 1.0
    sink_conditioning: str = "exact_kv_and_rows"
    dense_backend: str = "auto"
    minimum_sequence_length: int = 4096

    def validate(self) -> MiniMaxH3SolAttentionConfig:
        if not math.isfinite(self.tau) or not (0.0 <= self.tau <= 4.0):
            raise ValueError("MiniMax H3 Sol tau must be finite and in [0.0, 4.0].")
        if self.block_size not in (64, 128):
            raise ValueError("MiniMax H3 Sol block size must be 64 or 128.")
        if not math.isfinite(self.start_percent) or not (0.0 <= self.start_percent <= 1.0):
            raise ValueError("MiniMax H3 Sol start_percent must be in [0.0, 1.0].")
        if not math.isfinite(self.end_percent) or not (0.0 <= self.end_percent <= 1.0):
            raise ValueError("MiniMax H3 Sol end_percent must be in [0.0, 1.0].")
        if self.start_percent > self.end_percent:
            raise ValueError("MiniMax H3 Sol start_percent must be less than or equal to end_percent.")
        if self.sink_conditioning not in SOL_SINK_CONDITIONING_MODES:
            raise ValueError("MiniMax H3 Sol sink_conditioning must be exact_kv_and_rows, text_and_audio, exact_kv, or off.")
        if self.dense_backend not in SLA_DENSE_BACKENDS:
            raise ValueError("Choose a supported MiniMax H3 Sol dense backend.")
        if self.minimum_sequence_length < 0:
            raise ValueError("MiniMax H3 Sol minimum sequence length must be zero or greater.")
        return self


@dataclass(frozen=True)
class SparkAttentionConfig:
    keep_percent: float = 20.0
    start_percent: float = 0.0
    end_percent: float = 1.0
    min_tokens: int = 0
    dense_blocks: str = ""
    sink_conditioning: str = "exact_kv_and_rows"
    dense_backend: str = "pytorch"

    def validate(self) -> SparkAttentionConfig:
        if not math.isfinite(self.keep_percent) or not (0.5 <= self.keep_percent <= 95.0):
            raise ValueError("Spark-Attn keep_percent must be finite and in [0.5, 95.0].")
        if not math.isfinite(self.start_percent) or not (0.0 <= self.start_percent <= 1.0):
            raise ValueError("Spark-Attn start_percent must be in [0.0, 1.0].")
        if not math.isfinite(self.end_percent) or not (0.0 <= self.end_percent <= 1.0):
            raise ValueError("Spark-Attn end_percent must be in [0.0, 1.0].")
        if self.start_percent > self.end_percent:
            raise ValueError("Spark-Attn start_percent must be less than or equal to end_percent.")
        if self.min_tokens < 0:
            raise ValueError("Spark-Attn min_tokens must be zero or greater.")
        if self.sink_conditioning not in SOL_SINK_CONDITIONING_MODES:
            raise ValueError("Spark-Attn sink_conditioning must be exact_kv_and_rows, text_and_audio, exact_kv, or off.")
        if self.dense_backend not in SLA_DENSE_BACKENDS:
            raise ValueError("Choose a supported Spark-Attn dense backend.")
        return self


UNIFIED_ATTENTION_MODES = ("disabled", "ComfyKitchen", "FlashAttention", "SageAttention", "Sparse / Spark-Attn", "Sparse / MiniMax H3 SLA", "Sparse / MiniMax H3 Sol", "Sparse / MiniMax H3 Radial")

CUSTOM_SAGE_MODES = ("auto", "sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp16_triton", "sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda++", "sageattn3", "sageattn3_per_block_mean")

SLA_REFERENCE_PROTECTION_MODES = ("Off", "Light", "Heavy Enforcement")
SLA_DENSE_BACKENDS = ("comfy_kitchen", "auto", "pytorch", *CUSTOM_SAGE_MODES[1:])
SLA_REFERENCE_LIGHT_SPARSITY = 0.85


def _call_attention_function(attention_function: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:

    def override(_original: Callable[..., torch.Tensor], *args: Any, **kwargs: Any) -> torch.Tensor:
        wrapped = getattr(attention_function, "__wrapped__", attention_function)
        return wrapped(*args, **kwargs)

    return override


def _attention_as_nhd(q, k, v, heads: int, already_hnd: bool):
    if already_hnd:
        batch, _, _, head_dim = q.shape
        return (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)), batch, head_dim
    batch, _, hidden_size = q.shape
    head_dim = hidden_size // heads
    return (q.reshape(batch, -1, heads, head_dim), k.reshape(batch, -1, heads, head_dim), v.reshape(batch, -1, heads, head_dim)), batch, head_dim


def _attention_from_nhd(output, batch: int, heads: int, head_dim: int, hnd_output: bool):
    return output.transpose(1, 2) if hnd_output else output.reshape(batch, -1, heads * head_dim)


def _sage_mask(mask):
    if mask is None:
        return None
    if mask.ndim == 2:
        return mask[None]
    return mask[:, None] if mask.ndim == 3 else mask


def _make_sage_backend(mode: str, allow_compile: bool) -> Callable[..., torch.Tensor]:
    if mode == "auto":
        from sageattention import sageattn

        def sage_function(q, k, v, **kwargs):
            return sageattn(q, k, v, **kwargs)
    elif mode == "sageattn_qk_int8_pv_fp16_cuda":
        from sageattention import sageattn_qk_int8_pv_fp16_cuda

        def sage_function(q, k, v, **kwargs):
            return sageattn_qk_int8_pv_fp16_cuda(q, k, v, pv_accum_dtype="fp32", **kwargs)
    elif mode == "sageattn_qk_int8_pv_fp16_triton":
        from sageattention import sageattn_qk_int8_pv_fp16_triton

        def sage_function(q, k, v, **kwargs):
            return sageattn_qk_int8_pv_fp16_triton(q, k, v, pv_accum_dtype="fp32", **kwargs)
    elif mode in ("sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda++"):
        from sageattention import sageattn_qk_int8_pv_fp8_cuda

        accumulation = "fp32+fp16" if mode.endswith("++") else "fp32+fp32"

        def sage_function(q, k, v, **kwargs):
            return sageattn_qk_int8_pv_fp8_cuda(q, k, v, pv_accum_dtype=accumulation, **kwargs)
    elif mode in ("sageattn3", "sageattn3_per_block_mean"):
        from sageattn3 import sageattn3_blackwell

        def sage_function(q, k, v, **kwargs):
            tensor_layout = kwargs.pop("tensor_layout", "NHD")
            if tensor_layout == "NHD":
                q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
            result = sageattn3_blackwell(q, k, v, per_block_mean=mode == "sageattn3_per_block_mean", **kwargs)
            return result.transpose(1, 2) if tensor_layout == "NHD" else result
    else:
        raise ValueError(f"Unsupported custom SageAttention mode: {mode}")

    if not allow_compile:
        sage_function = torch.compiler.disable()(sage_function)

    def attention(q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        if kwargs.get("low_precision_attention", True) is False:
            return comfy.ldm.modules.attention.attention_pytorch.__wrapped__(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        input_dtype = v.dtype
        if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
            q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        (q, k, v), batch, head_dim = _attention_as_nhd(q, k, v, heads, skip_reshape)
        output = sage_function(q, k, v, attn_mask=_sage_mask(mask), is_causal=False, tensor_layout="NHD").to(input_dtype)
        return _attention_from_nhd(output, batch, heads, head_dim, skip_output_reshape)

    return attention


def _parse_h3_sla_dense_steps(value: str) -> frozenset[int]:
    if not isinstance(value, str):
        raise TypeError("MiniMax H3 SLA dense steps must be a comma-separated string.")
    steps = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            if "-" in item:
                first, last = (int(part.strip()) for part in item.split("-", 1))
                if first < 0 or last < 0:
                    raise ValueError
                steps.update(range(min(first, last), max(first, last) + 1))
            else:
                step = int(item)
                if step < 0:
                    raise ValueError
                steps.add(step)
        except ValueError:
            logging.getLogger(__name__).warning("MiniMax H3 SLA ignoring invalid dense step %r.", item)
    return frozenset(steps)


def _attention_on_taken_tensors(attention_function: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:

    def attention(q, k, v, *args: Any, **kwargs: Any) -> torch.Tensor:
        return attention_function(q.take(), k.take(), v.take(), *args, **kwargs)

    return attention


def _optimized_attention_on_containers(q, k, v, *args: Any, **kwargs: Any) -> torch.Tensor:
    # Called from inside wrap_attn, so kwargs carry its in-wrapper flag and the global backend consumes the containers itself.
    return comfy.ldm.modules.attention.optimized_attention(q, k, v, *args, **kwargs)


def _resolve_h3_sla_dense_backend(backend: str) -> Callable[..., torch.Tensor] | None:
    """Return a dense attention callable that consumes AttentionTensorContainer q, k, v, or None for the caller's own backend."""
    if backend == "auto":
        return None
    if backend == "pytorch":
        return _attention_on_taken_tensors(comfy.ldm.modules.attention.attention_pytorch.__wrapped__)
    if backend == "comfy_kitchen":
        for name in ("attention_comfy_kitchen_int8", "attention_ck", "attention_composable_kernel"):
            candidate = getattr(comfy.ldm.modules.attention, name, None)
            if callable(candidate):
                container_function = getattr(candidate, "container_function", None)
                return container_function if container_function is not None else _attention_on_taken_tensors(getattr(candidate, "__wrapped__", candidate))
        raise RuntimeError("MiniMax H3 SLA dense backend comfy_kitchen is unavailable in this ComfyUI installation.")
    if backend in CUSTOM_SAGE_MODES:
        try:
            return _attention_on_taken_tensors(_make_sage_backend(backend, False))
        except (AttributeError, ImportError) as error:
            raise RuntimeError(f"MiniMax H3 SLA dense backend {backend} is unavailable: {error}") from error
    raise ValueError("Choose a supported MiniMax H3 SLA dense backend.")


def _make_flash_backend(allow_compile: bool, cast_dtype: torch.dtype) -> Callable[..., torch.Tensor]:
    try:
        from flash_attn import flash_attn_func

        is_v3 = False
    except ImportError:
        try:
            from flash_attn_interface import flash_attn_func

            is_v3 = True
        except ImportError as error:
            raise RuntimeError("Custom FlashAttention requires flash_attn or flash_attn_interface.") from error

    def flash_function(q, k, v):
        result = flash_attn_func(q, k, v, causal=False) if is_v3 else flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
        return result[0] if isinstance(result, tuple) else result

    if not allow_compile:
        flash_function = torch.compiler.disable()(flash_function)

    def attention(q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **_kwargs):
        if mask is not None:
            raise RuntimeError("Custom FlashAttention does not support attention masks.")
        input_dtype = v.dtype
        if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
            q, k, v = q.to(cast_dtype), k.to(cast_dtype), v.to(cast_dtype)
        (q, k, v), batch, head_dim = _attention_as_nhd(q, k, v, heads, skip_reshape)
        output = flash_function(q, k, v).to(input_dtype)
        return _attention_from_nhd(output, batch, heads, head_dim, skip_output_reshape)

    return attention


def _model_compute_dtype(model: Any) -> torch.dtype:
    diffusion_model = model.get_model_object("diffusion_model")
    get_dtype = getattr(diffusion_model, "get_dtype_inference", None)
    dtype = get_dtype() if callable(get_dtype) else torch.float16
    return dtype if dtype in (torch.float16, torch.bfloat16) else torch.float16


def _ensure_transformer_options(model: Any) -> dict[str, Any]:
    options = dict(getattr(model, "model_options", {}).get("transformer_options", {}))
    model.model_options["transformer_options"] = options
    return options


def _h3_sage_forward(self, x, rope_freqs=None, transformer_options=None):
    if x.device.type != "cuda":
        raise RuntimeError("MiniMax H3 memory optimizations require CUDA.")
    try:
        from sageattention import sageattn_qk_int8_pv_fp8_cuda
    except ImportError as error:
        raise RuntimeError("MiniMax H3 memory optimizations require SageAttention.") from error

    token_count = x.shape[0]
    inner = self.heads * self.head_dim
    q, k, v = self.qkv_proj(x).split(inner, dim=-1)
    q = q.view(1, token_count, self.heads, self.head_dim).contiguous()
    k = k.view(1, token_count, self.heads, self.head_dim).contiguous()
    v = v.view(1, token_count, self.heads, self.head_dim).contiguous()
    if rope_freqs is not None:
        qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
        comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rope_freqs.shape[-3] * 2)
    else:
        q = self.q_norm(q.view(token_count, self.heads, self.head_dim)).unsqueeze(0).contiguous()
        k = self.k_norm(k.view(token_count, self.heads, self.head_dim)).unsqueeze(0).contiguous()
    attended = sageattn_qk_int8_pv_fp8_cuda(q, k, v, is_causal=False, tensor_layout="NHD", pv_accum_dtype="fp32+fp32")
    return self.out_proj(attended.to(x.dtype).flatten(2).squeeze(0))


def _h3_sparse_step(transformer_options: dict[str, Any], timestep: torch.Tensor, config: MiniMaxH3RadialAttentionConfig) -> bool:
    sigmas = transformer_options.get("sample_sigmas")
    if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or len(sigmas) < 2:
        raise ValueError("MiniMax H3 Radial requires the sampler sigma schedule.")
    current = timestep.flatten()[0].to(sigmas.dtype)
    if current <= sigmas[-1]:
        return False
    step_index = torch.searchsorted(-sigmas, -current, right=True) - 1
    step_index = int(step_index.clamp(0, len(sigmas) - 2).item())
    return config.dense_start_steps <= step_index < len(sigmas) - 1 - config.dense_end_steps


def _h3_radial_block_mask(state: dict[str, Any], device: torch.device) -> torch.Tensor:
    block_size = state["config"].block_size
    total_blocks = math.ceil(state["sequence_length"] / block_size)
    plan = torch.ones((total_blocks, total_blocks), dtype=torch.bool, device=device)
    video_start, video_end = state["video_start"], state["video_end"]
    first_video_block = (video_start + block_size - 1) // block_size
    last_video_block = video_end // block_size - 1
    if last_video_block < first_video_block:
        return plan

    plan[first_video_block:last_video_block + 1, first_video_block:last_video_block + 1] = False
    frame_tokens = state["tokens_per_frame"]
    frame_count = state["frame_count"]

    def describe(block_index: int):
        start = max(video_start, block_index * block_size) - video_start
        end = min(video_end, (block_index + 1) * block_size) - video_start
        return min(frame_count - 1, start // frame_tokens), start % frame_tokens, (end - 1) % frame_tokens

    for output_block in range(first_video_block, last_video_block + 1):
        output_frame, output_left, output_right = describe(output_block)
        for input_block in range(first_video_block, last_video_block + 1):
            input_frame, input_left, input_right = describe(input_block)
            frame_distance = abs(output_frame - input_frame)
            if frame_distance == 0:
                plan[output_block, input_block] = True
                continue
            radius = frame_tokens // 2 if frame_distance == 1 else max(block_size, int((2**frame_tokens.bit_length()) * state["config"].decay_factor / 2**frame_distance))
            plan[output_block, input_block] = output_left <= input_right + radius and input_left <= output_right + radius
    return plan


def _convert_sparse_mask(mask: torch.Tensor, block_size: int) -> torch.Tensor:
    compute_capability = "sm{}{}".format(*torch.cuda.get_device_capability(mask.device))
    if block_size == 128:
        expand_axis = 0 if compute_capability == "sm90" else 1
        return mask.repeat_interleave(2, dim=expand_axis)
    rows, columns = mask.shape
    if compute_capability == "sm90":
        return mask.reshape(rows, columns // 2, 2).any(dim=2)
    return mask.reshape(rows // 2, 2, columns).any(dim=1)


def _run_h3_radial_attention(self, x, rope_freqs, state: dict[str, Any]) -> torch.Tensor:
    if x.device.type != "cuda":
        raise RuntimeError("MiniMax H3 Radial requires CUDA.")
    try:
        from spas_sage_attn import block_sparse_sage2_attn_cuda
    except ImportError as error:
        raise RuntimeError("MiniMax H3 Radial requires spas_sage_attn.") from error

    sequence_length = x.shape[0]
    block_size = state["config"].block_size
    padded_length = math.ceil(sequence_length / block_size) * block_size
    q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
    q = q.view(1, sequence_length, self.heads, self.head_dim)
    k = k.view(1, sequence_length, self.heads, self.head_dim)
    v = v.view(1, sequence_length, self.heads, self.head_dim)
    if rope_freqs is not None:
        qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
        comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rope_freqs.shape[-3] * 2)
    else:
        q = self.q_norm(q)
        k = self.k_norm(k)
    if padded_length != sequence_length:
        padding = (0, 0, 0, 0, 0, padded_length - sequence_length)
        q, k, v = (torch.nn.functional.pad(tensor, padding) for tensor in (q, k, v))
    mask = state.setdefault("masks", {}).get((x.device, padded_length))
    if mask is None:
        mask = _convert_sparse_mask(_h3_radial_block_mask(state, x.device), block_size)
        state["masks"][(x.device, padded_length)] = mask
    mask_id = mask.unsqueeze(0).unsqueeze(0).expand(1, self.heads, -1, -1).to(torch.int8)
    output = block_sparse_sage2_attn_cuda(q, k, v, mask_id=mask_id, tensor_layout="NHD", output_dtype=x.dtype)
    return self.out_proj(output[:, :sequence_length].to(x.dtype).reshape(sequence_length, self.heads * self.head_dim))


def _make_h3_radial_attention_forward(original: Callable[..., torch.Tensor], config: MiniMaxH3RadialAttentionConfig):

    def forward(self, x, rope_freqs=None, transformer_options=None):
        transformer_options = {} if transformer_options is None else transformer_options
        state = transformer_options.get(MINIMAX_H3_RADIAL_STATE_KEY)
        if state is None or not _h3_sparse_step(transformer_options, state["timestep"], config):
            return original(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        return _run_h3_radial_attention(self, x, rope_freqs, state)

    return forward


def _make_h3_radial_wrapper(config: MiniMaxH3RadialAttentionConfig):

    def wrapper(executor, x, timestep, context, transformer_options=None, minimax_payload=None, **kwargs):
        transformer_options = {} if transformer_options is None else transformer_options
        model = executor.class_obj
        video_x, audio_x = x
        video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, model.patch_size)
        latent_t, latent_h, latent_w = video_x.shape[2:5]
        payload = minimax_payload or {}
        layout = payload.get("layout")
        signature = (context.shape[1], latent_t, latent_h, latent_w, audio_x.shape[-1])
        if layout is None or layout.signature != signature:
            layout = minimax_model.PackedLayout(*signature, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
        video_start, video_end, _ = next(segment for segment in layout.segments if segment[2] == "video")
        options = dict(transformer_options)
        options[MINIMAX_H3_RADIAL_STATE_KEY] = {"config": config, "timestep": timestep, "sequence_length": layout.seq_len, "video_start": video_start, "video_end": video_end, "frame_count": latent_t, "tokens_per_frame": (video_end - video_start) // latent_t, "masks": {}}
        return executor(x, timestep, context, options, minimax_payload=minimax_payload, **kwargs)

    return wrapper


def _patch_h3_radial_attention(model: Any, config: MiniMaxH3RadialAttentionConfig) -> Any:
    config.validate()
    patched = model.clone()
    diffusion_model = patched.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError("MiniMax H3 Radial requires a MiniMax H3 diffusion model.")
    attention_head_dims = {block.attn.head_dim for block in diffusion_model.blocks}
    if not attention_head_dims <= {64, 128}:
        raise ValueError("MiniMax H3 Radial requires a 64 or 128 dimension attention head.")
    _clear_prior_unified_attention(patched)
    options = _ensure_transformer_options(patched)
    options[UNIFIED_ATTENTION_OWNER_KEY] = "Sparse / MiniMax H3 Radial"
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_RADIAL_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_RADIAL_WRAPPER_KEY, _make_h3_radial_wrapper(config))
    for index, block in enumerate(diffusion_model.blocks[config.dense_blocks:], start=config.dense_blocks):
        original = block.attn.forward
        patched_forward = _make_h3_radial_attention_forward(original, config)
        if config.allow_compile:
            patched_forward = torch.compile(patched_forward, dynamic=True)
        patched_forward = types.MethodType(patched_forward, block.attn)
        patched.add_object_patch(f"diffusion_model.blocks.{index}.attn.forward", patched_forward)
    return patched


def _sla_block_ranges(ranges: tuple[tuple[int, int], ...], block_size: int, block_count: int) -> tuple[tuple[int, int], ...]:
    blocks = []
    for start, stop in ranges:
        first = max(0, int(start)) // block_size
        last = min(block_count, (max(0, int(stop)) + block_size - 1) // block_size)
        if first < last:
            blocks.append((first, last))
    return tuple(blocks)


def _sla_merge_block_ranges(ranges: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for first, last in sorted(ranges):
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return tuple(merged)


def _sla_block_means(value: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fp32 per-block token means and the token sum of a [batch, heads, tokens, dim] view, reading it in place."""
    sequence = value.shape[2]
    full = sequence // block_size
    sums = value[:, :, :full * block_size].unflatten(2, (full, block_size)).sum(dim=3, dtype=torch.float32)
    means = sums / block_size
    if full * block_size < sequence:
        tail = value[:, :, full * block_size:].sum(dim=2, keepdim=True, dtype=torch.float32)
        sums = torch.cat((sums, tail), dim=2)
        means = torch.cat((means, tail / (sequence - full * block_size)), dim=2)
    return means, sums.sum(dim=2, keepdim=True)


# Routing scores are [batch, heads, query blocks, key blocks] in fp32; heads are scored in chunks to keep this transient bounded.
SLA_SCORE_CHUNK_BYTES = 256 * 1024 * 1024


def _sla_select_blocks(q: torch.Tensor, k: torch.Tensor, config: MiniMaxH3SlaAttentionConfig, protected_ranges: tuple[tuple[int, int], ...], reference_ranges: tuple[tuple[int, int], ...], previous: tuple[torch.Tensor, int] | None) -> tuple[torch.Tensor, int, tuple[torch.Tensor, int] | None]:
    """Select key blocks for each query block of [batch, heads, tokens, dim] q and k; history entries carry their key-block count."""
    key_block = 64 if config.block_size == 128 else config.block_size
    pooled_q, _ = _sla_block_means(q, config.block_size)
    pooled_k, key_sum = _sla_block_means(k, key_block)
    pooled_k -= key_sum / k.shape[2]
    batch, heads, query_blocks = pooled_q.shape[:3]
    key_blocks = pooled_k.shape[2]
    base_count = max(1, min(key_blocks, int((1.0 - config.sparsity) * key_blocks)))
    forced = _sla_merge_block_ranges(_sla_block_ranges(protected_ranges, key_block, key_blocks))
    reference_sparsity = {"Off": None, "Light": SLA_REFERENCE_LIGHT_SPARSITY, "Heavy Enforcement": 0.0}[config.protect_reference_media]
    references = ()
    if reference_sparsity is not None:
        references = tuple((first, last, max(1, min(last - first, math.ceil((1.0 - reference_sparsity) * (last - first))))) for first, last in _sla_block_ranges(reference_ranges, key_block, key_blocks))
    selected_count = min(key_blocks, base_count + sum(last - first for first, last in forced) + sum(keep for _, _, keep in references))
    lookup = torch.empty((batch, heads, query_blocks, selected_count), dtype=torch.int32, device=q.device)
    history = torch.empty((batch, heads, query_blocks, min(4, selected_count)), dtype=torch.int32, device=q.device) if config.stabilize_routing else None
    # A prior call with another key-block count (another tile, window or prompt length) would index past these scores.
    stabilize = config.stabilize_routing and previous is not None and previous[1] == key_blocks and previous[0].shape[:3] == (batch, heads, query_blocks)
    chunk = max(1, SLA_SCORE_CHUNK_BYTES // (batch * query_blocks * key_blocks * 4))
    for start in range(0, heads, chunk):
        stop = min(heads, start + chunk)
        scores = pooled_q[:, start:stop] @ pooled_k[:, start:stop].transpose(-1, -2)
        if stabilize:
            prior = previous[0][:, start:stop]
            scale = scores.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
            scores.scatter_add_(-1, prior.long(), scale.expand_as(prior) * 0.01)
        for first, last, keep in references:
            selected_reference = torch.topk(scores[..., first:last], keep, dim=-1, sorted=False).indices + first
            scores.scatter_(-1, selected_reference, float("inf"))
        for first, last in forced:
            scores[..., first:last] = float("inf")
        selected = torch.topk(scores, selected_count, dim=-1, sorted=False).indices
        del scores
        lookup[:, start:stop] = selected
        if history is not None:
            history[:, start:stop] = selected[..., :history.shape[-1]]
        del selected
    return lookup, selected_count, None if history is None else (history, key_blocks)


SLA_TRITON_LAUNCH_LADDER = {(32, 32): ((4, 2), (2, 1), (4, 1), (2, 2)), (64, 64): ((4, 1), (4, 3), (8, 3), (8, 1)), (64, 128): ((4, 2), (8, 2), (4, 1)), (128, 64): ((8, 3), (4, 3), (8, 2), (4, 1)), (128, 128): ((8, 2), (4, 2), (8, 1), (4, 1))}
_SLA_TRITON_CHOSEN: dict[tuple[int, int, int], tuple[int, int]] = {}

if triton is not None:

    @triton.jit
    def _sla_attention_kernel(Q, K, V, lookup, output, topk, heads, query_length, key_length, query_blocks, stride_qb, stride_qh, stride_qs, stride_kb, stride_kh, stride_ks, stride_vb, stride_vh, stride_vs, stride_ob, stride_oh, stride_os, scale: tl.constexpr, head_dim: tl.constexpr, query_block: tl.constexpr, key_block: tl.constexpr):
        query_block_index = tl.program_id(0).to(tl.int64)
        batch_head_index = tl.program_id(1).to(tl.int64)
        batch_index = batch_head_index // heads
        head_index = batch_head_index % heads
        lookup_offset = (batch_head_index * query_blocks + query_block_index) * topk
        row = query_block_index * query_block + tl.arange(0, query_block)
        column = tl.arange(0, key_block)
        dimension = tl.arange(0, head_dim)
        query_ptr = Q + batch_index * stride_qb + head_index * stride_qh + row[:, None] * stride_qs + dimension[None, :]
        output_ptr = output + batch_index * stride_ob + head_index * stride_oh + row[:, None] * stride_os + dimension[None, :]
        key_base = K + batch_index * stride_kb + head_index * stride_kh
        value_base = V + batch_index * stride_vb + head_index * stride_vh
        running_max = tl.full([query_block], -float("inf"), tl.float32)
        running_sum = tl.zeros([query_block], tl.float32)
        running_output = tl.zeros([query_block, head_dim], tl.float32)
        query = tl.load(query_ptr, mask=row[:, None] < query_length, other=0.0)
        for selection_index in tl.range(topk):
            key_block_index = tl.load(lookup + lookup_offset + selection_index).to(tl.int64)
            key_row = key_block_index * key_block + column
            key_valid = key_row < key_length
            key = tl.load(key_base + key_row[None, :] * stride_ks + dimension[:, None], mask=key_valid[None, :], other=0.0)
            logits = tl.dot(query, key) * (scale * 1.4426950408889634)
            logits = tl.where(key_valid[None, :], logits, -float("inf"))
            value = tl.load(value_base + key_row[:, None] * stride_vs + dimension[None, :], mask=key_valid[:, None], other=0.0)
            local_max = tl.max(logits, 1)
            next_max = tl.maximum(running_max, local_max)
            probabilities = tl.math.exp2(logits - next_max[:, None])
            alpha = tl.math.exp2(running_max - next_max)
            running_output = running_output * alpha[:, None] + tl.dot(probabilities.to(value.dtype), value)
            running_sum = running_sum * alpha + tl.sum(probabilities, 1)
            running_max = next_max
        tl.store(output_ptr, (running_output / running_sum[:, None]).to(output.type.element_ty), mask=row[:, None] < query_length)


def _sla_sparse_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lookup: torch.Tensor, selected_count: int, config: MiniMaxH3SlaAttentionConfig) -> torch.Tensor:
    """Attend [batch, heads, tokens, dim] views in place; return [batch, tokens, heads, dim]."""
    if triton is None:
        raise RuntimeError("MiniMax H3 SLA requires Triton.")
    batch, heads, sequence, head_dim = q.shape
    key_block = 64 if config.block_size == 128 else config.block_size
    query_blocks = triton.cdiv(sequence, config.block_size)
    output = torch.empty((batch, sequence, heads, head_dim), dtype=q.dtype, device=q.device)
    output_hnd = output.transpose(1, 2)
    key = (config.block_size, key_block, head_dim)
    ladder = (_SLA_TRITON_CHOSEN[key], ) if key in _SLA_TRITON_CHOSEN else SLA_TRITON_LAUNCH_LADDER[(config.block_size, key_block)]
    last_error = None
    for num_warps, num_stages in ladder:
        try:
            _sla_attention_kernel[(query_blocks, batch * heads)](q, k, v, lookup, output, selected_count, heads, sequence, k.shape[2], query_blocks, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *output_hnd.stride()[:3], scale=head_dim**-0.5, head_dim=head_dim, query_block=config.block_size, key_block=key_block, num_warps=num_warps, num_stages=num_stages)
        except triton.runtime.errors.OutOfResources as error:
            last_error = error
            continue
        _SLA_TRITON_CHOSEN[key] = (num_warps, num_stages)
        return output
    raise last_error if last_error is not None else RuntimeError("MiniMax H3 SLA found no viable Triton launch configuration.")


def _sla_sampler_step_index(transformer_options: dict[str, Any]) -> tuple[int, int] | None:
    # The diffusion model's timestep is in model units (sigma * 1000 for H3); the sampler's own sigma is in transformer_options.
    sigmas = transformer_options.get("sample_sigmas")
    current = transformer_options.get("sigmas")
    if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or len(sigmas) < 2 or not isinstance(current, torch.Tensor) or current.numel() == 0:
        return None
    current = current.flatten()[0].to(sigmas.device, sigmas.dtype)
    index = int((torch.searchsorted(-sigmas, -current, right=True) - 1).clamp(0, len(sigmas) - 2).item())
    return index, len(sigmas) - 1


def _sla_dense_step(transformer_options: dict[str, Any], config: MiniMaxH3SlaAttentionConfig) -> str | None:
    step = _sla_sampler_step_index(transformer_options)
    if step is None:
        if config.dense_tail_steps > 0 or config.dense_step_set:
            return "sampling schedule is unavailable"
        return None
    index, total_steps = step
    if index in config.dense_step_set:
        return f"sampling step {index} is configured dense"
    if config.dense_tail_steps > 0 and index >= total_steps - config.dense_tail_steps:
        return f"one of the final {config.dense_tail_steps} sampler steps is configured dense"
    return None


def _report_sla_fallback(state: dict[str, Any], reason: str, level: int = logging.INFO) -> None:
    reported = state.setdefault("reported_fallbacks", set())
    if reason in reported:
        return
    reported.add(reason)
    logging.getLogger(__name__).log(level, "MiniMax H3 SLA using dense attention: %s", reason)


def _sla_layout_ranges(layout: Any, config: MiniMaxH3SlaAttentionConfig) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    protected_ranges = []
    reference_ranges = []
    for start, stop, kind in layout.segments:
        if config.protect_audio and kind in ("text", "audio", "cond_audio", "ref_audio"):
            protected_ranges.append((int(start), int(stop)))
        elif kind in ("cond", "ref_img", "ref_video", "video_ref"):
            reference_ranges.append((int(start), int(stop)))
    return tuple(protected_ranges), tuple(reference_ranges)


def _run_h3_sla_sparse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, current: dict[str, Any], layout: Any, config: MiniMaxH3SlaAttentionConfig, state: dict[str, Any]) -> torch.Tensor:
    # The model's own layout for this forward: correct for every context window and spatial tile.
    if "ranges" not in current:
        current["ranges"] = _sla_layout_ranges(layout, config)
    q, k, v = (value if value.stride(-1) == 1 else value.contiguous() for value in (q, k, v))
    call_index = current["call_index"]
    current["call_index"] = call_index + 1
    lookup, selected_count, history = _sla_select_blocks(q, k, config, *current["ranges"], state["history"].get(call_index))
    output = _sla_sparse_attention(q, k, v, lookup, selected_count, config)
    if history is not None:
        state["history"][call_index] = history
    return output


def _make_h3_sla_override(config: MiniMaxH3SlaAttentionConfig, state: dict[str, Any]) -> Callable[..., torch.Tensor]:
    """Return the attention override. Its container_function receives core's AttentionTensorContainer inputs untaken."""

    def run(dense, q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        options = kwargs.get("transformer_options") or {}
        current = options.get(MINIMAX_H3_SLA_STATE_KEY)
        query = q.peek()
        reason = None
        if state.get("sparse_disabled_reason") is not None:
            reason = state["sparse_disabled_reason"]
        elif current is None:
            reason = "SLA step state is unavailable"
        elif current.get("dense", True):
            reason = current.get("dense_reason", "this sampler step is configured dense")
        elif mask is not None:
            reason = "the attention call has a mask"
        elif not skip_reshape or query.ndim != 4 or query.shape[-1] != 128:
            reason = "the attention call is not MiniMax H3 packed self-attention"
        elif query.dtype not in (torch.float16, torch.bfloat16):
            reason = f"the attention dtype is {query.dtype}"
        elif query.shape[2] < config.minimum_sequence_length:
            reason = f"sequence length {query.shape[2]} is below {config.minimum_sequence_length}"
        elif query.device.type != "cuda":
            reason = "the attention call is not on CUDA"
        elif options.get("minimax_h3_layout") is None:
            reason = "MiniMax H3 layout metadata is unavailable"
        batch, sequence = query.shape[0], query.shape[-2]
        # Holding a view of the shared qkv buffer here would stop a container-consuming dense backend from freeing it.
        del query
        if reason is not None:
            _report_sla_fallback(state, reason)
            return dense(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        try:
            output = _run_h3_sla_sparse(q.peek(), k.peek(), v.peek(), current, options["minimax_h3_layout"], config, state)
            return output.transpose(1, 2) if skip_output_reshape else output.reshape(batch, sequence, -1)
        except Exception as error:
            state["history"].clear()
            state["sparse_disabled_reason"] = f"the sparse kernel failed with {error.__class__.__name__}: {error}"
            _report_sla_fallback(state, state["sparse_disabled_reason"], logging.WARNING)
        # Outside the except block, so the traceback no longer pins the sparse attempt's tensors.
        return dense(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    def override(original, q, k, v, *args, **kwargs):
        dense = state.get("dense_backend") or _attention_on_taken_tensors(original)
        return run(dense, comfy.ldm.modules.attention.AttentionTensorContainer(q), comfy.ldm.modules.attention.AttentionTensorContainer(k), comfy.ldm.modules.attention.AttentionTensorContainer(v), *args, **kwargs)

    def container_function(q, k, v, *args, **kwargs):
        return run(state.get("dense_backend") or _optimized_attention_on_containers, q, k, v, *args, **kwargs)

    override.container_function = container_function
    return override


def _set_h3_sla_reduced_precision_accumulation(enabled: bool) -> dict[str, bool]:
    backend = torch.backends.cuda.matmul
    previous = {}
    for name in ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction"):
        if hasattr(backend, name):
            previous[name] = getattr(backend, name)
            setattr(backend, name, enabled)
    return previous


def _restore_h3_sla_reduced_precision_accumulation(previous: dict[str, bool]) -> None:
    backend = torch.backends.cuda.matmul
    for name, value in previous.items():
        setattr(backend, name, value)


class MiniMaxH3SlaSamplingScope:

    def __init__(self, state: dict[str, Any], config: MiniMaxH3SlaAttentionConfig) -> None:
        self.state = state
        self.config = config

    def __call__(self, sample_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        self.state["history"].clear()
        self.state["reported_fallbacks"].clear()
        self.state["sparse_disabled_reason"] = None
        self.state["last_timestep"] = None
        self.state["last_window_key"] = None
        previous = _set_h3_sla_reduced_precision_accumulation(False) if self.config.disable_fp16_accumulation else {}
        try:
            return sample_fn(*args, **kwargs)
        finally:
            self.state["history"].clear()
            self.state["last_timestep"] = None
            self.state["last_window_key"] = None
            _restore_h3_sla_reduced_precision_accumulation(previous)


def _make_h3_sla_wrapper(config: MiniMaxH3SlaAttentionConfig, state: dict[str, Any]):

    def wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        options = dict(transformer_options or {})
        win_key = _extract_window_key({"transformer_options": options})
        cur_ts = MiniMaxH3Cache._timestep_value(timestep)
        prev_ts = state.get("last_timestep")
        if win_key != state.get("last_window_key") or (cur_ts is not None and prev_ts is not None and cur_ts > prev_ts + 1e-4):
            state["history"].clear()
        state["last_window_key"] = win_key
        if cur_ts is not None:
            state["last_timestep"] = cur_ts
        dense_reason = state.get("sparse_disabled_reason")
        if dense_reason is None:
            dense_reason = _sla_dense_step(options, config)
        if config.disable_fp16_accumulation:
            _set_h3_sla_reduced_precision_accumulation(False)
        current = {"dense": dense_reason is not None, "dense_reason": dense_reason, "call_index": 0}
        if dense_reason is not None:
            state["history"].clear()
            _report_sla_fallback(state, dense_reason)
        options[MINIMAX_H3_SLA_STATE_KEY] = current
        try:
            return executor(x, timestep, context, options, **kwargs)
        except Exception:
            state["history"].clear()
            raise

    return wrapper


def _patch_h3_sla_attention(model: Any, config: MiniMaxH3SlaAttentionConfig) -> Any:
    config.validate()
    if triton is None:
        raise RuntimeError("MiniMax H3 SLA requires Triton.")
    patched = model.clone()
    diffusion_model = patched.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError("MiniMax H3 SLA requires a MiniMax H3 diffusion model.")
    if {block.attn.head_dim for block in diffusion_model.blocks} != {128}:
        raise ValueError("MiniMax H3 SLA requires 128-dimensional attention heads.")
    state = {"history": {}, "reported_fallbacks": set(), "sparse_disabled_reason": None, "dense_backend": _resolve_h3_sla_dense_backend(config.dense_backend)}
    _clear_prior_unified_attention(patched)
    options = _ensure_transformer_options(patched)
    options[UNIFIED_ATTENTION_OWNER_KEY] = "Sparse / MiniMax H3 SLA"
    options["optimized_attention_override"] = _make_h3_sla_override(config, state)
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_SLA_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_SLA_WRAPPER_KEY, _make_h3_sla_wrapper(config, state))
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MINIMAX_H3_SLA_SAMPLING_SCOPE_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MINIMAX_H3_SLA_SAMPLING_SCOPE_KEY, MiniMaxH3SlaSamplingScope(state, config))
    logging.getLogger(__name__).info(
        "MiniMax H3 SLA installed: sparsity=%.2f, block_size=%d, minimum_sequence_length=%d, dense_steps=%s, dense_tail_steps=%d, protect_audio=%s, protect_reference_media=%s, dense_backend=%s, disable_fp16_accumulation=%s, stabilize_routing=%s",
        config.sparsity,
        config.block_size,
        config.minimum_sequence_length,
        config.dense_steps,
        config.dense_tail_steps,
        config.protect_audio,
        config.protect_reference_media,
        config.dense_backend,
        config.disable_fp16_accumulation,
        config.stabilize_routing,
    )
    return patched


SOL_TRITON_LAUNCH_LADDER = {64: ((4, 2), (4, 1), (8, 2), (8, 1)), 128: ((8, 2), (4, 2), (4, 1), (8, 1))}
_SOL_TRITON_CHOSEN: dict[tuple[int, int], tuple[int, int]] = {}
_SOL_LOG2E = 1.4426950408889634


def _sol_pool_blocks(value: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return fp32 per-block means, per-block sums, and live block lengths from a [B, H, S, D] view without copying value."""
    sequence = value.shape[2]
    full = sequence // block_size
    tail_len = sequence - full * block_size
    if full > 0:
        sums = value[:, :, :full * block_size].unflatten(2, (full, block_size)).sum(dim=3, dtype=torch.float32)
        means = sums / float(block_size)
        lengths = torch.full((full, ), float(block_size), dtype=torch.float32, device=value.device)
    else:
        sums = torch.empty((value.shape[0], value.shape[1], 0, value.shape[3]), dtype=torch.float32, device=value.device)
        means = sums
        lengths = torch.empty((0, ), dtype=torch.float32, device=value.device)
    if tail_len > 0:
        tail_sum = value[:, :, full * block_size:].sum(dim=2, keepdim=True, dtype=torch.float32)
        sums = torch.cat((sums, tail_sum), dim=2)
        means = torch.cat((means, tail_sum / float(tail_len)), dim=2)
        lengths = torch.cat((lengths, torch.tensor([float(tail_len)], dtype=torch.float32, device=value.device)), dim=0)
    return means, sums, lengths


def _merge_contiguous_spans(spans: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, stop in spans:
        if stop <= start:
            continue
        if merged and merged[-1][1] == start:
            merged[-1] = (merged[-1][0], stop)
        else:
            merged.append((start, stop))
    return tuple(merged)


def _sol_sink_ranges(layout: Any, tokens: int, block_size: int, sink_conditioning: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """MiniMax H3 conditioning rows as (exact-KV blocks, dense-query blocks)."""
    if sink_conditioning == "off" or layout is None or getattr(layout, "seq_len", None) != tokens:
        return (0, 0), (0, 0)
    segments = getattr(layout, "segments", ()) or ()
    if sink_conditioning == "text_and_audio":
        ta_blocks = [(int(start) // block_size, (int(stop) + block_size - 1) // block_size) for start, stop, kind in segments if kind in H3_TEXT_AND_AUDIO_SEGMENT_KINDS and int(stop) > int(start)]
        if not ta_blocks:
            return (0, 0), (0, 0)
        span = (min(b0 for b0, _ in ta_blocks), max(b1 for _, b1 in ta_blocks))
        return span, span
    video = next(((int(start), int(stop)) for start, stop, kind in segments if kind == "video"), None)
    if video is None or video[0] <= 0:
        return (0, 0), (0, 0)
    sink_kv = (0, (video[0] + block_size - 1) // block_size)
    if sink_conditioning != "exact_kv_and_rows":
        return sink_kv, (0, 0)
    audio = next(((int(start), int(stop)) for start, stop, kind in segments if kind == "audio"), None)
    if audio is None:
        return sink_kv, sink_kv
    return sink_kv, (audio[0] // block_size, sink_kv[1])


def _sol_sink_block_spans(layout: Any, tokens: int, block_size: int, sink_conditioning: str) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Return disjoint (exact-KV block spans, dense-query block spans) without sweeping interleaved ref_img blocks into text_and_audio."""
    if sink_conditioning == "off" or layout is None or getattr(layout, "seq_len", None) != tokens:
        return (), ()
    segments = getattr(layout, "segments", ()) or ()
    if sink_conditioning == "text_and_audio":
        raw_blocks = sorted((int(start) // block_size, (int(stop) + block_size - 1) // block_size) for start, stop, kind in segments if kind in H3_TEXT_AND_AUDIO_SEGMENT_KINDS and int(stop) > int(start))
        merged: list[tuple[int, int]] = []
        for b0, b1 in raw_blocks:
            if b1 <= b0:
                continue
            if merged and b0 <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b1))
            else:
                merged.append((b0, b1))
        spans = tuple(merged)
        return spans, spans
    sink_kv, sink_q = _sol_sink_ranges(layout, tokens, block_size, sink_conditioning)
    kv_spans = (sink_kv, ) if sink_kv[1] > sink_kv[0] else ()
    q_spans = (sink_q, ) if sink_q[1] > sink_q[0] else ()
    return kv_spans, q_spans


def _sol_route_and_tail(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    config: MiniMaxH3SolAttentionConfig,
    layout: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Sol adaptive block routing and exact pooled-tail softmax accumulators in fp32."""
    batch, heads, sequence, head_dim = q.shape
    block_size = config.block_size
    log2s = (head_dim**-0.5) * _SOL_LOG2E

    q_mean, _, _ = _sol_pool_blocks(q, block_size)
    k_mean_blocks, _, lengths = _sol_pool_blocks(k, block_size)
    _, v_sum_blocks, _ = _sol_pool_blocks(v, block_size)
    k_global_mean = k_mean_blocks.mean(dim=2, keepdim=True)
    kcc = k_mean_blocks - k_global_mean
    kc_var = kcc.pow(2).mean(dim=2)
    n_blocks = q_mean.shape[2]

    kv_spans, q_spans = _sol_sink_block_spans(layout, sequence, block_size, config.sink_conditioning)
    idx = torch.arange(n_blocks, device=q.device)
    forced = (idx[None, :] - idx[:, None]).abs() <= 1
    for sink_kv0, sink_kv1 in kv_spans:
        if sink_kv1 > sink_kv0:
            forced[:, sink_kv0:sink_kv1] = True
    for sink_q0, sink_q1 in q_spans:
        if sink_q1 > sink_q0:
            forced[sink_q0:sink_q1, :] = True
    forced_4d = forced.view(1, 1, n_blocks, n_blocks)

    exact_mask = torch.empty((batch, heads, n_blocks, n_blocks), dtype=torch.bool, device=q.device)
    tail_max = torch.empty((batch, heads, n_blocks), dtype=torch.float32, device=q.device)
    tail_den = torch.empty((batch, heads, n_blocks), dtype=torch.float32, device=q.device)
    tail_num = torch.empty((batch, heads, n_blocks, head_dim), dtype=torch.float32, device=q.device)

    lengths_view = lengths.view(1, 1, 1, n_blocks)
    chunk = max(1, SLA_SCORE_CHUNK_BYTES // max(1, batch * n_blocks * n_blocks * 4))
    for start in range(0, heads, chunk):
        stop = min(heads, start + chunk)
        qm_c = q_mean[:, start:stop]
        kcc_c = kcc[:, start:stop]
        colmean = (qm_c @ kcc_c.transpose(-1, -2)) * log2s
        var = (qm_c.pow(2) * kc_var[:, start:stop].unsqueeze(2)).sum(dim=-1)
        thr = config.tau * torch.sqrt(var * (log2s * log2s) + 1e-6).unsqueeze(-1)
        exact = (colmean > thr) | forced_4d
        exact_mask[:, start:stop] = exact

        tail_logits = colmean.masked_fill(exact, float("-inf"))
        t_max = tail_logits.amax(dim=-1)
        has_tail = (~exact).any(dim=-1)
        safe_max = torch.where(has_tail, t_max, torch.zeros_like(t_max))
        weights = torch.exp2(tail_logits - safe_max.unsqueeze(-1)).masked_fill(exact, 0.0)
        tail_max[:, start:stop] = torch.where(has_tail, t_max, torch.full_like(t_max, float("-inf")))
        tail_den[:, start:stop] = (weights * lengths_view).sum(dim=-1)
        tail_num[:, start:stop] = weights @ v_sum_blocks[:, start:stop]
        del colmean, tail_logits, weights, exact

    exact_indices = exact_mask.nonzero(as_tuple=False)[:, 3].to(torch.int32).contiguous()
    exact_counts = exact_mask.sum(dim=-1, dtype=torch.int32).reshape(-1).contiguous()
    exact_offsets = (torch.cumsum(exact_counts, dim=0, dtype=torch.int64) - exact_counts).contiguous()
    return (
        k_global_mean.squeeze(2).contiguous(),
        tail_max.reshape(-1).contiguous(),
        tail_den.reshape(-1).contiguous(),
        tail_num.reshape(-1, head_dim).contiguous(),
        exact_offsets,
        exact_counts,
        exact_indices,
    )


if triton is not None:

    @triton.jit
    def _sol_attention_kernel(
        Q,
        K,
        V,
        K_mean,
        Tail_max,
        Tail_den,
        Tail_num,
        exact_offsets,
        exact_counts,
        exact_indices,
        output,
        heads,
        seq_length,
        n_blocks,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_kmb,
        stride_kmh,
        stride_ob,
        stride_oh,
        stride_os,
        log2_scale: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
    ):
        query_block_index = tl.program_id(0).to(tl.int64)
        batch_head_index = tl.program_id(1).to(tl.int64)
        batch_index = batch_head_index // heads
        head_index = batch_head_index % heads
        row_id = batch_head_index * n_blocks + query_block_index

        row = query_block_index * block_size + tl.arange(0, block_size)
        column = tl.arange(0, block_size)
        dimension = tl.arange(0, head_dim)

        query_ptr = Q + batch_index * stride_qb + head_index * stride_qh + row[:, None] * stride_qs + dimension[None, :]
        output_ptr = output + batch_index * stride_ob + head_index * stride_oh + row[:, None] * stride_os + dimension[None, :]
        key_base = K + batch_index * stride_kb + head_index * stride_kh
        value_base = V + batch_index * stride_vb + head_index * stride_vh

        query = tl.load(query_ptr, mask=row[:, None] < seq_length, other=0.0)
        km = tl.load(K_mean + batch_index * stride_kmb + head_index * stride_kmh + dimension)
        q_km_shift = tl.sum(query.to(tl.float32) * km[None, :], axis=1) * log2_scale

        t_max = tl.load(Tail_max + row_id)
        t_den = tl.load(Tail_den + row_id)
        t_num = tl.load(Tail_num + row_id * head_dim + dimension)
        running_max = tl.zeros([block_size], tl.float32) + t_max
        running_sum = tl.zeros([block_size], tl.float32) + t_den
        running_output = tl.zeros([block_size, head_dim], tl.float32) + t_num[None, :]

        start_offset = tl.load(exact_offsets + row_id)
        exact_count = tl.load(exact_counts + row_id)
        for selection_index in tl.range(exact_count):
            key_block_index = tl.load(exact_indices + start_offset + selection_index).to(tl.int64)
            key_row = key_block_index * block_size + column
            key_valid = key_row < seq_length
            key = tl.load(key_base + key_row[None, :] * stride_ks + dimension[:, None], mask=key_valid[None, :], other=0.0)
            logits = tl.dot(query, key) * log2_scale - q_km_shift[:, None]
            logits = tl.where(key_valid[None, :], logits, -float("inf"))
            value = tl.load(value_base + key_row[:, None] * stride_vs + dimension[None, :], mask=key_valid[:, None], other=0.0)
            local_max = tl.max(logits, 1)
            next_max = tl.maximum(running_max, local_max)
            probabilities = tl.math.exp2(logits - next_max[:, None])
            alpha = tl.math.exp2(running_max - next_max)
            running_output = running_output * alpha[:, None] + tl.dot(probabilities.to(value.dtype), value)
            running_sum = running_sum * alpha + tl.sum(probabilities, 1)
            running_max = next_max

        tl.store(output_ptr, (running_output / tl.maximum(running_sum, 1e-30)[:, None]).to(output.type.element_ty), mask=row[:, None] < seq_length)


def _sol_sparse_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, config: MiniMaxH3SolAttentionConfig, layout: Any) -> torch.Tensor:
    """Run BF16/FP16 Triton Sol-Attn directly on [B, H, S, D] views; return [B, S, H, D]."""
    if triton is None:
        raise RuntimeError("MiniMax H3 Sol requires Triton.")
    q, k, v = (value if value.stride(-1) == 1 else value.contiguous() for value in (q, k, v))
    batch, heads, sequence, head_dim = q.shape
    block_size = config.block_size
    n_blocks = triton.cdiv(sequence, block_size)

    k_mean, tail_max, tail_den, tail_num, exact_offsets, exact_counts, exact_indices = _sol_route_and_tail(q, k, v, config, layout)
    output = torch.empty((batch, sequence, heads, head_dim), dtype=q.dtype, device=q.device)
    output_hnd = output.transpose(1, 2)

    key = (block_size, head_dim)
    ladder = (_SOL_TRITON_CHOSEN[key], ) if key in _SOL_TRITON_CHOSEN else SOL_TRITON_LAUNCH_LADDER[block_size]
    last_error = None
    log2_scale = (head_dim**-0.5) * _SOL_LOG2E
    for num_warps, num_stages in ladder:
        try:
            _sol_attention_kernel[(n_blocks, batch * heads)](
                q,
                k,
                v,
                k_mean,
                tail_max,
                tail_den,
                tail_num,
                exact_offsets,
                exact_counts,
                exact_indices,
                output,
                heads,
                sequence,
                n_blocks,
                *q.stride()[:3],
                *k.stride()[:3],
                *v.stride()[:3],
                *k_mean.stride()[:2],
                *output_hnd.stride()[:3],
                log2_scale=log2_scale,
                head_dim=head_dim,
                block_size=block_size,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        except triton.runtime.errors.OutOfResources as error:
            last_error = error
            continue
        _SOL_TRITON_CHOSEN[key] = (num_warps, num_stages)
        return output
    raise last_error if last_error is not None else RuntimeError("MiniMax H3 Sol found no viable Triton launch configuration.")


def _report_sol_fallback(state: dict[str, Any], reason: str, level: int = logging.INFO) -> None:
    if reason in state["reported_fallbacks"]:
        return
    state["reported_fallbacks"].add(reason)
    logging.getLogger(__name__).log(level, "MiniMax H3 Sol using dense attention: %s", reason)


def _make_h3_sol_override(config: MiniMaxH3SolAttentionConfig, state: dict[str, Any]) -> Callable[..., torch.Tensor]:
    """Return the Sol attention override with container_function support for dense handoff."""

    def run(dense, q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        options = kwargs.get("transformer_options") or {}
        current = options.get(MINIMAX_H3_SOL_STATE_KEY)
        query = q.peek()
        key_tensor = k.peek()
        reason = None
        if state.get("sparse_disabled_reason") is not None:
            reason = state["sparse_disabled_reason"]
        elif current is None:
            reason = "Sol step state is unavailable"
        elif current.get("dense", True):
            reason = current.get("dense_reason", "this sampler step is outside the sparse window")
        elif mask is not None:
            reason = "the attention call has a mask"
        elif not skip_reshape or query.ndim != 4 or query.shape[-1] != 128 or query.shape[2] != key_tensor.shape[2]:
            reason = "the attention call is not MiniMax H3 packed self-attention"
        elif query.dtype not in (torch.float16, torch.bfloat16):
            reason = f"the attention dtype is {query.dtype}"
        elif query.shape[2] < config.minimum_sequence_length:
            reason = f"sequence length {query.shape[2]} is below {config.minimum_sequence_length}"
        elif query.device.type != "cuda":
            reason = "the attention call is not on CUDA"
        batch, sequence = query.shape[0], query.shape[-2]
        del query, key_tensor
        if reason is not None:
            _report_sol_fallback(state, reason)
            return dense(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        try:
            output = _sol_sparse_attention(q.peek(), k.peek(), v.peek(), config, options.get("minimax_h3_layout"))
            return output.transpose(1, 2) if skip_output_reshape else output.reshape(batch, sequence, -1)
        except Exception as error:
            state["sparse_disabled_reason"] = f"the sparse kernel failed with {error.__class__.__name__}: {error}"
            _report_sol_fallback(state, state["sparse_disabled_reason"], logging.WARNING)
        return dense(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    def override(original, q, k, v, *args, **kwargs):
        dense = state.get("dense_backend") or _attention_on_taken_tensors(original)
        return run(dense, comfy.ldm.modules.attention.AttentionTensorContainer(q), comfy.ldm.modules.attention.AttentionTensorContainer(k), comfy.ldm.modules.attention.AttentionTensorContainer(v), *args, **kwargs)

    def container_function(q, k, v, *args, **kwargs):
        return run(state.get("dense_backend") or _optimized_attention_on_containers, q, k, v, *args, **kwargs)

    override.container_function = container_function
    return override


class MiniMaxH3SolSamplingScope:

    def __init__(self, state: dict[str, Any]):
        self.state = state

    def __call__(self, sample_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        self.state["reported_fallbacks"].clear()
        self.state["sparse_disabled_reason"] = None
        try:
            return sample_fn(*args, **kwargs)
        finally:
            self.state["reported_fallbacks"].clear()
            self.state["sparse_disabled_reason"] = None


def _make_h3_sol_wrapper(sigma_start: float, sigma_end: float, state: dict[str, Any]):

    def wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        options = dict(transformer_options or {})
        dense_reason = state.get("sparse_disabled_reason")
        if dense_reason is None:
            sigmas = options.get("sigmas")
            if isinstance(sigmas, torch.Tensor) and sigmas.numel() > 0:
                sigma = float(sigmas.flatten()[0].item())
                if sigma > sigma_start or sigma < sigma_end:
                    dense_reason = f"sigma {sigma:.4g} is outside [{sigma_end:.4g}, {sigma_start:.4g}]"
        options[MINIMAX_H3_SOL_STATE_KEY] = {"dense": dense_reason is not None, "dense_reason": dense_reason}
        if dense_reason is not None:
            _report_sol_fallback(state, dense_reason)
        return executor(x, timestep, context, options, **kwargs)

    return wrapper


def _patch_h3_sol_attention(model: Any, config: MiniMaxH3SolAttentionConfig) -> Any:
    config.validate()
    if triton is None:
        raise RuntimeError("MiniMax H3 Sol requires Triton.")
    patched = model.clone()
    diffusion_model = patched.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError("MiniMax H3 Sol requires a MiniMax H3 diffusion model.")
    if {block.attn.head_dim for block in diffusion_model.blocks} != {128}:
        raise ValueError("MiniMax H3 Sol requires 128-dimensional attention heads.")

    model_sampling = patched.get_model_object("model_sampling")
    sigma_start = float(model_sampling.percent_to_sigma(config.start_percent))
    sigma_end = float(model_sampling.percent_to_sigma(config.end_percent))

    state = {"reported_fallbacks": set(), "sparse_disabled_reason": None, "dense_backend": _resolve_h3_sla_dense_backend(config.dense_backend)}
    _clear_prior_unified_attention(patched)
    options = _ensure_transformer_options(patched)
    options[UNIFIED_ATTENTION_OWNER_KEY] = "Sparse / MiniMax H3 Sol"
    options["optimized_attention_override"] = _make_h3_sol_override(config, state)
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_SOL_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_SOL_WRAPPER_KEY, _make_h3_sol_wrapper(sigma_start, sigma_end, state))
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MINIMAX_H3_SOL_SAMPLING_SCOPE_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MINIMAX_H3_SOL_SAMPLING_SCOPE_KEY, MiniMaxH3SolSamplingScope(state))
    logging.getLogger(__name__).info(
        "MiniMax H3 Sol installed: tau=%.2f, block_size=%d, start_percent=%.2f, end_percent=%.2f, sink_conditioning=%s, dense_backend=%s",
        config.tau,
        config.block_size,
        config.start_percent,
        config.end_percent,
        config.sink_conditioning,
        config.dense_backend,
    )
    return patched


def _parse_spark_block_list(text: str) -> set[int]:
    blocks: set[int] = set()
    for part in re.findall(r"\d+\s*-\s*\d+|\d+", text or ""):
        if "-" in part:
            start, end = (int(value) for value in part.split("-", 1))
            blocks.update(range(min(start, end), max(start, end) + 1))
        else:
            blocks.add(int(part))
    return blocks


def _load_comfy_kitchen():
    try:
        import comfy_kitchen
    except ImportError:
        return None
    return comfy_kitchen


def _is_amd_gpu() -> bool:
    is_amd = getattr(comfy.model_management, "is_amd", None)
    if callable(is_amd):
        return bool(is_amd())
    return getattr(torch.version, "hip", None) is not None


def _pause_malloc_graph():
    model_prefetch = getattr(comfy, "model_prefetch", None)
    pause = getattr(model_prefetch, "pause_malloc_graph", None)
    if callable(pause):
        return pause()
    return contextlib.nullcontext()


def _hip_supports_spark_key_order(ck: Any) -> bool:
    """Return False when a comfy-kitchen HIP backend predates PR 368 (key_order_from on HIP)."""
    registry = getattr(ck, "registry", None)
    get_constraints = getattr(registry, "get_constraints", None)
    if callable(get_constraints):
        try:
            rules = get_constraints("hip", "sol_attn")
        except Exception:
            rules = None
        if rules is not None:
            call_rules = getattr(rules, "call_rules", ()) or ()
            if any(getattr(rule, "__name__", "") == "sol_attn_no_row_order_call_rule" for rule in call_rules):
                return False
            return True
    backends = getattr(ck, "backends", None)
    hip_backend = getattr(backends, "hip", None) if backends is not None else None
    if hip_backend is None:
        return True
    return hasattr(hip_backend, "sol_key_order")


def _ensure_spark_aligned(tensor: torch.Tensor) -> torch.Tensor:
    """Ensure 16-byte / 8-element stride alignment required by comfy-kitchen staging loads without copying aligned views."""
    if tensor.stride(-1) != 1 or (tensor.data_ptr() % 16) != 0 or any(stride % 8 != 0 for stride in tensor.stride()[:-1]):
        return tensor.contiguous()
    return tensor


def _spark_head_dim_available(ck: Any, device: Any, head_dim: int) -> bool:
    """Check whether comfy-kitchen has a compiled Sol-Attn kernel for (device, head_dim).

    Supports both pre-#392 builds (sol_attn_is_available(device), head_dim=128 only)
    and #392/#398+ builds (sol_attn_is_available(device, head_dim=...)).
    """
    sol_attn_is_available = getattr(ck, "sol_attn_is_available", None)
    if not callable(sol_attn_is_available):
        return False
    try:
        params = inspect.signature(sol_attn_is_available).parameters
    except (TypeError, ValueError):
        params = {}
    if "head_dim" in params:
        return bool(sol_attn_is_available(device, head_dim=head_dim))
    if head_dim != SPARK_ATTN_HEAD_DIM:
        return False
    return bool(sol_attn_is_available(device))


def _spark_key_order_from(sink: tuple[int, int], tokens: int) -> int | None:
    """Return 64-aligned key_order_from inside [0, tokens), or None when sinks cover the sequence."""
    start = sink[1] * SPARK_ATTN_BLOCK_SIZE
    return start if 0 <= start < tokens else None


def _spark_chunked_rope_ineligible_reason(rope_freqs: torch.Tensor, head_dim: int, rope_split_half: bool) -> str | None:
    """Validate comfy-kitchen #392 chunked RoPE alignment and split-half constraints before calling."""
    if not rope_split_half and (head_dim // 32) % 2:
        return f"chunked Spark-Attn head_dim {head_dim} requires split-half RoPE pairs"
    if rope_freqs.ndim < 3:
        return f"chunked Spark-Attn expects rope_freqs with at least 3 dims, got {rope_freqs.ndim}"
    if head_dim < 16:
        return f"chunked Spark-Attn head_dim {head_dim} is smaller than minimum RoPE stride 16"
    rot = int(rope_freqs.shape[-3]) * 2
    step = head_dim // 16
    if rot <= 0 or rot > head_dim or (step > 0 and rot % step != 0):
        return f"chunked Spark-Attn rot_dim {rot} is not a multiple of {step} in (0, {head_dim}]"
    return None


def check_spark_attn_available(ck: Any = None, require_chunked: bool = False) -> tuple[bool, str | None]:
    """Verify the installed comfy-kitchen wheel and GPU support Spark-Attn (key_order_from)."""
    if ck is None:
        ck = _load_comfy_kitchen()
    if ck is None:
        return False, "Sparse / Spark-Attn requires comfy-kitchen with Spark-Attn support, but comfy_kitchen is not installed."
    sol_attn = getattr(ck, "sol_attn", None)
    sol_attn_is_available = getattr(ck, "sol_attn_is_available", None)
    if not callable(sol_attn) or not callable(sol_attn_is_available):
        return False, "Your installed comfy-kitchen package is too old for Sparse / Spark-Attn. Update comfy-kitchen to a build that includes Spark-Attn (PR 367+)."
    try:
        sol_params = inspect.signature(sol_attn).parameters
    except (TypeError, ValueError):
        sol_params = {}
    if "key_order_from" not in sol_params:
        return False, "Your installed comfy-kitchen package does not include Spark-Attn (missing key_order_from on sol_attn). Update comfy-kitchen to PR 367+."
    if _is_amd_gpu() and not _hip_supports_spark_key_order(ck):
        return False, "Your installed comfy-kitchen package does not include AMD/ROCm Spark-Attn key grouping. Update comfy-kitchen to PR 368+."
    if require_chunked:
        sol_chunked = getattr(ck, "sol_attn_chunked", None)
        if not callable(sol_chunked):
            return False, "Your installed comfy-kitchen package does not include sol_attn_chunked for Spark-Attn."
        try:
            chunked_params = inspect.signature(sol_chunked).parameters
        except (TypeError, ValueError):
            chunked_params = {}
        if "key_order_from" not in chunked_params:
            return False, "Your installed comfy-kitchen package does not include Spark-Attn chunked support (missing key_order_from on sol_attn_chunked)."
    device = comfy.model_management.get_torch_device()
    if getattr(device, "type", None) != "cuda":
        return False, "Sparse / Spark-Attn requires a supported CUDA or AMD ROCm GPU."
    if not sol_attn_is_available(device):
        return False, "No compiled comfy-kitchen Spark-Attn kernel is available for this GPU."
    return True, None


class _SparkAttnRuntime:
    """Per-patched-model runtime state for Spark-Attn; reset on sampling cleanup."""

    def __init__(self, config: SparkAttentionConfig, sigma_start: float, sigma_end: float, dense_backend: Callable[..., torch.Tensor] | None):
        self.config = config
        self.topk_ratio = float(config.keep_percent) / 100.0
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.min_tokens = int(config.min_tokens)
        self.dense_blocks = _parse_spark_block_list(config.dense_blocks)
        self.sink_conditioning = config.sink_conditioning
        self.dense_backend = dense_backend
        self.reset()

    def reset(self) -> None:
        self.pooled: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        self.reported_fallbacks: set[str] = set()
        self.reported_active: set[str] = set()
        self.sparse_disabled_reason: str | None = None

    def report_active_once(self, path: str, tokens: int) -> None:
        key = f"{path}:{tokens}"
        if key in self.reported_active:
            return
        self.reported_active.add(key)
        logging.getLogger(__name__).info("Spark-Attn active (%s): %d tokens, keep=%.1f%%.", path, tokens, self.config.keep_percent)

    def report_once(self, reason: str, level: int = logging.WARNING) -> None:
        if reason in self.reported_fallbacks:
            return
        self.reported_fallbacks.add(reason)
        logging.getLogger(__name__).log(level, "Spark-Attn falling back to dense (%s): %s.", self.config.dense_backend, reason)

    def dense_reason(self, transformer_options: dict[str, Any], tokens: int, block_index: Any) -> str | None:
        if self.sparse_disabled_reason is not None:
            return self.sparse_disabled_reason
        sigmas = transformer_options.get("sigmas")
        if isinstance(sigmas, torch.Tensor) and sigmas.numel() > 0:
            sigma = float(sigmas.flatten()[0].item())
            if sigma > self.sigma_start or sigma < self.sigma_end:
                return f"sigma {sigma:.4g} is outside [{self.sigma_end:.4g}, {self.sigma_start:.4g}]"
        if tokens < self.min_tokens:
            return f"sequence length {tokens} is below min_tokens {self.min_tokens}"
        if self.dense_blocks and block_index is not None and block_index in self.dense_blocks:
            return f"block {block_index} is in dense_blocks"
        return None

    def plan_layout(self, transformer_options: dict[str, Any], tokens: int) -> tuple[tuple[int, int], tuple[int, int], tuple[tuple[int, int], ...] | None]:
        """Resolve (sink_blocks, sink_q, optional_reorder_spans) for MiniMax H3 packed layouts.

        Under text_and_audio, non-contiguous text/audio segments (text, cond_audio, ref_audio, audio)
        are packed ahead of visual segments (cond, ref_img, video) so large reference-image or
        reference-video token blocks stay in Spark-Attn's key-grouped sparse pool instead of dense sinks.
        """
        if self.sink_conditioning == "off":
            return (0, 0), (0, 0), None
        layout = transformer_options.get("minimax_h3_layout")
        if layout is None or getattr(layout, "seq_len", None) != tokens:
            return (0, 0), (0, 0), None
        segments = getattr(layout, "segments", ()) or ()
        if self.sink_conditioning == "text_and_audio":
            ta_raw = [(int(start), int(stop)) for start, stop, kind in segments if kind in H3_TEXT_AND_AUDIO_SEGMENT_KINDS and int(stop) > int(start)]
            vis_raw = [(int(start), int(stop)) for start, stop, kind in segments if kind not in H3_TEXT_AND_AUDIO_SEGMENT_KINDS and int(stop) > int(start)]
            n_ta = sum(stop - start for start, stop in ta_raw)
            n_vis = sum(stop - start for start, stop in vis_raw)
            if n_ta <= 0 or n_ta + n_vis != tokens:
                return (0, 0), (0, 0), None
            sink_end = (n_ta + SPARK_ATTN_BLOCK_SIZE - 1) // SPARK_ATTN_BLOCK_SIZE
            blocks = (0, sink_end)
            if sink_end * SPARK_ATTN_BLOCK_SIZE >= tokens:
                return blocks, blocks, None
            merged = _merge_contiguous_spans([*ta_raw, *vis_raw])
            reorder_spans = None if merged == ((0, tokens), ) else merged
            return blocks, blocks, reorder_spans
        video = next(((int(start), int(stop)) for start, stop, kind in segments if kind == "video"), None)
        if video is None or video[0] <= 0:
            return (0, 0), (0, 0), None
        blocks = (0, (video[0] + SPARK_ATTN_BLOCK_SIZE - 1) // SPARK_ATTN_BLOCK_SIZE)
        if self.sink_conditioning != "exact_kv_and_rows":
            return blocks, (0, 0), None
        return blocks, blocks, None

    def sinks(self, transformer_options: dict[str, Any], tokens: int) -> tuple[tuple[int, int], tuple[int, int]]:
        sink, sink_q, _ = self.plan_layout(transformer_options, tokens)
        return sink, sink_q

    def sol_attn_chunked(self, ck: Any, key: Any, chunks: Any, n: int, heads: int, freqs: torch.Tensor, qk_norm_weights: tuple[torch.Tensor, torch.Tensor], **kwargs: Any) -> torch.Tensor:
        head_dim = int(qk_norm_weights[0].shape[-1])
        pooled = self.pooled.get(key)
        first = pooled is None or pooled[0].device != freqs.device or pooled[0].shape != (heads, head_dim)
        with _pause_malloc_graph():
            if first:
                pooled = (
                    torch.empty((heads, head_dim), dtype=torch.float32, device=freqs.device),
                    torch.empty((heads, head_dim), dtype=torch.float32, device=freqs.device),
                )
            out, kmean, vscale = ck.sol_attn_chunked(
                chunks,
                n,
                heads,
                freqs,
                qk_norm_weights,
                kmean=None if first else pooled[0],
                vscale=None if first else pooled[1],
                tau=1.3,
                topk_ratio=self.topk_ratio,
                token_aug=0,
                **kwargs,
            )
        if torch.isfinite(kmean).all() and torch.isfinite(vscale).all():
            pooled[0].copy_(kmean)
            pooled[1].copy_(vscale)
            self.pooled[key] = pooled
        else:
            self.pooled.pop(key, None)
        return out


def _iter_reordered_chunks(h: torch.Tensor, spans: tuple[tuple[int, int], ...], chunk_size: int):
    """Stream fixed-size chunk_size slices across reordered contiguous spans without copying full h."""
    buf: list[torch.Tensor] = []
    buf_rows = 0
    for start, stop in spans:
        pos = start
        while pos < stop:
            need = chunk_size - buf_rows
            avail = stop - pos
            if buf_rows == 0 and avail >= chunk_size:
                yield h[pos:pos + chunk_size]
                pos += chunk_size
            elif avail >= need:
                buf.append(h[pos:pos + need])
                yield torch.cat(buf, dim=0)
                buf.clear()
                buf_rows = 0
                pos += need
            else:
                buf.append(h[pos:stop])
                buf_rows += avail
                pos = stop
    if buf:
        yield buf[0] if len(buf) == 1 else torch.cat(buf, dim=0)


def _unpermute_by_spans(tensor: torch.Tensor, spans: tuple[tuple[int, int], ...], dim: int = 0) -> torch.Tensor:
    out = torch.empty_like(tensor)
    cursor = 0
    for start, stop in spans:
        length = stop - start
        if dim == 0:
            out[start:stop] = tensor[cursor:cursor + length]
        else:
            out[:, start:stop] = tensor[:, cursor:cursor + length]
        cursor += length
    return out


def _spark_ineligible_reason(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dim_head: int, ck: Any) -> str | None:
    if q.shape[1] <= 0:
        return "empty attention sequence"
    if q.device.type != "cuda":
        return "attention tensors are not on a CUDA/ROCm GPU"
    if not _spark_head_dim_available(ck, q.device, dim_head):
        return f"no compiled comfy-kitchen Spark-Attn kernel for this GPU at head_dim={dim_head}"
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return f"unsupported dtype {q.dtype}"
    if q.shape != k.shape or q.shape != v.shape:
        return "cross-attention or mismatched Q/K/V shapes"
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return f"mixed dtypes {q.dtype}/{k.dtype}/{v.dtype}"
    return None


def _make_spark_attn_override(runtime: _SparkAttnRuntime, ck: Any) -> Callable[..., torch.Tensor]:
    """Return Spark-Attn override supporting both raw tensors and AttentionTensorContainer."""

    def run(dense, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        options = kwargs.get("transformer_options") or {}
        if mask is not None:
            runtime.report_once("attention mask is present")
            return dense(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        if kwargs.get("low_precision_attention", True) is False:
            runtime.report_once("layer requested full-precision attention (low_precision_attention=False)")
            return dense(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        qt = q.peek()
        tokens = qt.shape[2] if skip_reshape else qt.shape[1]
        reason = runtime.dense_reason(options, tokens, options.get("block_index"))
        if reason is not None:
            runtime.report_once(reason)
            return dense(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        kt = k.peek()
        vt = v.peek()
        if skip_reshape:
            batch, _, _, dim_head = qt.shape
            qs, ks, vs = qt.transpose(1, 2), kt.transpose(1, 2), vt.transpose(1, 2)
        else:
            batch, _, hidden = qt.shape
            dim_head = hidden // heads
            qs, ks, vs = qt.reshape(batch, -1, heads, dim_head), kt.reshape(batch, -1, heads, dim_head), vt.reshape(batch, -1, heads, dim_head)
        orig_dtype = qt.dtype
        del qt, kt, vt
        reason = _spark_ineligible_reason(qs, ks, vs, dim_head, ck)
        if reason is not None:
            runtime.report_once(reason)
            return dense(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        sink, sink_q, reorder_spans = runtime.plan_layout(options, tokens)
        if reorder_spans is not None:
            qs = torch.cat([qs[:, a:b] for a, b in reorder_spans], dim=1)
            ks = torch.cat([ks[:, a:b] for a, b in reorder_spans], dim=1)
            vs = torch.cat([vs[:, a:b] for a, b in reorder_spans], dim=1)
        if orig_dtype == torch.float32:
            qs, ks, vs = qs.to(torch.bfloat16), ks.to(torch.bfloat16), vs.to(torch.bfloat16)
        qs, ks, vs = _ensure_spark_aligned(qs), _ensure_spark_aligned(ks), _ensure_spark_aligned(vs)
        try:
            out = ck.sol_attn(
                qs,
                ks,
                vs,
                tau=1.3,
                scale=kwargs.get("scale"),
                sink_blocks=list(sink),
                sink_q=list(sink_q),
                topk_ratio=runtime.topk_ratio,
                token_aug=0,
                key_order_from=_spark_key_order_from(sink, tokens),
            ).to(orig_dtype)
            if reorder_spans is not None:
                out = _unpermute_by_spans(out, reorder_spans, dim=1)
            runtime.report_active_once("standard", tokens)
            return out.transpose(1, 2) if skip_output_reshape else out.reshape(batch, -1, heads * dim_head)
        except (ValueError, NotImplementedError) as error:
            runtime.report_once(f"Spark-Attn ineligible for call ({error.__class__.__name__}: {error})", logging.WARNING)
            return dense(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        except Exception as error:
            runtime.sparse_disabled_reason = f"Spark-Attn kernel failed with {error.__class__.__name__}: {error}"
            runtime.report_once(runtime.sparse_disabled_reason, logging.WARNING)
            return dense(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    def override(original, q, k, v, *args, **kwargs):
        dense = runtime.dense_backend or _attention_on_taken_tensors(original)
        return run(
            dense,
            comfy.ldm.modules.attention.AttentionTensorContainer(q),
            comfy.ldm.modules.attention.AttentionTensorContainer(k),
            comfy.ldm.modules.attention.AttentionTensorContainer(v),
            *args,
            **kwargs,
        )

    def container_function(q, k, v, *args, **kwargs):
        return run(runtime.dense_backend or _optimized_attention_on_containers, q, k, v, *args, **kwargs)

    override.container_function = container_function
    return override


def _make_spark_h3_block_patch(block: Any, block_index: int, runtime: _SparkAttnRuntime, ck: Any, prev_patch: Any = None):

    def attention(h: torch.Tensor, rope_freqs: torch.Tensor | None = None, transformer_options: dict[str, Any] | None = None) -> torch.Tensor:
        options = transformer_options or {}
        attn = block.attn
        n_tokens = h.shape[0]
        heads, head_dim = attn.heads, attn.head_dim
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=h.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=h.device)
        sink, sink_q, reorder_spans = runtime.plan_layout(options, n_tokens)
        active_rope = torch.cat([rope_freqs[..., a:b, :, :, :, :] for a, b in reorder_spans], dim=-5) if (reorder_spans is not None and rope_freqs is not None) else rope_freqs
        key = (block_index, n_tokens, tuple(options.get("uuids", ())))

        def chunks():
            if reorder_spans is None:
                for start in range(0, n_tokens, SPARK_ATTN_PRODUCER_CHUNK):
                    yield attn.qkv_proj(h[start:start + SPARK_ATTN_PRODUCER_CHUNK])
            else:
                for h_chunk in _iter_reordered_chunks(h, reorder_spans, SPARK_ATTN_PRODUCER_CHUNK):
                    yield attn.qkv_proj(h_chunk)

        try:
            out = runtime.sol_attn_chunked(
                ck,
                key,
                chunks,
                n_tokens,
                heads,
                active_rope,
                (qw, kw),
                sink_blocks=list(sink),
                sink_q=list(sink_q),
                rope_eps=attn.q_norm.eps,
                rope_split_half=True,
                key_order_from=_spark_key_order_from(sink, n_tokens),
            )
            runtime.report_active_once("chunked_h3", n_tokens)
            flat_out = out.view(n_tokens, heads * head_dim)
            if reorder_spans is not None:
                flat_out = _unpermute_by_spans(flat_out, reorder_spans, dim=0)
            return attn.out_proj(flat_out)
        except (ValueError, NotImplementedError) as error:
            runtime.report_once(f"Spark-Attn chunked ineligible for call ({error.__class__.__name__}: {error})", logging.WARNING)
            return attn(h, rope_freqs=rope_freqs, transformer_options=options)
        except Exception as error:
            runtime.sparse_disabled_reason = f"Spark-Attn chunked kernel failed with {error.__class__.__name__}: {error}"
            runtime.report_once(runtime.sparse_disabled_reason, logging.WARNING)
            return attn(h, rope_freqs=rope_freqs, transformer_options=options)

    attention._uc_spark_h3_chunked_attn = True

    def block_patch(args: dict[str, Any], extra: dict[str, Any]):
        x = args["img"]
        rope_freqs = args.get("rope_freqs")
        options = args.get("transformer_options") or {}
        attn = block.attn
        reason = None
        if x.shape[0] <= 0:
            reason = "empty attention sequence"
        elif rope_freqs is None:
            reason = "MiniMax H3 chunked path missing rope_freqs"
        elif x.dtype not in (torch.bfloat16, torch.float16):
            reason = f"MiniMax H3 chunked path requires bfloat16 or float16 (got {x.dtype})"
        elif x.device.type != "cuda":
            reason = "attention tensors are not on a CUDA/ROCm GPU"
        elif attn.q_norm.weight.numel() != attn.head_dim or attn.k_norm.weight.numel() != attn.head_dim:
            reason = f"chunked QK norm weight size does not match head_dim={attn.head_dim}"
        else:
            reason = runtime.dense_reason(options, x.shape[0], block_index)
            if reason is None and not _spark_head_dim_available(ck, x.device, attn.head_dim):
                reason = f"no compiled comfy-kitchen Spark-Attn kernel for this GPU at head_dim={attn.head_dim}"
            if reason is None:
                reason = _spark_chunked_rope_ineligible_reason(rope_freqs, attn.head_dim, rope_split_half=True)
        if reason is None:
            args = {**args, "attention": attention}
        else:
            runtime.report_once(reason)
        if prev_patch is not None:
            return prev_patch(args, extra)
        return extra["original_block"](args)

    block_patch._uc_spark_h3_block_patch = True
    block_patch._uc_spark_h3_prev_patch = prev_patch
    block_patch._uc_spark_h3_rebind = lambda new_prev: _make_spark_h3_block_patch(block, block_index, runtime, ck, prev_patch=new_prev)
    return block_patch


def _make_spark_chunked_override(runtime: _SparkAttnRuntime, ck: Any):

    def override(qkv_chunks, heads, pe, q_scale, k_scale, eps, transformer_options):
        n = pe.shape[2]
        head_dim = int(q_scale.shape[-1])
        reason = runtime.dense_reason(transformer_options, n, transformer_options.get("block_index"))
        if reason is None and n <= 0:
            reason = "empty attention sequence"
        elif reason is None and pe.device.type != "cuda":
            reason = "attention tensors are not on a CUDA/ROCm GPU"
        elif reason is None and q_scale.dtype not in (torch.bfloat16, torch.float16):
            reason = f"unsupported chunked dtype {q_scale.dtype}"
        elif reason is None and (q_scale.numel() != head_dim or k_scale.numel() != head_dim):
            reason = f"chunked QK norm weight size does not match head_dim={head_dim}"
        elif reason is None and not _spark_head_dim_available(ck, pe.device, head_dim):
            reason = f"no compiled comfy-kitchen Spark-Attn kernel for this GPU at head_dim={head_dim}"
        elif reason is None:
            reason = _spark_chunked_rope_ineligible_reason(pe, head_dim, rope_split_half=False)
        if reason is not None:
            runtime.report_once(reason)
            return None
        key = (transformer_options.get("block_type"), transformer_options.get("block_index"), n, tuple(transformer_options.get("uuids", ())))
        try:
            out = runtime.sol_attn_chunked(
                ck,
                key,
                lambda: qkv_chunks(SPARK_ATTN_PRODUCER_CHUNK),
                n,
                heads,
                pe,
                (q_scale, k_scale),
                rope_eps=eps,
                rope_split_half=False,
                key_order_from=0,
            )
            runtime.report_active_once("chunked", n)
            return out.view(1, n, heads * head_dim)
        except (ValueError, NotImplementedError) as error:
            runtime.report_once(f"Spark-Attn chunked ineligible for call ({error.__class__.__name__}: {error})", logging.WARNING)
            return None
        except Exception as error:
            runtime.sparse_disabled_reason = f"Spark-Attn chunked kernel failed with {error.__class__.__name__}: {error}"
            runtime.report_once(runtime.sparse_disabled_reason, logging.WARNING)
            return None

    override._uc_spark_chunked_override = True
    return override


def _get_dit_double_block_patch(patched: Any, index: int) -> Any:
    dit_replaces = getattr(patched, "model_options", {}).get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    if ("double_block", index) in dit_replaces:
        return dit_replaces[("double_block", index)]
    replaces = getattr(patched, "replaces", None)
    if isinstance(replaces, dict):
        return replaces.get(("dit", "double_block", index))
    return None


def _strip_spark_patch_chain(patch_obj: Any) -> Any:
    if patch_obj is None:
        return None
    if getattr(patch_obj, "_uc_spark_h3_block_patch", False):
        return _strip_spark_patch_chain(getattr(patch_obj, "_uc_spark_h3_prev_patch", None))
    if isinstance(patch_obj, _MiniMaxH3RefRowBlockPatch):
        cleaned_prev = _strip_spark_patch_chain(patch_obj.prev_patch)
        if cleaned_prev is patch_obj.prev_patch:
            return patch_obj
        return _MiniMaxH3RefRowBlockPatch(patch_obj.loras, patch_obj.patchers, patch_obj.index, expose_model=patch_obj.expose_model, prev_patch=cleaned_prev)
    return patch_obj


def _clear_prior_unified_attention(patched: Any) -> None:
    """Remove hooks installed by an earlier UC_UnifiedAttentionPatcher pass while preserving non-attention block patches such as ref-row LoRAs."""
    options = _ensure_transformer_options(patched)
    prev_owner = options.pop(UNIFIED_ATTENTION_OWNER_KEY, None)
    options.pop(MINIMAX_H3_RADIAL_STATE_KEY, None)
    options.pop(MINIMAX_H3_SLA_STATE_KEY, None)
    options.pop(MINIMAX_H3_SOL_STATE_KEY, None)
    if prev_owner is not None:
        options.pop("optimized_attention_override", None)
    if getattr(options.get("chunked_attention_override"), "_uc_spark_chunked_override", False) or prev_owner == "Sparse / Spark-Attn":
        options.pop("chunked_attention_override", None)

    dit_replaces = options.get("patches_replace", {}).get("dit")
    if isinstance(dit_replaces, dict):
        for key, cur in list(dit_replaces.items()):
            if isinstance(key, tuple) and len(key) == 2 and key[0] == "double_block":
                cleaned = _strip_spark_patch_chain(cur)
                if cleaned is None:
                    dit_replaces.pop(key, None)
                elif cleaned is not cur:
                    dit_replaces[key] = cleaned
    fake_replaces = getattr(patched, "replaces", None)
    if isinstance(fake_replaces, dict):
        for key, cur in list(fake_replaces.items()):
            if isinstance(key, tuple) and len(key) == 3 and key[0] == "dit" and key[1] == "double_block":
                cleaned = _strip_spark_patch_chain(cur)
                if cleaned is None:
                    fake_replaces.pop(key, None)
                elif cleaned is not cur:
                    fake_replaces[key] = cleaned

    if hasattr(patched, "remove_wrappers_with_key") and hasattr(comfy.patcher_extension, "WrappersMP"):
        for wkey in (MINIMAX_H3_RADIAL_WRAPPER_KEY, MINIMAX_H3_SLA_WRAPPER_KEY, MINIMAX_H3_SOL_WRAPPER_KEY):
            patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, wkey)
        for skey in (MINIMAX_H3_SLA_SAMPLING_SCOPE_KEY, MINIMAX_H3_SOL_SAMPLING_SCOPE_KEY, SPARK_ATTN_CALLBACK_KEY):
            patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, skey)
    if hasattr(comfy.patcher_extension, "CallbacksMP"):
        if hasattr(patched, "remove_callbacks_with_key"):
            patched.remove_callbacks_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, SPARK_ATTN_CALLBACK_KEY)
        elif isinstance(getattr(patched, "callbacks", None), dict):
            patched.callbacks.get(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, {}).pop(SPARK_ATTN_CALLBACK_KEY, None)
    if prev_owner in ("SageAttention", "Sparse / MiniMax H3 Radial") and isinstance(getattr(patched, "object_patches", None), dict):
        for obj_key in list(patched.object_patches):
            if obj_key.startswith("diffusion_model.blocks.") and obj_key.endswith(".attn.forward"):
                patched.object_patches.pop(obj_key, None)


class _SparkAttnSamplingScope:

    def __init__(self, runtime: _SparkAttnRuntime):
        self.runtime = runtime

    def __call__(self, sample_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        self.runtime.reset()
        try:
            return sample_fn(*args, **kwargs)
        finally:
            self.runtime.reset()


def _patch_spark_attention(model: Any, config: SparkAttentionConfig) -> Any:
    config.validate()
    ck = _load_comfy_kitchen()
    available, reason = check_spark_attn_available(ck=ck)
    if not available:
        raise RuntimeError(reason)

    patched = model.clone()
    _clear_prior_unified_attention(patched)
    model_sampling = patched.get_model_object("model_sampling")
    sigma_start = float(model_sampling.percent_to_sigma(config.start_percent))
    sigma_end = float(model_sampling.percent_to_sigma(config.end_percent))

    dense_backend = _resolve_h3_sla_dense_backend(config.dense_backend)
    runtime = _SparkAttnRuntime(config=config, sigma_start=sigma_start, sigma_end=sigma_end, dense_backend=dense_backend)
    options = _ensure_transformer_options(patched)
    options[UNIFIED_ATTENTION_OWNER_KEY] = "Sparse / Spark-Attn"
    options["optimized_attention_override"] = _make_spark_attn_override(runtime, ck)

    if hasattr(patched, "add_callback_with_key") and hasattr(comfy.patcher_extension, "CallbacksMP"):
        patched.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, SPARK_ATTN_CALLBACK_KEY, lambda _mp: runtime.reset())
    if hasattr(patched, "remove_wrappers_with_key") and hasattr(patched, "add_wrapper_with_key"):
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, SPARK_ATTN_CALLBACK_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, SPARK_ATTN_CALLBACK_KEY, _SparkAttnSamplingScope(runtime))

    chunked_available, _ = check_spark_attn_available(ck=ck, require_chunked=True)
    if chunked_available:
        diffusion_model = patched.get_model_object("diffusion_model")
        if isinstance(diffusion_model, minimax_model.MiniMaxH3Model) and hasattr(patched, "set_model_patch_replace"):
            for index, block in enumerate(diffusion_model.blocks):
                prev = _get_dit_double_block_patch(patched, index)
                patched.set_model_patch_replace(_make_spark_h3_block_patch(block, index, runtime, ck, prev_patch=prev), "dit", "double_block", index)
        else:
            options["chunked_attention_override"] = _make_spark_chunked_override(runtime, ck)

    logging.getLogger(__name__).info(
        "Spark-Attn installed: keep_percent=%.1f, start_percent=%.2f, end_percent=%.2f, min_tokens=%d, dense_blocks=%r, sink_conditioning=%s, dense_backend=%s",
        config.keep_percent,
        config.start_percent,
        config.end_percent,
        config.min_tokens,
        config.dense_blocks,
        config.sink_conditioning,
        config.dense_backend,
    )
    return patched


def patch_unified_attention_model(model: Any, attention_mode: dict[str, Any]) -> Any:
    mode = attention_mode.get("attention_mode")
    if mode not in UNIFIED_ATTENTION_MODES:
        raise ValueError("Choose a supported attention mode.")
    if mode == "disabled":
        if UNIFIED_ATTENTION_OWNER_KEY in getattr(model, "model_options", {}).get("transformer_options", {}):
            patched = model.clone()
            _clear_prior_unified_attention(patched)
            return patched
        return model
    if mode == "Sparse / Spark-Attn":
        config = SparkAttentionConfig(
            keep_percent=attention_mode.get("keep_percent", 20.0),
            start_percent=attention_mode.get("start_percent", 0.0),
            end_percent=attention_mode.get("end_percent", 1.0),
            min_tokens=attention_mode.get("min_tokens", 0),
            dense_blocks=attention_mode.get("dense_blocks", ""),
            sink_conditioning=attention_mode.get("sink_conditioning", "exact_kv_and_rows"),
            dense_backend=attention_mode.get("dense_backend", "pytorch"),
        )
        return _patch_spark_attention(model, config)
    if mode == "Sparse / MiniMax H3 Radial":
        config = attention_mode.get("minimax_h3_radial_config")
        if not isinstance(config, MiniMaxH3RadialAttentionConfig):
            raise ValueError("Sparse / MiniMax H3 Radial requires MiniMax H3 Radial Attention Config.")
        return _patch_h3_radial_attention(model, config)
    if mode == "Sparse / MiniMax H3 SLA":
        config = attention_mode.get("minimax_h3_sla_config")
        if config is None:
            config = MiniMaxH3SlaAttentionConfig()
        if not isinstance(config, MiniMaxH3SlaAttentionConfig):
            raise ValueError("Sparse / MiniMax H3 SLA requires MiniMax H3 SLA Attention Config.")
        config = replace(
            config,
            sparsity=attention_mode.get("sparsity", 0.9),
            block_size=attention_mode.get("block_size", 32),
            dense_tail_steps=attention_mode.get("dense_tail_steps", 1),
            protect_reference_media=attention_mode.get("protect_reference_media", "Light"),
            dense_backend=attention_mode.get("dense_backend", "comfy_kitchen"),
        )
        return _patch_h3_sla_attention(model, config)
    if mode == "Sparse / MiniMax H3 Sol":
        config = MiniMaxH3SolAttentionConfig(
            tau=attention_mode.get("tau", 1.3),
            block_size=attention_mode.get("block_size", 64),
            start_percent=attention_mode.get("start_percent", 0.0),
            end_percent=attention_mode.get("end_percent", 1.0),
            sink_conditioning=attention_mode.get("sink_conditioning", "exact_kv_and_rows"),
            dense_backend=attention_mode.get("dense_backend", "auto"),
        )
        return _patch_h3_sol_attention(model, config)

    patched = model.clone()
    _clear_prior_unified_attention(patched)
    options = _ensure_transformer_options(patched)
    options[UNIFIED_ATTENTION_OWNER_KEY] = mode
    if mode == "ComfyKitchen":
        attention_function = comfy.ldm.modules.attention.get_attention_function("comfy_kitchen_int8", None)
        if attention_function is None:
            logging.warning("Attention backend 'comfy_kitchen_int8' is unavailable; using PyTorch attention.")
            attention_function = comfy.ldm.modules.attention.get_attention_function("pytorch")
        if hasattr(patched, "set_model_optimized_attention"):
            patched.set_model_optimized_attention(attention_function)
        else:
            override = _call_attention_function(attention_function)
            container_fn = getattr(attention_function, "container_function", None)
            if container_fn is not None:
                override.container_function = container_fn
            options["optimized_attention_override"] = override
    elif mode == "FlashAttention":
        options["optimized_attention_override"] = _call_attention_function(_make_flash_backend(bool(attention_mode.get("allow_compile", False)), _model_compute_dtype(patched)))
    elif mode == "SageAttention":
        h3_memory_optimizations = bool(attention_mode.get("h3_memory_optimizations", False))
        options["optimized_attention_override"] = _call_attention_function(_make_sage_backend(attention_mode.get("sage_mode", "auto"), bool(attention_mode.get("allow_compile", False))))
        if h3_memory_optimizations:
            diffusion_model = patched.get_model_object("diffusion_model")
            if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
                raise ValueError("MiniMax H3 memory optimizations require a MiniMax H3 diffusion model.")
            for index, block in enumerate(diffusion_model.blocks):
                patched_forward = types.MethodType(_h3_sage_forward, block.attn)
                patched.add_object_patch(f"diffusion_model.blocks.{index}.attn.forward", patched_forward)
    return patched


def load_ideogram4_debanner_directions() -> dict[int, torch.Tensor]:
    if not IDEOGRAM4_DEBANNER_BUNDLE.is_file():
        raise FileNotFoundError(f"Ideogram 4 debanner bundle is missing: {IDEOGRAM4_DEBANNER_BUNDLE}")
    target_keys = [f"direction.block_{index:02d}" for index in range(25, 29)]
    tensors, _ = read_uel_safetensors_dict(IDEOGRAM4_DEBANNER_BUNDLE, target_keys)
    return {index: tensors[f"direction.block_{index:02d}"] for index in range(25, 29)}


def _validate_ideogram4_debanner_directions(directions: dict[int, torch.Tensor]) -> None:
    for index in range(25, 29):
        direction = directions.get(index)
        if not torch.is_tensor(direction) or tuple(direction.shape) != (1, 8, 8, 4608):
            raise ValueError(f"Ideogram 4 debanner direction for block {index} must have shape [1, 8, 8, 4608].")


def _make_ideogram4_debanner_wrapper(strength: float):

    def wrapper(executor, x, timesteps, context=None, attention_mask=None, transformer_options=None, **kwargs):
        _, _, grid_height, grid_width = x.shape
        options = {} if transformer_options is None else dict(transformer_options)
        options[IDEOGRAM4_DEBANNER_STATE_KEY] = {"grid_height": grid_height, "grid_width": grid_width, "image_token_count": grid_height * grid_width, "strength": strength, "is_conditional": context is not None}
        return executor(x, timesteps, context, attention_mask, options, **kwargs)

    return wrapper


def _make_ideogram4_debanner_forward(original: Callable[..., torch.Tensor], direction: torch.Tensor):

    def forward(self, x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
        output = original(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
        state = transformer_options.get(IDEOGRAM4_DEBANNER_STATE_KEY)
        if state is None or not state["is_conditional"]:
            return output

        grid_height = state["grid_height"]
        grid_width = state["grid_width"]
        image_token_count = state["image_token_count"]
        image_offset = output.shape[1] - image_token_count
        spatial_direction = torch.nn.functional.interpolate(direction.permute(0, 3, 1, 2), size=(grid_height, grid_width), mode="nearest").permute(0, 2, 3, 1).reshape(1, image_token_count, -1).to(device=output.device, dtype=output.dtype)
        image_tokens = output[:, image_offset:]
        original_norm = torch.linalg.vector_norm(image_tokens, dim=-1, keepdim=True)
        corrected = torch.nn.functional.normalize(image_tokens - state["strength"] * spatial_direction, p=2, dim=-1) * original_norm
        return torch.cat((output[:, :image_offset], corrected), dim=1)

    return forward


def patch_ideogram4_debanner_model(model: Any, directions: dict[int, torch.Tensor], strength: float) -> Any:
    strength = float(strength)
    if strength < 0.0:
        raise ValueError("Ideogram 4 debanner strength must be nonnegative.")
    _validate_ideogram4_debanner_directions(directions)

    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, ideogram4_model.Ideogram4Transformer2DModel):
        raise ValueError("Ideogram 4 Debanner requires an Ideogram4Transformer2DModel diffusion model.")

    patched = model.clone()
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, IDEOGRAM4_DEBANNER_WRAPPER_KEY, _make_ideogram4_debanner_wrapper(strength))
    for index in range(25, 29):
        block = diffusion_model.layers[index]
        patched_forward = types.MethodType(_make_ideogram4_debanner_forward(block.forward, directions[index]), block)
        patched.add_object_patch(f"diffusion_model.layers.{index}.forward", patched_forward)
    return patched


def patch_ideogram4_debanner(model: Any, strength: float) -> Any:
    return patch_ideogram4_debanner_model(model, load_ideogram4_debanner_directions(), strength)


def apply_nag_guidance(z_pos: torch.Tensor, z_neg: torch.Tensor, nag_scale: float, nag_tau: float, nag_alpha: float, eps: float = 1e-6, heads: int | None = None) -> torch.Tensor:
    orig_shape = z_pos.shape
    z_pos_f = z_pos.float()
    z_neg_f = z_neg.float()
    if heads is not None and heads > 1 and orig_shape[-1] % heads == 0:
        head_shape = (*orig_shape[:-1], heads, orig_shape[-1] // heads)
        z_pos_f = z_pos_f.reshape(head_shape)
        z_neg_f = z_neg_f.reshape(head_shape)
    guided = z_pos_f * nag_scale - z_neg_f * (nag_scale - 1.0)
    norm_pos = torch.linalg.vector_norm(z_pos_f, ord=1, dim=-1, keepdim=True).clamp_min(eps)
    norm_guided = torch.linalg.vector_norm(guided, ord=1, dim=-1, keepdim=True).clamp_min(eps)
    ratio = norm_guided / norm_pos
    scale_factor = torch.clamp(ratio, max=nag_tau) / ratio
    guided_normalized = guided * scale_factor
    z_final = guided_normalized * nag_alpha + z_pos_f * (1.0 - nag_alpha)
    return z_final.reshape(orig_shape).to(dtype=z_pos.dtype)


def _extract_krea2_cross_attn(cond_source: Any) -> torch.Tensor | None:
    if torch.is_tensor(cond_source):
        return cond_source
    if isinstance(cond_source, Sequence) and len(cond_source) > 0:
        first = cond_source[0]
        if isinstance(first, (list, tuple)) and len(first) > 0 and torch.is_tensor(first[0]):
            return first[0]
        if isinstance(first, dict):
            model_conds = first.get("model_conds")
            if isinstance(model_conds, dict) and "c_crossattn" in model_conds:
                c_ca = model_conds["c_crossattn"]
                tensor = getattr(c_ca, "cond", c_ca)
                if torch.is_tensor(tensor):
                    return tensor
            if torch.is_tensor(first.get("cross_attn")):
                return first["cross_attn"]
            if torch.is_tensor(first.get("c_crossattn")):
                return first["c_crossattn"]
    return None


def _is_krea2_nag_sigma_active(sigma_source: Any, sigma_window: tuple[float, float] | None) -> bool:
    if sigma_window is None or sigma_source is None:
        return True
    sigma_start, sigma_end = sigma_window
    if torch.is_tensor(sigma_source):
        if sigma_source.numel() == 0:
            return True
        sigma_val = float(sigma_source.reshape(-1)[0].detach().cpu().item())
    elif isinstance(sigma_source, Sequence) and len(sigma_source) > 0:
        first = sigma_source[0]
        sigma_val = float(first.detach().cpu().item()) if torch.is_tensor(first) else float(first)
    else:
        sigma_val = float(sigma_source)
    return (sigma_end - 1e-5) <= sigma_val <= (sigma_start + 1e-5)


def _krea2_nag_post_input_patch(args: dict[str, Any]) -> dict[str, Any]:
    transformer_options = args["transformer_options"]
    state = transformer_options.get(KREA2_NAG_STATE_KEY)
    if state is None:
        return args

    dit = state["dit"]
    img = args["img"]
    context = args["txt"]
    imgpos = args["img_ids"]
    txtpos = args["txt_ids"]
    bs = context.shape[0]

    neg_context = state["neg_context"]
    neg_context = comfy.model_management.cast_to_device(neg_context, context.device, context.dtype)
    neg_context = comfy.utils.repeat_to_batch_size(neg_context, bs)
    neg_unpacked = dit._unpack_context(neg_context)
    txt_neg = dit.txtfusion(neg_unpacked, mask=None, transformer_options=transformer_options)
    txt_neg = dit.txtmlp(txt_neg)

    l_pos = context.shape[1]
    l_neg = txt_neg.shape[1]
    neg_key_log_scale = 0.0
    if 0 < l_neg < l_pos:
        idx = torch.arange(l_pos, device=txt_neg.device) % l_neg
        txt_neg = txt_neg[:, idx, :]
        l_neg = l_pos
    elif l_neg > l_pos > 0:
        neg_key_log_scale = math.log(l_pos / l_neg)

    ref_num_tokens = transformer_options.get("reference_image_num_tokens")
    ref_total = sum(ref_num_tokens) if ref_num_tokens else 0
    img_tokens = img.shape[1] - ref_total

    txtpos_neg = torch.zeros(bs, l_neg, 3, device=imgpos.device, dtype=imgpos.dtype)
    if ref_total > 0:
        img = torch.cat((img[:, :img_tokens], txt_neg, img[:, img_tokens:]), dim=1)
        imgpos = torch.cat((imgpos[:, :img_tokens], txtpos_neg, imgpos[:, img_tokens:]), dim=1)
    else:
        img = torch.cat((img, txt_neg), dim=1)
        imgpos = torch.cat((imgpos, txtpos_neg), dim=1)

    state["l_pos"] = l_pos
    state["img_tokens"] = img_tokens
    state["l_neg"] = l_neg
    state["ref_total"] = ref_total
    state["neg_key_log_scale"] = neg_key_log_scale
    return {"img": img, "txt": context, "img_ids": imgpos, "txt_ids": txtpos, "transformer_options": transformer_options}


def _krea2_nag_attn1_patch(q, k, v, pe=None, attn_mask=None, extra_options=None):
    if extra_options is None:
        return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": attn_mask}
    state = extra_options.get(KREA2_NAG_STATE_KEY)
    if state is None or "l_neg" not in state:
        return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": attn_mask}

    if pe is not None:
        q, k = apply_rope(q, k, pe)

    l_pos = state["l_pos"]
    img_tokens = state["img_tokens"]
    l_neg = state["l_neg"]
    ref_total = state["ref_total"]
    neg_start = l_pos + img_tokens
    neg_end = neg_start + l_neg

    if ref_total > 0:
        q_pos = torch.cat((q[:, :, :neg_start, :], q[:, :, neg_end:, :]), dim=2)
        k_pos = torch.cat((k[:, :, :neg_start, :], k[:, :, neg_end:, :]), dim=2)
        v_pos = torch.cat((v[:, :, :neg_start, :], v[:, :, neg_end:, :]), dim=2)
        q_neg = torch.cat((q[:, :, neg_start:neg_end, :], q[:, :, l_pos:neg_start, :], q[:, :, neg_end:, :]), dim=2)
        k_neg = torch.cat((k[:, :, neg_start:neg_end, :], k[:, :, l_pos:neg_start, :], k[:, :, neg_end:, :]), dim=2)
        v_neg = torch.cat((v[:, :, neg_start:neg_end, :], v[:, :, l_pos:neg_start, :], v[:, :, neg_end:, :]), dim=2)
    else:
        q_pos = q[:, :, :neg_start, :]
        k_pos = k[:, :, :neg_start, :]
        v_pos = v[:, :, :neg_start, :]
        q_neg = torch.cat((q[:, :, neg_start:, :], q[:, :, l_pos:neg_start, :]), dim=2)
        k_neg = torch.cat((k[:, :, neg_start:, :], k[:, :, l_pos:neg_start, :]), dim=2)
        v_neg = torch.cat((v[:, :, neg_start:, :], v[:, :, l_pos:neg_start, :]), dim=2)

    extra_options[KREA2_NAG_ATTN_STEP_KEY] = (q_neg, k_neg, v_neg, attn_mask)
    return {"q": q_pos, "k": k_pos, "v": v_pos, "pe": None, "attn_mask": attn_mask}


def _krea2_nag_attn1_output_patch(out_pos, extra_options):
    if extra_options is None:
        return out_pos
    step_tensors = extra_options.pop(KREA2_NAG_ATTN_STEP_KEY, None)
    state = extra_options.get(KREA2_NAG_STATE_KEY)
    if step_tensors is None or state is None:
        return out_pos

    q_neg, k_neg, v_neg, attn_mask = step_tensors
    heads = q_neg.shape[1]
    if k_neg.shape[1] != heads:
        rep = heads // k_neg.shape[1]
        k_neg = k_neg.repeat_interleave(rep, dim=1)
        v_neg = v_neg.repeat_interleave(rep, dim=1)

    dit = state["dit"]
    block_index = extra_options.get("block_index", 0)
    preferred_attention = None
    if hasattr(dit, "blocks") and block_index < len(dit.blocks):
        preferred_attention = getattr(dit.blocks[block_index].attn, "comfy_attention", None)

    l_pos = state["l_pos"]
    img_tokens = state["img_tokens"]
    l_neg = state["l_neg"]
    ref_total = state["ref_total"]
    neg_key_log_scale = state.get("neg_key_log_scale", 0.0)
    neg_mask = attn_mask
    if neg_key_log_scale != 0.0:
        bias = q_neg.new_zeros(1, 1, 1, k_neg.shape[2])
        bias[..., :l_neg] = neg_key_log_scale
        if neg_mask is None:
            neg_mask = bias
        elif neg_mask.dtype == torch.bool:
            additive = torch.zeros(neg_mask.shape, device=neg_mask.device, dtype=q_neg.dtype)
            additive.masked_fill_(~neg_mask, -torch.finfo(q_neg.dtype).max)
            neg_mask = additive + bias
        else:
            neg_mask = neg_mask.to(dtype=q_neg.dtype) + bias

    q_neg_c = comfy.ldm.modules.attention.AttentionTensorContainer(q_neg)
    k_neg_c = comfy.ldm.modules.attention.AttentionTensorContainer(k_neg)
    v_neg_c = comfy.ldm.modules.attention.AttentionTensorContainer(v_neg)
    out_neg = comfy.ldm.modules.attention.optimized_attention_masked(q_neg_c, k_neg_c, v_neg_c, heads, mask=neg_mask, skip_reshape=True, preferred_attention=preferred_attention, transformer_options=extra_options)

    z_img_pos = out_pos[:, l_pos:l_pos + img_tokens, :]
    z_img_neg = out_neg[:, l_neg:l_neg + img_tokens, :]
    z_img_nag = apply_nag_guidance(z_img_pos, z_img_neg, nag_scale=state["nag_scale"], nag_tau=state["nag_tau"], nag_alpha=state["nag_alpha"], heads=heads)

    if ref_total > 0:
        return torch.cat((out_pos[:, :l_pos, :], z_img_nag, out_neg[:, :l_neg, :], out_pos[:, l_pos + img_tokens:, :]), dim=1)
    return torch.cat((out_pos[:, :l_pos, :], z_img_nag, out_neg[:, :l_neg, :]), dim=1)


_krea2_nag_post_input_patch._uc_krea2_nag_patch = True
_krea2_nag_attn1_patch._uc_krea2_nag_patch = True
_krea2_nag_attn1_output_patch._uc_krea2_nag_patch = True


def _make_krea2_nag_block_forward(original: Callable[..., torch.Tensor]):

    def forward(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}):
        if timestep_zero_index is not None:
            state = transformer_options.get(KREA2_NAG_STATE_KEY)
            if state is not None and "l_neg" in state:
                timestep_zero_index = timestep_zero_index + state["l_neg"]
        return original(x, vec, freqs, mask=mask, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)

    return forward


def _make_krea2_nag_diffusion_wrapper(nag_scale: float, nag_tau: float, nag_alpha: float, sigma_window: tuple[float, float] | None, explicit_neg_context: torch.Tensor | None):

    def wrapper(executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        options = {} if transformer_options is None else dict(transformer_options)
        options.pop(KREA2_NAG_STATE_KEY, None)

        cond_or_uncond = options.get("cond_or_uncond")
        if cond_or_uncond is not None and 0 not in cond_or_uncond:
            return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)

        neg_context = options.get(KREA2_NAG_NEG_CONTEXT_KEY, explicit_neg_context)
        sigma_source = options.get("sigmas", timesteps)
        if neg_context is not None and context is not None and _is_krea2_nag_sigma_active(sigma_source, sigma_window):
            options[KREA2_NAG_STATE_KEY] = {"dit": executor.class_obj, "neg_context": neg_context, "nag_scale": nag_scale, "nag_tau": nag_tau, "nag_alpha": nag_alpha}
        return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)

    return wrapper


def _make_krea2_nag_predict_noise_wrapper():

    def wrapper(executor, x, timestep, model_options={}, seed=None):
        guider = executor.class_obj
        cfg = getattr(guider, "cfg", None)
        options = comfy.model_patcher.create_model_options_clone(model_options)
        options.setdefault("transformer_options", {})[KREA2_NAG_CFG_SCALE_KEY] = cfg
        return executor(x, timestep, options, seed)

    return wrapper


def _make_krea2_nag_calc_cond_batch_wrapper(sigma_window: tuple[float, float] | None, explicit_neg_context: torch.Tensor | None):

    def wrapper(executor, model, conds, x_in, timestep, model_options):
        if not conds or conds[0] is None:
            return executor(model, conds, x_in, timestep, model_options)

        uncond = conds[1] if len(conds) > 1 else None
        neg_context = explicit_neg_context if explicit_neg_context is not None else _extract_krea2_cross_attn(uncond)
        active = neg_context is not None and _is_krea2_nag_sigma_active(timestep, sigma_window)

        transformer_options = model_options.get("transformer_options", {})
        cfg = transformer_options.get(KREA2_NAG_CFG_SCALE_KEY)
        has_custom_cfg = "sampler_cfg_function" in model_options or bool(model_options.get("sampler_pre_cfg_function")) or bool(model_options.get("sampler_post_cfg_function"))
        skip_uncond = cfg is not None and math.isclose(float(cfg), 1.0) and not has_custom_cfg

        if not active:
            if skip_uncond and uncond is not None:
                return executor(model, [conds[0], None], x_in, timestep, model_options)
            return executor(model, conds, x_in, timestep, model_options)

        pos_options = comfy.model_patcher.create_model_options_clone(model_options)
        pos_options.setdefault("transformer_options", {})[KREA2_NAG_NEG_CONTEXT_KEY] = neg_context

        if uncond is None or skip_uncond:
            conds_to_run = [conds[0], None] if len(conds) > 1 else [conds[0]]
            return executor(model, conds_to_run, x_in, timestep, pos_options)

        out_pos = executor(model, [conds[0], None], x_in, timestep, pos_options)[0]
        out_neg = executor(model, [None, uncond], x_in, timestep, model_options)[1]
        return [out_pos, out_neg]

    return wrapper


def patch_krea2_nag_model(model: Any, nag_scale: float = 5.0, nag_tau: float = 2.5, nag_alpha: float = 0.25, start_percent: float = 0.0, end_percent: float = 1.0, nag_negative: Any = None) -> Any:
    nag_scale = float(nag_scale)
    nag_tau = float(nag_tau)
    nag_alpha = float(nag_alpha)
    start_percent = float(start_percent)
    end_percent = float(end_percent)

    if nag_scale < 0.0:
        raise ValueError("Krea2 NAG scale must be nonnegative.")
    if nag_tau <= 0.0:
        raise ValueError("Krea2 NAG tau must be positive.")
    if not 0.0 <= nag_alpha <= 1.0:
        raise ValueError("Krea2 NAG alpha must be between 0.0 and 1.0.")
    if not 0.0 <= start_percent <= 1.0 or not 0.0 <= end_percent <= 1.0:
        raise ValueError("Krea2 NAG start_percent and end_percent must be between 0.0 and 1.0.")

    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, krea2_model.SingleStreamDiT):
        raise ValueError("Krea2 NAG requires a Krea2 SingleStreamDiT diffusion model.")

    explicit_neg_context = None
    if nag_negative is not None:
        explicit_neg_context = _extract_krea2_cross_attn(nag_negative)
        if explicit_neg_context is None:
            raise ValueError("Krea2 NAG nag_negative must contain a valid conditioning tensor.")

    patched = model.clone()
    if nag_alpha == 0.0 or nag_scale <= 1.0 or start_percent >= end_percent:
        return patched

    sigma_window: tuple[float, float] | None = None
    if start_percent > 0.0 or end_percent < 1.0:
        model_sampling = patched.get_model_object("model_sampling")
        if model_sampling is not None:
            sigma_window = (float(model_sampling.percent_to_sigma(start_percent)), float(model_sampling.percent_to_sigma(end_percent)))

    patches = patched.model_options.setdefault("transformer_options", {}).setdefault("patches", {})
    for patch_name in ("post_input", "attn1_patch", "attn1_output_patch"):
        if patch_name in patches:
            patches[patch_name] = [fn for fn in patches[patch_name] if not getattr(fn, "_uc_krea2_nag_patch", False)]

    patched.set_model_post_input_patch(_krea2_nag_post_input_patch)
    patched.set_model_attn1_patch(_krea2_nag_attn1_patch)
    patched.set_model_attn1_output_patch(_krea2_nag_attn1_output_patch)

    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KREA2_NAG_DIFFUSION_WRAPPER_KEY, _make_krea2_nag_diffusion_wrapper(nag_scale, nag_tau, nag_alpha, sigma_window, explicit_neg_context))
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREDICT_NOISE, KREA2_NAG_PREDICT_NOISE_WRAPPER_KEY, _make_krea2_nag_predict_noise_wrapper())
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, KREA2_NAG_CALC_COND_WRAPPER_KEY, _make_krea2_nag_calc_cond_batch_wrapper(sigma_window, explicit_neg_context))

    if hasattr(diffusion_model, "blocks"):
        for index, block in enumerate(diffusion_model.blocks):
            patched_forward = types.MethodType(_make_krea2_nag_block_forward(block.forward), block)
            patched.add_object_patch(f"diffusion_model.blocks.{index}.forward", patched_forward)

    if explicit_neg_context is None:
        patched.disable_model_cfg1_optimization()

    return patched


def _is_moss_image_diffusion_model(diffusion_model: Any) -> bool:
    if diffusion_model is None:
        return False
    if moss_image_model is not None and isinstance(diffusion_model, moss_image_model.MOSSImage):
        return True
    return hasattr(diffusion_model, "video_embedder") and hasattr(diffusion_model, "final_linear_video") and hasattr(diffusion_model, "rope")


def unpatchify_flux2_latent(latent: torch.Tensor) -> torch.Tensor:
    """Unpack 2x2-patchified Flux 2 / MOSS-Image latents (B, 128, H, W) to (B, 32, 2H, 2W)."""
    if not torch.is_tensor(latent) or latent.ndim != 4 or latent.shape[1] % 4 != 0:
        return latent
    b, c4, h, w = latent.shape
    c = c4 // 4
    return latent.reshape(b, c, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * 2, w * 2)


def patchify_flux2_latent(unpatched: torch.Tensor) -> torch.Tensor:
    """Pack unpatchified (B, 32, 2H, 2W) latents back into Flux 2 / MOSS-Image (B, 128, H, W)."""
    if not torch.is_tensor(unpatched) or unpatched.ndim != 4 or unpatched.shape[-2] % 2 != 0 or unpatched.shape[-1] % 2 != 0:
        return unpatched
    b, c, h2, w2 = unpatched.shape
    h, w = h2 // 2, w2 // 2
    return unpatched.reshape(b, c, h, 2, w, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h, w)


def resize_moss_reference_latent(ref: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Resize a 128-channel Flux 2 / MOSS-Image latent on its true unpatchified 2x2 sub-grid."""
    if ref.shape[-2] == int(target_h) and ref.shape[-1] == int(target_w):
        return ref
    if ref.ndim == 4 and ref.shape[1] % 4 == 0:
        unpatched = unpatchify_flux2_latent(ref)
        resized = F.interpolate(unpatched.to(torch.float32), size=(int(target_h) * 2, int(target_w) * 2), mode="bilinear", align_corners=False)
        return patchify_flux2_latent(resized).to(dtype=ref.dtype)
    return F.interpolate(ref.to(torch.float32), size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False).to(dtype=ref.dtype)


def lowpass_moss_latent(latent: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """Extract the low-frequency spatial structure on the unpatchified 32-channel Flux 2 grid."""
    k = max(1, int(kernel_size))
    if k <= 1:
        return latent
    if k % 2 == 0:
        k += 1
    unpatched = unpatchify_flux2_latent(latent.to(torch.float32))
    pad = k // 2
    h_ext, w_ext = unpatched.shape[-2], unpatched.shape[-1]
    pad_mode = "reflect" if (h_ext > pad and w_ext > pad) else "replicate"
    filtered = F.avg_pool2d(F.pad(unpatched, (pad, pad, pad, pad), mode=pad_mode), kernel_size=k, stride=1)
    filtered = F.avg_pool2d(F.pad(filtered, (pad, pad, pad, pad), mode=pad_mode), kernel_size=k, stride=1)
    return patchify_flux2_latent(filtered).to(dtype=latent.dtype)


def build_moss_reference_rope_ids(target_h: int, target_w: int, ref_h: int, ref_w: int, text_len: int, ref_index: int = 1, rope_mode: str = "spatial_aligned", for_self_attn: bool = False, device: torch.device | str = "cpu") -> torch.Tensor:
    """Build 4D RoPE (r, t, h, w) coordinates for a MOSS-Image reference latent."""
    target_h = max(1, int(target_h))
    target_w = max(1, int(target_w))
    ref_h = max(1, int(ref_h))
    ref_w = max(1, int(ref_w))
    text_len = max(0, int(text_len))
    num_tokens = ref_h * ref_w

    ids = torch.zeros(num_tokens, 4, device=device, dtype=torch.float32)
    if for_self_attn:
        ids[:, 0] = 0.0
        ids[:, 1] = float(text_len)
        row_coords = torch.arange(ref_h, device=device, dtype=torch.float32) - (ref_h - 1) / 2.0
        col_coords = torch.arange(ref_w, device=device, dtype=torch.float32) - (ref_w - 1) / 2.0
    elif str(rope_mode) == "reference_axis":
        ids[:, 0] = float(max(1, int(ref_index)))
        ids[:, 1] = float(text_len + max(1, int(ref_index)))
        row_coords = torch.arange(ref_h, device=device, dtype=torch.float32) - (ref_h - 1) / 2.0
        col_coords = torch.arange(ref_w, device=device, dtype=torch.float32) - (ref_w - 1) / 2.0
    else:
        ids[:, 0] = 0.0 if int(ref_index) <= 1 else 0.25 * float(int(ref_index) - 1)
        ids[:, 1] = float(text_len)
        if ref_h == 1:
            row_coords = torch.zeros(1, device=device, dtype=torch.float32)
        else:
            row_coords = torch.linspace(-(target_h - 1) / 2.0, (target_h - 1) / 2.0, steps=ref_h, device=device, dtype=torch.float32)
        if ref_w == 1:
            col_coords = torch.zeros(1, device=device, dtype=torch.float32)
        else:
            col_coords = torch.linspace(-(target_w - 1) / 2.0, (target_w - 1) / 2.0, steps=ref_w, device=device, dtype=torch.float32)

    ids[:, 2] = row_coords.repeat_interleave(ref_w)
    ids[:, 3] = col_coords.repeat(ref_h)
    return ids


def _embed_moss_rope_ids(diffusion_model: Any, ids: torch.Tensor) -> torch.Tensor:
    if hasattr(diffusion_model, "pe_embedder"):
        return diffusion_model.pe_embedder(ids.unsqueeze(0)).transpose(1, 2).contiguous()
    rope_mod = getattr(diffusion_model, "rope", None)
    if rope_mod is not None and hasattr(rope_mod, "_default_bands"):
        bands = rope_mod._default_bands(ids.device)
        phase = ids.unsqueeze(-1) * bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)
    if rope_mod is not None and hasattr(rope_mod, "bands"):
        bands = rope_mod.bands.to(device=ids.device, dtype=torch.float32)
        phase = ids.unsqueeze(-1) * bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)
    if hasattr(diffusion_model, "rope_axes_dim"):
        import comfy.ldm.flux.math

        ids_3d = ids.unsqueeze(0) if ids.ndim == 2 else ids
        pe = torch.cat([comfy.ldm.flux.math.rope(ids_3d[..., i], d, 10000) for i, d in enumerate(diffusion_model.rope_axes_dim)], dim=-3)
        return pe.unsqueeze(1).transpose(1, 2).contiguous()
    raise RuntimeError("MOSS-Image diffusion model does not expose a compatible RoPE embedder.")


def _prepare_moss_mask(mask: torch.Tensor | None, batch_size: int, target_h: int, target_w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    if not torch.is_tensor(mask):
        return None
    m = mask.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim > 4:
        m = m.reshape(-1, 1, m.shape[-2], m.shape[-1])
    if m.shape[-2] != int(target_h) or m.shape[-1] != int(target_w):
        m = F.interpolate(m, size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False)
    if m.shape[0] == 1 and int(batch_size) > 1:
        m = m.expand(int(batch_size), -1, -1, -1)
    elif m.shape[0] != int(batch_size):
        repeats = (int(batch_size) + m.shape[0] - 1) // m.shape[0]
        m = m.repeat(repeats, 1, 1, 1)[:int(batch_size)]
    return m.clamp(0.0, 1.0).to(dtype=dtype)


def _unpack_reference_latents_list(raw_refs: Sequence[torch.Tensor], target_batch: int, device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
    """Normalize reference latent tensors into a list of (target_batch, C, H_r, W_r) tensors."""
    resolved: list[torch.Tensor] = []
    for ref in raw_refs:
        if not torch.is_tensor(ref):
            continue
        t = ref.to(device=device, dtype=dtype)
        if t.ndim == 5:
            b5, c5, f5, h5, w5 = t.shape
            t = t.permute(0, 2, 1, 3, 4).reshape(b5 * f5, c5, h5, w5)
        if t.ndim != 4:
            continue
        if t.shape[0] == 1 and target_batch > 1:
            resolved.append(t.expand(target_batch, -1, -1, -1).contiguous())
        elif t.shape[0] == target_batch:
            resolved.append(t.contiguous())
        elif t.shape[0] > 1:
            for idx in range(t.shape[0]):
                single = t[idx:idx + 1]
                if target_batch > 1:
                    single = single.expand(target_batch, -1, -1, -1).contiguous()
                resolved.append(single)
        else:
            resolved.append(t.contiguous())
    return resolved


def _moss_apply_qk_norm_and_rope(block: Any, q: torch.Tensor, k: torch.Tensor, pe: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = q.shape
    q_v = q.view(bsz, seq_len, heads, -1)
    k_v = k.view(bsz, seq_len, heads, -1)
    use_ck = moss_image_model is not None and not comfy.model_management.in_training and hasattr(comfy, "quant_ops") and hasattr(comfy.quant_ops, "ck") and hasattr(comfy.quant_ops.ck, "rms_rope_split_half") and pe.ndim == 6
    if use_ck:
        q_scale, _, q_stream = comfy.ops.cast_bias_weight(block.q_norm, q_v, offloadable=True)
        k_scale, _, k_stream = comfy.ops.cast_bias_weight(block.k_norm, k_v, offloadable=True)
        q_out, k_out = comfy.quant_ops.ck.rms_rope_split_half(q_v, k_v, pe, q_scale, k_scale, block.q_norm.eps)
        comfy.ops.uncast_bias_weight(block.q_norm, q_scale, None, q_stream)
        comfy.ops.uncast_bias_weight(block.k_norm, k_scale, None, k_stream)
    elif moss_image_model is not None and hasattr(moss_image_model, "rope_split_half"):
        q_out = moss_image_model.rope_split_half(block.q_norm(q_v), pe)
        k_out = moss_image_model.rope_split_half(block.k_norm(k_v), pe)
    else:
        q_out = block.q_norm(q_v)
        k_out = block.k_norm(k_v)
    return q_out.flatten(2), k_out.flatten(2)


def _moss_modulated_rms_norm(block_norm: Any, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    if moss_image_model is not None and hasattr(moss_image_model, "modulated_rms_norm"):
        return moss_image_model.modulated_rms_norm(x, block_norm, scale, shift)
    return block_norm(x) * (1.0 + scale) + shift


def _moss_run_attention(block: Any, q_flat: torch.Tensor, k_flat: torch.Tensor, v_flat: torch.Tensor, heads: int, transformer_options: dict[str, Any]) -> torch.Tensor:
    if moss_image_model is not None and hasattr(moss_image_model, "AttentionTensorContainer"):
        q_c = moss_image_model.AttentionTensorContainer(q_flat)
        k_c = moss_image_model.AttentionTensorContainer(k_flat)
        v_c = moss_image_model.AttentionTensorContainer(v_flat)
        return moss_image_model.optimized_attention(q_c, k_c, v_c, heads, transformer_options=transformer_options, preferred_attention=getattr(block, "comfy_attention", None))
    head_dim = q_flat.shape[-1] // heads
    q_h = q_flat.view(q_flat.shape[0], q_flat.shape[1], heads, head_dim).transpose(1, 2)
    k_h = k_flat.view(k_flat.shape[0], k_flat.shape[1], heads, head_dim).transpose(1, 2)
    v_h = v_flat.view(v_flat.shape[0], v_flat.shape[1], heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q_h, k_h, v_h)
    return out.transpose(1, 2).flatten(2)


def _moss_project_qkv(block: Any, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if getattr(block, "fused_qkv", False):
        return block.proj["qkv"](y).chunk(3, dim=-1)
    return block.proj["q"](y), block.proj["k"](y), block.proj["v"](y)


def _moss_gated_residual(x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if moss_image_model is not None and hasattr(moss_image_model, "gated_residual"):
        return moss_image_model.gated_residual(x, y, gate)
    if getattr(comfy.model_management, "in_training", False):
        return torch.addcmul(x, y, gate)
    return x.addcmul_(y, gate)


def _moss_ffn_residual(block: Any, x: torch.Tensor, scale_f: torch.Tensor, shift_f: torch.Tensor, gate_f: torch.Tensor) -> torch.Tensor:
    y = _moss_modulated_rms_norm(block.norm2, x, scale_f, shift_f)
    if hasattr(comfy, "ops") and hasattr(comfy.ops, "linear_input_act"):
        out = comfy.ops.linear_input_act(block.proj["ffn_down"], block.proj["ffn_up_gate"](y), "situ")
        return _moss_gated_residual(x, out, gate_f)
    hidden, gate = block.proj["ffn_up_gate"](y).chunk(2, dim=-1)
    out = block.proj["ffn_down"](torch.tanh(gate / 4.0) * torch.sigmoid(gate) * torch.tanh(hidden / 25.0))
    return _moss_gated_residual(x, out, gate_f * 100.0)


class MOSSImageEditExecutionState:

    def __init__(self) -> None:
        self.step: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("moss_image_edit_step", default=None)
        self.sampler_latent_image: torch.Tensor | None = None
        self.sampler_denoise_mask: torch.Tensor | None = None


def make_moss_edit_layer_forward(layer_idx: int, block: Any, orig_forward: Any, exec_state: MOSSImageEditExecutionState):

    def _layer_forward(self, x: torch.Tensor, mod: tuple[torch.Tensor, ...], pe: torch.Tensor, transformer_options: dict[str, Any] = {}, *args: Any, **kwargs: Any) -> torch.Tensor:
        step_state = exec_state.step.get()
        if step_state is None or "kv_out" in kwargs:
            return orig_forward(x, mod, pe, transformer_options, *args, **kwargs)

        is_uncond_skip = layer_idx == step_state["uncond_skip_layer"] and step_state["has_uncond"]
        if is_uncond_skip and step_state["all_uncond"]:
            return x

        uncond_skip_buf: torch.Tensor | None = step_state.get("uncond_skip_buf") if is_uncond_skip else None
        uncond_indices: tuple[int, ...] = step_state.get("uncond_indices", ())
        if uncond_skip_buf is not None and uncond_skip_buf.shape == x.shape:
            uncond_skip_buf.copy_(x)
        else:
            uncond_skip_buf = None

        ref_entries: list[dict[str, Any]] = step_state["ref_entries"]
        if not ref_entries or not hasattr(self, "norm1") or not hasattr(self, "proj"):
            out = orig_forward(x, mod, pe, transformer_options, *args, **kwargs)
            if uncond_skip_buf is not None:
                for idx in uncond_indices:
                    out[idx].copy_(uncond_skip_buf[idx])
            return out

        heads = int(getattr(self, "num_heads", 24))
        mod_ref = step_state["mod_ref"]
        ref_shift_a, ref_scale_a, ref_gate_a, ref_shift_f, ref_scale_f, ref_gate_f = mod_ref
        k_ref_cross_list: list[torch.Tensor] = []
        v_ref_list: list[torch.Tensor] = []
        kv_scale = float(step_state["ref_kv_scale"])

        for entry in ref_entries:
            x_ref = entry["x"]
            y_ref = _moss_modulated_rms_norm(self.norm1, x_ref, ref_scale_a, ref_shift_a)
            q_ref, k_ref, v_ref = _moss_project_qkv(self, y_ref)
            q_ref_self, k_ref_self = _moss_apply_qk_norm_and_rope(self, q_ref, k_ref, entry["pe_self"], heads)
            _, k_ref_cross = _moss_apply_qk_norm_and_rope(self, q_ref, k_ref, entry["pe_cross"], heads)
            if kv_scale != 1.0:
                k_ref_cross = k_ref_cross * kv_scale
            k_ref_cross_list.append(k_ref_cross)
            v_ref_list.append(v_ref)

            out_ref = _moss_run_attention(self, q_ref_self, k_ref_self, v_ref, heads, transformer_options)
            x_ref = _moss_gated_residual(x_ref, self.proj["o"](out_ref), ref_gate_a)
            entry["x"] = _moss_ffn_residual(self, x_ref, ref_scale_f, ref_shift_f, ref_gate_f)

        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        y_main = _moss_modulated_rms_norm(self.norm1, x, scale_a, shift_a)
        q_main, k_main, v_main = _moss_project_qkv(self, y_main)
        q_main_r, k_main_r = _moss_apply_qk_norm_and_rope(self, q_main, k_main, pe, heads)
        out_main = _moss_run_attention(self, q_main_r, k_main_r, v_main, heads, transformer_options)

        vis_n = min(int(step_state["visual_tokens"]), int(q_main_r.shape[1]))
        if vis_n > 0 and k_ref_cross_list:
            q_vis = q_main_r[:, :vis_n]
            k_joint = torch.cat([k_main_r, *k_ref_cross_list], dim=1)
            v_joint = torch.cat([v_main, *v_ref_list], dim=1)
            out_vis_ref = _moss_run_attention(self, q_vis, k_joint, v_joint, heads, transformer_options)
            out_vis = torch.lerp(out_main[:, :vis_n], out_vis_ref, step_state["effective_blend"])
            out_main = torch.cat((out_vis, out_main[:, vis_n:]), dim=1)

        x = _moss_gated_residual(x, self.proj["o"](out_main), gate_a)
        x = _moss_ffn_residual(self, x, scale_f, shift_f, gate_f)

        if uncond_skip_buf is not None:
            for idx in uncond_indices:
                x[idx].copy_(uncond_skip_buf[idx])
        return x

    return types.MethodType(_layer_forward, block)


def _extract_sigma_tensor(sigma_source: Any, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(sigma_source):
        s = sigma_source.to(device=device, dtype=torch.float32).reshape(-1)
    elif isinstance(sigma_source, (int, float)):
        s = torch.tensor([float(sigma_source)], device=device, dtype=torch.float32)
    else:
        s = torch.ones((1, ), device=device, dtype=torch.float32)
    if torch.any(s > 1.5):
        s = s / 1000.0
    if s.shape[0] == 1 and batch_size > 1:
        s = s.expand(batch_size)
    elif s.shape[0] != batch_size:
        s = s[:1].expand(batch_size)
    return s.clamp(0.0, 1.0).to(dtype=dtype)


def _make_moss_edit_outer_sample_wrapper(exec_state: MOSSImageEditExecutionState, node_ref_latents: list[torch.Tensor], node_mask: torch.Tensor | None, noise_anchor: float, structure_retention: float, lowpass_kernel: int, process_in: Any = None):

    def outer_sample_wrapper(executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None, **kwargs):
        exec_state.sampler_latent_image = None
        exec_state.sampler_denoise_mask = None
        if torch.is_tensor(latent_image) and latent_image.ndim == 4:
            if float(latent_image.detach().abs().max().item()) > 1e-5:
                lat_processed = process_in(latent_image) if callable(process_in) else latent_image
                exec_state.sampler_latent_image = lat_processed.detach().clone()
        if torch.is_tensor(denoise_mask):
            exec_state.sampler_denoise_mask = denoise_mask.detach().clone()

        primary_ref = None
        if node_ref_latents:
            primary_ref = node_ref_latents[0]
        elif exec_state.sampler_latent_image is not None:
            primary_ref = exec_state.sampler_latent_image

        anchor_weight = float(noise_anchor) * float(structure_retention)
        if torch.is_tensor(noise) and noise.ndim == 4 and primary_ref is not None and anchor_weight > 0.0:
            ref_t = primary_ref.to(device=noise.device, dtype=torch.float32)
            if ref_t.shape[-2:] != noise.shape[-2:]:
                ref_t = resize_moss_reference_latent(ref_t, noise.shape[-2], noise.shape[-1])
            if ref_t.shape[0] != noise.shape[0]:
                ref_t = ref_t[:1].expand(noise.shape[0], -1, -1, -1)
            ref_lp = lowpass_moss_latent(ref_t, kernel_size=max(3, int(lowpass_kernel)))
            ref_std = ref_lp.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-5)
            ref_norm = (ref_lp - ref_lp.mean(dim=(-3, -2, -1), keepdim=True)) / ref_std
            rho = min(0.65, max(0.0, anchor_weight))
            noise_f32 = noise.to(torch.float32)
            anchored = math.sqrt(max(0.0, 1.0 - rho * rho)) * noise_f32 + rho * ref_norm
            active_mask = node_mask if node_mask is not None else exec_state.sampler_denoise_mask
            if active_mask is not None:
                m = _prepare_moss_mask(active_mask, noise.shape[0], noise.shape[-2], noise.shape[-1], noise.device, torch.float32)
                if m is not None:
                    anchored = m * noise_f32 + (1.0 - m) * anchored
            noise = anchored.to(dtype=noise.dtype)

        try:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, **kwargs)
        finally:
            exec_state.sampler_latent_image = None
            exec_state.sampler_denoise_mask = None

    return outer_sample_wrapper


def _make_moss_edit_diffusion_wrapper(
    diffusion_model: Any,
    exec_state: MOSSImageEditExecutionState,
    node_ref_latents: list[torch.Tensor],
    node_mask: torch.Tensor | None,
    rope_mode: str,
    strength: float,
    structure_retention: float,
    ref_kv_scale: float,
    structure_scale: float,
    structure_end_sigma: float,
    lowpass_kernel: int,
    uncond_ref_anchor: float,
    uncond_skip_layer: int,
    sigma_window: tuple[float, float] | None,
):

    def diffusion_wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        if transformer_options is None:
            transformer_options = {}

        sigma_source = transformer_options.get("sigmas", timestep)
        if not _is_krea2_nag_sigma_active(sigma_source, sigma_window):
            return executor(x, timestep, context, transformer_options, **kwargs)

        if not torch.is_tensor(x) or x.ndim != 4:
            return executor(x, timestep, context, transformer_options, **kwargs)

        local_options = transformer_options.copy() if isinstance(transformer_options, dict) else {}
        cond_flags = tuple(int(flag) for flag in local_options.get("cond_or_uncond", ()))
        has_uncond = 1 in cond_flags
        all_uncond = bool(cond_flags) and all(flag == 1 for flag in cond_flags)
        bsz, _, frame_h, frame_w = x.shape
        device, dtype = x.device, x.dtype
        text_len = int(context.shape[1]) if torch.is_tensor(context) and context.ndim >= 2 else 0
        visual_tokens = frame_h * frame_w

        uncond_indices: list[int] = []
        if has_uncond and not all_uncond and len(cond_flags) > 0 and bsz % len(cond_flags) == 0:
            per_flag = bsz // len(cond_flags)
            for flag_idx, flag in enumerate(cond_flags):
                if flag == 1:
                    uncond_indices.extend(range(flag_idx * per_flag, (flag_idx + 1) * per_flag))

        model_dim = int(getattr(diffusion_model, "dim", 3072))
        uncond_skip_buf: torch.Tensor | None = None
        if int(uncond_skip_layer) >= 0 and uncond_indices:
            uncond_skip_buf = torch.empty((bsz, visual_tokens + text_len, model_dim), device=device, dtype=dtype)

        raw_refs: list[torch.Tensor] = []
        if node_ref_latents:
            raw_refs.extend(node_ref_latents)
        cond_refs = kwargs.get("ref_latents")
        if isinstance(cond_refs, (list, tuple)):
            for r in cond_refs:
                if torch.is_tensor(r):
                    raw_refs.append(r)
        elif torch.is_tensor(cond_refs):
            raw_refs.append(cond_refs)
        if not raw_refs and torch.is_tensor(exec_state.sampler_latent_image):
            raw_refs.append(exec_state.sampler_latent_image)

        resolved_refs = _unpack_reference_latents_list(raw_refs, bsz, device, dtype)

        if not resolved_refs or (float(strength) <= 0.0 and float(structure_retention) <= 0.0 and node_mask is None):
            if int(uncond_skip_layer) >= 0 and has_uncond:
                skip_state = {
                    "ref_entries": [],
                    "mod_ref": (),
                    "visual_tokens": visual_tokens,
                    "effective_blend": None,
                    "ref_kv_scale": float(ref_kv_scale),
                    "uncond_skip_layer": int(uncond_skip_layer),
                    "has_uncond": has_uncond,
                    "all_uncond": all_uncond,
                    "uncond_indices": tuple(uncond_indices),
                    "uncond_skip_buf": uncond_skip_buf,
                }
                token = exec_state.step.set(skip_state)
                try:
                    return executor(x, timestep, context, local_options, **kwargs)
                finally:
                    exec_state.step.reset(token)
            return executor(x, timestep, context, local_options, **kwargs)

        raw_mask = node_mask if node_mask is not None else exec_state.sampler_denoise_mask
        spatial_mask = _prepare_moss_mask(raw_mask, bsz, frame_h, frame_w, device, torch.float32)
        attn_spatial_mask: torch.Tensor | None = None
        if spatial_mask is not None:
            flat_m = spatial_mask.reshape(bsz, visual_tokens, 1)
            attn_spatial_mask = (1.0 - 0.35 * flat_m).clamp(0.25, 1.0)

        can_run_ref_kv = float(strength) > 0.0 and hasattr(diffusion_model, "layers") and hasattr(diffusion_model, "video_embedder") and hasattr(diffusion_model, "time_embedding") and hasattr(diffusion_model, "shared_block_modulation")
        step_state: dict[str, Any] | None = None
        if can_run_ref_kv:
            t_zero = torch.zeros((bsz, ), device=device, dtype=torch.float32)
            if moss_image_model is not None and hasattr(moss_image_model, "timestep_embedding"):
                t_emb = moss_image_model.timestep_embedding(t_zero, 256).to(dtype)
            else:
                half = 128
                freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=device, dtype=torch.float32) / float(half))
                args_t = t_zero[:, None] * freqs[None, :]
                t_emb = torch.cat([torch.cos(args_t), torch.sin(args_t)], dim=-1).to(dtype)
            vec_ref = diffusion_model.time_embedding(t_emb)
            mod_ref = diffusion_model.shared_block_modulation(vec_ref).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)

            ref_entries: list[dict[str, Any]] = []
            for idx, ref_lat in enumerate(resolved_refs):
                ref_h, ref_w = int(ref_lat.shape[-2]), int(ref_lat.shape[-1])
                x_ref_tokens = diffusion_model.video_embedder(ref_lat.flatten(2).transpose(1, 2)).contiguous()
                ids_self = build_moss_reference_rope_ids(target_h=frame_h, target_w=frame_w, ref_h=ref_h, ref_w=ref_w, text_len=text_len, ref_index=idx + 1, rope_mode=rope_mode, for_self_attn=True, device=device)
                ids_cross = build_moss_reference_rope_ids(target_h=frame_h, target_w=frame_w, ref_h=ref_h, ref_w=ref_w, text_len=text_len, ref_index=idx + 1, rope_mode=rope_mode, for_self_attn=False, device=device)
                ref_entries.append({"x": x_ref_tokens, "pe_self": _embed_moss_rope_ids(diffusion_model, ids_self), "pe_cross": _embed_moss_rope_ids(diffusion_model, ids_cross)})

            base_blend = min(1.0, max(0.0, float(strength) * 0.65))
            blend_per_batch = torch.full((bsz, 1, 1), base_blend, device=device, dtype=torch.float32)
            if len(cond_flags) > 0 and bsz % len(cond_flags) == 0:
                per_flag = bsz // len(cond_flags)
                for flag_idx, flag in enumerate(cond_flags):
                    if int(flag) == 1:
                        blend_per_batch[flag_idx * per_flag:(flag_idx + 1) * per_flag] = base_blend * 0.35

            effective_blend = blend_per_batch
            if attn_spatial_mask is not None and attn_spatial_mask.shape[1] == visual_tokens:
                effective_blend = effective_blend * attn_spatial_mask
            effective_blend = effective_blend.to(device=device, dtype=dtype).contiguous()

            step_state = {
                "ref_entries": ref_entries,
                "mod_ref": mod_ref,
                "visual_tokens": visual_tokens,
                "effective_blend": effective_blend,
                "ref_kv_scale": float(ref_kv_scale),
                "uncond_skip_layer": int(uncond_skip_layer),
                "has_uncond": has_uncond,
                "all_uncond": all_uncond,
                "uncond_indices": tuple(uncond_indices),
                "uncond_skip_buf": uncond_skip_buf,
            }
        elif int(uncond_skip_layer) >= 0 and has_uncond:
            step_state = {
                "ref_entries": [],
                "mod_ref": (),
                "visual_tokens": visual_tokens,
                "effective_blend": None,
                "ref_kv_scale": float(ref_kv_scale),
                "uncond_skip_layer": int(uncond_skip_layer),
                "has_uncond": has_uncond,
                "all_uncond": all_uncond,
                "uncond_indices": tuple(uncond_indices),
                "uncond_skip_buf": uncond_skip_buf,
            }

        token = exec_state.step.set(step_state) if step_state is not None else None
        try:
            v_pred = executor(x, timestep, context, local_options, **kwargs)
        finally:
            if token is not None:
                exec_state.step.reset(token)

        sigma_vec = _extract_sigma_tensor(sigma_source, bsz, device, torch.float32)
        if torch.all(sigma_vec <= 1e-4):
            return v_pred

        sigma_4d = sigma_vec.view(bsz, 1, 1, 1)
        x_f32 = x.to(torch.float32)
        v_f32 = v_pred.to(torch.float32)
        x0_pred = x_f32 - sigma_4d * v_f32

        primary_ref = resize_moss_reference_latent(resolved_refs[0].to(torch.float32), frame_h, frame_w)
        struct_weight = float(structure_retention) * float(structure_scale) * min(1.25, max(0.25, float(strength)))

        if struct_weight > 0.0:
            s_end = float(structure_end_sigma)
            span = max(1e-4, 1.0 - s_end)
            phase = ((sigma_vec - s_end) / span).clamp(0.0, 1.0)
            sigma_factor = 0.5 * (1.0 - torch.cos(math.pi * phase)).view(bsz, 1, 1, 1)
            w_struct = (struct_weight * 0.55 * sigma_factor).clamp(0.0, 0.85)

            if torch.any(w_struct > 1e-4):
                ref_lp = lowpass_moss_latent(primary_ref, kernel_size=lowpass_kernel)
                pred_lp = lowpass_moss_latent(x0_pred, kernel_size=lowpass_kernel)
                struct_delta = ref_lp - pred_lp
                if spatial_mask is not None:
                    mask_weight = 0.35 * spatial_mask + (1.0 - spatial_mask)
                    struct_delta = struct_delta * mask_weight
                x0_pred = x0_pred + w_struct * struct_delta

            uncond_anchor = float(uncond_ref_anchor) * float(structure_retention)
            if uncond_anchor > 0.0 and len(cond_flags) > 0 and has_uncond and bsz % len(cond_flags) == 0:
                per_flag = bsz // len(cond_flags)
                w_uncond = (uncond_anchor * sigma_factor).clamp(0.0, 0.65)
                ref_lp_u = lowpass_moss_latent(primary_ref, kernel_size=max(3, int(lowpass_kernel) - 2))
                for flag_idx, flag in enumerate(cond_flags):
                    if int(flag) == 1:
                        sl = slice(flag_idx * per_flag, (flag_idx + 1) * per_flag)
                        x0_pred[sl] = torch.lerp(x0_pred[sl], ref_lp_u[sl], w_uncond[sl])

        if spatial_mask is not None:
            preserve = (1.0 - spatial_mask).clamp(0.0, 1.0)
            x0_pred = x0_pred * (1.0 - preserve) + primary_ref * preserve

        v_edited = (x_f32 - x0_pred) / sigma_4d.clamp_min(1e-4)
        return v_edited.to(dtype=v_pred.dtype)

    return diffusion_wrapper


def patch_moss_image_edit_model(
    model: Any,
    preset: str = "balanced_edit",
    strength: float = 0.65,
    structure_retention: float = 0.50,
    uncond_skip_layer_22: bool = True,
    reference_latent: dict[str, Any] | torch.Tensor | list[Any] | tuple[Any, ...] | None = None,
    mask: torch.Tensor | None = None,
    rope_mode: str | None = None,
    ref_kv_scale: float | None = None,
    structure_scale: float | None = None,
    structure_end_sigma: float | None = None,
    lowpass_kernel: int | None = None,
    uncond_ref_anchor: float | None = None,
    noise_anchor: float | None = None,
    uncond_skip_layer: int | None = None,
    start_percent: float = 0.0,
    end_percent: float | None = None,
) -> Any:
    if moss_image_model is None:
        raise RuntimeError("MOSS-Image Edit Patcher requires ComfyUI's comfy.ldm.moss_image.model module.")

    preset_key = str(preset or "balanced_edit")
    if preset_key not in MOSS_IMAGE_EDIT_PRESETS:
        raise ValueError(f"Unsupported MOSS-Image edit preset: {preset_key}")
    defaults = MOSS_IMAGE_EDIT_PRESETS[preset_key]

    strength = float(strength)
    structure_retention = float(structure_retention)
    rope_mode = str(rope_mode if rope_mode is not None else defaults["rope_mode"])
    ref_kv_scale = float(ref_kv_scale if ref_kv_scale is not None else defaults["ref_kv_scale"])
    structure_scale = float(structure_scale if structure_scale is not None else defaults["structure_scale"])
    structure_end_sigma = float(structure_end_sigma if structure_end_sigma is not None else defaults["structure_end_sigma"])
    lowpass_kernel = int(lowpass_kernel if lowpass_kernel is not None else defaults["lowpass_kernel"])
    uncond_ref_anchor = float(uncond_ref_anchor if uncond_ref_anchor is not None else defaults["uncond_ref_anchor"])
    noise_anchor = float(noise_anchor if noise_anchor is not None else defaults["noise_anchor"])
    if uncond_skip_layer is not None:
        uncond_skip_layer = int(uncond_skip_layer)
    else:
        uncond_skip_layer = 22 if bool(uncond_skip_layer_22) else -1
    start_percent = float(start_percent)
    end_percent = float(end_percent if end_percent is not None else defaults["end_percent"])

    if not math.isfinite(strength) or not 0.0 <= strength <= 2.0:
        raise ValueError("MOSS-Image edit strength must be finite and between 0.0 and 2.0.")
    if not math.isfinite(structure_retention) or not 0.0 <= structure_retention <= 1.0:
        raise ValueError("MOSS-Image edit structure_retention must be finite and between 0.0 and 1.0.")
    if rope_mode not in MOSS_IMAGE_EDIT_ROPE_MODES:
        raise ValueError(f"Unsupported MOSS-Image edit rope_mode: {rope_mode}")
    if not math.isfinite(ref_kv_scale) or ref_kv_scale <= 0.0:
        raise ValueError("MOSS-Image edit ref_kv_scale must be finite and positive.")
    if not math.isfinite(structure_scale) or structure_scale < 0.0:
        raise ValueError("MOSS-Image edit structure_scale must be finite and non-negative.")
    if not math.isfinite(structure_end_sigma) or structure_end_sigma < 0.0:
        raise ValueError("MOSS-Image edit structure_end_sigma must be finite and non-negative.")
    if lowpass_kernel < 0:
        raise ValueError("MOSS-Image edit lowpass_kernel must be non-negative.")
    if not math.isfinite(uncond_ref_anchor) or not 0.0 <= uncond_ref_anchor <= 1.0:
        raise ValueError("MOSS-Image edit uncond_ref_anchor must be finite and between 0.0 and 1.0.")
    if not math.isfinite(noise_anchor) or noise_anchor < 0.0:
        raise ValueError("MOSS-Image edit noise_anchor must be finite and non-negative.")
    if not math.isfinite(start_percent) or not 0.0 <= start_percent <= 1.0 or not math.isfinite(end_percent) or not 0.0 <= end_percent <= 1.0:
        raise ValueError("MOSS-Image edit start_percent and end_percent must be finite and between 0.0 and 1.0.")

    diffusion_model = model.get_model_object("diffusion_model")
    if not _is_moss_image_diffusion_model(diffusion_model):
        raise ValueError("MOSS-Image Edit Patcher requires a MOSS-Image diffusion model.")

    num_layers = len(getattr(diffusion_model, "layers", ()))
    if uncond_skip_layer < -1:
        raise ValueError("MOSS-Image uncond_skip_layer must be -1 (disabled) or a non-negative layer index.")
    if uncond_skip_layer >= 0 and (num_layers == 0 or uncond_skip_layer >= num_layers):
        raise ValueError(f"MOSS-Image uncond_skip_layer must be less than {num_layers} (or -1 to disable).")

    patched = model.clone()
    if start_percent >= end_percent:
        return patched

    node_ref_latents: list[torch.Tensor] = []
    inferred_mask = mask
    base_model = getattr(patched, "model", None)
    process_in = getattr(base_model, "process_latent_in", None)

    def _append_reference_latent(entry: Any) -> None:
        nonlocal inferred_mask
        if isinstance(entry, dict):
            if "samples" not in entry or not torch.is_tensor(entry.get("samples")):
                raise ValueError("MOSS-Image reference_latent dict must contain a tensor 'samples' entry.")
            processed = process_in(entry["samples"]) if callable(process_in) else entry["samples"]
            node_ref_latents.append(processed.detach().clone())
            if inferred_mask is None and torch.is_tensor(entry.get("noise_mask")):
                inferred_mask = entry["noise_mask"].detach().clone()
        elif torch.is_tensor(entry):
            processed = process_in(entry) if callable(process_in) else entry
            node_ref_latents.append(processed.detach().clone())
        else:
            raise TypeError(f"Unsupported MOSS-Image reference_latent item type: {type(entry).__name__}")

    if reference_latent is not None:
        if isinstance(reference_latent, (list, tuple)):
            for item in reference_latent:
                _append_reference_latent(item)
        else:
            _append_reference_latent(reference_latent)

    if base_model is not None and hasattr(base_model, "extra_conds") and hasattr(patched, "add_object_patch"):
        orig_extra_conds = (patched.get_model_object("extra_conds") if hasattr(patched, "get_model_object") else None) or base_model.extra_conds

        def _moss_extra_conds(self, **kwargs):
            out = orig_extra_conds(**kwargs)
            ref_lats = kwargs.get("reference_latents", None)
            if ref_lats is not None and comfy is not None and hasattr(comfy, "conds"):
                latents = [self.process_latent_in(lat) if hasattr(self, "process_latent_in") else lat for lat in ref_lats if torch.is_tensor(lat)]
                if latents:
                    existing = out.get("ref_latents")
                    existing_list = list(existing.cond) if existing is not None and hasattr(existing, "cond") and isinstance(existing.cond, (list, tuple)) else []
                    out["ref_latents"] = comfy.conds.CONDList(existing_list + latents)
            return out

        patched.add_object_patch("extra_conds", types.MethodType(_moss_extra_conds, base_model))

    sigma_window: tuple[float, float] | None = None
    if start_percent > 0.0 or end_percent < 1.0:
        model_sampling = patched.get_model_object("model_sampling")
        if model_sampling is not None:
            sigma_window = (float(model_sampling.percent_to_sigma(start_percent)), float(model_sampling.percent_to_sigma(end_percent)))

    exec_state = MOSSImageEditExecutionState()
    for layer_idx, block in enumerate(getattr(diffusion_model, "layers", ())):
        patch_key = f"diffusion_model.layers.{layer_idx}.forward"
        orig_forward = (patched.get_model_object(patch_key) if hasattr(patched, "get_model_object") else None) or block.forward
        patched.add_object_patch(patch_key, make_moss_edit_layer_forward(layer_idx, block, orig_forward, exec_state))

    if hasattr(patched, "remove_wrappers_with_key"):
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MOSS_IMAGE_EDIT_OUTER_SAMPLE_WRAPPER_KEY)
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MOSS_IMAGE_EDIT_DIFFUSION_WRAPPER_KEY)

    patched.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
        MOSS_IMAGE_EDIT_OUTER_SAMPLE_WRAPPER_KEY,
        _make_moss_edit_outer_sample_wrapper(exec_state=exec_state, node_ref_latents=node_ref_latents, node_mask=inferred_mask, noise_anchor=noise_anchor, structure_retention=structure_retention, lowpass_kernel=lowpass_kernel, process_in=process_in),
    )
    patched.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
        MOSS_IMAGE_EDIT_DIFFUSION_WRAPPER_KEY,
        _make_moss_edit_diffusion_wrapper(
            diffusion_model=diffusion_model,
            exec_state=exec_state,
            node_ref_latents=node_ref_latents,
            node_mask=inferred_mask,
            rope_mode=rope_mode,
            strength=strength,
            structure_retention=structure_retention,
            ref_kv_scale=ref_kv_scale,
            structure_scale=structure_scale,
            structure_end_sigma=structure_end_sigma,
            lowpass_kernel=lowpass_kernel,
            uncond_ref_anchor=uncond_ref_anchor,
            uncond_skip_layer=uncond_skip_layer,
            sigma_window=sigma_window,
        ),
    )
    return patched


class Krea2CachedTextFusion(torch.nn.Module):

    def __init__(self, original_txtfusion: Any) -> None:
        super().__init__()
        self.original = original_txtfusion
        self.cache: torch.Tensor | None = None
        self.cache_key: tuple[Any, ...] | None = None

    def reset(self) -> None:
        self.cache = None
        self.cache_key = None

    def forward(self, x: torch.Tensor, mask: Any = None, transformer_options: dict[str, Any] = {}) -> torch.Tensor:
        cache_key = (x.data_ptr(), x.shape, x.device)
        if self.cache is None or self.cache_key != cache_key:
            self.cache = self.original(x, mask=mask, transformer_options=transformer_options)
            self.cache_key = cache_key
        return self.cache


class Krea2EditExecutionState:

    def __init__(self, ref_position: str = "aligned (trained)", ref_position_a: str = "aligned (trained)", ref_boost: float = 1.0, ref_boost_a: float = 1.0, boost_mode: str = "Fast / Key Scaling (FlashAttention)", cached_txtfusion: Krea2CachedTextFusion | None = None) -> None:
        self.ref_position = ref_position
        self.ref_position_a = ref_position_a
        self.ref_boost = ref_boost
        self.ref_boost_a = ref_boost_a
        self.boost_mode = boost_mode
        self.cached_txtfusion = cached_txtfusion
        self.target_hw: tuple[int, int] | None = None
        self.ref_widths: dict[int, int] = {}
        self.cached_bias: torch.Tensor | None = None
        self.cached_bias_key: tuple[Any, ...] | None = None

    def reset_step_state(self) -> None:
        self.target_hw = None
        self.ref_widths.clear()

    def reset_all(self) -> None:
        self.reset_step_state()
        self.cached_bias = None
        self.cached_bias_key = None
        if self.cached_txtfusion is not None:
            self.cached_txtfusion.reset()


def _make_krea2_edit_process_img(original_process_img: Callable[..., tuple[torch.Tensor, torch.Tensor, int, int]], exec_state: Krea2EditExecutionState, total_refs: int):

    def process_img(self, x: torch.Tensor, index: int = 0):
        img, img_ids, h, w = original_process_img(x, index=index)
        if index == 0:
            exec_state.target_hw = (h, w)
            return img, img_ids, h, w

        exec_state.ref_widths[index] = w
        target_hw = exec_state.target_hw
        if target_hw is not None:
            target_h, target_w = target_hw
            mode = exec_state.ref_position if index == total_refs else exec_state.ref_position_a
            if mode == "beside (right of target)":
                prior_offset = sum(exec_state.ref_widths.get(i, 0) for i in range(1, index))
                img_ids[..., 2] += float(target_w + prior_offset)
            elif mode == "bag of features":
                img_ids[..., 1] = float(target_h - 1) / 2.0
                img_ids[..., 2] = float(target_w - 1) / 2.0
        return img, img_ids, h, w

    return process_img


def _make_krea2_edit_attn_forward(original_attn_forward: Callable[..., torch.Tensor], exec_state: Krea2EditExecutionState, total_refs: int):

    def forward(self, x: torch.Tensor, freqs: Any = None, mask: Any = None, transformer_options: dict[str, Any] = {}) -> torch.Tensor:
        ref_tokens = transformer_options.get("reference_image_num_tokens")
        if not ref_tokens or (exec_state.ref_boost == 1.0 and exec_state.ref_boost_a == 1.0):
            return original_attn_forward(x, freqs=freqs, mask=mask, transformer_options=transformer_options)

        img_slice = transformer_options.get("img_slice")
        txtlen = img_slice[0] if img_slice else 0
        total_ref = sum(ref_tokens)
        target_tokens = (x.shape[1] - txtlen) - total_ref
        target_start = txtlen
        target_end = txtlen + target_tokens

        slices = []
        curr = target_end
        for count in ref_tokens:
            slices.append((curr, curr + count))
            curr += count

        boosts = [exec_state.ref_boost_a] * (len(slices) - 1) + [exec_state.ref_boost]

        if exec_state.boost_mode == "Fast / Key Scaling (FlashAttention)":
            transformer_patches = transformer_options.get("patches", {})
            extra_options = transformer_options.copy()
            q, k, v, gate = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
            q = rearrange(q, "B L (H D) -> B H L D", H=self.heads)
            k = rearrange(k, "B L (H D) -> B H L D", H=self.kvheads)
            v = rearrange(v, "B L (H D) -> B H L D", H=self.kvheads)
            q, k = self.qknorm(q, k)

            if "block_index" in transformer_options and "attn1_patch" in transformer_patches:
                for p in transformer_patches["attn1_patch"]:
                    out = p(q, k, v, pe=freqs, attn_mask=mask, extra_options=extra_options)
                    q, k, v = out.get("q", q), out.get("k", k), out.get("v", v)
                    freqs, mask = out.get("pe", freqs), out.get("attn_mask", mask)

            k = k.clone()
            for (r_start, r_end), b in zip(slices, boosts):
                if b != 1.0 and b > 0.0:
                    k[:, :, r_start:r_end, :] *= math.sqrt(b)

            if freqs is not None:
                q, k = apply_rope(q, k, freqs)
            if self.kvheads != self.heads:
                rep = self.heads // self.kvheads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)

            q_c = comfy.ldm.modules.attention.AttentionTensorContainer(q)
            k_c = comfy.ldm.modules.attention.AttentionTensorContainer(k)
            v_c = comfy.ldm.modules.attention.AttentionTensorContainer(v)
            out = comfy.ldm.modules.attention.optimized_attention_masked(q_c, k_c, v_c, self.heads, mask=mask, skip_reshape=True, preferred_attention=self.comfy_attention, transformer_options=transformer_options)
            if "block_index" in transformer_options and "attn1_output_patch" in transformer_patches:
                for p in transformer_patches["attn1_output_patch"]:
                    out = p(out, extra_options)
            return self.wo(out * F.sigmoid(gate))

        else:
            L = x.shape[1]
            bias_key = (L, x.device, x.dtype, exec_state.ref_boost, exec_state.ref_boost_a)
            if exec_state.cached_bias is None or exec_state.cached_bias_key != bias_key:
                bias = torch.zeros(1, 1, L, L, device=x.device, dtype=x.dtype)
                for (r_start, r_end), b in zip(slices, boosts):
                    if b != 1.0:
                        bias[:, :, target_start:target_end, r_start:r_end] = math.log(max(b, 1e-4))
                exec_state.cached_bias = bias
                exec_state.cached_bias_key = bias_key
            effective_mask = exec_state.cached_bias if mask is None else (mask + exec_state.cached_bias)
            return original_attn_forward(x, freqs=freqs, mask=effective_mask, transformer_options=transformer_options)

    return forward


class Krea2EditSamplingScope:

    def __init__(self, exec_state: Krea2EditExecutionState) -> None:
        self.exec_state = exec_state

    def __call__(self, sample_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        self.exec_state.reset_all()
        try:
            return sample_fn(*args, **kwargs)
        finally:
            self.exec_state.reset_all()


def patch_krea2_edit_model(
    model: Any,
    reference_latent: dict[str, Any] | torch.Tensor | None = None,
    reference_latent_b: dict[str, Any] | torch.Tensor | None = None,
    source_image: torch.Tensor | None = None,
    source_image_b: torch.Tensor | None = None,
    vae: Any = None,
    ref_boost: float = 1.0,
    ref_boost_a: float = 1.0,
    boost_mode: str = "Fast / Key Scaling (FlashAttention)",
    ref_position: str = "aligned (trained)",
    ref_position_a: str = "aligned (trained)",
    fit_mode: str = "fit",
    target_width: int = 1024,
    target_height: int = 1024,
    cache_text_fusion: bool = True,
    **kwargs: Any,
) -> Any:
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, krea2_model.SingleStreamDiT):
        raise ValueError("Krea2 Edit Patcher requires a Krea2 SingleStreamDiT diffusion model.")

    ref_boost = float(ref_boost)
    ref_boost_a = float(ref_boost_a)
    if ref_boost < 0.0 or ref_boost_a < 0.0:
        raise ValueError("Reference boost factors must be non-negative.")
    if boost_mode not in KREA2_EDIT_BOOST_MODES:
        raise ValueError(f"Unsupported boost_mode: {boost_mode}")
    if ref_position not in KREA2_EDIT_ROPE_POSITIONS:
        raise ValueError(f"Unsupported ref_position: {ref_position}")
    if ref_position_a not in KREA2_EDIT_ROPE_POSITIONS:
        raise ValueError(f"Unsupported ref_position_a: {ref_position_a}")
    if fit_mode not in ("fit", "crop"):
        raise ValueError(f"Unsupported fit_mode: {fit_mode}")
    if target_width < 64 or target_height < 64:
        raise ValueError("Target dimensions must be at least 64 pixels.")

    base_model = getattr(model, "model", None)
    process_in = getattr(base_model, "process_latent_in", None)
    node_ref_latents: list[torch.Tensor] = []

    from .encoder_helpers import prepare_krea2_edit_reference_latent

    # Primary reference (image or latent)
    if source_image is not None and vae is not None:
        ref_lat = prepare_krea2_edit_reference_latent(source_image, vae, target_width, target_height, fit_mode)
        processed = process_in(ref_lat) if callable(process_in) else ref_lat
        node_ref_latents.append(processed.detach().clone())
    elif reference_latent is not None:
        samples = reference_latent.get("samples") if isinstance(reference_latent, dict) else reference_latent
        if torch.is_tensor(samples):
            processed = process_in(samples) if callable(process_in) else samples
            node_ref_latents.append(processed.detach().clone())

    # Secondary reference (image_b or latent_b)
    if source_image_b is not None and vae is not None:
        ref_lat_b = prepare_krea2_edit_reference_latent(source_image_b, vae, target_width, target_height, fit_mode)
        processed_b = process_in(ref_lat_b) if callable(process_in) else ref_lat_b
        node_ref_latents.append(processed_b.detach().clone())
    elif reference_latent_b is not None:
        samples_b = reference_latent_b.get("samples") if isinstance(reference_latent_b, dict) else reference_latent_b
        if torch.is_tensor(samples_b):
            processed_b = process_in(samples_b) if callable(process_in) else samples_b
            node_ref_latents.append(processed_b.detach().clone())

    patched = model.clone()

    if base_model is not None and hasattr(base_model, "extra_conds") and hasattr(patched, "add_object_patch"):
        orig_extra_conds = base_model.extra_conds

        def _krea2_edit_extra_conds(self, **extra_kwargs):
            out = orig_extra_conds(**extra_kwargs)
            existing = extra_kwargs.get("reference_latents", None) or []
            proc = getattr(self, "process_latent_in", None)
            all_refs = list(node_ref_latents) + [proc(lat) if callable(proc) else lat for lat in existing if torch.is_tensor(lat)]
            if all_refs and comfy is not None and hasattr(comfy, "conds"):
                out["ref_latents"] = comfy.conds.CONDList(all_refs)
                out["ref_latents_method"] = comfy.conds.CONDConstant("index_timestep_zero")
            return out

        patched.add_object_patch("extra_conds", types.MethodType(_krea2_edit_extra_conds, base_model))

    total_refs = len(node_ref_latents) or 1
    cached_txtfusion = Krea2CachedTextFusion(diffusion_model.txtfusion) if (cache_text_fusion and hasattr(diffusion_model, "txtfusion")) else None
    exec_state = Krea2EditExecutionState(ref_position=ref_position, ref_position_a=ref_position_a, ref_boost=ref_boost, ref_boost_a=ref_boost_a, boost_mode=boost_mode, cached_txtfusion=cached_txtfusion)

    if hasattr(diffusion_model, "process_img"):
        patched_process_img = types.MethodType(_make_krea2_edit_process_img(diffusion_model.process_img, exec_state, total_refs), diffusion_model)
        patched.add_object_patch("diffusion_model.process_img", patched_process_img)

    if cached_txtfusion is not None:
        patched.add_object_patch("diffusion_model.txtfusion", cached_txtfusion)

    if hasattr(diffusion_model, "blocks"):
        for index, block in enumerate(diffusion_model.blocks):
            patched_attn = types.MethodType(_make_krea2_edit_attn_forward(block.attn.forward, exec_state, total_refs), block.attn)
            patched.add_object_patch(f"diffusion_model.blocks.{index}.attn.forward", patched_attn)

    if hasattr(patched, "remove_wrappers_with_key"):
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, KREA2_EDIT_OUTER_SAMPLE_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, KREA2_EDIT_OUTER_SAMPLE_WRAPPER_KEY, Krea2EditSamplingScope(exec_state))
    patched.model_options[KREA2_EDIT_OWNER_KEY] = True
    return patched


try:
    import comfy.context_windows as _comfy_context_windows
    H3_CONTEXT_FUSE_METHODS = tuple(_comfy_context_windows.ContextFuseMethods.LIST_STATIC)
except (ImportError, AttributeError) as exc:
    logging.debug("[UtilsCollection MiniMax H3 Context] Using fallback fuse methods (%s).", exc)
    H3_CONTEXT_FUSE_METHODS = ("pyramid", "relative", "flat", "overlap-linear")

try:
    import nodes as _comfy_nodes
    H3_CONTEXT_MAX_FRAMES = int(getattr(_comfy_nodes, "MAX_RESOLUTION", 16384))
except (ImportError, AttributeError, TypeError, ValueError) as exc:
    logging.debug("[UtilsCollection MiniMax H3 Context] Using fallback max frames 16384 (%s).", exc)
    H3_CONTEXT_MAX_FRAMES = 16384


def parse_h3_context_frames(option: Any, default: int) -> int:
    """Extract integer frame count from option string or numeric value."""
    if isinstance(option, (int, float)):
        return int(option)
    match = re.search(r"\d+", str(option or ""))
    return int(match.group()) if match else default


def _h3_frames_to_video_latents(frames: int) -> int:
    return h3_frames_to_video_latents(frames)


def build_minimax_h3_context_config(
    context_length: Any = 124,
    context_overlap: Any = 5,
    fuse_method: str = "pyramid",
    freenoise: bool = True,
    split_conds_to_windows: bool = False,
    sequential_steps: int = 0,
    carry_frames: Any = 5,
    slice_ref_video: bool = True,
    enabled: bool = True,
    rezero_timestamps: bool = True,
    preserve_subject_anchors: bool = True,
    min_segment_overlap_seconds: float = 0.25,
    prune_summary_prose: bool = False,
    segment_lengths: list[int] | tuple[int, ...] | None = None,
    tail_frames: int | str | None = None,
    trim_trailing_frames: list[int] | tuple[int, ...] | int | None = None,
    straddling_speech_mode: str = "split_by_words",
) -> dict[str, Any]:
    disabled_by_len = str(context_length).strip().lower().startswith("disable") or (isinstance(context_length, (int, float)) and not isinstance(context_length, bool) and int(context_length) <= 0)
    w_frames = h3_snap_frame_count(max(22, parse_h3_context_frames(context_length, 124)))
    ov_frames = h3_snap_frame_count(max(5, parse_h3_context_frames(context_overlap, 5)))
    c_frames = h3_snap_frame_count(max(5, parse_h3_context_frames(carry_frames, 5)))
    ctx_len = h3_frames_to_video_latents(w_frames)
    ctx_ov = min(h3_frames_to_video_latents(ov_frames), max(0, ctx_len - 5))
    clamped_ov_frames = 5 if ctx_ov <= 2 else ((ctx_ov - 2) // 5) * 17 + 5
    norm_segments = [int(s) for s in segment_lengths] if segment_lengths else None
    norm_trim = [int(t) for t in trim_trailing_frames] if isinstance(trim_trailing_frames, (list, tuple)) else (int(trim_trailing_frames) if trim_trailing_frames is not None else None)
    return {
        "enabled": bool(enabled) and not disabled_by_len,
        "context_length": w_frames,
        "context_overlap": clamped_ov_frames,
        "context_length_latents": ctx_len,
        "context_overlap_latents": ctx_ov,
        "fuse_method": str(fuse_method).strip().lower(),
        "freenoise": bool(freenoise),
        "split_conds_to_windows": bool(split_conds_to_windows),
        "sequential_steps": max(0, int(sequential_steps or 0)),
        "carry_frames": c_frames,
        "slice_ref_video": bool(slice_ref_video),
        "rezero_timestamps": bool(rezero_timestamps),
        "preserve_subject_anchors": bool(preserve_subject_anchors),
        "min_segment_overlap_seconds": max(0.0, float(min_segment_overlap_seconds)),
        "prune_summary_prose": bool(prune_summary_prose),
        "segment_lengths": norm_segments,
        "tail_frames": tail_frames,
        "trim_trailing_frames": norm_trim,
        "straddling_speech_mode": str(straddling_speech_mode or "split_by_words").strip().lower(),
    }


def _slice_window_tensor(window: Any, tensor: torch.Tensor) -> torch.Tensor:
    idxs = window.index_list
    if idxs and idxs[-1] - idxs[0] + 1 == len(idxs) and idxs == list(range(idxs[0], idxs[-1] + 1)):
        return tensor.narrow(window.dim, idxs[0], len(idxs))
    return tensor.index_select(window.dim, torch.tensor(idxs, device=tensor.device, dtype=torch.long))


def _slice_ref_prune_mask_for_window(blk: dict[str, Any], window: Any) -> bool:
    """Slice a 3D [T_full, H_tok, W_tok] reference token keep mask to match a temporally sliced context window."""
    info = blk.get("uc_ref_prune")
    if not isinstance(info, dict):
        return False
    keep = info.get("keep")
    if not (torch.is_tensor(keep) and keep.ndim == 3 and keep.shape[0] == window.total_frames and len(window.index_list) < window.total_frames):
        return False
    idxs = window.index_list
    if idxs and idxs[-1] - idxs[0] + 1 == len(idxs) and idxs == list(range(idxs[0], idxs[-1] + 1)):
        sliced_keep = keep.narrow(0, idxs[0], len(idxs)).clone()
    else:
        sliced_keep = keep.index_select(0, torch.tensor(idxs, dtype=torch.long, device=keep.device)).clone()
    if not sliced_keep.any():
        sliced_keep.view(-1)[0] = True
    blk["uc_ref_prune"] = {**info, "keep": sliced_keep}
    return True


def _slice_h3_ref_videos_for_window(payload: dict[str, Any], window: Any, model: Any) -> dict[str, Any] | None:
    refs_in = payload.get("refs")
    if not refs_in or len(window.index_list) >= window.total_frames:
        return None
    if not any(blk.get("kind") in ("video", "video_audio") and blk.get("latent_t") == window.total_frames for blk in refs_in):
        return None
    modality_windows = getattr(window, "modality_windows", None)
    audio_window = modality_windows.get(1) if isinstance(modality_windows, dict) else None
    refs_out = []
    for blk in refs_in:
        if blk.get("kind") in ("video", "video_audio") and blk.get("latent_t") == window.total_frames:
            sliced_latent = _slice_window_tensor(window, blk["latent"])
            updated = dict(blk, latent=sliced_latent, latent_t=sliced_latent.shape[2])
            if updated.get("ref_audio_t") and updated.get("audio_latent") is not None:
                if audio_window is not None and getattr(audio_window, "index_list", None):
                    a0, a1 = audio_window.index_list[0], audio_window.index_list[-1] + 1
                    sliced_audio = updated["audio_latent"][..., a0:a1]
                    updated.update(audio_latent=sliced_audio if sliced_audio.shape[-1] else None, ref_audio_t=sliced_audio.shape[-1])
                elif window.total_frames > 0:
                    total_a = updated["audio_latent"].shape[-1]
                    a0 = round(window.index_list[0] * total_a / window.total_frames)
                    a1 = round((window.index_list[-1] + 1) * total_a / window.total_frames)
                    sliced_audio = updated["audio_latent"][..., a0:a1]
                    updated.update(audio_latent=sliced_audio if sliced_audio.shape[-1] else None, ref_audio_t=sliced_audio.shape[-1])
            _slice_ref_prune_mask_for_window(updated, window)
            refs_out.append(updated)
        else:
            refs_out.append(blk)
    new_payload = {k: v for k, v in payload.items() if k != "layout"}
    new_payload["refs"] = refs_out
    keyframes = new_payload.get("keyframes") or []
    cond_latents_fn = getattr(model, "_cond_latents", None)
    if callable(cond_latents_fn):
        new_payload.update(cond_latents_fn(keyframes, refs_out))
    else:
        new_payload["cond_video_latents"] = [kf["latent"] for kf in keyframes if kf.get("latent") is not None] + [r["latent"] for r in refs_out if "latent" in r]
        new_payload["cond_audio_latents"] = [kf["audio_latent"] for kf in keyframes if kf.get("audio_latent") is not None] + [r["audio_latent"] for r in refs_out if r.get("audio_latent") is not None]
    return new_payload


def _build_h3_context_handler(
    sched_enum: Any,
    fuse_enum: Any,
    ctx_len: int,
    ctx_ov: int,
    freenoise: bool,
    split_conds_to_windows: bool,
    sequential_steps: int,
    sequential_carry: int,
    slice_ref_video: bool,
    segment_lengths: list[int] | tuple[int, ...] | None = None,
    tail_frames: int | str | None = None,
    trim_trailing_frames: list[int] | tuple[int, ...] | int | None = None,
    segment_context_length: int = 124,
    segment_context_overlap: int = 5,
) -> Any:
    import comfy.context_windows
    import comfy.utils

    seg_list = [int(s) for s in segment_lengths] if segment_lengths else None
    if seg_list and getattr(fuse_enum, "name", "") == "overlap-linear":
        orig_fuse_func = fuse_enum.func

        def _safe_overlap_linear(length, sigma=None, handler=None, full_length=None, idxs=None, context_overlap=None):
            if not context_overlap or int(context_overlap) <= 0:
                return [1.0] * length
            return orig_fuse_func(length, sigma=sigma, handler=handler, full_length=full_length, idxs=idxs, context_overlap=context_overlap)

        fuse_enum = comfy.context_windows.ContextFuseMethod(fuse_enum.name, _safe_overlap_linear)

    class _MiniMaxH3ContextHandler(comfy.context_windows.IndexListContextHandler):

        def __init__(self) -> None:
            super().__init__(
                context_schedule=sched_enum,
                fuse_method=fuse_enum,
                context_length=ctx_len,
                context_overlap=ctx_ov,
                context_stride=1,
                closed_loop=False,
                dim=2,
                freenoise=bool(freenoise),
                cond_retain_index_list="",
                split_conds_to_windows=bool(split_conds_to_windows),
                latent_retain_index_list="",
                causal_window_fix=False,
            )
            self.sequential_steps = max(0, int(sequential_steps))
            self.sequential_carry = max(2, int(sequential_carry))
            self.slice_ref_video = bool(slice_ref_video)
            self.segment_lengths = seg_list
            self.tail_frames = tail_frames
            self.trim_trailing_frames = trim_trailing_frames
            self.segment_context_length = int(segment_context_length)
            self.segment_context_overlap = int(segment_context_overlap)
            self._active_window_idx: int | None = None
            self._active_total_windows: int = 0
            if not self.slice_ref_video:
                import comfy.patcher_extension

                def _preserve_unsliced_ref_videos(cond_key, cond_value, window, x_in, device, new_cond_item):
                    if cond_key != "minimax_payload":
                        return None
                    payload = getattr(cond_value, "cond", None)
                    if not isinstance(payload, dict):
                        return None
                    refs = payload.get("refs") or []
                    if not any(r.get("kind") in ("video", "video_audio") and r.get("latent_t") == window.total_frames for r in refs):
                        return None
                    model_ref = getattr(self, "_model", None)
                    if payload.get("keyframes") and model_ref is not None and callable(getattr(model_ref, "_window_payload", None)):
                        windowed = model_ref._window_payload(dict(payload, refs=[]), window)
                        windowed["refs"] = refs
                        cond_latents_fn = getattr(model_ref, "_cond_latents", None)
                        if callable(cond_latents_fn):
                            windowed.update(cond_latents_fn(windowed.get("keyframes"), refs))
                        else:
                            kfs = windowed.get("keyframes") or []
                            windowed["cond_video_latents"] = [kf["latent"] for kf in kfs if kf.get("latent") is not None] + [r["latent"] for r in refs if "latent" in r]
                            windowed["cond_audio_latents"] = [kf["audio_latent"] for kf in kfs if kf.get("audio_latent") is not None] + [r["audio_latent"] for r in refs if r.get("audio_latent") is not None]
                        return cond_value._copy_with(windowed)
                    preserved = {k: v for k, v in payload.items() if k != "layout"}
                    return cond_value._copy_with(preserved)

                comfy.patcher_extension.add_callback_with_key(
                    comfy.context_windows.IndexListCallbacks.RESIZE_COND_ITEM,
                    "uc_h3_preserve_unsliced_refs",
                    _preserve_unsliced_ref_videos,
                    self.callbacks,
                )

        def should_use_context(self, model, conds, x_in, timestep, model_options):
            if not self.segment_lengths:
                return super().should_use_context(model, conds, x_in, timestep, model_options)
            window_state = self._build_window_state(x_in, conds, model)
            latents = window_state.latents[0]
            windows = self.get_context_windows(model, latents, model_options)
            if len(windows) > 1:
                lengths = [len(w.index_list) for w in windows]
                overlaps = [int(w.context_overlap) for w in windows[1:]]
                logging.info(f"\nUsing H3 segment context windows: lengths {lengths} with overlaps {overlaps} for {latents.size(self.dim)} latent frames.")
                return True
            return False

        def get_context_windows(self, model, x_in, model_options):
            if not self.segment_lengths:
                return super().get_context_windows(model, x_in, model_options)
            from .minimax_h3_timeline_helpers import compute_h3_timeline_windows

            full_length = x_in.size(self.dim)
            total_video_frames = 5 + max(0, (full_length - 2) // 5) * 17
            win_defs = compute_h3_timeline_windows(
                total_frames=total_video_frames,
                context_length=self.segment_context_length,
                context_overlap=self.segment_context_overlap,
                mode="clip_continuation",
                segment_lengths=self.segment_lengths,
                tail_frames=self.tail_frames,
                trim_trailing_frames=self.trim_trailing_frames,
            )
            windows = []
            prev_end: int | None = None
            for w in win_defs:
                s = max(0, int(w["start_latent"]))
                e = min(full_length - 1, int(w["end_latent"]))
                if e < s:
                    continue
                ov_lat = max(0, min(prev_end, e) - s + 1) if (prev_end is not None and s <= prev_end) else 0
                prev_end = max(prev_end, e) if prev_end is not None else e
                windows.append(comfy.context_windows.IndexListContextWindow(list(range(s, e + 1)), dim=self.dim, total_frames=full_length, context_overlap=ov_lat))
            return windows or super().get_context_windows(model, x_in, model_options)

        def _select_window_conds(self, cond_in: list[dict], window: Any) -> tuple[list[dict], bool]:
            if not cond_in or len(cond_in) <= 1:
                return cond_in, False
            win_start = int(window.index_list[0])
            win_end = int(window.index_list[-1])
            tagged: list[tuple[int, int, dict]] = []
            untagged: list[dict] = []
            for entry in cond_in:
                bounds = entry.get("minimax_context_window_bounds")
                if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
                    tagged.append((int(bounds[0]), int(bounds[1]), entry))
                else:
                    untagged.append(entry)
            if tagged:
                exact = [entry for b_start, b_end, entry in tagged if b_start == win_start and b_end == win_end]
                if exact:
                    return exact + untagged, True
                best_bounds = max({(b_start, b_end) for b_start, b_end, _ in tagged}, key=lambda b: (min(b[1], win_end) - max(b[0], win_start), -abs(b[0] - win_start)))
                matched = [entry for b_start, b_end, entry in tagged if (b_start, b_end) == best_bounds]
                return matched + untagged, True
            if self.split_conds_to_windows and self._active_window_idx is not None and self._active_total_windows == len(cond_in):
                if 0 <= self._active_window_idx < len(cond_in):
                    return [cond_in[self._active_window_idx]], True
            return cond_in, False

        def evaluate_context_windows(self, calc_cond_batch, model, x_in, conds, timestep, enumerated_context_windows, model_options, window_state, total_windows=None, device=None, first_device=None):
            resolved_total = total_windows or len(enumerated_context_windows)
            extra_kw = {}
            if device is not None:
                extra_kw["device"] = device
            if first_device is not None:
                extra_kw["first_device"] = first_device
            if len(enumerated_context_windows) == 1:
                self._active_window_idx = enumerated_context_windows[0][0]
                self._active_total_windows = resolved_total
                try:
                    return super().evaluate_context_windows(calc_cond_batch, model, x_in, conds, timestep, enumerated_context_windows, model_options, window_state, total_windows=total_windows, **extra_kw)
                finally:
                    self._active_window_idx = None
                    self._active_total_windows = 0
            results = []
            for win_idx, win in enumerated_context_windows:
                self._active_window_idx = win_idx
                self._active_total_windows = resolved_total
                try:
                    results.extend(super().evaluate_context_windows(calc_cond_batch, model, x_in, conds, timestep, [(win_idx, win)], model_options, window_state, total_windows=resolved_total, **extra_kw))
                finally:
                    self._active_window_idx = None
                    self._active_total_windows = 0
            return results

        def get_resized_cond(self, cond_in: list[dict] | None, x_in: torch.Tensor, window: Any, device=None) -> list | None:
            routed = False
            selected_in = cond_in
            if cond_in is not None:
                selected_in, routed = self._select_window_conds(cond_in, window)
            if routed and self.split_conds_to_windows:
                prev_split = self.split_conds_to_windows
                self.split_conds_to_windows = False
                try:
                    resized = super().get_resized_cond(selected_in, x_in, window, device=device)
                finally:
                    self.split_conds_to_windows = prev_split
            else:
                resized = super().get_resized_cond(selected_in, x_in, window, device=device)
            if not self.slice_ref_video or not resized:
                return resized
            model_ref = getattr(self, "_model", None)
            for cond_item in resized:
                model_conds = cond_item.get("model_conds")
                if not isinstance(model_conds, dict):
                    continue
                payload_cond = model_conds.get("minimax_payload")
                if payload_cond is None or not isinstance(getattr(payload_cond, "cond", None), dict):
                    continue
                sliced_payload = _slice_h3_ref_videos_for_window(payload_cond.cond, window, model_ref)
                if sliced_payload is not None:
                    model_conds["minimax_payload"] = payload_cond._copy_with(sliced_payload)
                elif len(window.index_list) < window.total_frames:
                    # Core 6905872e3 may have already sliced the video latent while leaving a 3D prune mask unsliced
                    refs_cur = payload_cond.cond.get("refs") or []
                    if any(isinstance(r.get("uc_ref_prune"), dict) and torch.is_tensor(r["uc_ref_prune"].get("keep")) and r["uc_ref_prune"]["keep"].ndim == 3 and r["uc_ref_prune"]["keep"].shape[0] == window.total_frames and torch.is_tensor(r.get("latent")) and r["latent"].ndim == 5 and r["latent"].shape[2] == len(window.index_list) for r in refs_cur):
                        updated_refs = []
                        for r in refs_cur:
                            r_copy = dict(r)
                            _slice_ref_prune_mask_for_window(r_copy, window)
                            updated_refs.append(r_copy)
                        patched_payload = dict(payload_cond.cond, refs=updated_refs)
                        model_conds["minimax_payload"] = payload_cond._copy_with(patched_payload)
            return resized

        def sample_sequential(self, executor, guider, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            model = guider.inner_model
            self._model = model
            steps = min(self.sequential_steps, max(0, len(sigmas) - 1))
            if steps <= 0:
                return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
            eff_latent = torch.zeros_like(noise) if latent_image is None else latent_image
            window_state = self._build_window_state(noise, list(guider.conds.values()), model)
            windows = [window_state.prepare_window(w, model) for w in self.get_context_windows(model, window_state.latents[0], extra_args["model_options"])]
            if len(windows) <= 1:
                return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)

            total_steps = len(windows) * steps + len(sigmas) - 1 - steps
            state = self._sample_windows(
                executor,
                guider,
                sigmas[:steps + 1],
                extra_args,
                callback,
                noise,
                eff_latent,
                denoise_mask,
                disable_pbar,
                window_state,
                windows,
                total_steps,
            )
            sigma = sigmas[steps]
            model_sampling = model.model_sampling
            if steps == len(sigmas) - 1 or float(sigma) <= 0.0:
                inv_fn = getattr(model_sampling, "inverse_noise_scaling", None)
                return inv_fn(sigma, state) if callable(inv_fn) else state

            state -= model_sampling.noise_scaling(sigma, torch.zeros_like(state), eff_latent)
            denom = model_sampling.noise_scaling(sigma, torch.ones_like(state), torch.zeros_like(state))
            state /= denom

            def joint_callback(i, x0, x, total):
                if callback is not None:
                    callback(len(windows) * steps + i, x0, x, total_steps)

            return executor(guider, sigmas[steps:], extra_args, joint_callback, state, latent_image, denoise_mask, disable_pbar)

        def _sample_windows(self, executor, guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar, window_state, windows, total_steps):
            model = guider.inner_model
            steps = len(sigmas) - 1
            cond_lists = list(guider.conds.values())
            dims = window_state.modality_dims
            mask_conds_fn = getattr(model, "denoise_mask_conds", None) or getattr(model, "_denoise_mask_conds", None)

            def unpack(t, shapes):
                return list(comfy.utils.unpack_latents(t, shapes)) if window_state.is_multimodal else [t]

            def pack(parts):
                return comfy.utils.pack_latents(parts) if window_state.is_multimodal else (parts[0], [parts[0].shape])

            shapes = window_state.latent_shapes
            noise_parts = unpack(noise, shapes)
            mask_parts = unpack(denoise_mask, shapes) if denoise_mask is not None else None
            state = [torch.empty_like(p) for p in noise_parts]
            clean = [p.clone() for p in unpack(latent_image, shapes)]
            owned = [0] * len(dims)
            base_model_options = {k: v for k, v in extra_args["model_options"].items() if k != "context_handler"}
            base_t_opts = base_model_options.get("transformer_options") or {}
            conds, latent_shapes = guider.conds, getattr(model, "latent_shapes", None)

            for wi, window in enumerate(windows):
                warm_t_opts = dict(base_t_opts)
                warm_t_opts["context_window"] = window
                warm_t_opts["uc_h3_sequential_warmup"] = True
                warm_model_options = dict(base_model_options)
                warm_model_options["transformer_options"] = warm_t_opts
                warm_args = {**extra_args, "model_options": warm_model_options}
                if extra_args.get("seed") is not None:
                    warm_args["seed"] = extra_args["seed"] + wi

                mod_windows = [window.get_window_for_modality(m) for m in range(len(dims))]
                sub_noise, sub_shapes = pack([_slice_window_tensor(w, p) for w, p in zip(mod_windows, noise_parts)])
                sub_latent, _ = pack([_slice_window_tensor(w, p) for w, p in zip(mod_windows, clean)])
                masks = [_slice_window_tensor(w, p).clone() for w, p in zip(mod_windows, mask_parts)] if mask_parts is not None else None
                for m, w in enumerate(mod_windows):
                    held = owned[m] - w.index_list[0]
                    if held > 0:
                        start = max(0, held - self.sequential_carry) if m == 0 else 0
                        if masks is None:
                            masks = [torch.ones_like(p) for p in unpack(sub_noise, sub_shapes)]
                        masks[m].narrow(dims[m], start, held - start).zero_()
                sub_mask = pack(masks)[0] if masks is not None else None

                self._active_window_idx = wi
                self._active_total_windows = len(windows)
                try:
                    sub_conds = [self.get_resized_cond(c, window_state.latents[0], window) for c in cond_lists]
                finally:
                    self._active_window_idx = None
                    self._active_total_windows = 0
                window_state.patch_latent_shapes(sub_conds, sub_shapes)
                if sub_mask is not None and callable(mask_conds_fn):
                    mask_conds = mask_conds_fn(sub_mask, sub_shapes)
                    if mask_conds:
                        for c in sub_conds:
                            for item in c or []:
                                item["model_conds"].update(mask_conds)

                def window_callback(i, x0, x, total, _wi=wi, _mod_windows=mod_windows, _sub_shapes=sub_shapes):
                    for m, (w, p) in enumerate(zip(_mod_windows, unpack(x0, _sub_shapes))):
                        clean[m].narrow(dims[m], w.index_list[0], len(w.index_list)).copy_(p)
                    if callback is not None:
                        full = pack(clean)[0]
                        callback(_wi * steps + i, full, full, total_steps)

                guider.conds = dict(zip(conds.keys(), sub_conds))
                if window_state.is_multimodal:
                    model.latent_shapes = sub_shapes
                try:
                    out = executor(guider, sigmas, warm_args, window_callback, sub_noise, sub_latent, sub_mask, disable_pbar)
                finally:
                    guider.conds = conds
                    if hasattr(model, "latent_shapes"):
                        model.latent_shapes = latent_shapes

                out = model.model_sampling.noise_scaling(sigmas[-1], torch.zeros_like(out), out)
                for m, (w, x_part) in enumerate(zip(mod_windows, unpack(out, sub_shapes))):
                    local = max(0, owned[m] - w.index_list[0])
                    n = len(w.index_list) - local
                    state[m].narrow(dims[m], w.index_list[0] + local, n).copy_(x_part.narrow(dims[m], local, n))
                    owned[m] = w.index_list[-1] + 1
                del out, sub_noise, sub_latent, sub_mask, sub_conds, masks

            return pack(state)[0]

    return _MiniMaxH3ContextHandler()


def _uc_h3_sampler_sample_wrapper(executor, guider, sigmas, extra_args, callback, noise, *args, **kwargs):
    model_options = extra_args.get("model_options", None)
    if model_options is None:
        raise Exception("model_options not found in sampler_sample_wrapper; this should never happen, something went wrong.")
    handler = model_options.get("context_handler", None)
    if handler is None:
        raise Exception("context_handler not found in sampler_sample_wrapper; this should never happen, something went wrong.")
    if getattr(handler, "sequential_steps", 0) > 0 and hasattr(handler, "sample_sequential"):
        return handler.sample_sequential(executor, guider, sigmas, extra_args, callback, noise, *args, **kwargs)
    if getattr(handler, "freenoise", False):
        conds = [guider.conds.get("positive", guider.conds.get("negative", []))]
        noise = handler._apply_freenoise(noise, conds, extra_args["seed"], guider.model_patcher.model)
    return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)


def patch_minimax_h3_context_windows(
    model: Any,
    context_length: Any = 124,
    context_overlap: Any = 5,
    fuse_method: str = "pyramid",
    freenoise: bool = True,
    split_conds_to_windows: bool = False,
    sequential_steps: int = 0,
    carry_frames: Any = 5,
    slice_ref_video: bool = True,
    enabled: bool = True,
    *,
    window_size: Any = None,
    overlap: Any = None,
    blend_profile: str | None = None,
    segment_lengths: list[int] | tuple[int, ...] | None = None,
    tail_frames: int | str | None = None,
    trim_trailing_frames: list[int] | tuple[int, ...] | int | None = None,
) -> Any:
    """Patch a MiniMax H3 model with sliding temporal context windows aligned to its 17n+5 grid."""
    if not enabled:
        return model

    raw_length = window_size if window_size is not None else context_length
    raw_overlap = overlap if overlap is not None else context_overlap
    raw_fuse = blend_profile if blend_profile is not None else fuse_method

    if str(raw_length).strip().lower().startswith("disable") or (isinstance(raw_length, (int, float)) and not isinstance(raw_length, bool) and int(raw_length) <= 0):
        return model

    import comfy.context_windows
    import comfy.patcher_extension

    w_frames = h3_snap_frame_count(max(22, parse_h3_context_frames(raw_length, 124)))
    ov_frames = h3_snap_frame_count(max(5, parse_h3_context_frames(raw_overlap, 5)))
    c_frames = h3_snap_frame_count(max(5, parse_h3_context_frames(carry_frames, 5)))

    # Convert frames on the 17n+5 grid to DiT video latent temporal units (5n+2)
    ctx_len = _h3_frames_to_video_latents(w_frames)
    ctx_ov = min(_h3_frames_to_video_latents(ov_frames), max(0, ctx_len - 5))
    seq_steps = max(0, int(sequential_steps or 0))
    seq_carry = _h3_frames_to_video_latents(c_frames)

    fuse_enum = comfy.context_windows.get_matching_fuse_method(str(raw_fuse).strip().lower())
    sched_enum = comfy.context_windows.get_matching_context_schedule(comfy.context_windows.ContextSchedules.STATIC_STANDARD)

    patched = model.clone()
    patched.model_options["context_handler"] = _build_h3_context_handler(
        sched_enum=sched_enum,
        fuse_enum=fuse_enum,
        ctx_len=ctx_len,
        ctx_ov=ctx_ov,
        freenoise=bool(freenoise),
        split_conds_to_windows=bool(split_conds_to_windows),
        sequential_steps=seq_steps,
        sequential_carry=seq_carry,
        slice_ref_video=bool(slice_ref_video),
        segment_lengths=segment_lengths,
        tail_frames=tail_frames,
        trim_trailing_frames=trim_trailing_frames,
        segment_context_length=w_frames,
        segment_context_overlap=ov_frames,
    )
    if hasattr(patched, "remove_wrappers_with_key"):
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, "ContextWindows_prepare_sampling")
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, "ContextWindows_sampler_sample")
    comfy.context_windows.create_prepare_sampling_wrapper(patched)
    if freenoise or seq_steps > 0:
        if hasattr(comfy.context_windows.IndexListContextHandler, "sample_sequential") and hasattr(comfy.context_windows, "create_sampler_sample_wrapper"):
            comfy.context_windows.create_sampler_sample_wrapper(patched)
        else:
            patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, "ContextWindows_sampler_sample", _uc_h3_sampler_sample_wrapper)
    return patched


MINIMAX_H3_SPATIAL_TILE_WRAPPER_KEY = "uc_minimax_h3_spatial_tiles"
H3_SPATIAL_BLEND_PROFILES = ("cosine", "pyramid")


def _h3_px_to_lat_even(px: int) -> int:
    return max(2, (round(int(px) / 16) // 2) * 2)


def _h3_snap_lat_even(val: float) -> int:
    return max(0, int(round(float(val) / 2)) * 2)


def compute_h3_spatial_tile_axis(size: int, tile: int, overlap: int, min_tile: int = 0) -> tuple[list[int], list[int], list[int], list[int]]:
    if size <= tile:
        return [0], [size], [0], [0]
    stride = max(2, tile - overlap)
    count = math.ceil((size - overlap) / stride)
    if (count - 1) * stride + tile < size:
        count += 1
    starts = [i * stride for i in range(count)]
    lengths = [min(tile, size - s) for s in starts]
    if min_tile > 0 and count >= 2:
        edge = size - starts[-1]
        if edge < min_tile:
            new_last = _h3_snap_lat_even(size - min_tile)
            if starts[-2] < new_last < starts[-2] + lengths[-2]:
                starts[-1] = new_last
                lengths[-1] = size - new_last
    prev_ovl = [0] * count
    for i in range(1, count):
        prev_ovl[i] = max(0, starts[i - 1] + lengths[i - 1] - starts[i])
    next_ovl = [prev_ovl[i + 1] if i + 1 < count else 0 for i in range(count)]
    return starts, lengths, prev_ovl, next_ovl


def build_h3_spatial_tile_weight(tile_h: int, tile_w: int, top_ov: int, bottom_ov: int, left_ov: int, right_ov: int, blend_profile: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:

    def _axis_w(length: int, lead_ov: int, tail_ov: int) -> torch.Tensor:
        w = torch.ones(length, device=device, dtype=torch.float32)
        lo = min(lead_ov, length)
        if lo > 0:
            t = torch.arange(1, lo + 1, device=device, dtype=torch.float32) / float(lo + 1)
            ramp = 0.5 * (1.0 - torch.cos(math.pi * t)) if blend_profile == "cosine" else t
            w[:lo] = torch.minimum(w[:lo], ramp)
        ro = min(tail_ov, length)
        if ro > 0:
            t = torch.arange(ro, 0, -1, device=device, dtype=torch.float32) / float(ro + 1)
            ramp = 0.5 * (1.0 - torch.cos(math.pi * t)) if blend_profile == "cosine" else t
            w[length - ro:] = torch.minimum(w[length - ro:], ramp)
        return w.clamp_min(1e-4)

    wy = _axis_w(tile_h, top_ov, bottom_ov).view(1, 1, 1, tile_h, 1)
    wx = _axis_w(tile_w, left_ov, right_ov).view(1, 1, 1, 1, tile_w)
    return (wy * wx).to(dtype=dtype)


def _find_conds_latent_shapes(conds: Sequence[Any]) -> list[torch.Size] | None:
    for cond_list in conds:
        if not cond_list:
            continue
        for c_dict in cond_list:
            mc = c_dict.get("model_conds", {})
            ls_obj = mc.get("latent_shapes")
            if ls_obj is not None:
                shapes = getattr(ls_obj, "cond", ls_obj)
                if shapes:
                    return list(shapes)
    return None


def _crop_h3_conds_for_spatial_tile(conds: Sequence[Any], h_full: int, w_full: int, r0: int, c0: int, tr: int, tc: int, tile_shapes: list[torch.Size] | None) -> list[Any]:
    import comfy.conds

    cropped_outer: list[Any] = []
    for cond_list in conds:
        if not cond_list:
            cropped_outer.append(cond_list)
            continue
        new_list = []
        for c_dict in cond_list:
            nc = dict(c_dict)
            mask = nc.get("mask")
            if torch.is_tensor(mask) and mask.ndim >= 2 and mask.shape[-2] == h_full and mask.shape[-1] == w_full:
                nc["mask"] = mask[..., r0:r0 + tr, c0:c0 + tc].contiguous()
            mc = dict(nc.get("model_conds", {}))
            if tile_shapes is not None and "latent_shapes" in mc:
                ls_obj = mc["latent_shapes"]
                mc["latent_shapes"] = ls_obj._copy_with(tile_shapes) if hasattr(ls_obj, "_copy_with") else comfy.conds.CONDConstant(tile_shapes)
            if "denoise_mask" in mc:
                dm_obj = mc["denoise_mask"]
                dm_val = getattr(dm_obj, "cond", dm_obj)
                if torch.is_tensor(dm_val) and dm_val.ndim == 5 and dm_val.shape[-2] == h_full and dm_val.shape[-1] == w_full:
                    dm_crop = dm_val[..., r0:r0 + tr, c0:c0 + tc].contiguous()
                    mc["denoise_mask"] = dm_obj._copy_with(dm_crop) if hasattr(dm_obj, "_copy_with") else dm_crop
            if "minimax_payload" in mc:
                mp_obj = mc["minimax_payload"]
                payload = getattr(mp_obj, "cond", None)
                if isinstance(payload, dict):
                    new_payload = {k: v for k, v in payload.items() if k != "layout"}
                    kfs = payload.get("keyframes")
                    if kfs:
                        cropped_kfs = []
                        for kf in kfs:
                            nkf = dict(kf)
                            lt = kf.get("latent")
                            if torch.is_tensor(lt) and lt.ndim == 5:
                                if lt.shape[3] == h_full and lt.shape[4] == w_full:
                                    nkf["latent"] = lt[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
                                else:
                                    b_k, c_k, t_k, h_k, w_k = lt.shape
                                    lt_res = F.interpolate(lt.to(torch.float32).reshape(b_k * t_k, c_k, h_k, w_k), size=(h_full, w_full), mode="bilinear", align_corners=False).to(lt.dtype).reshape(b_k, c_k, t_k, h_full, w_full)
                                    nkf["latent"] = lt_res[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
                            cropped_kfs.append(nkf)
                        new_payload["keyframes"] = cropped_kfs
                        refs = payload.get("refs") or []
                        new_payload["cond_video_latents"] = [kf["latent"] for kf in cropped_kfs if kf.get("latent") is not None] + [r["latent"] for r in refs if "latent" in r]
                        new_payload["cond_audio_latents"] = [kf["audio_latent"] for kf in cropped_kfs if kf.get("audio_latent") is not None] + [r["audio_latent"] for r in refs if r.get("audio_latent") is not None]
                    mc["minimax_payload"] = mp_obj._copy_with(new_payload) if hasattr(mp_obj, "_copy_with") else comfy.conds.CONDConstant(new_payload)
            nc["model_conds"] = mc
            new_list.append(nc)
        cropped_outer.append(new_list)
    return cropped_outer


def patch_minimax_h3_spatial_tiles(model: Any, tile_width: int = 768, tile_height: int = 768, overlap_ratio: float = 0.25, min_tile_size: int = 256, blend_profile: str = "cosine") -> Any:
    """Patch a MiniMax H3 model to evaluate overlapping 2D spatial tiles per denoising step."""
    profile = str(blend_profile or "cosine").strip().lower()
    if profile not in H3_SPATIAL_BLEND_PROFILES:
        raise ValueError(f"Unsupported spatial blend_profile {blend_profile!r}; choose from {H3_SPATIAL_BLEND_PROFILES}.")

    tw = _h3_px_to_lat_even(tile_width)
    th = _h3_px_to_lat_even(tile_height)
    ol_w = min(tw - 2, _h3_snap_lat_even(tw * float(overlap_ratio)))
    ol_h = min(th - 2, _h3_snap_lat_even(th * float(overlap_ratio)))
    mt = min(_h3_px_to_lat_even(min_tile_size), th, tw) if int(min_tile_size) > 0 else 0

    def _spatial_tile_calc_cond_batch(executor, inner_model, conds, x_in, timestep, model_options):
        latent_shapes = _find_conds_latent_shapes(conds)
        is_packed_av = latent_shapes is not None and len(latent_shapes) > 1
        if is_packed_av:
            streams = comfy.utils.unpack_latents(x_in, latent_shapes)
            video = streams[0]
            extra_streams = list(streams[1:])
        elif torch.is_tensor(x_in) and x_in.ndim == 5:
            video = x_in
            extra_streams = []
        else:
            return executor(inner_model, conds, x_in, timestep, model_options)

        if video.ndim != 5:
            return executor(inner_model, conds, x_in, timestep, model_options)

        b_sz, c_sz, t_len, h_full, w_full = video.shape
        rows, trows, top_ovl, bottom_ovl = compute_h3_spatial_tile_axis(h_full, th, ol_h, mt)
        cols, tcols, left_ovl, right_ovl = compute_h3_spatial_tile_axis(w_full, tw, ol_w, mt)
        if len(rows) == 1 and len(cols) == 1:
            return executor(inner_model, conds, x_in, timestep, model_options)

        accum_device = comfy.model_management.intermediate_device()
        num_branches = len(conds)
        video_acc = [torch.zeros_like(video, device=accum_device, dtype=torch.float32) for _ in range(num_branches)]
        video_w_acc = torch.zeros((1, 1, 1, h_full, w_full), device=accum_device, dtype=torch.float32)
        extra_acc = [[torch.zeros_like(s, device=accum_device, dtype=torch.float32) for s in extra_streams] for _ in range(num_branches)]
        extra_w_sum = 0.0

        orig_model_shapes = getattr(inner_model, "latent_shapes", None)
        try:
            for ri, r0 in enumerate(rows):
                tr = trows[ri]
                for cj, c0 in enumerate(cols):
                    tc = tcols[cj]
                    v_tile = video[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
                    if is_packed_av:
                        tile_x_in, tile_shapes = comfy.utils.pack_latents([v_tile, *extra_streams])
                    else:
                        tile_x_in = v_tile
                        tile_shapes = None

                    tile_conds = _crop_h3_conds_for_spatial_tile(conds, h_full, w_full, r0, c0, tr, tc, tile_shapes)
                    tile_opts = dict(model_options)
                    t_opts = dict(tile_opts.get("transformer_options", {}))
                    t_opts["uc_spatial_tile"] = (ri, cj, r0, c0, tr, tc)
                    tile_opts["transformer_options"] = t_opts

                    tile_outs = executor(inner_model, tile_conds, tile_x_in, timestep, tile_opts)
                    w_2d = build_h3_spatial_tile_weight(tr, tc, top_ovl[ri], bottom_ovl[ri], left_ovl[cj], right_ovl[cj], profile, accum_device, torch.float32)
                    video_w_acc[:, :, :, r0:r0 + tr, c0:c0 + tc] += w_2d
                    area_w = float(tr * tc)
                    extra_w_sum += area_w

                    for bi in range(num_branches):
                        out_b = tile_outs[bi]
                        if is_packed_av:
                            unpacked_b = comfy.utils.unpack_latents(out_b, tile_shapes)
                            v_out = unpacked_b[0]
                            for si, s_out in enumerate(unpacked_b[1:]):
                                extra_acc[bi][si].add_(s_out.to(device=accum_device, dtype=torch.float32), alpha=area_w)
                        else:
                            v_out = out_b
                        video_acc[bi][:, :, :, r0:r0 + tr, c0:c0 + tc] += v_out.to(device=accum_device, dtype=torch.float32) * w_2d
        finally:
            if orig_model_shapes is not None:
                inner_model.latent_shapes = orig_model_shapes

        inv_vw = 1.0 / video_w_acc.clamp_min(1e-6)
        inv_aw = 1.0 / max(extra_w_sum, 1e-6)
        final_branches: list[torch.Tensor] = []
        for bi in range(num_branches):
            fused_v = (video_acc[bi] * inv_vw).to(device=video.device, dtype=video.dtype)
            if is_packed_av:
                fused_extras = [(acc * inv_aw).to(device=orig.device, dtype=orig.dtype) for acc, orig in zip(extra_acc[bi], extra_streams)]
                packed_out, _ = comfy.utils.pack_latents([fused_v, *fused_extras])
                final_branches.append(packed_out)
            else:
                final_branches.append(fused_v)
        return final_branches

    patched = model.clone()
    wrapper_type = comfy.patcher_extension.WrappersMP.CALC_COND_BATCH
    patched.remove_wrappers_with_key(wrapper_type, MINIMAX_H3_SPATIAL_TILE_WRAPPER_KEY)
    patched.add_wrapper_with_key(wrapper_type, MINIMAX_H3_SPATIAL_TILE_WRAPPER_KEY, _spatial_tile_calc_cond_batch)
    return patched


MINIMAX_H3_REF_PRUNE_WRAPPER_KEY = "uc_minimax_h3_ref_token_prune"
_H3_REF_LORA_QKV = (("attn.to_q", "q_up"), ("attn.to_k", "k_up"), ("attn.to_v", "v_up"))
_H3_REF_LORA_DIFFUSERS_PAIRS = {
    "attn.to_out.0": ("out_down", "out_up"),
    "ff.net.0.proj": ("fc1_down", "fc1_up"),
    "ff.net.2": ("fc2_down", "fc2_up"),
}
_H3_REF_LORA_COMFY_PAIRS = {
    "attn.qkv_proj": ("qkv_full_down", "qkv_full_up"),
    "attn.out_proj": ("out_down", "out_up"),
    "mlp.fc1": ("fc1_down", "fc1_up"),
    "mlp.fc2": ("fc2_down", "fc2_up"),
}
_H3_REF_LORA_FACTOR_RE = re.compile(r"^(?:base_model\.model\.)?(?:transformer\.|diffusion_model\.)?(?:transformer_blocks|blocks)\.(?P<block>\d+)\.(?P<tail>.+?)\.(?:lora_(?P<ab>[AB])|lora[._](?P<word>down|up))(?:\.default)?(?:\.weight)?$")
_H3_REF_LORA_ALPHA_RE = re.compile(r"^(?:base_model\.model\.)?(?:transformer\.|diffusion_model\.)?(?:transformer_blocks|blocks)\.(?P<block>\d+)\.(?P<tail>.+?)\.alpha$")


def _supports_preferred_attention() -> bool:
    try:
        return "preferred_attention" in inspect.signature(comfy.ldm.modules.attention.optimized_attention).parameters
    except (AttributeError, TypeError, ValueError):
        return hasattr(comfy.ldm.modules.attention, "ComfyAttention")


_H3_SUPPORTS_PREFERRED_ATTN = _supports_preferred_attention()


class MiniMaxH3RefRowLoRA(torch.nn.Module):
    """Reference-row-only LoRA for MiniMax H3 DiT blocks using ComfyUI cast-aware linear layers."""

    def __init__(self, shapes: list[dict[str, tuple[int, int]]], meta: list[dict[str, Any]], dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        import comfy.ops

        ops = comfy.ops.manual_cast
        self.blocks = torch.nn.ModuleList()
        for layer_shapes in shapes:
            mod = torch.nn.ModuleDict()
            for name, (out_f, in_f) in layer_shapes.items():
                mod[name] = ops.Linear(in_f, out_f, bias=False, device="meta", dtype=dtype)
            self.blocks.append(mod)
        self.meta = meta
        self.train(False)

    def bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


def _resolve_h3_ref_lora_scale(meta_alpha: float | None, layer_alpha: torch.Tensor | None, rank: int, strength: float) -> float:
    if layer_alpha is not None and torch.is_tensor(layer_alpha) and layer_alpha.numel() > 0:
        alpha = float(layer_alpha.detach().float().flatten()[0].item())
    elif meta_alpha is not None and meta_alpha > 0.0:
        alpha = meta_alpha
    else:
        alpha = float(rank)
    return (alpha / max(1, int(rank))) * float(strength)


def load_minimax_h3_ref_row_lora(
    path: str,
    strength: float,
    num_blocks: int,
    load_device: Any = None,
    offload_device: Any = None,
) -> tuple[MiniMaxH3RefRowLoRA, Any, dict[str, str]]:
    """Stream a Diffusers or ComfyUI MiniMax H3 LoRA via UnifiedEfficientLoader into a ref-row-only ModelPatcher."""
    from unifiedefficientloader import MemoryEfficientSafeOpen

    handler = MemoryEfficientSafeOpen(path, low_memory=True)
    try:
        file_meta = {str(k): str(v) for k, v in (handler.metadata() or {}).items()}
        raw_alpha = file_meta.get("lora_alpha")
        meta_alpha = float(raw_alpha) if raw_alpha not in (None, "", "0", "0.0") else None

        by_block: dict[int, dict[str, dict[str, str]]] = {}
        alphas_by_block: dict[int, dict[str, str]] = {}
        for key in handler.keys():
            m = _H3_REF_LORA_FACTOR_RE.fullmatch(key)
            if m:
                blk_idx = int(m.group("block"))
                if 0 <= blk_idx < num_blocks:
                    tail = m.group("tail")
                    factor = m.group("ab") or ("A" if m.group("word") == "down" else "B")
                    by_block.setdefault(blk_idx, {}).setdefault(tail, {})[factor] = key
                continue
            am = _H3_REF_LORA_ALPHA_RE.fullmatch(key)
            if am:
                blk_idx = int(am.group("block"))
                if 0 <= blk_idx < num_blocks:
                    alphas_by_block.setdefault(blk_idx, {})[am.group("tail")] = key

        if not by_block:
            raise ValueError(f"LoRA '{os.path.basename(path)}' contains no compatible MiniMax H3 block keys.")

        shapes: list[dict[str, tuple[int, int]]] = []
        meta: list[dict[str, Any]] = []
        sd: dict[str, torch.Tensor] = {}

        for blk_idx in range(num_blocks):
            blk_tails = by_block.get(blk_idx, {})
            blk_alphas = alphas_by_block.get(blk_idx, {})
            if not blk_tails:
                shapes.append({})
                meta.append({})
                continue

            needed_keys: list[str] = []
            for tail, pair in blk_tails.items():
                if "A" in pair and "B" in pair:
                    needed_keys.append(pair["A"])
                    needed_keys.append(pair["B"])
                    if tail in blk_alphas:
                        needed_keys.append(blk_alphas[tail])

            loaded: dict[str, torch.Tensor] = {}
            if needed_keys:
                stream = handler.async_stream(needed_keys, batch_size=1, prefetch_batches=1, pin_memory=False)
                try:
                    for batch in stream:
                        for k, tensor in batch:
                            try:
                                loaded[k] = tensor.to(dtype=torch.bfloat16).cpu().contiguous() if tensor.ndim == 2 else tensor.detach().cpu()
                            finally:
                                handler.mark_processed(k)
                finally:
                    stream.close()

            w: dict[str, torch.Tensor] = {}
            m_blk: dict[str, Any] = {}

            def _get_pair(t_name: str) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
                pair = blk_tails.get(t_name)
                if not pair or "A" not in pair or "B" not in pair:
                    return None, None, None
                a_t = loaded.get(pair["A"])
                b_t = loaded.get(pair["B"])
                alp_t = loaded.get(blk_alphas[t_name]) if t_name in blk_alphas else None
                return a_t, b_t, alp_t

            # Diffusers split Q/K/V LoRA
            qkv_present = []
            for slice_idx, (t_name, up_name) in enumerate(_H3_REF_LORA_QKV):
                a_t, b_t, alp_t = _get_pair(t_name)
                if a_t is not None and b_t is not None:
                    qkv_present.append((slice_idx, up_name, a_t, b_t, alp_t))
            if qkv_present:
                w["qkv_down"] = torch.cat([a_t for _, _, a_t, _, _ in qkv_present], dim=0).contiguous()
                m_blk["qkv"] = []
                for slice_idx, up_name, a_t, b_t, alp_t in qkv_present:
                    w[up_name] = b_t
                    rank = int(a_t.shape[0])
                    m_blk["qkv"].append((slice_idx, up_name, _resolve_h3_ref_lora_scale(meta_alpha, alp_t, rank, strength), rank))

            # Diffusers direct pairs (with SwiGLU [value; gate] -> ComfyUI [gate; value] swap on ff.net.0.proj)
            for t_name, (down_name, up_name) in _H3_REF_LORA_DIFFUSERS_PAIRS.items():
                a_t, b_t, alp_t = _get_pair(t_name)
                if a_t is None or b_t is None:
                    continue
                if t_name == "ff.net.0.proj":
                    half = b_t.shape[0] // 2
                    b_t = torch.cat([b_t[half:], b_t[:half]], dim=0).contiguous()
                w[down_name] = a_t
                w[up_name] = b_t
                m_blk[down_name] = _resolve_h3_ref_lora_scale(meta_alpha, alp_t, int(a_t.shape[0]), strength)

            # ComfyUI native pairs (when a pre-converted LoRA is provided): match comfy/lora.py by using per-layer .alpha only, never Diffusers header lora_alpha against block-diagonal fused QKV rank.
            for t_name, (down_name, up_name) in _H3_REF_LORA_COMFY_PAIRS.items():
                if down_name in w or (down_name == "qkv_full_down" and "qkv" in m_blk):
                    continue
                a_t, b_t, alp_t = _get_pair(t_name)
                if a_t is None or b_t is None:
                    continue
                w[down_name] = a_t
                w[up_name] = b_t
                m_blk[down_name] = _resolve_h3_ref_lora_scale(None, alp_t, int(a_t.shape[0]), strength)

            shapes.append({k: (int(v.shape[0]), int(v.shape[1])) for k, v in w.items()})
            meta.append(m_blk)
            for k, v in w.items():
                sd[f"blocks.{blk_idx}.{k}.weight"] = v
            loaded.clear()
    finally:
        handler.close()

    module = MiniMaxH3RefRowLoRA(shapes, meta)
    module.load_state_dict(sd, assign=True)
    sd.clear()
    resolved_load_device = load_device if load_device is not None else comfy.model_management.get_torch_device()
    resolved_offload_device = offload_device if offload_device is not None else comfy.model_management.unet_offload_device()
    module.device = resolved_offload_device
    patcher_cls = getattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher)
    patcher = patcher_cls(
        module,
        load_device=resolved_load_device,
        offload_device=resolved_offload_device,
    )
    return module, patcher, file_meta


def _h3_ref_row_spans(layout: Any) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for a, b, kind in layout.segments:
        if kind != "ref_img" or b <= a:
            continue
        if spans and spans[-1][1] == a:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


def _h3_ref_lora_apply(x: torch.Tensor, down: torch.nn.Module, up: torch.nn.Module, scale: float) -> torch.Tensor:
    return up(down(x)).mul_(scale)


def _h3_ref_row_attention(attn: Any, x: torch.Tensor, rope_freqs: torch.Tensor | None, transformer_options: dict[str, Any], spans: list[tuple[int, int]], active_loras: Sequence[tuple[Any, dict[str, Any]]]) -> torch.Tensor:
    import comfy.quant_ops

    s = x.shape[0]
    inner = attn.heads * attn.head_dim
    qkv = attn.qkv_proj(x)
    for lw, lm in active_loras:
        if "qkv" in lm:
            for a, b in spans:
                d = lw["qkv_down"](x[a:b])
                off = 0
                for slice_idx, up_name, scale, rank in lm["qkv"]:
                    qkv[a:b, slice_idx * inner:(slice_idx + 1) * inner] += lw[up_name](d[:, off:off + rank]).mul_(scale)
                    off += rank
        elif "qkv_full_down" in lm:
            for a, b in spans:
                qkv[a:b] += _h3_ref_lora_apply(x[a:b], lw["qkv_full_down"], lw["qkv_full_up"], lm["qkv_full_down"])

    q, k, v = qkv.split(inner, dim=-1)
    v = v.view(s, attn.heads, attn.head_dim)
    if rope_freqs is not None:
        q = q.view(1, s, attn.heads, attn.head_dim)
        k = k.view(1, s, attn.heads, attn.head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
        rot = rope_freqs.shape[-3] * 2
        comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        q, k = q[0], k[0]
    else:
        q = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
        k = attn.k_norm(k.view(s, attn.heads, attn.head_dim))

    q = comfy.ldm.modules.attention.AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
    k = comfy.ldm.modules.attention.AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
    v = comfy.ldm.modules.attention.AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
    extra: dict[str, Any] = {}
    if _H3_SUPPORTS_PREFERRED_ATTN:
        extra["preferred_attention"] = getattr(attn, "comfy_attention", None)
    o = comfy.ldm.modules.attention.optimized_attention(q, k, v, attn.heads, mask=None, skip_reshape=True, transformer_options=transformer_options, **extra).squeeze(0)
    out = attn.out_proj(o)
    for lw, lm in active_loras:
        if "out_down" in lm:
            for a, b in spans:
                out[a:b] += _h3_ref_lora_apply(o[a:b], lw["out_down"], lw["out_up"], lm["out_down"])
    return out


def _h3_ref_row_mlp(mlp: Any, h: torch.Tensor, spans: list[tuple[int, int]], active_loras: Sequence[tuple[Any, dict[str, Any]]]) -> torch.Tensor:
    import comfy.ops

    h1 = mlp.fc1(h)
    for lw, lm in active_loras:
        if "fc1_down" in lm:
            for a, b in spans:
                h1[a:b] += _h3_ref_lora_apply(h[a:b], lw["fc1_down"], lw["fc1_up"], lm["fc1_down"])
    acts = []
    if any("fc2_down" in lm for _, lm in active_loras):
        for a, b in spans:
            gate, value = h1[a:b].chunk(2, dim=-1)
            acts.append(F.silu(gate).mul_(value))
    out = comfy.ops.linear_input_act(mlp.fc2, h1, "swiglu")
    if acts:
        for lw, lm in active_loras:
            if "fc2_down" in lm:
                for (a, b), act in zip(spans, acts):
                    out[a:b] += _h3_ref_lora_apply(act, lw["fc2_down"], lw["fc2_up"], lm["fc2_down"])
    return out


class _MiniMaxH3RefRowBlockPatch:
    """Reversible double_block replacement applying one or more stacked ref-row-only LoRAs to ref_img segments."""

    def __init__(self, loras: Sequence[MiniMaxH3RefRowLoRA] | MiniMaxH3RefRowLoRA, patchers: Sequence[Any] | Any, index: int, expose_model: bool = False, prev_patch: Any = None) -> None:
        self.loras: tuple[MiniMaxH3RefRowLoRA, ...] = tuple(loras) if isinstance(loras, (list, tuple)) else (loras, )
        self.patchers: tuple[Any, ...] = tuple(patchers) if isinstance(patchers, (list, tuple)) else (() if patchers is None else (patchers, ))
        self.index = index
        self.expose_model = bool(expose_model)
        self.prev_patch = prev_patch

    @property
    def lora(self) -> MiniMaxH3RefRowLoRA:
        return self.loras[-1]

    @property
    def patcher(self) -> Any:
        return self.patchers[-1] if self.patchers else None

    def models(self) -> list[Any]:
        return list(self.patchers) if self.expose_model else []

    def to(self, device_or_dtype: Any) -> _MiniMaxH3RefRowBlockPatch:
        return self

    def _run_ref_block(self, args: dict[str, Any], extra: dict[str, Any]) -> dict[str, torch.Tensor]:
        x = args["img"]
        layout = args["layout"]
        spans = _h3_ref_row_spans(layout)
        active_loras = [(lora.blocks[self.index], lora.meta[self.index]) for lora in self.loras if lora.meta[self.index]] if spans else []
        if not active_loras:
            return extra["original_block"](args)
        to = args["transformer_options"]
        block = extra.get("block") or to["uc_h3_ref_prune_blocks"][self.index]
        t_emb, mod_segments, rope_freqs = args["t_emb"], args["mod_segments"], args["rope_freqs"]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
        h = minimax_model._mod_scale_shift(block.norm1(x), shift_msa, scale_msa, mod_segments)
        custom_attn = args.get("attention")
        has_attn_lora = any("qkv" in lm or "qkv_full_down" in lm or "out_down" in lm for _, lm in active_loras)
        is_spark_chunked = bool(getattr(custom_attn, "_uc_spark_h3_chunked_attn", False))
        if custom_attn is not None and (not is_spark_chunked or not has_attn_lora):
            attn_out = custom_attn(h, rope_freqs=rope_freqs, transformer_options=to)
        else:
            attn_to = {**to, "block_index": self.index} if "block_index" not in to else to
            attn_out = _h3_ref_row_attention(block.attn, h, rope_freqs, attn_to, spans, active_loras)
        x = minimax_model._mod_gate(x, gate_msa, attn_out, mod_segments)
        h = minimax_model._mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments)
        return {"img": minimax_model._mod_gate(x, gate_mlp, _h3_ref_row_mlp(block.mlp, h, spans, active_loras), mod_segments)}

    def __call__(self, args: dict[str, Any], extra: dict[str, Any]) -> dict[str, torch.Tensor]:
        if self.prev_patch is not None:
            return self.prev_patch(args, {**extra, "original_block": lambda inner_args: self._run_ref_block(inner_args, extra)})
        return self._run_ref_block(args, extra)


def _sync_h3_ref_row_lora_on_clone(_src_mp: Any, dst_mp: Any) -> None:
    """Rebind cloned double_block ref-row LoRA patchers to dst_mp.additional_models so load_models_gpu never registers duplicate LoadedModel entries."""
    cloned_patchers = tuple(getattr(dst_mp, "additional_models", {}).get("uc_h3_ref_row_lora", ()))
    if not cloned_patchers:
        return

    def _rebind(cur: Any) -> Any:
        if isinstance(cur, _MiniMaxH3RefRowBlockPatch):
            return _MiniMaxH3RefRowBlockPatch(cur.loras, cloned_patchers, cur.index, expose_model=cur.expose_model, prev_patch=cur.prev_patch)
        if getattr(cur, "_uc_spark_h3_block_patch", False):
            inner = getattr(cur, "_uc_spark_h3_prev_patch", None)
            rebound_inner = _rebind(inner)
            if rebound_inner is not inner and hasattr(cur, "_uc_spark_h3_rebind"):
                return cur._uc_spark_h3_rebind(rebound_inner)
        return cur

    dit_replaces = getattr(dst_mp, "model_options", {}).get("transformer_options", {}).get("patches_replace", {}).get("dit")
    if isinstance(dit_replaces, dict):
        for key, cur in list(dit_replaces.items()):
            if isinstance(key, tuple) and len(key) == 2 and key[0] == "double_block":
                rebound = _rebind(cur)
                if rebound is not cur:
                    dit_replaces[key] = rebound
    fake_replaces = getattr(dst_mp, "replaces", None)
    if isinstance(fake_replaces, dict):
        for key, cur in list(fake_replaces.items()):
            if isinstance(key, tuple) and len(key) == 3 and key[0] == "dit" and key[1] == "double_block":
                rebound = _rebind(cur)
                if rebound is not cur:
                    fake_replaces[key] = rebound


class _PrunedPackedLayout:
    """PackedLayout-compatible view containing only kept tokens at their original 3D RoPE coordinates."""


def _extract_h3_ref_prune_info(payload: dict[str, Any]) -> tuple[torch.Tensor | None, list[torch.Tensor | None]] | None:
    refs = payload.get("refs") or []
    visual_refs = [r for r in refs if r.get("kind") in ("image", "video", "video_audio")]
    infos = [r.get("uc_ref_prune") for r in visual_refs]
    text_rows = payload.get("uc_ref_prune_text_rows")
    if text_rows is None:
        text_rows = next((i.get("text_rows") for i in infos if isinstance(i, dict) and i.get("text_rows") is not None), None)
    keeps = [None if not isinstance(i, dict) else i.get("keep") for i in infos]
    if text_rows is None and all(k is None for k in keeps):
        return None
    return text_rows, keeps


def build_pruned_minimax_h3_layout(
    text_len_kept: int,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    audio_t: int,
    keyframes: Any,
    refs: Any,
    text_rows: torch.Tensor | None,
    ref_keeps: list[torch.Tensor | None],
) -> _PrunedPackedLayout:
    """Build a pruned MiniMax H3 PackedLayout retaining original 3D RoPE coordinates for all kept tokens.

    Contract: `lay.signature[0]` and the `"text"` segment span must both equal `text_len_kept`.
    If `text_rows` kept count disagrees with `text_len_kept`, falls back to sequential text RoPE
    (`text_rows = None`) so `_embed_and_pack` never fails with a tensor size mismatch.
    """
    if text_rows is not None:
        tr_check = text_rows.to(torch.bool).reshape(-1)
        kept_count = int(tr_check.sum().item())
        if kept_count != int(text_len_kept):
            logging.warning(
                "[MiniMax H3 Ref Prune] Ignoring stale uc_ref_prune_text_rows (kept=%d != context_len=%d); falling back to sequential text RoPE.",
                kept_count,
                int(text_len_kept),
            )
            text_rows = None

    full_text = text_len_kept if text_rows is None else int(text_rows.numel())
    full = minimax_model.PackedLayout(full_text, latent_t, lat_h, lat_w, audio_t, keyframes=keyframes, refs=refs)
    keep = torch.ones(full.seq_len, dtype=torch.bool)
    segments: list[tuple[str, int]] = []
    ref_i = 0
    for a, b, kind in full.segments:
        if kind == "text" and text_rows is not None:
            tr = text_rows.to(torch.bool).reshape(-1)
            if tr.numel() != b - a:
                raise ValueError(f"Pruned text row mask length {tr.numel()} does not match full text segment length {b - a}.")
            keep[a:b] = tr
        elif kind == "ref_img":
            k = ref_keeps[ref_i] if ref_i < len(ref_keeps) else None
            ref_i += 1
            if k is not None:
                flat_k = k.to(torch.bool).reshape(-1)
                if flat_k.numel() != b - a:
                    raise ValueError(f"Reference keep mask has {flat_k.numel()} tokens for a reference segment of {b - a} tokens.")
                keep[a:b] = flat_k
        segments.append((kind, int(keep[a:b].sum().item())))

    lay = _PrunedPackedLayout()
    lay.seq_len = int(keep.sum().item())
    lay.position_ids = full.position_ids[keep]
    img_keep = keep[full.img_pos]
    aud_keep = keep[full.audio_pos]
    new_index = torch.cumsum(keep.long(), dim=0) - 1
    lay.img_pos = new_index[full.img_pos[img_keep]]
    lay.img_update = full.img_update[img_keep]
    lay.audio_pos = new_index[full.audio_pos[aud_keep]]
    lay.audio_update = full.audio_update[aud_keep]
    lay.signature = (text_len_kept, latent_t, lat_h, lat_w, audio_t)
    off = 0
    seg_abs: list[tuple[int, int, str]] = []
    for kind, n in segments:
        seg_abs.append((off, off + n, kind))
        off += n
    lay.segments = seg_abs
    lay.full_seq_len = full.seq_len
    lay.cond_keep = img_keep[~full.img_update]
    return lay


class _MiniMaxH3RefLoraBlocksWrapper:
    """Expose MiniMax H3 transformer blocks to chained ref-row double_block patches."""

    def __call__(self, executor, x, timestep, context, transformer_options, **kwargs):
        options = dict(transformer_options or {})
        options["uc_h3_ref_prune_blocks"] = executor.class_obj.blocks
        return executor(x, timestep, context, options, **kwargs)


def is_minimax_h3_ref_row_lora(path: str, num_blocks: int) -> bool:
    """Zero-allocation safetensors header check detecting MiniMax H3 reference-row-only LoRAs."""
    if not path or not str(path).lower().endswith(".safetensors") or int(num_blocks) <= 0:
        return False
    from unifiedefficientloader import MemoryEfficientSafeOpen

    try:
        handler = MemoryEfficientSafeOpen(path, low_memory=True)
    except Exception as exc:
        logging.warning("[UtilsCollection MiniMax H3 Ref-Row LoRA] Failed to probe safetensors header for '%s': %s", path, exc)
        return False
    try:
        file_meta = handler.metadata() or {}
        has_h3_block = False
        last_block = int(num_blocks) - 1
        last_qkv: set[str] = set()
        for key in handler.keys():
            m = _H3_REF_LORA_FACTOR_RE.fullmatch(key)
            if not m:
                continue
            blk_idx = int(m.group("block"))
            if 0 <= blk_idx < num_blocks:
                has_h3_block = True
                if blk_idx == last_block:
                    tail = m.group("tail")
                    if tail in ("attn.to_q", "attn.to_k", "attn.to_v"):
                        last_qkv.add(tail)
        if not has_h3_block:
            return False
        if "gazer" in file_meta or "vlm_drop" in file_meta:
            return True
        # Final block having K/V without Q is a distinctive signature of reference-row-only MiniMax H3 LoRAs.
        return ("attn.to_k" in last_qkv and "attn.to_v" in last_qkv and "attn.to_q" not in last_qkv)
    finally:
        handler.close()


def apply_minimax_h3_ref_row_lora(model: Any, path: str, strength: float, *, block_filter: set[int] | None = None, whitelist: bool = True) -> Any:
    """Attach a MiniMax H3 reference-row-only LoRA to a cloned ModelPatcher via native Core lifecycles."""
    if float(strength) == 0.0:
        return model
    patched = model.clone()
    diffusion_model = patched.get_model_object("diffusion_model") if hasattr(patched, "get_model_object") else patched.model.diffusion_model
    if not hasattr(diffusion_model, "blocks") or not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError(f"MiniMax H3 reference-row LoRA requires a MiniMax H3 diffusion model; received {type(diffusion_model).__name__}.")

    lora_mod, lora_patcher, meta = load_minimax_h3_ref_row_lora(
        path,
        float(strength),
        len(diffusion_model.blocks),
        load_device=getattr(patched, "load_device", None),
        offload_device=getattr(patched, "offload_device", None),
    )
    if block_filter:
        for blk_idx in range(len(diffusion_model.blocks)):
            matched = blk_idx in block_filter
            if (whitelist and not matched) or (not whitelist and matched):
                lora_mod.meta[blk_idx] = {}

    existing_patchers = list(getattr(patched, "additional_models", {}).get("uc_h3_ref_row_lora", ()))
    has_new_blocks = any(bool(m) for m in lora_mod.meta)
    all_patchers = [*existing_patchers, lora_patcher] if has_new_blocks else existing_patchers
    if all_patchers and hasattr(patched, "set_additional_models"):
        patched.set_additional_models("uc_h3_ref_row_lora", all_patchers)
    if all_patchers and hasattr(patched, "add_callback_with_key") and hasattr(comfy.patcher_extension, "CallbacksMP"):
        if hasattr(patched, "remove_callbacks_with_key"):
            patched.remove_callbacks_with_key(comfy.patcher_extension.CallbacksMP.ON_CLONE, "uc_h3_ref_row_lora")
        elif isinstance(getattr(patched, "callbacks", None), dict):
            patched.callbacks.get(comfy.patcher_extension.CallbacksMP.ON_CLONE, {}).pop("uc_h3_ref_row_lora", None)
        patched.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLONE, "uc_h3_ref_row_lora", _sync_h3_ref_row_lora_on_clone)

    exposed = False
    active_blocks = 0
    total_active_blocks = 0
    for blk_idx in range(len(diffusion_model.blocks)):
        has_curr = bool(lora_mod.meta[blk_idx])
        if has_curr:
            active_blocks += 1
        prev = _get_dit_double_block_patch(patched, blk_idx)
        spark_outer = None
        existing_lora_patch: _MiniMaxH3RefRowBlockPatch | None = None
        underlying_prev = prev
        if isinstance(prev, _MiniMaxH3RefRowBlockPatch):
            existing_lora_patch = prev
            underlying_prev = prev.prev_patch
        elif getattr(prev, "_uc_spark_h3_block_patch", False) and isinstance(getattr(prev, "_uc_spark_h3_prev_patch", None), _MiniMaxH3RefRowBlockPatch):
            spark_outer = prev
            existing_lora_patch = prev._uc_spark_h3_prev_patch
            underlying_prev = existing_lora_patch.prev_patch

        merged_loras = list(existing_lora_patch.loras) if existing_lora_patch is not None else []
        if has_curr:
            merged_loras.append(lora_mod)
        if not merged_loras:
            continue

        total_active_blocks += 1
        new_patch: Any = _MiniMaxH3RefRowBlockPatch(merged_loras, all_patchers, blk_idx, expose_model=(not exposed), prev_patch=underlying_prev)
        exposed = True
        if spark_outer is not None and hasattr(spark_outer, "_uc_spark_h3_rebind"):
            new_patch = spark_outer._uc_spark_h3_rebind(new_patch)
        patched.set_model_patch_replace(
            new_patch,
            "dit",
            "double_block",
            blk_idx,
        )

    wrapper_key = f"{MINIMAX_H3_REF_PRUNE_WRAPPER_KEY}_lora_blocks"
    if hasattr(patched, "remove_wrappers_with_key"):
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, wrapper_key)
    if total_active_blocks > 0:
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, wrapper_key, _MiniMaxH3RefLoraBlocksWrapper())
    logging.info(
        "[UtilsCollection MiniMax H3 Ref-Row LoRA] Loaded '%s' (%d active blocks, %.1f MiB bf16, vlm_drop=%s).",
        os.path.basename(path),
        active_blocks,
        lora_mod.bytes() / (1024.0 * 1024.0),
        meta.get("vlm_drop", "unspecified"),
    )
    return patched


def _log_h3_sampler_token_pruning(payload: dict[str, Any], text_rows: torch.Tensor | None, keeps: list[torch.Tensor | None], lay: _PrunedPackedLayout) -> None:
    visual_refs = [r for r in (payload.get("refs") or ()) if isinstance(r, dict) and r.get("kind") in ("image", "video", "video_audio")]
    lat_stats: dict[str, list[int]] = {"image": [0, 0, 0], "video": [0, 0, 0]}
    vlm_stats = next((r["uc_ref_prune"].get("vlm_stats") for r in visual_refs if isinstance(r.get("uc_ref_prune"), dict) and isinstance(r["uc_ref_prune"].get("vlm_stats"), dict)), None)
    if not isinstance(vlm_stats, dict) and isinstance(payload.get("uc_ref_prune_vlm_stats"), dict):
        vlm_stats = payload.get("uc_ref_prune_vlm_stats")
    for ref_blk, k in zip(visual_refs, keeps):
        bucket = "image" if ref_blk.get("kind") == "image" else "video"
        if torch.is_tensor(k):
            lat_stats[bucket][0] += int(k.numel())
            lat_stats[bucket][1] += int(k.sum().item())
            lat_stats[bucket][2] += 1
    vlm_active = torch.is_tensor(text_rows)
    lat_in = lat_stats["image"][0] + lat_stats["video"][0]
    lat_kept = lat_stats["image"][1] + lat_stats["video"][1]
    lat_active = lat_in > 0
    if not vlm_active and not lat_active:
        return
    media_kinds: list[str] = []
    for kind in ("image", "video"):
        vlm_cnt = int(vlm_stats.get(kind, (0, 0, 0))[2]) if isinstance(vlm_stats, dict) else 0
        if vlm_cnt > 0 or lat_stats[kind][2] > 0:
            media_kinds.append(kind)
    if not media_kinds and vlm_active:
        for ref_blk in visual_refs:
            bucket = "image" if ref_blk.get("kind") == "image" else "video"
            if bucket not in media_kinds:
                media_kinds.append(bucket)
    media_str = "+".join(media_kinds) if media_kinds else "visual"
    target_str = "VLM+latent" if (vlm_active and lat_active) else ("VLM" if vlm_active else "latent")

    def _fmt(t_in: int, t_kept: int) -> str:
        pruned = t_in - t_kept
        pct = (100.0 * pruned / t_in) if t_in > 0 else 0.0
        return f"{t_in} -> {t_kept} (-{pruned}, {pct:.1f}%)"

    parts: list[str] = []
    if lat_active:
        sub = [f"{k}[{lat_stats[k][2]}] {lat_stats[k][0]}->{lat_stats[k][1]}" for k in ("image", "video") if lat_stats[k][2] > 0]
        parts.append(f"ref_latent {_fmt(lat_in, lat_kept)} ({', '.join(sub)})")
    if vlm_active:
        parts.append(f"VLM text_seg {_fmt(int(text_rows.numel()), int(text_rows.sum().item()))}")
    parts.append(f"total H3 seq {_fmt(int(lay.full_seq_len), int(lay.seq_len))}")
    logging.info("[UC MiniMax H3 Prune] Sampler layout (target=%s, media=%s): %s", target_str, media_str, " | ".join(parts))


def _extract_h3_layout_dims(x: Any, context: Any, prior_sig: tuple[Any, ...] | None = None) -> tuple[int, int, int, int, int] | None:
    """Resolve (text_len, lat_t, lat_h, lat_w, audio_t) from runtime tensors or prior layout signature."""
    text_len: int | None = None
    if prior_sig is not None and len(prior_sig) >= 1:
        text_len = int(prior_sig[0])
    elif torch.is_tensor(context) and context.ndim >= 2:
        text_len = int(context.shape[1])
    if text_len is None:
        return None
    video_x = x[0] if isinstance(x, (list, tuple)) else x
    audio_x = x[1] if isinstance(x, (list, tuple)) and len(x) > 1 else None
    if torch.is_tensor(video_x) and video_x.ndim >= 5:
        lat_t = int(video_x.shape[2])
        lat_h = (int(video_x.shape[3]) + 1) // 2 * 2
        lat_w = (int(video_x.shape[4]) + 1) // 2 * 2
        audio_t = int(audio_x.shape[-1]) if audio_x is not None and torch.is_tensor(audio_x) else 0
        return (text_len, lat_t, lat_h, lat_w, audio_t)
    if prior_sig is not None and len(prior_sig) >= 5:
        return (text_len, int(prior_sig[1]), int(prior_sig[2]), int(prior_sig[3]), int(prior_sig[4]))
    return None


def _rebuild_pruned_h3_layout(payload: dict[str, Any], x: Any, context: Any, keyframes: Any, info: tuple[Any, tuple[Any, ...]] | None = None, prior_layout: Any = None) -> _PrunedPackedLayout | None:
    """Rebuild and attach pruned MiniMax H3 layout/cond_keep on payload when dimensions and prune info are available."""
    prune_info = info if info is not None else _extract_h3_ref_prune_info(payload)
    prior_sig = getattr(prior_layout, "signature", None) if prior_layout is not None else None
    dims = _extract_h3_layout_dims(x, context, prior_sig=prior_sig)
    if prune_info is None or dims is None:
        payload["layout"] = None
        return None
    text_len, lat_t, lat_h, lat_w, audio_t = dims
    text_rows, keeps = prune_info
    lay = build_pruned_minimax_h3_layout(text_len, lat_t, lat_h, lat_w, audio_t, keyframes, payload.get("refs"), text_rows, keeps)
    payload["layout"] = lay
    payload["_uc_ref_prune_cond_keep"] = lay.cond_keep
    return lay


class _MiniMaxH3RefPruneWrapper:
    """Reversible DIFFUSION_MODEL wrapper applying pruned layout and condition-row narrowing."""

    def __init__(self) -> None:
        self._layout_cache: dict[Any, tuple[_PrunedPackedLayout, Any, tuple[Any, ...]]] = {}

    def clear_cache(self) -> None:
        self._layout_cache.clear()

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        payload = minimax_payload or {}
        options = dict(transformer_options or {})

        info = _extract_h3_ref_prune_info(payload)
        if info is None:
            return executor(x, timestep, context, options, minimax_payload=minimax_payload, **kwargs)

        dims = _extract_h3_layout_dims(x, context)
        if dims is None:
            return executor(x, timestep, context, options, minimax_payload=minimax_payload, **kwargs)
        text_len, lat_t, lat_h, lat_w, audio_t = dims
        text_rows, keeps = info
        kfs_sig = tuple((kf.get("resolved_frame_index"), None if kf.get("latent") is None else tuple(kf["latent"].shape), None if kf.get("audio_latent") is None else tuple(kf["audio_latent"].shape)) for kf in (payload.get("keyframes") or ()))
        refs_sig = tuple((r.get("kind"), r.get("latent_t"), r.get("latent_h"), r.get("latent_w"), r.get("ref_audio_t")) for r in (payload.get("refs") or ()))
        keeps_sig = tuple(None if k is None else (id(k), tuple(k.shape)) for k in keeps)
        cache_key = (text_len, lat_t, lat_h, lat_w, audio_t, kfs_sig, refs_sig, None if text_rows is None else id(text_rows), keeps_sig)

        new_payload = dict(payload)
        cached = self._layout_cache.get(cache_key)
        if cached is not None and cached[1] is text_rows and len(cached[2]) == len(keeps) and all(a is b for a, b in zip(cached[2], keeps)):
            lay = cached[0]
            new_payload["layout"] = lay
            new_payload["_uc_ref_prune_cond_keep"] = lay.cond_keep
        else:
            lay = _rebuild_pruned_h3_layout(new_payload, x, context, payload.get("keyframes"), info=info)
            if lay is not None:
                if len(self._layout_cache) >= 8:
                    self._layout_cache.pop(next(iter(self._layout_cache)))
                # Retain references to the small boolean keep masks while cached so Python cannot reuse their object ids.
                self._layout_cache[cache_key] = (lay, text_rows, tuple(keeps))
                _log_h3_sampler_token_pruning(payload, text_rows, keeps, lay)

        return executor(x, timestep, context, options, minimax_payload=new_payload, **kwargs)


def _install_minimax_h3_ref_cond_rows_patch(patched: Any, diffusion_model: Any) -> None:
    """Install a reversible native ModelPatcher object patch narrowing _cond_video_rows when pruned."""
    orig = patched.get_model_object("diffusion_model._cond_video_rows") if hasattr(patched, "get_model_object") else getattr(diffusion_model, "_cond_video_rows", None)
    if orig is None or getattr(orig, "_uc_ref_prune_wrapped", False):
        return

    def _narrowed_cond_video_rows(self_dm, p, device):
        rows = orig(p, device)
        if rows is None or not isinstance(p, dict):
            return rows
        cond_keep = p.get("_uc_ref_prune_cond_keep")
        if cond_keep is None:
            return rows
        return rows[cond_keep.to(rows.device)]

    _narrowed_cond_video_rows._uc_ref_prune_wrapped = True
    patched.add_object_patch("diffusion_model._cond_video_rows", types.MethodType(_narrowed_cond_video_rows, diffusion_model))


def _install_minimax_h3_ref_extra_conds_patch(patched: Any) -> None:
    """Install a reversible native ModelPatcher object patch forwarding VLM text-row prune metadata into minimax_payload."""
    orig = patched.get_model_object("extra_conds") if hasattr(patched, "get_model_object") else getattr(getattr(patched, "model", None), "extra_conds", None)
    if orig is None or getattr(orig, "_uc_ref_prune_wrapped", False):
        return

    def _wrapped_extra_conds(self_model, **kwargs):
        out = orig(**kwargs)
        text_rows = kwargs.get("uc_ref_prune_text_rows")
        if text_rows is not None and isinstance(out, dict):
            payload_cond = out.get("minimax_payload")
            if payload_cond is not None and isinstance(getattr(payload_cond, "cond", None), dict) and hasattr(payload_cond, "_copy_with"):
                patched_payload = dict(payload_cond.cond)
                patched_payload["uc_ref_prune_text_rows"] = text_rows
                vlm_stats = kwargs.get("uc_ref_prune_vlm_stats")
                if vlm_stats is not None:
                    patched_payload["uc_ref_prune_vlm_stats"] = vlm_stats
                out["minimax_payload"] = payload_cond._copy_with(patched_payload)
        return out

    _wrapped_extra_conds._uc_ref_prune_wrapped = True
    patched.add_object_patch("extra_conds", types.MethodType(_wrapped_extra_conds, patched.model))


def patch_minimax_h3_ref_token_pruner(model: Any, enabled: bool = True) -> Any:
    """Patch a MiniMax H3 model to drop pruned reference tokens during denoising."""
    if not enabled:
        return model

    patched = model.clone()
    diffusion_model = patched.get_model_object("diffusion_model") if hasattr(patched, "get_model_object") else patched.model.diffusion_model
    if not hasattr(diffusion_model, "blocks") or not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError(f"MiniMax H3 Reference Token Pruner requires a MiniMax H3 diffusion model; received {type(diffusion_model).__name__}.")

    _install_minimax_h3_ref_cond_rows_patch(patched, diffusion_model)
    _install_minimax_h3_ref_extra_conds_patch(patched)
    wrapper = _MiniMaxH3RefPruneWrapper()
    if hasattr(patched, "remove_wrappers_with_key"):
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_REF_PRUNE_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_REF_PRUNE_WRAPPER_KEY, wrapper)
    if hasattr(patched, "add_callback_with_key"):
        patched.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, MINIMAX_H3_REF_PRUNE_WRAPPER_KEY, lambda _mp: wrapper.clear_cache())
    return patched


def _normalize_sigma(timestep: Any, sigma_min: float | None = None, sigma_max: float | None = None) -> float:
    """Normalize a raw sigma or 0..1000-scaled timestep onto [0.0, 1.0]."""
    if torch.is_tensor(timestep):
        ts = float(timestep.flatten()[0].item()) if timestep.numel() > 0 else 0.0
    else:
        ts = float(timestep)
    if sigma_min is not None and sigma_max is not None:
        high = max(sigma_max, sigma_min)
        low = min(sigma_max, sigma_min)
        if ts > 1.5 and high <= 1.05:
            current = ts / 1000.0
        elif ts <= 1.5 and high > 50.0:
            current = ts * 1000.0
        else:
            current = ts
        span = max(1e-6, high - low)
        norm = (current - low) / span
        return float(max(0.0, min(1.0, norm)))
    current = ts / 1000.0 if ts > 1.5 else ts
    return float(max(0.0, min(1.0, current)))


MINIMAX_H3_KEYFRAME_UNTIL_WRAPPER_KEY = "uc_h3_keyframe_until"


class _MiniMaxH3KeyframeUntilWrapper:
    """Reversible DIFFUSION_MODEL wrapper releasing MiniMax H3 keyframe conditioning below a sigma cutoff."""

    def __init__(self, until: float) -> None:
        self.until = float(until)

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        sigma = _normalize_sigma(timestep)
        should_release = self.until >= 1.0 or (self.until > 0.0 and sigma < self.until)
        if isinstance(minimax_payload, dict) and minimax_payload.get("keyframes") and should_release:
            refs = minimax_payload.get("refs") or []
            prior_layout = minimax_payload.get("layout")
            had_pruned_layout = isinstance(prior_layout, _PrunedPackedLayout) or (minimax_payload.get("_uc_ref_prune_cond_keep") is not None)
            new_payload = dict(minimax_payload)
            new_payload["keyframes"] = None
            new_payload["cond_video_latents"] = [r["latent"] for r in refs if "latent" in r]
            new_payload["cond_audio_latents"] = [r["audio_latent"] for r in refs if r.get("audio_latent") is not None]
            new_payload.pop("_uc_ref_prune_cond_keep", None)

            if had_pruned_layout:
                _rebuild_pruned_h3_layout(new_payload, x, context, None, prior_layout=prior_layout)
            else:
                new_payload["layout"] = None

            return executor(x, timestep, context, transformer_options, minimax_payload=new_payload, **kwargs)

        return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)


def patch_minimax_h3_keyframe_until(model: Any, until: float = 0.9) -> Any:
    """Patch a MiniMax H3 model to drop keyframe conditioning once noise drops below `until`."""
    if isinstance(until, bool):
        raise ValueError(f"MiniMax H3 Keyframe Until 'until' must be a float between 0.0 and 1.0; received {until!r}.")
    until_f = float(until)
    if not math.isfinite(until_f) or until_f < 0.0 or until_f > 1.0:
        raise ValueError(f"MiniMax H3 Keyframe Until 'until' must be between 0.0 and 1.0; received {until}.")

    diffusion_model = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else model.model.diffusion_model
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError(f"MiniMax H3 Keyframe Until requires a MiniMax H3 diffusion model; received {type(diffusion_model).__name__}.")

    patched = model.clone()
    if hasattr(patched, "remove_wrappers_with_key"):
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_KEYFRAME_UNTIL_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MINIMAX_H3_KEYFRAME_UNTIL_WRAPPER_KEY, _MiniMaxH3KeyframeUntilWrapper(until_f))
    return patched


MINIMAX_H3_STEP_INTERVAL_ADDITIONAL_KEY = "uc_h3_step_interval_heads"
MINIMAX_H3_STEP_INTERVAL_PATCH_KEY = "uc_h3_step_interval_models"
MINIMAX_H3_STEP_INTERVAL_WRAPPER_KEY = "uc_h3_step_interval_wrapper"
MINIMAX_H3_STEP_INTERVAL_CALLBACK_KEY = "uc_h3_step_interval_callbacks"
_H3_STEP_INTERVAL_FINAL_FORWARD_PATH = "diffusion_model.final_layer.forward"
_H3_STEP_INTERVAL_HEAD_KEY_RE = re.compile(r"^(?:model\.)?diffusion_model\.final_layer\.(?P<stream>video|audio)_out\.basis_proj\.(?P<part>lora_A\.weight|lora_B\.weight|lora_down\.weight|lora_up\.weight|alpha)$")


def has_minimax_h3_step_interval_keys(state_dict: dict[str, Any] | None) -> bool:
    """Return True when an in-memory LoRA state dict carries MiniMax H3 step-interval output-head factors."""
    if not isinstance(state_dict, dict):
        return False
    for key in state_dict:
        match = _H3_STEP_INTERVAL_HEAD_KEY_RE.fullmatch(key)
        if match and match.group("part") in ("lora_A.weight", "lora_down.weight"):
            return True
    return False


def is_minimax_h3_step_interval_lora(path: str) -> bool:
    """Zero-allocation safetensors header probe detecting MiniMax H3 step-interval output-head LoRAs."""
    if not path or not str(path).lower().endswith(".safetensors"):
        return False
    from unifiedefficientloader import MemoryEfficientSafeOpen

    try:
        handler = MemoryEfficientSafeOpen(str(path), low_memory=True)
    except Exception as exc:
        logging.warning("[UtilsCollection MiniMax H3 Step-Interval LoRA] Failed to probe safetensors header for '%s': %s", path, exc)
        return False
    try:
        for key in handler.keys():
            match = _H3_STEP_INTERVAL_HEAD_KEY_RE.fullmatch(key)
            if match and match.group("part") in ("lora_A.weight", "lora_down.weight"):
                return True
        return False
    finally:
        handler.close()


def _minimax_h3_step_interval_weights(sigma_lo: float, sigma_hi: float, shift: float, head_count: int) -> torch.Tensor:
    """Analytical interval average of evenly spaced raw-time piecewise-linear hat functions over [sigma_lo, sigma_hi].

    Evaluated in CPU float64 with a Taylor branch near beta=0 to avoid catastrophic cancellation,
    returning a CPU float32 [head_count] partition-of-unity weight vector (sum == 1.0).
    """
    s = float(shift)
    if s <= 0.0:
        raise ValueError(f"MiniMax H3 step-interval flow shift must be positive; received {shift}.")
    if head_count <= 1:
        return torch.ones(1, dtype=torch.float32)

    lo_f = float(sigma_lo)
    hi_f = min(float(sigma_hi), lo_f)
    denom_lo = s - (s - 1.0) * lo_f
    denom_hi = s - (s - 1.0) * hi_f
    start_val = max(0.0, min(1.0, 1.0 - (lo_f / denom_lo if denom_lo != 0.0 else 0.0)))
    end_val = max(start_val, min(1.0, 1.0 - (hi_f / denom_hi if denom_hi != 0.0 else 0.0)))

    centers = torch.linspace(0.0, 1.0, head_count, dtype=torch.float64)
    spacing = 1.0 / (head_count - 1)
    point = (1.0 - (start_val - centers).abs() / spacing).clamp_min(0.0)
    if end_val - start_val < 1e-6:
        return point.to(torch.float32)

    k = s - 1.0

    def _integrate_half(left: torch.Tensor, right: torch.Tensor, slope: float, val_left: torch.Tensor) -> torch.Tensor:
        length = (right - left).clamp_min(0.0)
        zl = 1.0 + k * (1.0 - left)
        zr = zl - k * length
        mass = s * length / (zl * zr)
        beta = k * length / zl
        small = beta.abs() < 1e-3
        safe = torch.where(small, torch.full_like(beta, 0.5), beta)
        frac = (safe + (1.0 - safe) * torch.log1p(-safe)) / safe.square()
        frac = torch.where(small, 0.5 + beta / 6.0 + beta.square() / 12.0 + beta.pow(3) / 20.0, frac)
        return mass * (val_left + slope * length * frac)

    start_t = torch.tensor(start_val, dtype=torch.float64)
    end_t = torch.tensor(end_val, dtype=torch.float64)
    left_r = torch.maximum(start_t, centers - spacing)
    right_r = torch.minimum(end_t, centers)
    rising = _integrate_half(left_r, right_r, 1.0 / spacing, 1.0 + (left_r - centers) / spacing)

    left_f = torch.maximum(start_t, centers)
    right_f = torch.minimum(end_t, centers + spacing)
    falling = _integrate_half(left_f, right_f, -1.0 / spacing, 1.0 - (left_f - centers) / spacing)

    delta = s * (end_val - start_val) / ((1.0 + k * (1.0 - start_val)) * (1.0 + k * (1.0 - end_val)))
    if delta == 0.0:
        return point.to(torch.float32)
    return ((rising + falling) / delta).to(torch.float32)


class _MiniMaxH3StepIntervalHead(torch.nn.Module):
    """Offload-managed FP32 step-interval output-head LoRA module aligned with MiniMax H3's FP32 FinalLayer."""

    def __init__(
        self,
        *,
        strength: float,
        video_shape_a: tuple[int, int] | None,
        video_shape_b: tuple[int, int] | None,
        video_head_count: int,
        video_scale: float,
        audio_shape_a: tuple[int, int] | None,
        audio_shape_b: tuple[int, int] | None,
        audio_head_count: int,
        audio_scale: float,
        device: Any = "meta",
    ) -> None:
        super().__init__()
        self.strength = float(strength)
        self.video_head_count = int(video_head_count)
        self.video_scale = float(video_scale)
        self.audio_head_count = int(audio_head_count)
        self.audio_scale = float(audio_scale)
        if video_shape_a is not None and video_shape_b is not None:
            self.register_buffer("video_lora_a", torch.empty(video_shape_a, dtype=torch.float32, device=device))
            self.register_buffer("video_lora_b", torch.empty(video_shape_b, dtype=torch.float32, device=device))
        else:
            self.video_lora_a = None
            self.video_lora_b = None
        if audio_shape_a is not None and audio_shape_b is not None:
            self.register_buffer("audio_lora_a", torch.empty(audio_shape_a, dtype=torch.float32, device=device))
            self.register_buffer("audio_lora_b", torch.empty(audio_shape_b, dtype=torch.float32, device=device))
        else:
            self.audio_lora_a = None
            self.audio_lora_b = None

    def delta(
        self,
        stream: str,
        h: torch.Tensor,
        out_features: int,
        lo_v: float,
        hi_v: float,
        shift_video: float,
        shift_audio: float,
        weight_cache: dict[tuple[Any, ...], torch.Tensor],
    ) -> torch.Tensor | None:
        if stream == "video":
            lora_a, lora_b = self.video_lora_a, self.video_lora_b
            head_count, scale = self.video_head_count, self.video_scale
            lo_s, hi_s, shift_s = lo_v, hi_v, shift_video
        elif stream == "audio":
            lora_a, lora_b = self.audio_lora_a, self.audio_lora_b
            head_count, scale = self.audio_head_count, self.audio_scale
            lo_s = float(minimax_model.time_shift_sigma(lo_v, shift_video, shift_audio))
            hi_s = float(minimax_model.time_shift_sigma(hi_v, shift_video, shift_audio))
            shift_s = shift_audio
        else:
            return None
        if lora_a is None or lora_b is None:
            return None
        eff_scale = self.strength * scale
        if eff_scale == 0.0:
            return None
        cache_key = (round(lo_s, 7), round(hi_s, 7), round(shift_s, 6), head_count)
        weights_cpu = weight_cache.get(cache_key)
        if weights_cpu is None:
            weights_cpu = _minimax_h3_step_interval_weights(lo_s, hi_s, shift_s, head_count)
            weight_cache[cache_key] = weights_cpu
        weights = weights_cpu.to(device=h.device, dtype=h.dtype)
        a_eff = comfy.ops.cast_to_input(lora_a, h)
        b_slices = comfy.ops.cast_to_input(lora_b, h).reshape(head_count, out_features, lora_a.shape[0])
        b_step = torch.einsum("n,nor->or", weights, b_slices)
        return eff_scale * F.linear(F.linear(h, a_eff), b_step)


class _StepIntervalModelsCarrier:
    """Exposes step-interval output-head ModelPatchers through transformer_options['patches'] for direct load_models_gpu callers."""

    def __init__(self, patchers: Sequence[Any]) -> None:
        self.patchers = tuple(patchers)

    def models(self) -> list[Any]:
        return list(self.patchers)

    def to(self, _device_or_dtype: Any) -> _StepIntervalModelsCarrier:
        return self


class _MiniMaxH3StepIntervalRuntime:
    """Clone-isolated execution scope bridging active transformer_options shifts into FinalLayer.forward."""

    def __init__(self, patchers: Sequence[Any], default_shift_video: float, default_shift_audio: float) -> None:
        self.patchers = tuple(patchers)
        self.default_shift_video = float(default_shift_video)
        self.default_shift_audio = float(default_shift_audio)
        self.active_shifts: contextvars.ContextVar[tuple[float, float] | None] = contextvars.ContextVar("uc_h3_step_interval_active_shifts", default=None)
        self.weight_cache: dict[tuple[Any, ...], torch.Tensor] = {}

    def clear_cache(self) -> None:
        self.weight_cache.clear()

    @staticmethod
    def resolve_interval(sigma: Any, sample_sigmas: torch.Tensor | None) -> tuple[float, float]:
        lo_v = float(sigma.detach().flatten()[0]) if torch.is_tensor(sigma) else float(sigma)
        if sample_sigmas is None or not torch.is_tensor(sample_sigmas) or sample_sigmas.numel() < 2:
            return lo_v, lo_v
        sig_list = sample_sigmas.detach().cpu().flatten().tolist()
        idx = min(range(len(sig_list)), key=lambda k: abs(float(sig_list[k]) - lo_v))
        hi_v = min(lo_v, float(sig_list[min(idx + 1, len(sig_list) - 1)]))
        return lo_v, hi_v

    def diffusion_wrapper(
        self,
        executor: Any,
        x: Any,
        timestep: Any,
        context: Any,
        transformer_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        options = transformer_options if isinstance(transformer_options, dict) else {}
        dm = getattr(executor, "class_obj", None)
        def_v = float(getattr(dm, "sigma_shift_video", self.default_shift_video))
        def_a = float(getattr(dm, "sigma_shift_audio", self.default_shift_audio))
        shift_v = float(options.get("minimax_h3_sigma_shift_video", def_v))
        shift_a = float(options.get("minimax_h3_sigma_shift_audio", def_a))
        token = self.active_shifts.set((shift_v, shift_a))
        try:
            return executor(x, timestep, context, options, **kwargs)
        finally:
            self.active_shifts.reset(token)

    def make_final_forward(self, final_layer: Any) -> Any:

        def _step_interval_final_forward(
            fl_self: Any,
            x: torch.Tensor,
            t_emb: torch.Tensor,
            video_seg: Any,
            audio_seg: Any,
            sigma: Any,
            sample_sigmas: torch.Tensor | None,
            grids: Sequence[Any],
        ) -> list[torch.Tensor]:
            n = int(getattr(fl_self, "pdd_steps", 1))
            if n != 1:
                raise ValueError(f"MiniMax H3 step-interval output heads require a single-head base checkpoint (pdd_steps=1); received pdd_steps={n}.")
            shifts = self.active_shifts.get()
            shift_v, shift_a = shifts if shifts is not None else (self.default_shift_video, self.default_shift_audio)
            lo_v, hi_v = self.resolve_interval(sigma, sample_sigmas)
            shift_mod, scale_mod = fl_self.adaln_proj(t_emb)
            heads = [cp.model for cp in self.patchers]
            out: list[torch.Tensor] = []
            for (stream, proj), seg, _grid in zip(
                (("video", fl_self.video_out), ("audio", fl_self.audio_out)),
                (video_seg, audio_seg),
                grids,
            ):
                if proj is None:
                    continue
                h = fl_self._modulate(x, shift_mod, scale_mod, seg)
                y = proj(h)
                for head_mod in heads:
                    delta = head_mod.delta(stream, h, y.shape[-1], lo_v, hi_v, shift_v, shift_a, self.weight_cache)
                    if delta is not None:
                        y = y + delta
                out.append(y)
            return out

        _step_interval_final_forward._uc_h3_step_interval_forward = True
        return types.MethodType(_step_interval_final_forward, final_layer)


def _remove_mp_callback(mp: Any, cb_type: str, key: str) -> None:
    if hasattr(mp, "remove_callbacks_with_key"):
        mp.remove_callbacks_with_key(cb_type, key)
    elif isinstance(getattr(mp, "callbacks", None), dict):
        cb_group = mp.callbacks.get(cb_type)
        if isinstance(cb_group, dict):
            cb_group.pop(key, None)


def _bind_h3_step_interval_runtime(mp: Any, patchers: Sequence[Any]) -> None:
    """Bind or rebind cloned step-interval output-head patchers, carrier, wrapper, object patch, and callbacks onto mp."""
    patcher_tuple = tuple(patchers)
    if not patcher_tuple:
        return
    diffusion_model = mp.get_model_object("diffusion_model") if hasattr(mp, "get_model_object") else mp.model.diffusion_model
    final_layer = mp.get_model_object("diffusion_model.final_layer") if hasattr(mp, "get_model_object") else diffusion_model.final_layer

    existing_forward = getattr(mp, "object_patches", {}).get(_H3_STEP_INTERVAL_FINAL_FORWARD_PATH)
    if existing_forward is not None and not getattr(existing_forward, "_uc_h3_step_interval_forward", False):
        raise ValueError("MiniMax H3 step-interval LoRA will not overwrite an existing incompatible final-layer object patch.")

    if hasattr(mp, "set_additional_models"):
        mp.set_additional_models(MINIMAX_H3_STEP_INTERVAL_ADDITIONAL_KEY, list(patcher_tuple))
    elif isinstance(getattr(mp, "additional_models", None), dict):
        mp.additional_models[MINIMAX_H3_STEP_INTERVAL_ADDITIONAL_KEY] = list(patcher_tuple)

    to = _ensure_transformer_options(mp)
    patches_dict = to.get("patches")
    if not isinstance(patches_dict, dict):
        patches_dict = {}
        to["patches"] = patches_dict
    else:
        patches_dict = dict(patches_dict)
        to["patches"] = patches_dict
    patches_dict[MINIMAX_H3_STEP_INTERVAL_PATCH_KEY] = [_StepIntervalModelsCarrier(patcher_tuple)]

    runtime = _MiniMaxH3StepIntervalRuntime(
        patcher_tuple,
        default_shift_video=float(getattr(diffusion_model, "sigma_shift_video")),
        default_shift_audio=float(getattr(diffusion_model, "sigma_shift_audio")),
    )
    wrapper_type = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    if hasattr(mp, "remove_wrappers_with_key"):
        mp.remove_wrappers_with_key(wrapper_type, MINIMAX_H3_STEP_INTERVAL_WRAPPER_KEY)
    mp.add_wrapper_with_key(wrapper_type, MINIMAX_H3_STEP_INTERVAL_WRAPPER_KEY, runtime.diffusion_wrapper)
    mp.add_object_patch(_H3_STEP_INTERVAL_FINAL_FORWARD_PATH, runtime.make_final_forward(final_layer))

    if hasattr(mp, "add_callback_with_key") and hasattr(comfy.patcher_extension, "CallbacksMP"):
        _remove_mp_callback(mp, comfy.patcher_extension.CallbacksMP.ON_CLONE, MINIMAX_H3_STEP_INTERVAL_CALLBACK_KEY)
        _remove_mp_callback(mp, comfy.patcher_extension.CallbacksMP.ON_CLEANUP, MINIMAX_H3_STEP_INTERVAL_CALLBACK_KEY)
        mp.add_callback_with_key(
            comfy.patcher_extension.CallbacksMP.ON_CLONE,
            MINIMAX_H3_STEP_INTERVAL_CALLBACK_KEY,
            _sync_h3_step_interval_on_clone,
        )
        mp.add_callback_with_key(
            comfy.patcher_extension.CallbacksMP.ON_CLEANUP,
            MINIMAX_H3_STEP_INTERVAL_CALLBACK_KEY,
            lambda _m: runtime.clear_cache(),
        )


def _sync_h3_step_interval_on_clone(_src_mp: Any, dst_mp: Any) -> None:
    """Rebind cloned step-interval final-layer object patch, wrapper, and carrier to dst_mp.additional_models."""
    cloned_patchers = tuple(getattr(dst_mp, "additional_models", {}).get(MINIMAX_H3_STEP_INTERVAL_ADDITIONAL_KEY, ()))
    if not cloned_patchers:
        return
    _bind_h3_step_interval_runtime(dst_mp, cloned_patchers)


def _validate_step_interval_stream(
    stream: str,
    parts: dict[str, torch.Tensor],
    base_proj: Any,
    filename: str,
) -> tuple[torch.Tensor, torch.Tensor, int, float] | None:
    if not parts:
        return None
    if base_proj is None:
        raise ValueError(f"{filename} carries a {stream} step-interval output head, but this MiniMax H3 model has no {stream}_out projection.")
    down = parts.get("down")
    up = parts.get("up")
    if down is None or up is None:
        raise ValueError(f"{filename} is missing paired LoRA factors for final_layer.{stream}_out.")
    base_out, base_in = int(base_proj.weight.shape[0]), int(base_proj.weight.shape[1])
    if down.ndim != 2 or up.ndim != 2 or down.shape[1] != base_in or down.shape[0] != up.shape[1]:
        raise ValueError(f"{filename} has incompatible {stream} step-interval LoRA shapes: down={list(down.shape)}, up={list(up.shape)}, expected in_features={base_in}.")
    if up.shape[0] % base_out != 0 or (up.shape[0] // base_out) < 2:
        raise ValueError(f"{filename} {stream} step-interval up-projection rows ({up.shape[0]}) must be an integer multiple (>=2) of {base_out}.")
    rank = int(down.shape[0])
    head_count = int(up.shape[0] // base_out)
    alpha_tensor = parts.get("alpha")
    scale = (float(alpha_tensor.item()) / rank) if alpha_tensor is not None else 1.0
    return down.detach().to(torch.float32).contiguous(), up.detach().to(torch.float32).contiguous(), head_count, scale


def apply_minimax_h3_step_interval_lora(
    model: Any,
    path: str,
    strength: float,
    *,
    layer_filter: str = "",
    block_filter: str = "",
    whitelist: bool = True,
    cached_data: tuple[dict[str, torch.Tensor], dict[str, str] | None] | None = None,
) -> tuple[Any, tuple[dict[str, torch.Tensor], dict[str, str]]]:
    """Apply a MiniMax H3 LoRA with step-interval output heads to a cloned ModelPatcher via native lifecycles."""
    from .loader_helpers import filter_lora_patches

    diffusion_model = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else model.model.diffusion_model
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model):
        raise ValueError(f"MiniMax H3 step-interval LoRA requires a MiniMax H3 diffusion model; received {type(diffusion_model).__name__}.")
    final_layer = model.get_model_object("diffusion_model.final_layer") if hasattr(model, "get_model_object") else diffusion_model.final_layer
    if int(getattr(final_layer, "pdd_steps", 1)) != 1:
        raise ValueError(f"MiniMax H3 step-interval LoRA requires a single-head base checkpoint (pdd_steps=1); received pdd_steps={final_layer.pdd_steps}.")

    if cached_data is not None:
        raw_state = cached_data[0]
        metadata = dict(cached_data[1] or {})
    else:
        raw_state, metadata = read_uel_safetensors_dict(path)

    if float(strength) == 0.0:
        return model, (raw_state, metadata)

    trunk_state: dict[str, torch.Tensor] = {}
    head_parts: dict[str, dict[str, torch.Tensor]] = {"video": {}, "audio": {}}
    for key, tensor in raw_state.items():
        match = _H3_STEP_INTERVAL_HEAD_KEY_RE.fullmatch(key)
        if match is None:
            trunk_state[key] = tensor
            continue
        stream = match.group("stream")
        part = match.group("part")
        if part in ("lora_A.weight", "lora_down.weight"):
            head_parts[stream]["down"] = tensor
        elif part in ("lora_B.weight", "lora_up.weight"):
            head_parts[stream]["up"] = tensor
        elif part == "alpha":
            head_parts[stream]["alpha"] = tensor

    filename = os.path.basename(path)
    head_probe = {
        "diffusion_model.final_layer.video_out.weight": True,
        "diffusion_model.final_layer.audio_out.weight": True,
    }
    allowed_heads = filter_lora_patches(head_probe, layer_filter, block_filter, whitelist=whitelist)
    video_allowed = "diffusion_model.final_layer.video_out.weight" in allowed_heads
    audio_allowed = "diffusion_model.final_layer.audio_out.weight" in allowed_heads
    skipped_heads = []
    if head_parts["video"] and not video_allowed:
        skipped_heads.append("video")
    if head_parts["audio"] and not audio_allowed:
        skipped_heads.append("audio")
    if skipped_heads:
        logging.warning(
            "[UtilsCollection MiniMax H3 Step-Interval LoRA] Output head(s) skipped by filter for '%s': %s (layer_filter=%r, block_filter=%r, whitelist=%s).",
            filename,
            ", ".join(skipped_heads),
            layer_filter,
            block_filter,
            whitelist,
        )
    video_spec = _validate_step_interval_stream("video", head_parts["video"], final_layer.video_out, filename) if video_allowed else None
    audio_spec = _validate_step_interval_stream("audio", head_parts["audio"], final_layer.audio_out, filename) if audio_allowed else None

    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    trunk_converted = comfy.lora_convert.convert_lora(trunk_state)
    loaded_trunk = comfy.lora.load_lora(trunk_converted, key_map)
    filtered_trunk = filter_lora_patches(loaded_trunk, layer_filter, block_filter, whitelist=whitelist)

    patched = model.clone()
    applied = set(patched.add_patches(filtered_trunk, float(strength)))
    for key in filtered_trunk:
        if key not in applied:
            logging.warning("NOT LOADED %s", key)
    if trunk_state and not applied:
        logging.warning("[UtilsCollection MiniMax H3 Step-Interval LoRA] No trunk patches were applied for '%s' (filtered=%d, loaded=%d).", filename, len(filtered_trunk), len(loaded_trunk))
    if metadata and hasattr(patched, "set_attachments"):
        patched.set_attachments("lora_metadata", metadata)

    if video_spec is not None or audio_spec is not None:
        buffer_sd: dict[str, torch.Tensor] = {}
        v_shape_a = v_shape_b = None
        v_heads, v_scale = 0, 1.0
        if video_spec is not None:
            v_a, v_b, v_heads, v_scale = video_spec
            v_shape_a, v_shape_b = tuple(v_a.shape), tuple(v_b.shape)
            buffer_sd["video_lora_a"] = v_a
            buffer_sd["video_lora_b"] = v_b
        a_shape_a = a_shape_b = None
        a_heads, a_scale = 0, 1.0
        if audio_spec is not None:
            a_a, a_b, a_heads, a_scale = audio_spec
            a_shape_a, a_shape_b = tuple(a_a.shape), tuple(a_b.shape)
            buffer_sd["audio_lora_a"] = a_a
            buffer_sd["audio_lora_b"] = a_b

        head_mod = _MiniMaxH3StepIntervalHead(
            strength=float(strength),
            video_shape_a=v_shape_a,
            video_shape_b=v_shape_b,
            video_head_count=v_heads,
            video_scale=v_scale,
            audio_shape_a=a_shape_a,
            audio_shape_b=a_shape_b,
            audio_head_count=a_heads,
            audio_scale=a_scale,
            device="meta",
        )
        head_mod.load_state_dict(buffer_sd, strict=True, assign=True)
        head_mod.train(False)

        load_dev = getattr(patched, "load_device", None) or torch.device("cpu")
        offload_dev = getattr(patched, "offload_device", None) or torch.device("cpu")
        head_patcher = comfy.model_patcher.ModelPatcher(head_mod, load_device=load_dev, offload_device=offload_dev)
        existing_patchers = list(getattr(patched, "additional_models", {}).get(MINIMAX_H3_STEP_INTERVAL_ADDITIONAL_KEY, ()))
        all_patchers = [*existing_patchers, head_patcher]
        _bind_h3_step_interval_runtime(patched, all_patchers)
        logging.info(
            "[UtilsCollection MiniMax H3 Step-Interval LoRA] Loaded '%s' (%d trunk patches, video_heads=%d, audio_heads=%d).",
            filename,
            len(applied),
            v_heads,
            a_heads,
        )
    else:
        logging.warning(
            "[UtilsCollection MiniMax H3 Step-Interval LoRA] No step-interval output heads were applied for '%s' (%d trunk patches).",
            filename,
            len(applied),
        )

    return patched, (raw_state, metadata)

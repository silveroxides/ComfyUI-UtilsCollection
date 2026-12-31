import json
import logging
import math
import re
from enum import Enum

import comfy.model_state
import torch
from comfy import model_management
from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids
from comfy_api.latest import io

from ..helpers.encoder_helpers import evaluate_tensor_expression, fuse_deepstack_layers, fuse_visual_token_sources, prepare_vlm_image
from ..helpers.minimax_h3_autocorrect_helpers import apply_h3_repair_output, build_h3_repair_messages
from ..helpers.minimax_h3_response_schema_helpers import get_minimax_h3_preset_spec
from ..helpers.textgen_helpers import (
    GenerationEarlyStop,
    TextGenTokenTracker,
    _qwen_execution_context,
    _resolve_model_state,
    build_empty_continuation_tokens,
    build_schema_repair_prompt,
    conform_and_validate_response_schema,
    diagnose_response_schema_errors,
    estimate_thinking_cutoff_capacity,
    fingerprint_textgen_inputs,
    fit_stateful_repair_max_length,
    generate_qwen3vl_video,
    is_mtp_cudagraph_pin_error,
    is_saved_cache_capacity_error,
    is_truncated_response_schema_json,
    prepare_qwen3vl_video_frames,
    qwen3vl_video_prompt,
    read_clip_attention_config,
    resolve_thinking_cutoff_plan,
    schema_guided_generation_context,
    scoped_textgen_attention_backend,
)
from ..helpers.textgen_helpers import _load_qwen_generation_model as _load_qwen_textgen_model
from ..helpers.vlm_token_prune_helpers import read_vlm_token_prune_config, strip_excessive_formatting_filler

VisualFusionConfig = io.Custom("VISUAL_FUSION_CONFIG")
ResponseSchema = io.Custom("GEMINI_RESPONSE_SCHEMA")

# -----------------------------------------------------------------------------
# 1. Helper classes, mappings and functions
# -----------------------------------------------------------------------------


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


def evaluate_formula(expression: str, processed_images: dict) -> torch.Tensor:
    try:
        result = evaluate_tensor_expression(expression, processed_images)
        return torch.clamp(result, 0.0, 1.0)
    except Exception as e:
        raise RuntimeError(f"Error evaluating textgen visual math expression '|{expression}|': {e}") from e


def _aligned_image_values(images):
    """Return temporary common-sized copies for pixel arithmetic only."""
    if not images:
        return images
    height = max(value.shape[1] for value in images.values())
    width = max(value.shape[2] for value in images.values())
    aligned = {}
    for key, value in images.items():
        if value.shape[1:3] == (height, width):
            aligned[key] = value
        else:
            aligned[key] = torch.nn.functional.interpolate(value.movedim(-1, 1), size=(height, width), mode="bicubic", align_corners=False).movedim(1, -1)
    return aligned


def _qwen_clip_model(clip):
    stage = getattr(clip, "cond_stage_model", None)
    if stage is None:
        return None
    for name in (getattr(stage, "clip", None), getattr(stage, "clip_name", None)):
        candidate = getattr(stage, name, None) if isinstance(name, str) else None
        if candidate is not None and hasattr(candidate, "process_tokens") and hasattr(candidate, "transformer"):
            return candidate
    if hasattr(stage, "process_tokens") and hasattr(stage, "transformer"):
        return stage
    return None


def _token_rows(tokens):
    if isinstance(tokens, dict):
        tokens = next(iter(tokens.values()))
    return [[item[0] for item in batch] for batch in tokens]


def _visual_grid_metadata(info):
    extra = info.get("extra")
    grid = extra.get("grid") if isinstance(extra, dict) else extra
    if grid is None:
        raise ValueError("Qwen visual fusion source is missing its exact visual grid metadata.")
    values = grid.reshape(-1).tolist() if torch.is_tensor(grid) else list(grid)
    if len(values) < 3:
        raise ValueError(f"Qwen visual fusion received a malformed grid: {grid!r}.")
    shape = (int(values[-2]) // 2, int(values[-1]) // 2)
    if shape[0] * shape[1] != info["size"]:
        raise ValueError(f"Qwen visual grid {shape} does not match its {info['size']} embeddings.")
    return grid, shape


def _load_qwen_generation_model(clip):
    model = _qwen_clip_model(clip)
    if model is None:
        raise ValueError("Active visual fusion requires a supported Core Qwen multimodal model wrapper.")
    if hasattr(model, "reset_clip_options"):
        model.reset_clip_options()
    if hasattr(clip, "load_model"):
        clip.load_model()
    device = getattr(getattr(clip, "patcher", None), "load_device", None) or getattr(model, "execution_device", None)
    if device is None:
        device = model.transformer.get_input_embeddings().weight.device
    if hasattr(model, "set_clip_options"):
        model.set_clip_options({"layer": None, "execution_device": device})
    return model, device


def _encode_qwen_visual_sources(clip, model, device, full_prompt, images, thinking, pending_tokens=None):
    passes = []
    for image in images:
        tokens = clip.tokenize(full_prompt, skip_template=True, min_length=1, thinking=thinking, images=[image], image=image)
        rows = _token_rows(tokens)
        if pending_tokens is not None:
            if len(rows) != 1:
                raise ValueError("Continuing a saved generation supports one sequence")
            rows[0] = list(pending_tokens) + rows[0]
        embeds, _, _, info = model.process_tokens(rows, device)
        visual = [entry for entry in info if entry.get("type") == "image"]
        if len(visual) != 1:
            raise ValueError(f"Qwen visual fusion expected one visual block per source pass, received {len(visual)}.")
        entry = visual[0]
        grid, merged_grid = _visual_grid_metadata(entry)
        passes.append((embeds, entry, grid, merged_grid))
    return passes


def _fuse_qwen_primary_sources(passes, config, device, mask_cache):
    canonical, canonical_info, _, _ = passes[0]
    start, size = canonical_info["index"], canonical_info["size"]
    primary = []
    grids = []
    for embeds, info, _, grid in passes:
        source_start, source_size = info["index"], info["size"]
        if source_start != start or embeds.shape[1] - source_start - source_size != canonical.shape[1] - start - size:
            raise ValueError("Qwen fusion source prompts produced incompatible text layouts.")
        if embeds.shape[-1] != canonical.shape[-1]:
            raise ValueError("Qwen fusion source prompts produced incompatible embedding dimensions.")
        primary.append(embeds[0, source_start:source_start + source_size].to(device))
        grids.append(grid)
    fused = fuse_visual_token_sources(primary, config, device, mask_cache, size, grids)
    canonical = canonical.clone()
    canonical[0, start:start + size] = fused
    return canonical, canonical_info, grids, size


def generate_fused_qwen3vl(clip, full_prompt, images, config, generation_args, thinking=False):
    """Encode isolated Qwen3-VL images, fuse primary/DeepStack blocks, then generate."""
    model, device = _load_qwen_generation_model(clip)
    if model is None or not hasattr(model.transformer, "build_image_inputs"):
        raise ValueError("Active visual fusion requires a Core Qwen3-VL model wrapper with DeepStack support.")
    if config.get("save_blended_embeds", False):
        logging.warning("UC_TextGenerate ignores save_blended_embeds: a primary block alone cannot save the complete DeepStack generation state.")

    with _qwen_execution_context(clip, device):
        passes = _encode_qwen_visual_sources(clip, model, device, full_prompt, images, thinking)
        deepstacks = {}
        for index, (_, entry, _, _) in enumerate(passes):
            deepstack = entry.get("extra", {}).get("deepstack")
            if not deepstack:
                raise ValueError("Qwen3-VL visual fusion source is missing DeepStack tensors.")
            deepstacks[index] = deepstack

        mask_cache = {}
        canonical, canonical_info, grids, size = _fuse_qwen_primary_sources(passes, config, device, mask_cache)
        fused_deepstack = fuse_deepstack_layers(deepstacks, config, device, mask_cache, size, grids)
        logging.info("TokenFusion visual-token fusion complete: fused %d Qwen3-VL visual sources into 1 block (%d visual tokens, %d DeepStack layers).", len(passes), size, len(fused_deepstack))
        fused_info = dict(canonical_info)
        fused_info["extra"] = dict(canonical_info["extra"])
        fused_info["extra"]["deepstack"] = fused_deepstack
        position_ids, visual_mask, rebuilt_deepstack = model.transformer.build_image_inputs(canonical, [fused_info])
        transformer_args = {k: v for k, v in generation_args.items() if k != "mtp"}
        return model.transformer.generate(canonical, **transformer_args, position_ids=position_ids, visual_pos_masks=visual_mask, deepstack_embeds=rebuilt_deepstack)


def generate_fused_qwen35(clip, full_prompt, images, config, generation_args, thinking=False, model_state=None):
    """Encode and fuse Qwen3.5's primary visual blocks, then generate with rebuilt MRoPE."""
    model, device = _load_qwen_generation_model(clip)
    if hasattr(model.transformer, "build_image_inputs"):
        raise ValueError("Qwen3.5 visual fusion received a Qwen3-VL model wrapper.")
    if config.get("save_blended_embeds", False):
        logging.warning("UC_TextGenerate ignores save_blended_embeds in the fused text-generation path.")
    logging.info("UC_TextGenerate: Qwen3.5 visual fusion uses the primary visual block only; this model has no configured DeepStack outputs.")

    with _qwen_execution_context(clip, device):
        state = _resolve_model_state(clip, model_state)
        meta = state.metadata if isinstance(state.metadata, dict) else {}
        resume = "pending" in meta
        passes = _encode_qwen_visual_sources(clip, model, device, full_prompt, images, thinking, pending_tokens=meta["pending"] if resume else None)
        canonical, canonical_info, _, _ = _fuse_qwen_primary_sources(passes, config, device, {})
        logging.info("TokenFusion visual-token fusion complete: fused %d Qwen3.5 visual sources into 1 block (%d visual tokens, no DeepStack).", len(passes), canonical_info["size"])
        fused_info = dict(canonical_info)
        fused_info["extra"] = passes[0][2]
        position_ids = qwen2vl_mrope_position_ids([fused_info], canonical.shape[1], canonical.device)
        if position_ids is None:
            raise ValueError("Qwen3.5 visual fusion could not rebuild multimodal MRoPE positions.")
        if resume:
            position_ids = position_ids + meta["position"]
        return model.transformer.generate(canonical, **generation_args, position_ids=position_ids, model_state=state)


# -----------------------------------------------------------------------------
# 2. Template Definitions for Unified Text Generation
# -----------------------------------------------------------------------------

MODEL_TEMPLATES = {
    "qwen35": {
        "system_prefix": "<|im_start|>system\n",
        "system_suffix": "<|im_end|>\n",
        "user_prefix": "<|im_start|>user\n",
        "user_suffix": "<|im_end|>\n",
        "assistant_prefix": "<|im_start|>assistant\n",
        "visual_token": "<|vision_start|><|image_pad|><|vision_end|>",
        "suppress_thinking": "<think>\n\n</think>\n\n"
    },
    "qwen3vl": {
        "system_prefix": "<|im_start|>system\n",
        "system_suffix": "<|im_end|>\n",
        "user_prefix": "<|im_start|>user\n",
        "user_suffix": "<|im_end|>\n",
        "assistant_prefix": "<|im_start|>assistant\n",
        "visual_token": "<|vision_start|><|image_pad|><|vision_end|>",
        "suppress_thinking": None
    },
    "llama3": {
        "system_prefix": "<|start_header_id|>system<|end_header_id|>\n\n",
        "system_suffix": "<|eot_id|>",
        "user_prefix": "<|start_header_id|>user<|end_header_id|>\n\n",
        "user_suffix": "<|eot_id|>",
        "assistant_prefix": "<|start_header_id|>assistant<|end_header_id|>\n\n",
        "visual_token": "<image_soft_token>",
        "suppress_thinking": None,
    },
    "gemma": {
        "system_prefix": "<start_of_turn>system\n",
        "system_suffix": "<end_of_turn>\n",
        "user_prefix": "<start_of_turn>user\n",
        "user_suffix": "<end_of_turn>\n",
        "assistant_prefix": "<start_of_turn>model\n",
        "visual_token": "<img><image_soft_token><end_of_image>",
        "suppress_thinking": "<think>\n\n</think>\n\n"
    },
    "gemma4": {
        "system_prefix": "",
        "system_suffix": "",
        "user_prefix": "",
        "user_suffix": "",
        "assistant_prefix": "",
        "visual_token": "<|image><|image|><image|>",
        "suppress_thinking": None
    },
    "custom": {
        "system_prefix": "",
        "system_suffix": "\n",
        "user_prefix": "\nUser: ",
        "user_suffix": "",
        "assistant_prefix": "\nAssistant: ",
        "visual_token": "<image>",
        "suppress_thinking": None
    },
}


def detect_textgen_template(clip) -> str:
    """Resolve the chat-template family from the connected tokenizer."""
    tokenizer = getattr(clip, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("UC_TextGenerate requires a clip with tokenizer metadata.")

    candidates = [getattr(tokenizer, "clip_name", ""), type(tokenizer).__name__]
    inner_name = getattr(tokenizer, "clip", None)
    if isinstance(inner_name, str):
        inner = getattr(tokenizer, inner_name, None)
        if inner is not None:
            candidates.extend([type(inner).__name__, getattr(inner, "embedding_key", "")])
    identity = " ".join(str(value).lower() for value in candidates if value)

    if "qwen35" in identity:
        return "qwen35"
    if "qwen3vl" in identity or "qwen3_vl" in identity:
        return "qwen3vl"
    if "llama" in identity:
        return "llama3"
    if "gemma4" in identity:
        return "gemma4"
    if "gemma" in identity:
        return "gemma"
    raise ValueError(f"UC_TextGenerate could not identify a supported tokenizer family from the connected clip ({identity or 'no tokenizer identity'}).")


# -----------------------------------------------------------------------------
# 3. Class Implementations
# -----------------------------------------------------------------------------


class UC_TextGenerate(io.ComfyNode):
    """
    Advanced text generation node that implements:
    - Multiple image handling via dynamic autogrow input.
    - Timestamped Qwen3-VL video handling from chronological image batches.
    - Image rescaling limits to optimize performance and prevent out-of-memory.
    - Safe system prompt template selection for different standard formats.
    - Safe manual concatenation to prevent formatting errors with user characters.
    """

    @classmethod
    def define_schema(cls):
        # Sampling Mode Options
        sampling_options = [
            io.DynamicCombo.Option(
                key="on",
                inputs=[
                    io.Float.Input("temperature", default=0.7, min=0.01, max=2.0, step=0.000001, tooltip="Controls variety. Lower is more predictable; higher is more varied."),
                    io.Int.Input("top_k", default=64, min=0, max=1000, tooltip="Restricts choices to the K most likely options. 0 turns it off."),
                    io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01, tooltip="Restricts choices to likely options. Higher values allow more variety."),
                    io.Float.Input("min_p", default=0.05, min=0.0, max=1.0, step=0.01, tooltip="Ignores unlikely options. 0 turns it off."),
                    io.Float.Input("repetition_penalty", default=1.05, min=0.0, max=5.0, step=0.01, tooltip="Discourages repeated text. 1 turns it off."),
                    io.Float.Input("presence_penalty", optional=True, default=0.0, min=0.0, max=5.0, step=0.01, tooltip="Discourages words already used in the response. 0 turns it off."),
                    io.Int.Input("empty_response_retries", default=4, min=0, max=32, advanced=True, tooltip="Retry blank generations with consecutive seeds and return the successful seed."),
                ],
            ),
            io.DynamicCombo.Option(key="off", inputs=[]),
        ]

        # Match Gemini/H3 Autogrow contract: 1-indexed TemplateNames, min=0, singular inner Input (default optional=False), optional outer Autogrow.
        video_template = io.Autogrow.TemplateNames(
            io.Image.Input("video", tooltip="Extra video clip frames added in order after the main video."),
            names=[f"video_{index}" for index in range(1, 101)],
            min=0,
        )
        audio_template = io.Autogrow.TemplateNames(
            io.Audio.Input("audio", tooltip="Optional audio clip for the model to listen to (supported by Gemma 4 models)."),
            names=[f"audio_{index}" for index in range(1, 101)],
            min=0,
        )
        image_template = io.Autogrow.TemplateNames(
            io.Image.Input("image", tooltip="Image passed to the model in socket order."),
            names=[f"image_{index}" for index in range(1, 101)],
            min=0,
        )

        return io.Schema(
            node_id="UC_TextGenerate",
            display_name="Text Generate (TokenFusion)",
            category="advanced/textgen",
            search_aliases=["LLM", "VLM", "textgen", "generate", "chat", "qwen", "gemma", "llama"],
            inputs=[
                io.Clip.Input("clip", tooltip="Text or vision language model that writes the reply."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=False, default="", tooltip="Main instruction for the generated text. Braces can be used normally."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=False, default="", tooltip="Optional background rules telling the model what role to play or how to format its reply."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Image analysis size. Higher values preserve fine detail on dense or multi-panel images and raise Gemma 4's vision token budget automatically, at the cost of extra memory."),
                io.Int.Input("vlm_video_resolution", default=384, min=0, max=4096, step=32, tooltip="Size used when reading video frames. Higher values keep more detail but run slower and use more memory."),
                io.Int.Input("max_length", default=512, min=1, max=32768, tooltip="Maximum response length."),
                io.String.Input("formula", default="", multiline=False, tooltip="Optional image blend. Leave empty to keep images separate."),
                io.Boolean.Input("thinking", optional=True, default=False, tooltip="Include model thinking text when available."),
                io.Combo.Input("mtp", options=["auto", "off", "2", "3", "4", "5", "tree2s1", "tree2s2", "tree3s1", "tree4s1m8"], default="auto", optional=True, tooltip="Predicts several words at once to write faster when the loaded model supports it. auto picks the best speed automatically; off turns it off; tree options try multiple word branches at once."),
                io.Boolean.Input("escape_parentheses", optional=True, default=False, tooltip="Prevents errors from parentheses left in generated text. Ignored when response_schema is connected."),
                VisualFusionConfig.Input("visual_fusion_config", display_name="fusion_config", optional=True, tooltip="Optional settings for combining images before generation."),
                ResponseSchema.Input("response_schema", display_name="response_schema", optional=True, tooltip="Optional format rule that forces the reply into exact JSON fields. Connect from a Schema Presets node when you need structured output."),
                io.DynamicCombo.Input("sampling_mode", options=sampling_options, display_name="sampling_mode", tooltip="On varies results using the seed. Off gives repeatable results."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True, tooltip="Random seed used when sampling mode is on."),
                io.Image.Input("video", optional=True, tooltip="Video frames in time order (for example, from Load Video or Get Video Components)."),
                io.Float.Input("video_fps", default=24.0, min=0.01, max=1000.0, step=0.01, tooltip="Source frame rate from Get Video Components."),
                io.Float.Input("sample_fps", default=2.0, min=0.01, max=1000.0, step=0.01, tooltip="How many video frames per second the model looks at. Higher values catch faster motion but use more memory."),
                io.ModelState.Input("model_state", optional=True, tooltip="Optional saved conversation state from a previous Text Generate node or Load Model State node. Leave unwired for single-node use."),
                io.Int.Input("schema_repair_retries", default=1, min=0, max=8, optional=True, advanced=True, tooltip="How many times to automatically continue a cut-off JSON reply or ask the model to fix a reply that breaks the required JSON format. Reuses saved chat memory when available so media is not read again, and falls back to a fresh re-prompt when saved memory cannot continue. Set to 0 to turn off."),
                io.Int.Input("repetition_stop_tokens", default=128, min=0, max=2048, optional=True, advanced=True, tooltip="Stops writing early if the exact same chunk of text repeats 3 or more times in a row across at least this many word pieces. Set to 0 to turn off."),
                io.Int.Input("max_thinking_tokens", default=0, min=0, max=32768, optional=True, advanced=True, tooltip="Hard token limit for thinking when thinking is enabled. Leave at 0 (default) for no limit. Set above 0 (smaller than max_length) to cut off thinking at that count, inject the close-thinking tag, and continue writing the final answer."),
                io.Int.Input("kv_cache_capacity", default=0, min=0, max=262144, step=4096, optional=True, advanced=True, tooltip="Conversation memory size in tokens reserved before generation starts. Leave at 0 (default) to size automatically. Raise this when long prompts, videos, or thinking cutoffs run out of memory during continuation or follow-up turns, or set a lower multiple of 4096 to cap VRAM use."),
                io.Autogrow.Input("videos", template=video_template, optional=True, tooltip="Extra video clip frames growing from video_1 through video_100 in order after the main video."),
                io.Autogrow.Input("audios", template=audio_template, optional=True, tooltip="Optional audio clips growing from audio_1 through audio_100 for Gemma 4 models."),
                io.Autogrow.Input("image_inputs", template=image_template, optional=True, tooltip="Images passed in socket order from image_1, image_2, ... through image_100. Each image in a connected batch is added in order."),
            ],
            outputs=[
                io.String.Output("generated_text", display_name="generated_text", is_output_list=True, tooltip="Final generated response text with thinking stripped when separated."),
                io.Int.Output("seed", display_name="seed", is_output_list=True, tooltip="Seed used to generate the response."),
                io.String.Output("thinking", display_name="thinking", is_output_list=True, tooltip="Model reasoning text when thinking mode is enabled."),
                io.ModelState.Output("model_state", display_name="model_state", is_output_list=True, tooltip="Saved conversation state after generation. Connect to another Text Generate node to continue without re-reading media, or leave unwired to release memory automatically."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            is_input_list=True,
        )

    @staticmethod
    def _compute_batch_count(direct_values, mapping_values) -> int:
        """Compute list batch count across direct inputs and Autogrow/DynamicCombo mappings."""
        saw_list = False
        max_len = 0
        for val in direct_values:
            if isinstance(val, list):
                saw_list = True
                if len(val) > max_len:
                    max_len = len(val)
        for mapping in mapping_values:
            if isinstance(mapping, list):
                saw_list = True
                if len(mapping) > max_len:
                    max_len = len(mapping)
                for item in mapping:
                    if isinstance(item, dict):
                        for leaf in item.values():
                            if isinstance(leaf, list) and len(leaf) > max_len:
                                max_len = len(leaf)
            elif isinstance(mapping, dict):
                for leaf in mapping.values():
                    if isinstance(leaf, list):
                        saw_list = True
                        if len(leaf) > max_len:
                            max_len = len(leaf)
        return max_len if saw_list else 1

    @staticmethod
    def _slice_value(val, idx: int, default=None):
        """Slice a list-wrapped input with ComfyUI repeat-last broadcasting, or pass scalars through."""
        if isinstance(val, list):
            if not val:
                return default
            return val[min(idx, len(val) - 1)]
        return val

    @staticmethod
    def _slice_mapping(val, idx: int):
        """Slice an Autogrow or DynamicCombo mapping whose container and/or leaf values may be lists."""
        if val is None:
            return None
        if isinstance(val, list):
            if not val:
                return {}
            val = val[min(idx, len(val) - 1)]
        if isinstance(val, dict):
            return {k: (v[min(idx, len(v) - 1)] if isinstance(v, list) and v else (None if isinstance(v, list) else v)) for k, v in val.items()}
        return val

    @staticmethod
    def _trim_video_chunk_metadata(video_tensor, turn_idx: int):
        """Strip trailing _uc_padded_frames and (for turn_idx > 0) leading _uc_overlap_frames if set."""
        if not isinstance(video_tensor, torch.Tensor) or video_tensor.ndim < 4 or video_tensor.shape[0] == 0:
            return video_tensor
        padded = int(getattr(video_tensor, "_uc_padded_frames", 0) or 0)
        overlap = int(getattr(video_tensor, "_uc_overlap_frames", 0) or 0)
        start = overlap if (turn_idx > 0 and overlap > 0) else 0
        end = video_tensor.shape[0] - padded if padded > 0 else video_tensor.shape[0]
        if start == 0 and end == video_tensor.shape[0]:
            return video_tensor
        if end > start:
            return video_tensor[start:end]
        return video_tensor

    @classmethod
    def fingerprint_inputs(cls, prompt="", system_prompt="", vlm_resolution=384, vlm_video_resolution=384, max_length=512, formula="", thinking=False, mtp="auto", escape_parentheses=False, sampling_mode=None, seed=None, video_fps=24.0, sample_fps=2.0, visual_fusion_config=None, response_schema=None, model_state=None, schema_repair_retries=1, repetition_stop_tokens=128, max_thinking_tokens=0, kv_cache_capacity=0, **kwargs):
        direct_values = (
            prompt,
            system_prompt,
            vlm_resolution,
            vlm_video_resolution,
            max_length,
            formula,
            thinking,
            mtp,
            escape_parentheses,
            seed,
            video_fps,
            sample_fps,
            visual_fusion_config,
            response_schema,
            model_state,
            schema_repair_retries,
            repetition_stop_tokens,
            max_thinking_tokens,
            kv_cache_capacity,
            *(v for k, v in kwargs.items() if k not in ("image_inputs", "videos", "audios")),
        )
        mapping_values = (sampling_mode, kwargs.get("image_inputs"), kwargs.get("videos"), kwargs.get("audios"))
        batch_count = cls._compute_batch_count(direct_values, mapping_values)
        if batch_count == 0:
            return ()
        fingerprints = tuple(fingerprint_textgen_inputs(
            prompt=cls._slice_value(prompt, idx, ""),
            system_prompt=cls._slice_value(system_prompt, idx, ""),
            vlm_resolution=cls._slice_value(vlm_resolution, idx, 384),
            vlm_video_resolution=cls._slice_value(vlm_video_resolution, idx, 384),
            max_length=cls._slice_value(max_length, idx, 512),
            formula=cls._slice_value(formula, idx, ""),
            thinking=cls._slice_value(thinking, idx, False),
            mtp=cls._slice_value(mtp, idx, "auto"),
            escape_parentheses=cls._slice_value(escape_parentheses, idx, False),
            sampling_mode=cls._slice_mapping(sampling_mode, idx),
            seed=cls._slice_value(seed, idx, None),
            video_fps=cls._slice_value(video_fps, idx, 24.0),
            sample_fps=cls._slice_value(sample_fps, idx, 2.0),
            visual_fusion_config=cls._slice_value(visual_fusion_config, idx, None),
            response_schema=cls._slice_value(response_schema, idx, None),
            model_state=cls._slice_value(model_state, idx, None),
            schema_repair_retries=cls._slice_value(schema_repair_retries, idx, 1),
            repetition_stop_tokens=cls._slice_value(repetition_stop_tokens, idx, 128),
            max_thinking_tokens=cls._slice_value(max_thinking_tokens, idx, 0),
            kv_cache_capacity=cls._slice_value(kv_cache_capacity, idx, 0),
        ) for idx in range(batch_count))
        return fingerprints[0] if batch_count == 1 else fingerprints

    @classmethod
    def execute(
        cls,
        clip,
        prompt,
        system_prompt,
        vlm_resolution,
        max_length,
        sampling_mode,
        formula="",
        thinking=False,
        mtp="auto",
        escape_parentheses=False,
        image_inputs=None,
        visual_fusion_config=None,
        response_schema=None,
        video=None,
        video_fps=24.0,
        sample_fps=2.0,
        vlm_video_resolution=384,
        videos=None,
        audios=None,
        seed=None,
        model_state=None,
        schema_repair_retries=1,
        repetition_stop_tokens=128,
        max_thinking_tokens=0,
        kv_cache_capacity=0,
        **extra_kwargs,
    ) -> io.NodeOutput:
        batch_count = cls._compute_batch_count(
            (
                clip,
                prompt,
                system_prompt,
                vlm_resolution,
                max_length,
                formula,
                thinking,
                mtp,
                escape_parentheses,
                visual_fusion_config,
                response_schema,
                video,
                video_fps,
                sample_fps,
                vlm_video_resolution,
                seed,
                model_state,
                schema_repair_retries,
                repetition_stop_tokens,
                max_thinking_tokens,
                kv_cache_capacity,
                *extra_kwargs.values(),
            ),
            (sampling_mode, image_inputs, videos, audios),
        )

        out_texts = []
        out_seeds = []
        out_thinkings = []
        out_states = []
        hidden = getattr(cls, "hidden", None)
        node_id = getattr(hidden, "unique_id", None)
        token_tracker = TextGenTokenTracker(node_id=node_id, turn_count=batch_count)

        for idx in range(batch_count):
            model_management.throw_exception_if_processing_interrupted()
            token_tracker.begin_turn(idx)
            turn_video = cls._trim_video_chunk_metadata(cls._slice_value(video, idx, None), idx)
            turn_videos = cls._slice_mapping(videos, idx)
            if isinstance(turn_videos, dict):
                turn_videos = {k: cls._trim_video_chunk_metadata(v, idx) for k, v in turn_videos.items()}
            turn_extra = {k: cls._slice_value(v, idx, None) for k, v in extra_kwargs.items()}
            generated_text, used_seed, thinking_text, final_state = cls._execute_single(
                clip=cls._slice_value(clip, idx, None),
                prompt=cls._slice_value(prompt, idx, ""),
                system_prompt=cls._slice_value(system_prompt, idx, ""),
                vlm_resolution=cls._slice_value(vlm_resolution, idx, 384),
                max_length=cls._slice_value(max_length, idx, 512),
                sampling_mode=cls._slice_mapping(sampling_mode, idx),
                formula=cls._slice_value(formula, idx, ""),
                thinking=cls._slice_value(thinking, idx, False),
                mtp=cls._slice_value(mtp, idx, "auto"),
                escape_parentheses=cls._slice_value(escape_parentheses, idx, False),
                image_inputs=cls._slice_mapping(image_inputs, idx),
                visual_fusion_config=cls._slice_value(visual_fusion_config, idx, None),
                response_schema=cls._slice_value(response_schema, idx, None),
                video=turn_video,
                video_fps=cls._slice_value(video_fps, idx, 24.0),
                sample_fps=cls._slice_value(sample_fps, idx, 2.0),
                vlm_video_resolution=cls._slice_value(vlm_video_resolution, idx, 384),
                videos=turn_videos,
                audios=cls._slice_mapping(audios, idx),
                seed=cls._slice_value(seed, idx, None),
                model_state=cls._slice_value(model_state, idx, None),
                schema_repair_retries=cls._slice_value(schema_repair_retries, idx, 1),
                repetition_stop_tokens=cls._slice_value(repetition_stop_tokens, idx, 128),
                max_thinking_tokens=cls._slice_value(max_thinking_tokens, idx, 0),
                kv_cache_capacity=cls._slice_value(kv_cache_capacity, idx, 0),
                token_tracker=token_tracker,
                **turn_extra,
            )
            out_texts.append(generated_text)
            out_seeds.append(used_seed)
            out_thinkings.append(thinking_text)
            out_states.append(final_state)
            token_tracker.update_kv_from_state(final_state)

        final_payload = token_tracker.finish()
        return io.NodeOutput(out_texts, out_seeds, out_thinkings, out_states, ui={"uc_textgen_token_stats": [final_payload]})

    @classmethod
    def _execute_single(
        cls,
        clip,
        prompt,
        system_prompt,
        vlm_resolution,
        max_length,
        sampling_mode,
        formula="",
        thinking=False,
        mtp="auto",
        escape_parentheses=False,
        image_inputs=None,
        visual_fusion_config=None,
        response_schema=None,
        video=None,
        video_fps=24.0,
        sample_fps=2.0,
        vlm_video_resolution=384,
        videos=None,
        audios=None,
        seed=None,
        model_state=None,
        schema_repair_retries=1,
        repetition_stop_tokens=128,
        max_thinking_tokens=0,
        kv_cache_capacity=0,
        token_tracker=None,
        **extra_kwargs,
    ):
        if clip is None:
            raise RuntimeError("ERROR: CLIP/TextEncoder input is invalid: None")

        if isinstance(mtp, bool):
            mtp_val = mtp
        elif mtp is None or str(mtp).strip().lower() == "off":
            mtp_val = False
        elif str(mtp).strip().lower() == "auto":
            mtp_val = True
        else:
            mtp_val = str(mtp)

        template_name = detect_textgen_template(clip)

        # 1. Parse Autogrow Inputs (strip dotted frontend prefixes and sort numerically)
        def _collect_autogrow(group, group_name: str, item_prefix: str) -> dict[int, object]:
            collected = {}
            entries = list(group.items()) if isinstance(group, dict) else []
            item_re = re.compile(rf"^{item_prefix}_?\d+$")
            for raw_key, val in extra_kwargs.items():
                key_str = str(raw_key)
                clean_key = key_str.split(".")[-1]
                if key_str.startswith(f"{group_name}.") or item_re.match(clean_key):
                    entries.append((clean_key, val))
            for raw_key, val in entries:
                if val is None:
                    continue
                clean_key = str(raw_key).split(".")[-1]
                digits = re.findall(r"\d+", clean_key)
                idx = int(digits[-1]) if digits else len(collected) + 1
                collected[idx] = val
            return collected

        raw_images = _collect_autogrow(image_inputs, "image_inputs", "image")
        raw_videos = _collect_autogrow(videos, "videos", "video")
        raw_audios = _collect_autogrow(audios, "audios", "audio")

        is_zero_indexed = 0 in raw_images

        # 2. Rescale Images to Target Resolutions & Create Variable Mapping
        processed_images = {}
        for idx, (num, img) in enumerate(sorted(raw_images.items())):
            display_name = ImageInputMapping.get_display_name(num, is_zero_indexed)
            scaled_img = prepare_vlm_image(img, vlm_resolution)
            processed_images[display_name] = scaled_img

            # Map sequentially to letter variables a, b, c, d... (matching TextEncodeKrea2SystemEditScaledAdv)
            letter = chr(97 + idx)  # 0 -> 'a', 1 -> 'b', 2 -> 'c'...
            processed_images[letter] = scaled_img

        fusion_method = (visual_fusion_config or {}).get("visual_fusion_method", "off")
        fusion_active = fusion_method != "off"

        if not fusion_active and formula and formula.strip():
            try:
                blended_image = evaluate_formula(formula.strip(), _aligned_image_values(processed_images))
                # Override raw_images and processed_images to contain only this single blended image
                raw_images = {1: blended_image}
                processed_images = {"image_input_1": blended_image, "a": blended_image}
                is_zero_indexed = False
            except Exception as e:
                raise RuntimeError(f"Error evaluating global textgen blending formula '{formula}': {e}")

        # 3. Parse and Evaluate Math Formulas inside |pipes|
        images_vl = []
        resolved_visuals = {}
        visual_marker_pattern = re.compile(r"__UC_TEXTGEN_VISUAL_(\d+)__")
        math_pattern = re.compile(r"\|([^|]+)\|")
        temp = MODEL_TEMPLATES[template_name]
        v_token = temp["visual_token"]

        def register_visual(image):
            index = len(resolved_visuals)
            resolved_visuals[index] = image
            return f"__UC_TEXTGEN_VISUAL_{index}__"

        def replace_formula(match):
            expression = match.group(1).strip()
            # Build list of valid active variables (e.g. "image_input_1", "a", "b", etc.)
            valid_vars = list(processed_images.keys())

            # Check if any valid variable is present as a word boundary inside the expression
            has_valid_var = any(re.search(r"\b" + re.escape(var) + r"\b", expression, re.IGNORECASE) for var in valid_vars)

            if not raw_images or not has_valid_var:
                return match.group(0)

            try:
                result_tensor = evaluate_formula(expression, _aligned_image_values(processed_images))
                return register_visual(result_tensor)
            except Exception:
                # Fallback to preserving the original text in case of evaluation error
                return match.group(0)

        modified_prompt = math_pattern.sub(replace_formula, prompt)

        # 4. Check for keyword references like 'image_input_1'
        pattern = re.compile(r"image_input_(\d+)", re.IGNORECASE)
        has_keywords = bool(pattern.search(modified_prompt)) or bool(resolved_visuals)

        all_videos = ([video] if video is not None else []) + [v for _, v in sorted(raw_videos.items())]
        all_audios = [a for _, a in sorted(raw_audios.items())]

        if fusion_active and template_name not in {"qwen3vl", "qwen35"}:
            raise ValueError(f"Active visual fusion is supported only by Core Qwen3-VL and Qwen3.5, not {template_name}.")

        is_continuation = model_state is not None and bool(getattr(model_state, "metadata", None))
        effective_system_prompt = "" if is_continuation else system_prompt
        schema_active = isinstance(response_schema, dict) and bool(response_schema)
        if template_name == "gemma4":
            if has_keywords:

                def _replace_gemma4_visual(match):
                    if match.group(1) is not None:
                        image = resolved_visuals[int(match.group(1))]
                        images_vl.extend(image[i:i + 1] for i in range(image.shape[0]))
                        return ""
                    num = int(match.group(2))
                    dict_key = ImageInputMapping.get_dict_key(num, is_zero_indexed)
                    if dict_key not in raw_images:
                        return ""
                    img = raw_images[dict_key]
                    display_name = ImageInputMapping.get_display_name(dict_key, is_zero_indexed)
                    processed_img = processed_images.get(display_name)
                    if processed_img is None:
                        processed_img = prepare_vlm_image(img, vlm_resolution)
                    start_idx = len(images_vl) + 1
                    images_vl.extend(processed_img[i:i + 1] for i in range(processed_img.shape[0]))
                    count = processed_img.shape[0]
                    return f"Image {start_idx}" if count == 1 else ", ".join(f"Image {start_idx + i}" for i in range(count))

                gemma4_visual_pattern = re.compile(r"__UC_TEXTGEN_VISUAL_(\d+)__|image_input_(\d+)", re.IGNORECASE)
                modified_prompt = gemma4_visual_pattern.sub(_replace_gemma4_visual, modified_prompt)
            if not images_vl:
                for num in sorted(raw_images.keys()):
                    processed_img = processed_images[ImageInputMapping.get_display_name(num, is_zero_indexed)]
                    images_vl.extend(processed_img[i:i + 1] for i in range(processed_img.shape[0]))
            video_frames = None
            prefill_open = ""
            full_prompt = modified_prompt
            tok_kwargs = {"images": images_vl, "videos": all_videos, "audios": all_audios, "fps": video_fps, "system_prompt": effective_system_prompt}
            if images_vl and not all_videos:
                max_area = max(int(img.shape[1]) * int(img.shape[2]) for img in images_vl)
                needed_soft_tokens = math.ceil(max_area / (48 * 48))
                if needed_soft_tokens > 280:
                    tok_kwargs["max_soft_tokens"] = 560 if needed_soft_tokens <= 560 else 1120
            tokens = clip.tokenize(modified_prompt, skip_template=False, min_length=1, thinking=thinking, **tok_kwargs)
        else:
            if all_audios:
                raise ValueError("Audio input is supported only by Gemma 4 models.")
            if has_keywords:

                def replace_keyword(match):
                    num = int(match.group(1))
                    dict_key = ImageInputMapping.get_dict_key(num, is_zero_indexed)
                    if dict_key in raw_images:
                        img = raw_images[dict_key]
                        display_name = ImageInputMapping.get_display_name(dict_key, is_zero_indexed)
                        processed_img = processed_images.get(display_name, prepare_vlm_image(img, vlm_resolution))
                        return register_visual(processed_img)
                    return ""

                modified_prompt = pattern.sub(replace_keyword, modified_prompt)

                def resolve_visual(match):
                    image = resolved_visuals[int(match.group(1))]
                    tokens_list = []
                    for index in range(image.shape[0]):
                        images_vl.append(image[index:index + 1])
                        tokens_list.append(v_token)
                    return "".join(tokens_list)

                modified_prompt = visual_marker_pattern.sub(resolve_visual, modified_prompt)
            else:
                # Fallback behavior: prepend all connected images in index-sorted order
                for num in sorted(raw_images.keys()):
                    display_name = ImageInputMapping.get_display_name(num, is_zero_indexed)
                    processed_img = processed_images[display_name]
                    for index in range(processed_img.shape[0]):
                        images_vl.append(processed_img[index:index + 1])
                if template_name not in {"qwen3vl", "qwen35"} and len(images_vl) >= 2 and not visual_fusion_config:
                    image_prompt_prefix = "".join(f"Image {idx + 1}: {v_token}\n" for idx in range(len(images_vl)))
                else:
                    image_prompt_prefix = v_token * len(images_vl)
                modified_prompt = image_prompt_prefix + modified_prompt

            video_frames = None
            if all_videos:
                if template_name not in {"qwen3vl", "qwen35"}:
                    raise ValueError("Video input is supported only by Core Qwen3-VL, Qwen3.5, and Gemma 4 models.")
                video_batches = []
                video_prompt_prefix = ""
                for vid_idx, vid in enumerate(all_videos, start=1):
                    vf, sampled_indices = prepare_qwen3vl_video_frames(vid, vlm_video_resolution, video_fps, sample_fps)
                    video_batches.append(vf)
                    vp = qwen3vl_video_prompt(sampled_indices, video_fps)
                    if vid_idx > 1 and vp.startswith("Video 1:"):
                        vp = f"Video {vid_idx}:" + vp[len("Video 1:"):]
                    video_prompt_prefix += vp
                video_frames = video_batches[0] if len(video_batches) == 1 else video_batches
                modified_prompt = video_prompt_prefix + modified_prompt

            if fusion_active:
                if not images_vl:
                    raise ValueError("Active visual fusion requires at least one resolved image source.")
                first = modified_prompt.find(v_token)
                if first < 0:
                    raise ValueError("Active visual fusion could not locate the resolved visual marker in the prompt.")
                modified_prompt = modified_prompt[:first] + v_token + modified_prompt[first + len(v_token):].replace(v_token, "")

            if template_name in {"qwen3vl", "qwen35"}:
                picture_number = 0

                def add_picture_id(_match):
                    nonlocal picture_number
                    picture_number += 1
                    return f"Picture {picture_number}: {v_token}"

                modified_prompt = re.sub(re.escape(v_token), add_picture_id, modified_prompt)

            # 5. Build Safe Non-Formatting Chat Template
            # We completely avoid standard formatting or f-strings which fail if prompts contain { } braces.
            full_prompt = ""

            # System prompt segment
            if effective_system_prompt and effective_system_prompt.strip():
                full_prompt += temp["system_prefix"] + effective_system_prompt + temp["system_suffix"]

            # User query segment
            full_prompt += temp["user_prefix"] + modified_prompt + temp["user_suffix"]

            # Assistant block entry
            full_prompt += temp["assistant_prefix"]

            if thinking and template_name == "qwen35":
                full_prompt += "<think>\n"
            elif not thinking and temp["suppress_thinking"]:
                full_prompt += temp["suppress_thinking"]

            prefill_open = ""
            if schema_active and not thinking:
                prefill_open = "[" if response_schema.get("type") == "array" else "{"
                full_prompt += prefill_open

            vlm_prune_config = read_vlm_token_prune_config(clip)
            if vlm_prune_config.get("strip_formatting_filler", False) and full_prompt:
                orig_len = len(full_prompt)
                full_prompt, saved_chars = strip_excessive_formatting_filler(full_prompt)
                if saved_chars > 0 and vlm_prune_config.get("log_stats", True):
                    logging.info("[UC_VlmTokenPruner] Stripped formatting filler: saved %d chars (%.1f%%).", saved_chars, 100.0 * saved_chars / orig_len)

            # 6. Setup Tokenizer Dispatch Arguments
            kwargs = {}
            if len(images_vl) > 0:
                kwargs["images"] = images_vl
                if len(images_vl) == 1:
                    kwargs["image"] = images_vl[0]

            # Use skip_template=True because we have assembled perfect, model-specific delimiters ourselves.
            tokens = None
            if not fusion_active and video_frames is None:
                tokens = clip.tokenize(full_prompt, skip_template=True, min_length=1, thinking=thinking, **kwargs)

        # 7. Extract Parameters from sampling_mode dynamic combo
        do_sample = sampling_mode.get("sampling_mode") == "on"
        temperature = sampling_mode.get("temperature", 1.0)
        top_k = sampling_mode.get("top_k", 50)
        top_p = sampling_mode.get("top_p", 1.0)
        min_p = sampling_mode.get("min_p", 0.0)
        resolved_seed = seed if seed is not None else sampling_mode.get("seed", None)
        repetition_penalty = sampling_mode.get("repetition_penalty", 1.0)
        presence_penalty = sampling_mode.get("presence_penalty", 0.0)
        empty_response_retries = sampling_mode.get("empty_response_retries", 0)

        # 8. Generation & Decoding
        generation_args = dict(do_sample=do_sample, max_length=max_length, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, seed=resolved_seed, mtp=mtp_val)
        attempts = empty_response_retries + 1 if do_sample and resolved_seed is not None else 1
        used_seed = int(resolved_seed) if resolved_seed is not None else 0
        generated_text = ""
        thinking_text = ""
        repeat_stop = max(0, int(repetition_stop_tokens)) if repetition_stop_tokens is not None else 128
        thinking_cap = max(0, int(max_thinking_tokens)) if max_thinking_tokens is not None else 0
        thinking_cap_active = bool(thinking and thinking_cap > 0 and thinking_cap < int(max_length))
        if kv_cache_capacity is not None:
            requested_kv_capacity = max(0, int(kv_cache_capacity))
        else:
            requested_kv_capacity = 0
        if requested_kv_capacity > 0:
            requested_kv_capacity = ((requested_kv_capacity + 4095) // 4096) * 4096
        dynprompt = cls.hidden.dynprompt if cls.hidden is not None else None
        state_output_wired = dynprompt is not None and any(value == [cls.hidden.unique_id, 3] for node_id in dynprompt.all_node_ids() for value in dynprompt.get_node(node_id)["inputs"].values())
        repair_retries = max(0, int(schema_repair_retries)) if schema_repair_retries is not None else 1
        abort_initial_close = (not state_output_wired) and (not (schema_active and repair_retries > 0))
        clip_attn_backend, clip_attn_min_tokens = read_clip_attention_config(clip)
        final_state = None
        vlm_prune_config = read_vlm_token_prune_config(clip)
        attempt_state = None
        try:
            for attempt in range(attempts):
                attempt_state = comfy.model_state.ModelState() if model_state is None else model_state.copy()
                if token_tracker is not None:
                    token_tracker.record_prefill(tokens, images_vl=images_vl, max_length=max_length, state=attempt_state)
                if resolved_seed is not None:
                    used_seed = (int(resolved_seed) + attempt) & 0xFFFFFFFFFFFFFFFF
                    generation_args["seed"] = used_seed

                early_stop_reason = None
                for _mtp_try in range(2):
                    phase1_args = {**generation_args, "max_length": thinking_cap} if thinking_cap_active else generation_args
                    if isinstance(attempt_state.metadata, dict) and "capacity" not in attempt_state.metadata:
                        if requested_kv_capacity > 0:
                            attempt_state.metadata["capacity"] = requested_kv_capacity
                        elif thinking_cap_active and not fusion_active:
                            attempt_state.metadata["capacity"] = estimate_thinking_cutoff_capacity(tokens, images_vl, max_length, video_frames=video_frames, full_prompt=full_prompt)
                    try:
                        on_tokens_cb = None
                        if token_tracker is not None:
                            token_tracker.begin_pass("generating", max_length=phase1_args.get("max_length", max_length), state=attempt_state)
                            on_tokens_cb = token_tracker.on_tokens
                        with scoped_textgen_attention_backend(clip_attn_backend, clip_attn_min_tokens), schema_guided_generation_context(clip, response_schema if schema_active else None, prefilled_open=prefill_open, thinking_prefilled=(thinking and template_name in {"qwen35", "gemma4"}), mtp=mtp_val, repetition_stop_tokens=repeat_stop, abort_on_json_close=abort_initial_close, on_tokens=on_tokens_cb):
                            if video_frames is not None:
                                generated_ids = generate_qwen3vl_video(clip, full_prompt, images_vl, video_frames, visual_fusion_config if fusion_active else None, phase1_args, thinking, model_state=attempt_state, vlm_prune_config=vlm_prune_config)
                            elif fusion_active:
                                if template_name == "qwen3vl":
                                    generated_ids = generate_fused_qwen3vl(clip, full_prompt, images_vl, visual_fusion_config, phase1_args, thinking)
                                else:
                                    generated_ids = generate_fused_qwen35(clip, full_prompt, images_vl, visual_fusion_config, phase1_args, thinking, model_state=attempt_state)
                            elif vlm_prune_config.get("mode", "off") != "off" and images_vl:
                                if template_name in {"qwen3vl", "qwen35"}:
                                    generated_ids = generate_qwen3vl_video(clip, full_prompt, images_vl, None, None, phase1_args, thinking, model_state=attempt_state, vlm_prune_config=vlm_prune_config)
                                else:
                                    logging.info("[UC_VlmTokenPruner] Skipping pruning for template %r (no grid metadata).", template_name)
                                    generated_ids = clip.generate(tokens, **phase1_args, state=attempt_state)
                            else:
                                generated_ids = clip.generate(tokens, **phase1_args, state=attempt_state)
                        break
                    except GenerationEarlyStop as exc:
                        generated_ids = exc.token_ids
                        early_stop_reason = exc.reason
                        if early_stop_reason == "repetition_loop":
                            logging.warning("[UC_TextGenerate] Stopped generation early after detecting a trailing repetition loop (%d tokens kept).", len(generated_ids))
                        elif early_stop_reason == "json_closed":
                            logging.info("[UC_TextGenerate] Stopped generation early after response_schema JSON closed (%d tokens kept).", len(generated_ids))
                        break
                    except RuntimeError as exc:
                        if _mtp_try == 0 and mtp_val not in (False, None, "off", 0) and is_mtp_cudagraph_pin_error(exc):
                            logging.warning("[UC_TextGenerate] Core failed CUDA graph capture on an unpinned CPU tensor during MTP; retrying once with mtp=False.")
                            attempt_state.release()
                            attempt_state = None
                            attempt_state = comfy.model_state.ModelState() if model_state is None else model_state.copy()
                            mtp_val = False
                            generation_args["mtp"] = False
                            continue
                        raise

                phase1_decoded = clip.decode(generated_ids, skip_special_tokens=True)
                cutoff_injected = ""
                phase2_decoded = ""
                last_gen_ids = list(generated_ids)
                last_gen_limit = phase1_args.get("max_length", max_length)
                active_turn_prefix = prefill_open
                active_turn_ids = list(generated_ids)
                if thinking_cap_active and early_stop_reason is None and len(generated_ids) >= thinking_cap:
                    phase1_raw = clip.decode(generated_ids, skip_special_tokens=False)
                    cutoff_prefill = ("[" if response_schema.get("type") == "array" else "{") if (schema_active and template_name != "gemma4") else prefill_open
                    thinking_closed, cutoff_injected = resolve_thinking_cutoff_plan(template_name, phase1_raw, phase1_decoded, schema_active, cutoff_prefill)
                    remaining_max_length = max(1, int(max_length) - len(generated_ids))
                    phase2_args = {**generation_args, "max_length": remaining_max_length}
                    phase2_prefill = cutoff_prefill if (schema_active and not thinking_closed) else ""
                    if not thinking_closed:
                        logging.info("[UC_TextGenerate] Reached max_thinking_tokens (%d); injecting close-thinking tag and continuing for up to %d tokens.", thinking_cap, remaining_max_length)
                    cont_ids = None
                    if isinstance(getattr(attempt_state, "metadata", None), dict) and bool(attempt_state.metadata.get("pending")):
                        if cutoff_injected:
                            cont_tokens = clip.tokenize(cutoff_injected, skip_template=True, min_length=1, thinking=False)
                        else:
                            cont_tokens = build_empty_continuation_tokens(clip, tokens)
                        fitted_len, avail_cap, saved_cap = fit_stateful_repair_max_length(attempt_state.metadata, cont_tokens, remaining_max_length, 0)
                        if fitted_len is not None:
                            if fitted_len < remaining_max_length:
                                phase2_args["max_length"] = fitted_len
                                logging.info("[UC_TextGenerate] Clamping thinking cutoff continuation max_length from %d to %d to fit saved KV cache capacity (%d).", remaining_max_length, fitted_len, saved_cap)
                            try:
                                on_tokens_cb = None
                                if token_tracker is not None:
                                    token_tracker.begin_pass("thinking_cutoff", max_length=phase2_args.get("max_length", remaining_max_length), state=attempt_state)
                                    on_tokens_cb = token_tracker.on_tokens
                                with scoped_textgen_attention_backend(clip_attn_backend, clip_attn_min_tokens), schema_guided_generation_context(clip, response_schema if schema_active else None, prefilled_open=phase2_prefill, thinking_prefilled=False, mtp=mtp_val, repetition_stop_tokens=repeat_stop, abort_on_json_close=abort_initial_close, on_tokens=on_tokens_cb):
                                    cont_ids = clip.generate(cont_tokens, **phase2_args, state=attempt_state)
                            except GenerationEarlyStop as exc:
                                cont_ids = exc.token_ids
                                early_stop_reason = exc.reason
                                if early_stop_reason == "repetition_loop":
                                    logging.warning("[UC_TextGenerate] Stopped thinking cutoff continuation early after detecting a trailing repetition loop (%d tokens kept).", len(cont_ids))
                                elif early_stop_reason == "json_closed":
                                    logging.info("[UC_TextGenerate] Stopped thinking cutoff continuation early after response_schema JSON closed (%d tokens kept).", len(cont_ids))
                        else:
                            logging.info("[UC_TextGenerate] Saved KV cache has only %d tokens remaining (capacity %d); switching to stateless thinking cutoff continuation.", avail_cap or 0, saved_cap or 0)
                    if cont_ids is None:
                        stateless_tokens = None
                        if template_name == "gemma4":
                            if not all_videos and not all_audios:
                                media = ("\n\n" + "\n\n\n\n".join("<|image><|image|><image|>" for _ in images_vl) + "\n\n") if images_vl else ""
                                stateless_prompt = f"<|turn>system\n<|think|>\n{effective_system_prompt}<turn|>\n<|turn>user\n{full_prompt}{media}<turn|>\n<|turn>model\n<|channel>thought\n{phase1_decoded}{cutoff_injected}"
                                gemma_cont_kwargs = {"images": images_vl}
                                if "max_soft_tokens" in tok_kwargs:
                                    gemma_cont_kwargs["max_soft_tokens"] = tok_kwargs["max_soft_tokens"]
                                stateless_tokens = clip.tokenize(stateless_prompt, skip_template=True, min_length=1, thinking=False, **gemma_cont_kwargs)
                        elif video_frames is None and not fusion_active:
                            stateless_prompt = full_prompt + phase1_decoded + cutoff_injected
                            stateless_tokens = clip.tokenize(stateless_prompt, skip_template=True, min_length=1, thinking=False, **kwargs)
                        if stateless_tokens is not None:
                            attempt_state.release()
                            attempt_state = comfy.model_state.ModelState() if model_state is None else model_state.copy()
                            try:
                                on_tokens_cb = None
                                if token_tracker is not None:
                                    token_tracker.begin_pass("thinking_cutoff", max_length=phase2_args.get("max_length", remaining_max_length), state=attempt_state)
                                    on_tokens_cb = token_tracker.on_tokens
                                with scoped_textgen_attention_backend(clip_attn_backend, clip_attn_min_tokens), schema_guided_generation_context(clip, response_schema if schema_active else None, prefilled_open=phase2_prefill, thinking_prefilled=False, mtp=mtp_val, repetition_stop_tokens=repeat_stop, abort_on_json_close=abort_initial_close, on_tokens=on_tokens_cb):
                                    cont_ids = clip.generate(stateless_tokens, **phase2_args, state=attempt_state)
                            except GenerationEarlyStop as exc:
                                cont_ids = exc.token_ids
                                early_stop_reason = exc.reason
                                if early_stop_reason == "repetition_loop":
                                    logging.warning("[UC_TextGenerate] Stopped thinking cutoff continuation early after detecting a trailing repetition loop (%d tokens kept).", len(cont_ids))
                                elif early_stop_reason == "json_closed":
                                    logging.info("[UC_TextGenerate] Stopped thinking cutoff continuation early after response_schema JSON closed (%d tokens kept).", len(cont_ids))
                    if cont_ids:
                        phase2_decoded = clip.decode(cont_ids, skip_special_tokens=True)
                        last_gen_ids = list(cont_ids)
                        last_gen_limit = phase2_args.get("max_length", remaining_max_length)
                        active_turn_prefix = prefill_open + phase1_decoded + cutoff_injected
                        active_turn_ids = list(cont_ids)
                        generated_ids = list(generated_ids) + list(cont_ids)
                raw_decoded = prefill_open + phase1_decoded + cutoff_injected + phase2_decoded
                split_tag = "<channel|>" if "<channel|>" in cutoff_injected else "</think>"
                open_think_prompt = full_prompt.rstrip().endswith("<think>")
                reasoning, sep, answer = raw_decoded.partition(split_tag)
                if not sep and not reasoning.lstrip().startswith("<think>") and not open_think_prompt:
                    reasoning, answer = "", raw_decoded
                thinking_text = reasoning.replace("<think>", "", 1).strip()
                answer_raw = answer.lstrip()
                generated_text = answer.strip()
                if final_state is not None:
                    final_state.release()
                final_state = attempt_state
                attempt_state = None
                if schema_active:
                    raw_answer = generated_text
                    if not raw_answer and thinking_text:
                        logging.warning("[UC_TextGenerate] Thinking exhausted max_length (%d) before closing </think>; response_schema output has no answer body.", max_length)
                    generated_text, schema_valid = conform_and_validate_response_schema(raw_answer, response_schema)
                    close_thinking = not raw_answer and bool(thinking_text)

                    def _needs_assistant_close(ids, closed_think, limit=max_length):
                        return bool(not closed_think and ids and len(ids) >= limit and clip.decode(ids[-1:], skip_special_tokens=False).strip() not in {"<|im_end|>", "<|endoftext|>", "<turn|>"})

                    close_assistant = _needs_assistant_close(last_gen_ids, close_thinking, last_gen_limit)
                    truncated_json = bool(raw_answer and close_assistant and is_truncated_response_schema_json(raw_answer, response_schema))
                    if (truncated_json or not (schema_valid and generated_text.strip())) and repair_retries > 0 and early_stop_reason != "repetition_loop":
                        has_pending = final_state is not None and isinstance(getattr(final_state, "metadata", None), dict) and bool(final_state.metadata.get("pending"))
                        if not has_pending:
                            logging.info("[UC_TextGenerate] Model state has no pending continuation; using stateless schema repair fallback (%d max retries).", repair_retries)
                        repair_temp = MODEL_TEMPLATES.get(template_name, {})
                        expect_array = response_schema.get("type") == "array"
                        base_prompt = full_prompt
                        gemma_base_prompt = None
                        accumulated_prompt = full_prompt
                        prior_thinking_text = thinking_text
                        active_split_tag = split_tag
                        active_open_think_prompt = open_think_prompt
                        last_output_tokens = min(len(generated_ids), max(512, len(raw_answer) // 2 + 256)) if (thinking_text and raw_answer) else len(generated_ids)
                        seen_invalid = {generated_text.strip()} if generated_text.strip() else set()
                        for repair_idx in range(repair_retries):
                            continue_truncated = bool(truncated_json and raw_answer)
                            errors = diagnose_response_schema_errors(raw_answer, response_schema)
                            if continue_truncated:
                                logging.warning("[UC_TextGenerate] JSON output truncated at max_length; continuing partial output (repair %d/%d)%s", repair_idx + 1, repair_retries, f": {' | '.join(errors[:5])}" if errors else ".")
                                repair_prompt = ""
                                repair_prefill = answer_raw
                            else:
                                logging.warning("[UC_TextGenerate] Schema validation failed (repair %d/%d): %s", repair_idx + 1, repair_retries, " | ".join(errors[:5]) or "unknown schema error")
                                repair_prompt, repair_prefill = build_schema_repair_prompt(errors, repair_temp, expect_array=expect_array, close_thinking=close_thinking, close_assistant=close_assistant)
                            repair_args = dict(generation_args)
                            if do_sample and resolved_seed is not None:
                                repair_args["seed"] = (used_seed + repair_idx + 1) & 0xFFFFFFFFFFFFFFFF
                            repair_tokens = None

                            def _prepare_stateless_repair() -> bool:
                                nonlocal gemma_base_prompt, accumulated_prompt, repair_tokens, repair_prompt, repair_prefill, final_state, attempt_state
                                prior_body = answer_raw[len(prefill_open):] if prefill_open and answer_raw.startswith(prefill_open) else answer_raw
                                if template_name == "gemma4":
                                    if all_videos or all_audios:
                                        logging.info("[UC_TextGenerate] Skipping stateless schema repair for Gemma 4 video/audio turn without pending state.")
                                        return False
                                    if gemma_base_prompt is None:
                                        think_tag = "<|think|>\n" if thinking else ""
                                        sys_turn = f"<|turn>system\n{think_tag}{effective_system_prompt}<turn|>\n" if (thinking or effective_system_prompt) else ""
                                        media = ("\n\n" + "\n\n\n\n".join("<|image><|image|><image|>" for _ in images_vl) + "\n\n") if images_vl else ""
                                        gemma_base_prompt = f"{sys_turn}<|turn>user\n{full_prompt}{media}<turn|>\n<|turn>model\n"
                                    thought_seg = f"<|channel>thought\n{prior_thinking_text}<channel|>" if prior_thinking_text else ""
                                    if continue_truncated:
                                        accumulated_prompt = f"{gemma_base_prompt}{thought_seg}{answer_raw}"
                                    else:
                                        if repair_prefill:
                                            if repair_prompt.endswith(repair_prefill):
                                                repair_prompt = repair_prompt[:-len(repair_prefill)]
                                            repair_prefill = ""
                                        clean_repair_prompt = repair_prompt
                                        if clean_repair_prompt.startswith("\n</think>"):
                                            clean_repair_prompt = clean_repair_prompt[len("\n</think>"):]
                                        if clean_repair_prompt.startswith("<|im_end|>\n"):
                                            clean_repair_prompt = clean_repair_prompt[len("<|im_end|>\n"):]
                                        clean_repair_prompt = clean_repair_prompt.lstrip()
                                        # Replace the prior invalid assistant turn instead of stacking every failed attempt in context.
                                        accumulated_prompt = f"{gemma_base_prompt}{thought_seg}{answer_raw}<turn|>\n<|turn>user\n{clean_repair_prompt}<turn|>\n<|turn>model\n"
                                    repair_tokens = clip.tokenize(accumulated_prompt, skip_template=True, min_length=1, thinking=False, **tok_kwargs)
                                else:
                                    think_open_tail = base_prompt.rstrip().endswith("<think>")
                                    if close_thinking:
                                        if think_open_tail:
                                            thinking_segment = prior_thinking_text
                                        elif prior_thinking_text:
                                            thinking_segment = f"<think>\n{prior_thinking_text}"
                                        else:
                                            thinking_segment = ""
                                            if repair_prompt.startswith("\n</think>"):
                                                repair_prompt = repair_prompt[len("\n</think>"):]
                                    elif think_open_tail:
                                        thinking_segment = f"{prior_thinking_text}</think>\n"
                                    elif prior_thinking_text:
                                        thinking_segment = f"<think>\n{prior_thinking_text}</think>\n"
                                    else:
                                        thinking_segment = ""
                                    if continue_truncated:
                                        accumulated_prompt = base_prompt + thinking_segment + prior_body
                                    else:
                                        turn_close = "" if (close_thinking or close_assistant) else (repair_temp.get("user_suffix") or "")
                                        # Replace the prior invalid assistant turn instead of stacking every failed attempt in context.
                                        accumulated_prompt = base_prompt + thinking_segment + prior_body + turn_close + repair_prompt
                                    if video_frames is None and not fusion_active and not (vlm_prune_config.get("mode", "off") != "off" and images_vl and template_name in {"qwen3vl", "qwen35"}):
                                        repair_tokens = clip.tokenize(accumulated_prompt, skip_template=True, min_length=1, thinking=False, **kwargs)
                                    else:
                                        repair_tokens = None
                                if final_state is not None:
                                    final_state.release()
                                    final_state = None
                                attempt_state = comfy.model_state.ModelState() if model_state is None else model_state.copy()
                                return True

                            if has_pending:
                                if continue_truncated:
                                    repair_tokens = build_empty_continuation_tokens(clip, tokens)
                                    fitted_max_len, avail_cap, saved_cap = fit_stateful_repair_max_length(getattr(final_state, "metadata", None), repair_tokens, max_length, 0, min_viable_tokens=min(max_length, 128))
                                else:
                                    repair_tokens = clip.tokenize(repair_prompt, skip_template=True, min_length=1, thinking=False)
                                    fitted_max_len, avail_cap, saved_cap = fit_stateful_repair_max_length(getattr(final_state, "metadata", None), repair_tokens, max_length, last_output_tokens)
                                if fitted_max_len is None:
                                    if template_name == "gemma4" and (all_videos or all_audios) and avail_cap is not None and avail_cap >= 1:
                                        repair_args["max_length"] = avail_cap
                                        logging.info("[UC_TextGenerate] Clamping stateful schema repair max_length from %d to %d to fit saved KV cache capacity (%d).", max_length, avail_cap, saved_cap)
                                        attempt_state = final_state.copy()
                                    else:
                                        logging.info("[UC_TextGenerate] Saved KV cache has only %d tokens remaining (capacity %d); switching to stateless schema repair with fresh cache.", avail_cap or 0, saved_cap or 0)
                                        has_pending = False
                                else:
                                    if fitted_max_len < max_length:
                                        repair_args["max_length"] = fitted_max_len
                                        logging.info("[UC_TextGenerate] Clamping stateful schema repair max_length from %d to %d to fit saved KV cache capacity (%d).", max_length, fitted_max_len, saved_cap)
                                    attempt_state = final_state.copy()
                            if not has_pending:
                                if not _prepare_stateless_repair():
                                    break
                            retried_mtp = False
                            retried_capacity = False
                            skip_repair = False
                            repair_early_stop_reason = None
                            for _repair_try in range(3):
                                try:
                                    # Keep abort_on_json_close off on non-final retries so Core saves pending KV state instead of re-prefilling.
                                    abort_repair_close = (not state_output_wired) and (repair_idx + 1 == repair_retries)
                                    on_tokens_cb = None
                                    if token_tracker is not None:
                                        token_tracker.begin_pass("repair", max_length=repair_args.get("max_length", max_length), state=attempt_state)
                                        on_tokens_cb = token_tracker.on_tokens
                                    with scoped_textgen_attention_backend(clip_attn_backend, clip_attn_min_tokens), schema_guided_generation_context(clip, response_schema, prefilled_open=repair_prefill, thinking_prefilled=False, mtp=mtp_val, repetition_stop_tokens=repeat_stop, abort_on_json_close=abort_repair_close, on_tokens=on_tokens_cb):
                                        if has_pending:
                                            repair_ids = clip.generate(repair_tokens, **repair_args, state=attempt_state)
                                        elif video_frames is not None:
                                            repair_ids = generate_qwen3vl_video(clip, accumulated_prompt, images_vl, video_frames, visual_fusion_config if fusion_active else None, repair_args, False, model_state=attempt_state, vlm_prune_config=vlm_prune_config)
                                        elif fusion_active:
                                            if template_name == "qwen3vl":
                                                repair_ids = generate_fused_qwen3vl(clip, accumulated_prompt, images_vl, visual_fusion_config, repair_args, False)
                                            else:
                                                repair_ids = generate_fused_qwen35(clip, accumulated_prompt, images_vl, visual_fusion_config, repair_args, False, model_state=attempt_state)
                                        elif vlm_prune_config.get("mode", "off") != "off" and images_vl and template_name in {"qwen3vl", "qwen35"}:
                                            repair_ids = generate_qwen3vl_video(clip, accumulated_prompt, images_vl, None, None, repair_args, False, model_state=attempt_state, vlm_prune_config=vlm_prune_config)
                                        else:
                                            repair_ids = clip.generate(repair_tokens, **repair_args, state=attempt_state)
                                    break
                                except GenerationEarlyStop as exc:
                                    repair_ids = exc.token_ids
                                    repair_early_stop_reason = exc.reason
                                    if exc.reason == "repetition_loop":
                                        logging.warning("[UC_TextGenerate] Stopped schema repair early after detecting a trailing repetition loop (%d tokens kept).", len(repair_ids))
                                    elif exc.reason == "json_closed":
                                        logging.info("[UC_TextGenerate] Stopped schema repair early after response_schema JSON closed (%d tokens kept).", len(repair_ids))
                                    break
                                except RuntimeError as exc:
                                    if not retried_mtp and mtp_val not in (False, None, "off", 0) and is_mtp_cudagraph_pin_error(exc):
                                        retried_mtp = True
                                        logging.warning("[UC_TextGenerate] Core failed CUDA graph capture on an unpinned CPU tensor during MTP schema repair; retrying once with mtp=False.")
                                        attempt_state.release()
                                        attempt_state = None
                                        attempt_state = final_state.copy() if (has_pending and final_state is not None) else (comfy.model_state.ModelState() if model_state is None else model_state.copy())
                                        mtp_val = False
                                        generation_args["mtp"] = False
                                        repair_args["mtp"] = False
                                        continue
                                    raise
                                except ValueError as exc:
                                    if has_pending and not retried_capacity and is_saved_cache_capacity_error(exc):
                                        retried_capacity = True
                                        logging.warning("[UC_TextGenerate] Saved KV cache capacity exceeded during stateful schema repair (%s); falling back to stateless repair with fresh cache.", exc)
                                        if attempt_state is not None:
                                            attempt_state.release()
                                            attempt_state = None
                                        has_pending = False
                                        repair_args["max_length"] = max_length
                                        if not _prepare_stateless_repair():
                                            skip_repair = True
                                            break
                                        continue
                                    raise
                            if skip_repair:
                                break
                            if final_state is not None:
                                final_state.release()
                            final_state = attempt_state
                            attempt_state = None
                            if continue_truncated:
                                if has_pending:
                                    active_turn_ids.extend(repair_ids)
                                    combined_raw = active_turn_prefix + clip.decode(active_turn_ids, skip_special_tokens=True)
                                    r_part, c_sep, a_part = combined_raw.partition(active_split_tag)
                                    if not c_sep and not r_part.lstrip().startswith("<think>") and not active_open_think_prompt:
                                        a_part = combined_raw
                                    repair_answer_raw = a_part.lstrip()
                                else:
                                    repair_answer_raw = answer_raw + clip.decode(repair_ids, skip_special_tokens=True)
                                    active_turn_prefix = answer_raw
                                    active_turn_ids = list(repair_ids)
                                    active_split_tag = "</think>"
                                    active_open_think_prompt = False
                                repair_answer = repair_answer_raw.strip()
                            else:
                                repair_raw = repair_prefill + clip.decode(repair_ids, skip_special_tokens=True)
                                _, repair_sep, repair_after = repair_raw.partition("</think>")
                                repair_answer_raw = (repair_after if repair_sep else repair_raw).lstrip()
                                repair_answer = repair_answer_raw.strip()
                                active_turn_prefix = repair_prefill
                                active_turn_ids = list(repair_ids)
                                active_split_tag = "</think>"
                                active_open_think_prompt = False
                            repair_text, repair_valid = conform_and_validate_response_schema(repair_answer, response_schema)
                            repair_close_assistant = _needs_assistant_close(repair_ids, False, repair_args.get("max_length", max_length))
                            repair_truncated = bool(repair_answer and repair_close_assistant and repair_early_stop_reason != "repetition_loop" and is_truncated_response_schema_json(repair_answer, response_schema))
                            generated_text = repair_text
                            if repair_valid and repair_text.strip() and not repair_truncated:
                                schema_valid = True
                                truncated_json = False
                                break
                            norm_repair = repair_text.strip()
                            if continue_truncated:
                                if repair_answer_raw == answer_raw and repair_truncated and not do_sample:
                                    logging.warning("[UC_TextGenerate] Stopping JSON continuation early: retry %d/%d made no progress under deterministic decoding.", repair_idx + 1, repair_retries)
                                    break
                                if norm_repair:
                                    seen_invalid.add(norm_repair)
                            else:
                                if norm_repair and norm_repair in seen_invalid and not do_sample:
                                    logging.warning("[UC_TextGenerate] Stopping schema repair early: retry %d/%d repeated the same invalid output under deterministic decoding.", repair_idx + 1, repair_retries)
                                    break
                                if norm_repair:
                                    seen_invalid.add(norm_repair)
                            raw_answer = repair_answer
                            answer_raw = repair_answer_raw
                            if not continue_truncated:
                                prior_thinking_text = ""
                            last_output_tokens = len(repair_ids)
                            has_pending = final_state is not None and isinstance(getattr(final_state, "metadata", None), dict) and bool(final_state.metadata.get("pending"))
                            close_thinking = False
                            close_assistant = repair_close_assistant
                            truncated_json = repair_truncated
                        if not schema_valid:
                            final_errors = diagnose_response_schema_errors(raw_answer, response_schema)
                            logging.warning("[UC_TextGenerate] Returning invalid response_schema output after repair loop: %s", " | ".join(final_errors[:5]) or "unknown schema error")
                        elif truncated_json:
                            logging.warning("[UC_TextGenerate] Returning truncated response_schema output after repair loop.")
                    if schema_valid and generated_text.strip():
                        break
                elif generated_text.strip():
                    break
        except Exception:
            if attempt_state is not None:
                attempt_state.release()
            if final_state is not None:
                final_state.release()
            raise

        if final_state is not None and not state_output_wired:
            model_management.register_ephemeral_model(final_state)

        if escape_parentheses:
            if schema_active:
                logging.warning("[UC_TextGenerate] Ignoring escape_parentheses because response_schema is connected; escaping parentheses produces invalid JSON.")
            else:
                generated_text = generated_text.replace("(", r"\(").replace(")", r"\)")
        return generated_text, used_seed, thinking_text, final_state


class UC_TextGenerateQwen35SystemPrompt(io.ComfyNode):
    """
    TextGenerate variant for Qwen3.5 models with custom system message support.
    Builds the chat template via string concatenation (never .format()) so any
    characters in user input, including { } \\ and control sequences, are safe.
    """

    @classmethod
    def define_schema(cls):
        sampling_options = [
            io.DynamicCombo.Option(
                key="on",
                inputs=[
                    io.Float.Input("temperature", default=0.7, min=0.01, max=2.0, step=0.000001, tooltip="Controls variety. Lower is more predictable; higher is more creative."),
                    io.Int.Input("top_k", default=64, min=0, max=1000, tooltip="Limits each word choice to the K most likely options. 0 turns it off."),
                    io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01, tooltip="Limits word choices to the most likely group. Higher values allow more variety."),
                    io.Float.Input("min_p", default=0.05, min=0.0, max=1.0, step=0.01, tooltip="Skips very unlikely word choices. 0 turns it off."),
                    io.Float.Input("repetition_penalty", default=1.05, min=0.0, max=5.0, step=0.01, tooltip="Discourages repeating the same text. 1 turns it off."),
                    io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, tooltip="Random number seed used when sampling mode is on."),
                    io.Float.Input("presence_penalty", optional=True, default=0.0, min=0.0, max=5.0, step=0.01, tooltip="Discourages reusing words already written. 0 turns it off."),
                ],
            ),
            io.DynamicCombo.Option(key="off", inputs=[]),
        ]

        return io.Schema(
            node_id="UC_TextGenerateQwen35SystemPrompt",
            display_name="Text Generate Qwen3.5 (System Prompt)",
            category="advanced/textgen",
            is_deprecated=True,
            description="Older node kept for saved workflows. Use Text Generate (TokenFusion) (UC_TextGenerate) instead.",
            search_aliases=["LLM", "VLM", "qwen", "qwen35", "system prompt", "textgen"],
            inputs=[
                io.Clip.Input("clip", tooltip="Text or vision language model that writes the reply."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=False, default="", tooltip="Message sent to the model. Braces can be used normally."),
                io.String.Input("system_message", multiline=True, dynamic_prompts=False, default="", tooltip="Optional instructions applied before the user message."),
                io.Image.Input("image", optional=True, tooltip="Optional image for the model to look at while writing its reply."),
                io.Int.Input("max_length", default=512, min=1, max=8192, tooltip="Maximum number of word pieces the model can write."),
                io.Boolean.Input("thinking", optional=True, default=False, tooltip="Include model thinking text when available."),
                io.Combo.Input("mtp", options=["auto", "off", "2", "3", "4", "5", "tree2s1", "tree2s2", "tree3s1", "tree4s1m8"], default="auto", optional=True, tooltip="Predicts several words at once to write faster when supported by the model. auto adjusts automatically; off turns it off."),
                ResponseSchema.Input("response_schema", display_name="response_schema", optional=True, tooltip="Optional format rule that guides and validates the reply into exact JSON fields. Multi-turn schema repair retries and model_state continuation are available on Text Generate (TokenFusion) (UC_TextGenerate)."),
                io.DynamicCombo.Input("sampling_mode", options=sampling_options, display_name="sampling_mode", tooltip="On varies replies using the seed. Off gives the same reply every time."),
            ],
            outputs=[io.String.Output(display_name="generated_text", tooltip="The text written by the model.")],
        )

    @classmethod
    def _build_prompt(cls, prompt: str, system_message: str, has_image: bool, thinking: bool) -> str:
        """
        Build the full Qwen3.5 chat-template string using concatenation only.
        No .format() / %-formatting; user-supplied strings are never interpolated,
        so { } and any other characters are completely safe.

        Template structure (matches qwen35.py Qwen35ImageTokenizer):
            [<|im_start|>system\\n{system_message}<|im_end|>\\n]   ... optional
            <|im_start|>user\\n
            [<|vision_start|><|image_pad|><|vision_end|>]          ... if image
            {prompt}<|im_end|>\\n
            <|im_start|>assistant\\n
            [<think>\\n</think>\\n]                                  ... if not thinking
        """
        result = ""

        # Optional system block
        if system_message and system_message.strip():
            result = "<|im_start|>system\n" + system_message + "<|im_end|>\n"

        # User block: image token placed before text per qwen35.py:761
        result += "<|im_start|>user\n"
        if has_image:
            result += "<|vision_start|><|image_pad|><|vision_end|>"
        result += prompt + "<|im_end|>\n"

        # Assistant block
        result += "<|im_start|>assistant\n"

        # Prime or suppress thinking to match qwen35.py template behavior
        if thinking:
            result += "<think>\n"
        else:
            result += "<think>\n</think>\n"

        return result

    @classmethod
    def execute(cls, clip, prompt, system_message, max_length, sampling_mode, image=None, thinking=False, mtp="auto", response_schema=None) -> io.NodeOutput:

        if isinstance(mtp, bool):
            mtp_val = mtp
        elif mtp is None or str(mtp).strip().lower() == "off":
            mtp_val = False
        elif str(mtp).strip().lower() == "auto":
            mtp_val = True
        else:
            mtp_val = str(mtp)

        formatted_prompt = cls._build_prompt(prompt=prompt, system_message=system_message, has_image=image is not None, thinking=thinking)
        schema_active = isinstance(response_schema, dict) and bool(response_schema)
        prefill_open = ""
        if schema_active and not thinking:
            prefill_open = "[" if response_schema.get("type") == "array" else "{"
            formatted_prompt += prefill_open

        # skip_template=True because we built the full template ourselves.
        # The tokenizer detects <|im_start|> prefix and skips its own template (qwen35.py:769).
        tokens = clip.tokenize(formatted_prompt, image=image, skip_template=True, min_length=1, thinking=thinking)

        do_sample = sampling_mode.get("sampling_mode") == "on"
        temperature = sampling_mode.get("temperature", 1.0)
        top_k = sampling_mode.get("top_k", 50)
        top_p = sampling_mode.get("top_p", 1.0)
        min_p = sampling_mode.get("min_p", 0.0)
        seed = sampling_mode.get("seed", None)
        repetition_penalty = sampling_mode.get("repetition_penalty", 1.0)
        presence_penalty = sampling_mode.get("presence_penalty", 0.0)

        for _mtp_try in range(2):
            try:
                with schema_guided_generation_context(clip, response_schema if schema_active else None, prefilled_open=prefill_open, thinking_prefilled=bool(thinking), mtp=mtp_val):
                    generated_ids = clip.generate(tokens, do_sample=do_sample, max_length=max_length, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, seed=seed, mtp=mtp_val)
                break
            except RuntimeError as exc:
                if _mtp_try == 0 and mtp_val not in (False, None, "off", 0) and is_mtp_cudagraph_pin_error(exc):
                    logging.warning("[UC_TextGenerateQwen35SystemPrompt] Core failed CUDA graph capture on an unpinned CPU tensor during MTP; retrying once with mtp=False.")
                    mtp_val = False
                    continue
                raise

        generated_text = prefill_open + clip.decode(generated_ids, skip_special_tokens=True)
        if schema_active:
            generated_text, _ = conform_and_validate_response_schema(generated_text, response_schema)
        return io.NodeOutput(generated_text)


class UC_MiniMaxH3PromptRepair(io.ComfyNode):
    """Text-only Qwen3.5 repair pass for MiniMax H3 lines still flagged after deterministic Tier 1 autocorrection."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3PromptRepair",
            display_name="H3 Prompt Repair",
            category="advanced/textgen",
            description="Fixes leftover multi-subject pronouns and subject-tag mistakes flagged by H3 JSON to Prompt using your loaded Qwen text model. Passes clean prompts straight through without loading the model.",
            search_aliases=["h3 prompt repair", "minimax h3 repair", "pronoun repair", "alias autocorrect"],
            inputs=[
                io.Clip.Input("clip", tooltip="Qwen language model used to rewrite only the lines flagged with leftover pronoun or subject-tag warnings."),
                io.String.Input("prompt", force_input=True, tooltip="Compiled MiniMax H3 prompt from H3 JSON to Prompt."),
                io.String.Input("prompt_state", force_input=True, tooltip="Structured prompt state JSON from H3 JSON to Prompt so repaired lines stay in sync with prompt builder outputs."),
                io.String.Input("validation_report", force_input=True, tooltip="Validation report JSON from H3 JSON to Prompt. If no lines are flagged, this node passes everything through unchanged without using GPU memory."),
            ],
            outputs=[
                io.String.Output("prompt", display_name="prompt", tooltip="Repaired MiniMax H3 prompt, or the original prompt unchanged when no lines were flagged."),
                io.String.Output("prompt_state", display_name="prompt_state", tooltip="Updated prompt state JSON matching the repaired prompt."),
                io.String.Output("validation_report", display_name="validation_report", tooltip="Updated validation report JSON after checking any repaired lines."),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt: str, prompt_state: str, validation_report: str) -> io.NodeOutput:
        try:
            report = json.loads(validation_report) if isinstance(validation_report, str) and validation_report.strip() else {}
        except Exception:
            report = {}
        if not isinstance(report, dict):
            report = {}

        flagged_lines = report.get("flagged_lines") or []
        if not isinstance(flagged_lines, list) or not flagged_lines:
            return io.NodeOutput(prompt, prompt_state, validation_report)

        parsed_state = None
        if isinstance(prompt_state, str) and prompt_state.strip():
            try:
                parsed_state = json.loads(prompt_state)
            except Exception:
                parsed_state = None

        state_obj = parsed_state if isinstance(parsed_state, dict) else None
        has_summary_dict = isinstance(state_obj.get("summary"), dict) if state_obj is not None else False
        segments_val = state_obj.get("segments") if state_obj is not None else None
        has_nonempty_segments = isinstance(segments_val, list) and len(segments_val) > 0
        if state_obj is None or (not has_summary_dict and not has_nonempty_segments):
            skip_msg = "Tier 2 repair skipped: prompt_state is empty, invalid JSON, or lacks repairable summary/segments."
            logging.warning("[UC_MiniMaxH3PromptRepair] %s", skip_msg)
            warnings_list = report.get("warnings")
            if not isinstance(warnings_list, list):
                warnings_list = []
                report["warnings"] = warnings_list
            if skip_msg not in warnings_list:
                warnings_list.append(skip_msg)
            return io.NodeOutput(prompt, prompt_state, json.dumps(report, ensure_ascii=False))

        subject_defs: list[str] = []
        defined_subject_ids: set[int] = set()
        raw_defs = state_obj.get("definitions") or state_obj.get("subjects") or []
        if isinstance(raw_defs, list):
            for entry in raw_defs:
                if isinstance(entry, str) and entry.strip():
                    line = entry.strip()
                    subject_defs.append(line)
                    for sid_str in re.findall(r"<Subject\s+([1-9][0-9]*)>", line):
                        defined_subject_ids.add(int(sid_str))
                elif isinstance(entry, dict):
                    raw_text = str(entry.get("raw") or "").strip()
                    if entry.get("kind") == "subject" and isinstance(entry.get("id"), int):
                        defined_subject_ids.add(int(entry["id"]))
                    if raw_text:
                        subject_defs.append(raw_text)
                        for sid_str in re.findall(r"<Subject\s+([1-9][0-9]*)>", raw_text):
                            defined_subject_ids.add(int(sid_str))
                    elif entry.get("kind", entry.get("type", "subject")) == "subject":
                        d_id = entry.get("id")
                        details = str(entry.get("text") or "").strip()
                        if isinstance(d_id, int):
                            defined_subject_ids.add(d_id)
                            if details.startswith(("is ", "are ")):
                                subject_defs.append(f"<Subject {d_id}> {details}")
                            elif details:
                                subject_defs.append(f"<Subject {d_id}> is {details}")
                            else:
                                subject_defs.append(f"<Subject {d_id}> is a primary visual subject.")

        if not subject_defs and isinstance(prompt, str) and prompt.strip():
            sec_m = re.search(
                r"^subject_definitions:\s*\n(.*?)(?=^(?:summary|retention_analysis|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music):|\Z)",
                prompt,
                re.MULTILINE | re.DOTALL,
            )
            if sec_m:
                for raw_line in sec_m.group(1).splitlines():
                    line = raw_line.strip()
                    if line:
                        subject_defs.append(line)
                        for sid_str in re.findall(r"<Subject\s+([1-9][0-9]*)>", line):
                            defined_subject_ids.add(int(sid_str))

        raw_cfg = report.get("validation_config")
        if isinstance(raw_cfg, dict) and raw_cfg:
            validation_cfg = dict(raw_cfg)
        else:
            preset_name = report.get("base_preset")
            validation_cfg = dict(get_minimax_h3_preset_spec(preset_name)) if preset_name else {}
            if report.get("envelope") and not validation_cfg.get("envelope"):
                validation_cfg["envelope"] = report["envelope"]
            if report.get("alias_policy") and not validation_cfg.get("alias_policy"):
                validation_cfg["alias_policy"] = report["alias_policy"]
        for tag_key in ("def_tags", "ret_tags"):
            if isinstance(validation_cfg.get(tag_key), list):
                validation_cfg[tag_key] = tuple(validation_cfg[tag_key])

        sys_msg, user_msg, masked_items = build_h3_repair_messages(subject_defs, flagged_lines)
        if not masked_items:
            return io.NodeOutput(prompt, prompt_state, validation_report)

        temp = MODEL_TEMPLATES["qwen35"]
        full_prompt = ""
        if sys_msg and sys_msg.strip():
            full_prompt += temp["system_prefix"] + sys_msg + temp["system_suffix"]
        full_prompt += temp["user_prefix"] + user_msg + temp["user_suffix"]
        full_prompt += temp["assistant_prefix"]
        if temp["suppress_thinking"]:
            full_prompt += temp["suppress_thinking"]

        tokens = clip.tokenize(full_prompt, skip_template=True, min_length=1, thinking=False)
        _, device = _load_qwen_textgen_model(clip, tokens=tokens, mtp=False)
        max_length = max(256, min(2048, len(user_msg) // 2 + 128))
        with _qwen_execution_context(clip, device):
            for _mtp_try in range(2):
                try:
                    generated_ids = clip.generate(tokens, do_sample=False, max_length=max_length, mtp=False)
                    break
                except RuntimeError as exc:
                    if _mtp_try == 0 and is_mtp_cudagraph_pin_error(exc):
                        logging.warning("[UC_MiniMaxH3PromptRepair] Core failed CUDA graph capture on an unpinned CPU tensor during MTP; retrying once with mtp=False.")
                        continue
                    raise
        raw_output = clip.decode(generated_ids, skip_special_tokens=True)

        repaired_prompt, repaired_state_str, updated_report = apply_h3_repair_output(
            raw_output,
            masked_items,
            state_obj,
            defined_subject_ids=defined_subject_ids,
            validation_cfg=validation_cfg,
            incoming_report=report,
        )
        logging.info(
            "[UC_MiniMaxH3PromptRepair] flagged=%d | repaired=%d | remaining_flagged=%d | valid=%s",
            len(flagged_lines),
            sum(1 for a in updated_report.get("autocorrections", []) if a.get("rule") == "tier2_qwen_repair"),
            len(updated_report.get("flagged_lines", [])),
            updated_report.get("valid"),
        )
        return io.NodeOutput(repaired_prompt, repaired_state_str, json.dumps(updated_report, ensure_ascii=False))

import contextvars
import hashlib
import json
import logging
import math
import numbers
import re
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

try:
    import jsonschema
except ImportError:
    jsonschema = None

import comfy.model_state
import comfy.ops
from comfy import model_management
from comfy.text_encoders.minimax import process_video_block
from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids

try:
    from comfy.text_encoders.token_stream import stream_generated_tokens
except ImportError:
    stream_generated_tokens = None

from .encoder_helpers import fuse_deepstack_layers, fuse_visual_token_sources, prepare_vlm_image
from .json_helpers import _find_balanced_json_bounds, parse_llm_json, strip_llm_json_wrappers
from .vlm_token_prune_helpers import DEFAULT_VLM_PRUNE_SCORER, build_embedding_keep_mask, build_token_keep_mask, read_vlm_token_prune_config, score_image_patch_importance, score_video_pair_importance, splice_pruned_visual_tokens

QWEN_IMAGE_PAD_ID = 151655
QWEN_VIDEO_PAD_ID = 151656
QWEN35_IMAGE_PAD_ID = 248056
QWEN35_VIDEO_PAD_ID = 248057
QWEN_IMAGE_PAD_IDS = frozenset({QWEN_IMAGE_PAD_ID, QWEN35_IMAGE_PAD_ID})
QWEN_VIDEO_PAD_IDS = frozenset({QWEN_VIDEO_PAD_ID, QWEN35_VIDEO_PAD_ID})
QWEN_VIDEO_TOKEN = "<|vision_start|><|video_pad|><|vision_end|>"
QWEN_MAX_VIDEO_FRAMES = 768


def _positive_fps(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"Qwen3-VL {name} must be a finite value greater than zero.")
    return float(value)


def prepare_qwen3vl_video_frames(video, resolution, video_fps, sample_fps, max_frames: int = QWEN_MAX_VIDEO_FRAMES) -> tuple[torch.Tensor, list[int]]:
    sources = list(video) if isinstance(video, (list, tuple)) else [video]
    source_frames = []
    for source in sources:
        if not torch.is_tensor(source) or source.ndim != 4 or source.shape[-1] != 3:
            raise ValueError("Qwen3-VL video requires BHWC RGB IMAGE tensors.")
        source_frames.extend(source[index:index + 1] for index in range(source.shape[0]))
    frame_count = len(source_frames)
    if frame_count < 1:
        raise ValueError("Qwen3-VL video requires at least one source frame.")
    source_fps = _positive_fps(video_fps, "video_fps")
    target_fps = min(_positive_fps(sample_fps, "sample_fps"), source_fps)
    indices = []
    sample_index = 0
    while True:
        source_index = int(math.floor(sample_index * source_fps / target_fps + 0.5))
        if source_index >= frame_count:
            break
        if not indices or source_index != indices[-1]:
            indices.append(source_index)
        sample_index += 1
    if max_frames and len(indices) > max_frames:
        logging.warning("[UC_TextGenerate] Sampled %d video frames at %.2f fps exceeds the %d-frame Qwen video limit; uniformly subsampling to %d frames.", len(indices), target_fps, max_frames, max_frames)
        indices = [indices[round(i * (len(indices) - 1) / (max_frames - 1))] for i in range(max_frames)]
    prepared = [prepare_vlm_image(source_frames[index], resolution) for index in indices]
    if len({tuple(frame.shape[1:3]) for frame in prepared}) != 1:
        raise ValueError("Qwen3-VL video frames must resolve to one common spatial size.")
    frames = torch.cat(prepared, dim=0)
    motion_delta = float((frames[1:] - frames[:-1]).abs().mean()) if frames.shape[0] > 1 else 0.0
    logging.info("UC_TextGenerate Qwen3-VL video: source_frames=%d sampled_frames=%d temporal_blocks=%d source_fps=%.4f sample_fps=%.4f first_index=%d last_index=%d motion_delta=%.8f", frame_count, len(indices), (len(indices) + 1) // 2, source_fps, target_fps, indices[0], indices[-1], motion_delta)
    if len(indices) % 2 == 1:
        frames = torch.cat([frames, frames[-1:]], dim=0)
        indices.append(indices[-1])
    return frames, indices


def qwen3vl_video_prompt(indices: list[int], video_fps, video_number: int = 1) -> str:
    source_fps = _positive_fps(video_fps, "video_fps")
    if not indices or len(indices) % 2 != 0:
        raise ValueError("Qwen3-VL video sampling must produce paired frame indices.")
    return f"Video {int(video_number)}: " + "".join(f"<{((indices[index] + indices[index + 1]) / 2) / source_fps:.1f} seconds>{QWEN_VIDEO_TOKEN}" for index in range(0, len(indices), 2))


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


def _visual_grid_shape(block):
    grid = block["extra"].get("grid")
    if grid is None:
        raise ValueError("Qwen3-VL visual source is missing its exact grid metadata.")
    values = grid.reshape(-1).tolist() if torch.is_tensor(grid) else list(grid)
    if len(values) < 3:
        raise ValueError(f"Qwen3-VL visual source received a malformed grid: {grid!r}.")
    shape = (int(values[-2]) // 2, int(values[-1]) // 2)
    size = block["embedding"].reshape(-1, block["embedding"].shape[-1]).shape[0]
    if shape[0] * shape[1] != size:
        raise ValueError(f"Qwen3-VL visual grid {shape} does not match its {size} embeddings.")
    return shape


def _load_qwen_generation_model(clip, tokens=None, mtp=None, model_state=None):
    model = _qwen_clip_model(clip)
    if model is None:
        raise ValueError("Qwen multimodal generation requires a supported Core Qwen model wrapper.")
    if hasattr(model, "reset_clip_options"):
        model.reset_clip_options()
    if mtp is not None and hasattr(model, "set_clip_options"):
        model.set_clip_options({"mtp": mtp})
    if hasattr(clip, "load_model"):
        if tokens is not None:
            clip.load_model(tokens)
        else:
            clip.load_model()
    device = getattr(getattr(clip, "patcher", None), "load_device", None) or getattr(model, "execution_device", None)
    if device is None:
        device = model.transformer.get_input_embeddings().weight.device
    if hasattr(model, "set_clip_options"):
        options = {"layer": None, "execution_device": device}
        if model_state is not None:
            options["model_state"] = model_state
        model.set_clip_options(options)
    return model, device


def _resolve_model_state(clip, model_state=None):
    """Return a patcher-owned ModelState, allocating an ephemeral one when omitted."""
    if model_state is None:
        state = comfy.model_state.ModelState()
        model_management.register_ephemeral_model(state)
    else:
        state = model_state
    state.owner = clip.patcher
    return state


def _model_state_fingerprint(model_state):
    if model_state is None:
        return None
    meta = getattr(model_state, "metadata", None)
    values = getattr(model_state, "_values", None)
    return {"version": getattr(values, "version", None), "length": meta.get("length") if isinstance(meta, dict) else None, "position": meta.get("position") if isinstance(meta, dict) else None}


def _qwen_execution_context(clip, device):
    stack = ExitStack()
    if hasattr(model_management, "cuda_device_context"):
        stack.enter_context(model_management.cuda_device_context(device))
    stage = getattr(clip, "cond_stage_model", None)
    if stage is not None and hasattr(stage, "modules") and getattr(device, "type", None) == "cuda" and hasattr(comfy.ops, "use_quantized_matmul"):
        stack.enter_context(comfy.ops.use_quantized_matmul(stage, device))
    return stack


def _preprocess_qwen3vl_image(model, device, image):
    embedding, extra = model.transformer.preprocess_embed({"type": "image", "data": image, "original_type": "image"}, device=device)
    if hasattr(model.transformer, "build_image_inputs"):
        if embedding is None or not isinstance(extra, dict) or extra.get("grid") is None or not extra.get("deepstack"):
            raise ValueError("Qwen3-VL image preprocessing did not return grid and DeepStack metadata.")
        return {"kind": "image", "embedding": embedding, "extra": extra}
    grid = extra.get("grid") if isinstance(extra, dict) else extra
    if embedding is None or grid is None:
        raise ValueError("Qwen3.5 image preprocessing did not return grid metadata.")
    return {"kind": "image", "embedding": embedding, "extra": {"grid": grid}}


def _preprocess_qwen3vl_video_pair(model, device, frames):
    flatten, grid = process_video_block(frames)
    visual_out = model.transformer.visual(flatten.to(device, dtype=torch.float32), grid)
    if hasattr(model.transformer, "build_image_inputs"):
        if not isinstance(visual_out, tuple) or len(visual_out) != 2:
            raise ValueError("Qwen3-VL video preprocessing did not return temporal and DeepStack embeddings.")
        embedding, deepstack = visual_out
        if embedding is None or not deepstack:
            raise ValueError("Qwen3-VL video preprocessing did not return temporal and DeepStack embeddings.")
        return {"kind": "video", "embedding": embedding, "extra": {"grid": grid, "deepstack": deepstack}}
    embedding = visual_out[0] if isinstance(visual_out, tuple) else visual_out
    if embedding is None:
        raise ValueError("Qwen3.5 video preprocessing did not return temporal embeddings.")
    return {"kind": "video", "embedding": embedding, "extra": {"grid": grid}}


def _fuse_preprocessed_qwen3vl_images(blocks, config, device):
    if not blocks:
        raise ValueError("Active visual fusion with video requires at least one image source.")
    shapes = [_visual_grid_shape(block) for block in blocks]
    size = blocks[0]["embedding"].reshape(-1, blocks[0]["embedding"].shape[-1]).shape[0]
    primary = [block["embedding"].reshape(-1, block["embedding"].shape[-1]).to(device) for block in blocks]
    mask_cache = {}
    fused = fuse_visual_token_sources(primary, config, device, mask_cache, size, shapes)
    extra = dict(blocks[0]["extra"])
    deepstacks = {index: block["extra"].get("deepstack") for index, block in enumerate(blocks)}
    if all(deepstacks.values()):
        extra["deepstack"] = fuse_deepstack_layers(deepstacks, config, device, mask_cache, size, shapes)
    return {"kind": "image", "embedding": fused, "extra": extra}


def _attach_preprocessed_visuals(rows, image_blocks, video_blocks):
    if len(rows) != 1:
        raise ValueError("Qwen3-VL mixed image/video generation requires one tokenizer batch.")
    image_queue = list(image_blocks)
    video_queue = list(video_blocks)
    tagged = []
    for index, value in enumerate(rows[0]):
        block = None
        if isinstance(value, numbers.Integral) and int(value) in QWEN_IMAGE_PAD_IDS and image_queue:
            block = image_queue.pop(0)
        elif isinstance(value, numbers.Integral) and int(value) in QWEN_VIDEO_PAD_IDS and video_queue:
            block = video_queue.pop(0)
        if block is not None:
            marker = {"type": "embedding", "data": block["embedding"], "_textgen_visual": block}
            rows[0][index] = marker
            tagged.append(marker)
    if image_queue or video_queue:
        raise ValueError("Qwen3-VL prompt did not contain every required image and video placeholder.")
    return tagged


def generate_qwen3vl_video(clip, full_prompt, images, video_frames, fusion_config, generation_args, thinking=False, model_state=None, vlm_prune_config=None):
    model = _qwen_clip_model(clip)
    if model is None:
        raise ValueError("Qwen multimodal generation requires a supported Core Qwen model wrapper.")
    has_deepstack = hasattr(model.transformer, "build_image_inputs")
    if not has_deepstack and (not hasattr(model.transformer, "visual") or not callable(getattr(model.transformer, "preprocess_embed", None))):
        raise ValueError("Video input requires a Core Qwen3-VL or Qwen3.5 model wrapper.")

    tokens = clip.tokenize(full_prompt, skip_template=True, min_length=1, thinking=thinking)
    state = None if has_deepstack else _resolve_model_state(clip, model_state)
    model, device = _load_qwen_generation_model(clip, tokens=tokens, mtp=generation_args.get("mtp"), model_state=state)

    prune_cfg = read_vlm_token_prune_config(clip) if vlm_prune_config is None else vlm_prune_config
    prune_active = prune_cfg.get("mode", "off") != "off" and fusion_config is None
    scoring_method = prune_cfg.get("scoring_method", DEFAULT_VLM_PRUNE_SCORER)

    with _qwen_execution_context(clip, device):
        block_keep_masks: dict[int, torch.Tensor | None] = {}
        t_visual = time.perf_counter()
        image_blocks = []
        for image in images:
            block = _preprocess_qwen3vl_image(model, device, image)
            if prune_active and prune_cfg.get("apply_to_images", True):
                if scoring_method == "pixel_detail":
                    grid_h, grid_w = _visual_grid_shape(block)
                    scores = score_image_patch_importance(image, grid_h, grid_w)
                    block_keep_masks[id(block)] = build_token_keep_mask(
                        scores,
                        mode=prune_cfg["mode"],
                        keep_ratio=prune_cfg["keep_ratio"],
                        min_keep_tokens=prune_cfg["min_keep_tokens"],
                        detail_threshold=prune_cfg["detail_threshold"],
                    )
                else:
                    block_keep_masks[id(block)] = build_embedding_keep_mask(
                        block["embedding"],
                        mode=prune_cfg["mode"],
                        scorer=scoring_method,
                        keep_ratio=prune_cfg["keep_ratio"],
                        min_keep_tokens=prune_cfg["min_keep_tokens"],
                        detail_threshold=prune_cfg["detail_threshold"],
                        hybrid_novelty_weight=prune_cfg["hybrid_novelty_weight"],
                        leverage_rank=prune_cfg["leverage_rank"],
                        leverage_subsample_cap=prune_cfg["leverage_subsample_cap"],
                    )
            image_blocks.append(block)
        if fusion_config is not None:
            if fusion_config.get("save_blended_embeds", False):
                logging.warning("UC_TextGenerate ignores save_blended_embeds in mixed image/video generation.")
            image_blocks = [_fuse_preprocessed_qwen3vl_images(image_blocks, fusion_config, device)]
        video_batches = [] if video_frames is None else (list(video_frames) if isinstance(video_frames, (list, tuple)) else [video_frames])
        video_blocks = []
        for batch in video_batches:
            prev_frame = None
            for index in range(0, batch.shape[0], 2):
                pair = batch[index:index + 2]
                block = _preprocess_qwen3vl_video_pair(model, device, pair)
                if prune_active and prune_cfg.get("apply_to_video", True):
                    if scoring_method == "pixel_detail":
                        grid_h, grid_w = _visual_grid_shape(block)
                        scores, motion = score_video_pair_importance(pair, grid_h, grid_w, prev_frame_hwc=prev_frame)
                        block_keep_masks[id(block)] = build_token_keep_mask(
                            scores,
                            mode=prune_cfg["mode"],
                            keep_ratio=prune_cfg["keep_ratio"],
                            min_keep_tokens=prune_cfg["min_keep_tokens"],
                            detail_threshold=prune_cfg["detail_threshold"],
                            motion_scores=motion,
                            motion_threshold=prune_cfg["motion_threshold"],
                        )
                    else:
                        motion = None
                        if scoring_method == "hybrid_diversity":
                            grid_h, grid_w = _visual_grid_shape(block)
                            _, motion = score_video_pair_importance(pair, grid_h, grid_w, prev_frame_hwc=prev_frame)
                        block_keep_masks[id(block)] = build_embedding_keep_mask(
                            block["embedding"],
                            mode=prune_cfg["mode"],
                            scorer=scoring_method,
                            keep_ratio=prune_cfg["keep_ratio"],
                            min_keep_tokens=prune_cfg["min_keep_tokens"],
                            detail_threshold=prune_cfg["detail_threshold"],
                            motion_scores=motion,
                            motion_threshold=prune_cfg["motion_threshold"],
                            hybrid_novelty_weight=prune_cfg["hybrid_novelty_weight"],
                            leverage_rank=prune_cfg["leverage_rank"],
                            leverage_subsample_cap=prune_cfg["leverage_subsample_cap"],
                        )
                prev_frame = pair[-1]
                video_blocks.append(block)
        visual_ms = (time.perf_counter() - t_visual) * 1000.0

        rows = _token_rows(tokens)
        tagged = _attach_preprocessed_visuals(rows, image_blocks, video_blocks)
        meta = state.metadata if state is not None and isinstance(state.metadata, dict) else {}
        resume = "pending" in meta
        if resume:
            if len(rows) != 1:
                raise ValueError("Continuing a saved generation supports one sequence")
            rows[0] = list(meta["pending"]) + rows[0]
        other_values = [value for row in rows for value in row if not isinstance(value, numbers.Integral)]
        embeds, _, _, embeds_info = model.process_tokens(rows, device)
        if len(embeds_info) != len(other_values):
            raise ValueError("Qwen3-VL could not preserve the prepared multimodal token layout.")

        tagged_ids = {id(marker) for marker in tagged}
        mapped = 0
        keep_masks: list[torch.Tensor | None] = []
        for source, info in zip(other_values, embeds_info, strict=True):
            if id(source) not in tagged_ids:
                keep_masks.append(None)
                continue
            block = source["_textgen_visual"]
            info["type"] = "image"
            info["extra"] = block["extra"]
            info["textgen_source_kind"] = block["kind"]
            keep_masks.append(block_keep_masks.get(id(block)))
            mapped += 1
        if mapped != len(tagged):
            raise ValueError("Qwen3-VL could not map every prepared visual embedding into the prompt.")

        logging.info("UC_TextGenerate Qwen3-VL media blocks: %s", [(info.get("textgen_source_kind"), int(info["index"]), int(info["size"])) for info in embeds_info if info.get("textgen_source_kind") is not None])

        splice_ms = 0.0
        if has_deepstack:
            position_ids, visual_mask, deepstack = model.transformer.build_image_inputs(embeds, embeds_info)
            if prune_active and any(m is not None for m in keep_masks):
                t_splice = time.perf_counter()
                embeds, embeds_info, position_ids, visual_mask, deepstack, stats = splice_pruned_visual_tokens(embeds, embeds_info, keep_masks, position_ids=position_ids, visual_pos_masks=visual_mask, deepstack_embeds=deepstack)
                splice_ms = (time.perf_counter() - t_splice) * 1000.0
                if prune_cfg.get("log_stats", True):
                    logging.info("[UC_VlmTokenPruner] Kept %d/%d visual tokens (dropped %d, %.1f%%) across %d media block(s).", stats.tokens_after, stats.tokens_before, stats.tokens_dropped, stats.drop_percent, stats.media_blocks)
            transformer_args = {k: v for k, v in generation_args.items() if k != "mtp"}
            t_gen = time.perf_counter()
            output = model.transformer.generate(embeds, **transformer_args, position_ids=position_ids, visual_pos_masks=visual_mask, deepstack_embeds=deepstack)
            generate_ms = (time.perf_counter() - t_gen) * 1000.0
            if prune_cfg.get("log_stats", True) or video_frames is not None:
                logging.info("[UC_TextGenerate] Phase timings: visual=%.1fms splice=%.1fms generate=%.1fms (seq=%d, media=%d).", visual_ms, splice_ms, generate_ms, int(embeds.shape[1]), len(tagged))
            return output
        position_ids = qwen2vl_mrope_position_ids(embeds_info, embeds.shape[1], embeds.device)
        if position_ids is None:
            raise ValueError("Qwen3.5 video generation could not rebuild multimodal MRoPE positions.")
        if prune_active and any(m is not None for m in keep_masks):
            t_splice = time.perf_counter()
            embeds, embeds_info, position_ids, _, _, stats = splice_pruned_visual_tokens(embeds, embeds_info, keep_masks, position_ids=position_ids)
            splice_ms = (time.perf_counter() - t_splice) * 1000.0
            if prune_cfg.get("log_stats", True):
                logging.info("[UC_VlmTokenPruner] Kept %d/%d visual tokens (dropped %d, %.1f%%) across %d media block(s).", stats.tokens_after, stats.tokens_before, stats.tokens_dropped, stats.drop_percent, stats.media_blocks)
        if resume:
            position_ids = position_ids + meta["position"]
        t_gen = time.perf_counter()
        output = model.transformer.generate(embeds, **generation_args, position_ids=position_ids, model_state=state)
        generate_ms = (time.perf_counter() - t_gen) * 1000.0
        if prune_cfg.get("log_stats", True) or video_frames is not None:
            logging.info("[UC_TextGenerate] Phase timings: visual=%.1fms splice=%.1fms generate=%.1fms (seq=%d, media=%d).", visual_ms, splice_ms, generate_ms, int(embeds.shape[1]), len(tagged))
        return output


def _strip_thinking_and_fences(text: str) -> str:
    candidate, _unstripped, _diagnostics = strip_llm_json_wrappers(text)
    return candidate


def _try_extract_balanced_json(text: str, expect_array: bool = False) -> tuple[Any, bool]:
    extracted, ok, _error_detail, diagnostics = parse_llm_json(text, expect_array=expect_array, allow_alt_root=True, repair=True, allow_truncated=True)
    if ok:
        for note in diagnostics:
            if note.startswith(("Repaired JSON syntax", "Closed truncated JSON", "Stripped dangling trailing backslash")):
                logging.warning("[UC_TextGenerate] %s", note)
    return extracted, ok


def _extract_balanced_json(text: str, expect_array: bool = False) -> Any:
    extracted, _ = _try_extract_balanced_json(text, expect_array=expect_array)
    return extracted


def _default_for_schema(schema: dict[str, Any]) -> Any:
    if not isinstance(schema, dict):
        return ""
    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        return schema["enum"][0]
    if "default" in schema:
        return schema["default"]
    stype = schema.get("type", "object")
    if isinstance(stype, list):
        stype = next((t for t in stype if t != "null"), stype[0] if stype else "string")
    if stype == "object":
        out: dict[str, Any] = {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        req = schema.get("required") if isinstance(schema.get("required"), list) else list(props.keys())
        for key in req:
            if key in props:
                out[key] = _default_for_schema(props[key])
        return out
    if stype == "array":
        min_items = int(schema.get("minItems", 0) or 0)
        item_schema = schema.get("items") if isinstance(schema.get("items"), dict) else {}
        return [_default_for_schema(item_schema) for _ in range(max(0, min_items))]
    if stype == "integer":
        low = schema.get("minimum")
        return int(low) if isinstance(low, (int, float)) else 0
    if stype == "number":
        low = schema.get("minimum")
        return float(low) if isinstance(low, (int, float)) else 0.0
    if stype == "boolean":
        return False
    return ""


def _conform_value_to_schema(value: Any, schema: dict[str, Any]) -> Any:
    if not isinstance(schema, dict):
        return value
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        if value in enum_vals:
            return value
        str_val = str(value or "").strip().lower()
        for candidate in enum_vals:
            if str(candidate).lower() == str_val:
                return candidate
        return enum_vals[0]

    stype = schema.get("type")
    if isinstance(stype, list):
        if value is None and "null" in stype:
            return None
        stype = next((t for t in stype if t != "null"), stype[0] if stype else "string")

    if stype == "object" or (stype is None and "properties" in schema):
        source = value if isinstance(value, dict) else {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        req = schema.get("required") if isinstance(schema.get("required"), list) else []
        out: dict[str, Any] = {}
        alias_map = {"caption": ("desc", "description", "summary"), "desc": ("caption", "description"), "label": ("type", "category"), "type": ("label", "category"), "palette": ("color_palette", "colors"), "color_palette": ("palette", "colors"), "bbox": ("box_2d", "box")}
        for key, prop_schema in props.items():
            raw_val = source.get(key)
            if raw_val is None and key in alias_map:
                for alt in alias_map[key]:
                    if alt in source and source[alt] is not None:
                        raw_val = source[alt]
                        break
            if raw_val is not None:
                conformed_val = _conform_value_to_schema(raw_val, prop_schema)
                if key == "text" and key not in req and str(out.get("label", source.get("label", "")) or "").strip().lower() not in ("", "text") and not str(conformed_val or "").strip():
                    continue
                out[key] = conformed_val
            elif key in req:
                out[key] = _default_for_schema(prop_schema)
        if not props:
            for k, v in source.items():
                out[str(k)] = v
        return out

    if stype == "array" or (stype is None and "items" in schema):
        raw_list = value if isinstance(value, list) else ([value] if value is not None and value != "" else [])
        item_schema = schema.get("items") if isinstance(schema.get("items"), dict) else None
        items = [_conform_value_to_schema(item, item_schema) if item_schema else item for item in raw_list]
        if isinstance(item_schema, dict) and item_schema.get("type") == "object":
            item_req = item_schema.get("required") if isinstance(item_schema.get("required"), list) else []
            if "bbox" in item_req:
                items = [it for it in items if isinstance(it, dict) and isinstance(it.get("bbox"), list) and len(it["bbox"]) == 4]
        elif isinstance(item_schema, dict) and item_schema.get("type") == "string" and "hex" in str(schema.get("description", "")).lower():
            items = [s for s in items if isinstance(s, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", s.strip())]
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and max_items >= 0:
            items = items[:max_items]
        min_items = int(schema.get("minItems", 0) or 0)
        while len(items) < min_items:
            items.append(_default_for_schema(item_schema or {}))
        return items

    if stype == "integer":
        try:
            num = int(round(float(value)))
        except (TypeError, ValueError):
            num = _default_for_schema(schema)
        low = schema.get("minimum")
        high = schema.get("maximum")
        if isinstance(low, (int, float)):
            num = max(int(math.ceil(low)), num)
        if isinstance(high, (int, float)):
            num = min(int(math.floor(high)), num)
        return num

    if stype == "number":
        try:
            num_f = float(value)
            if not math.isfinite(num_f):
                raise ValueError
        except (TypeError, ValueError):
            num_f = float(_default_for_schema(schema))
        low = schema.get("minimum")
        high = schema.get("maximum")
        if isinstance(low, (int, float)):
            num_f = max(float(low), num_f)
        if isinstance(high, (int, float)):
            num_f = min(float(high), num_f)
        return num_f

    if stype == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)

    if stype == "string":
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return str(value)

    return value


_SENTENCE_SPLIT_ABBREVS = frozenset({"mr", "mrs", "ms", "dr", "st", "prof", "sr", "jr", "vs", "etc", "no", "fig", "eq", "e.g", "i.e"})
_SENTENCE_BOUNDARY_RE = re.compile(r'([.!?]["\')\]]*)\s+(?=[A-Z<"\'(\[])')


def _split_packed_sentences(text: str) -> list[str]:
    """Split a multi-sentence string into separate sentences without breaking ellipses, decimals, or common abbreviations."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts: list[str] = []
    start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(cleaned):
        punct = match.group(1)
        end_idx = match.start(1)
        if punct.startswith(".") and end_idx > 0 and cleaned[end_idx - 1] == ".":
            continue
        if punct.startswith("."):
            word_match = re.search(r"([A-Za-z.]+)$", cleaned[start:end_idx])
            if word_match and word_match.group(1).lower().rstrip(".") in _SENTENCE_SPLIT_ABBREVS:
                continue
        seg = cleaned[start:match.end(1)].strip()
        if seg:
            parts.append(seg)
        start = match.end()
    tail = cleaned[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_packed_sentence_arrays(value: Any, schema: dict[str, Any]) -> Any:
    """Normalize sentence-array fields by stripping blank entries, splitting packed entries below minItems, and folding excess trailing entries above maxItems."""
    if not isinstance(schema, dict):
        return value
    stype = schema.get("type")
    types = stype if isinstance(stype, list) else ([stype] if isinstance(stype, str) else [])
    if isinstance(value, dict) and ("object" in types or isinstance(schema.get("properties"), dict)):
        props = schema.get("properties")
        if isinstance(props, dict):
            return {k: (_normalize_packed_sentence_arrays(v, props[k]) if k in props else v) for k, v in value.items()}
        return value
    if isinstance(value, list) and ("array" in types or isinstance(schema.get("items"), dict)):
        item_schema = schema.get("items")
        if not isinstance(item_schema, dict):
            return value
        item_type = item_schema.get("type")
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        desc = f"{schema.get('description', '')} {item_schema.get('description', '')}".lower()
        if item_type == "string" and "sentence" in desc and all(isinstance(it, str) for it in value):
            normalized = value
            if any(not it.strip() for it in normalized):
                non_empty = [it.strip() for it in normalized if it.strip()]
                if non_empty:
                    normalized = non_empty
            valid_min = isinstance(min_items, int) and not isinstance(min_items, bool)
            valid_max = isinstance(max_items, int) and not isinstance(max_items, bool)
            if valid_min and min_items >= 2 and len(normalized) < min_items:
                split_items: list[str] = []
                for entry in normalized:
                    split_items.extend(_split_packed_sentences(entry))
                if len(split_items) > len(normalized):
                    normalized = split_items
            min_bound = min_items if valid_min else 1
            if valid_max and max_items >= max(1, min_bound) and len(normalized) > max_items:
                normalized = normalized[:max_items - 1] + [" ".join(normalized[max_items - 1:])]
            if normalized is not value:
                return normalized
        return [_normalize_packed_sentence_arrays(item, item_schema) for item in value]
    return value


def _normalize_lossless_schema_values(value: Any, schema: dict[str, Any] | None, *, item_index: int | None = None) -> Any:
    """Apply strictly lossless schema-driven coercions before jsonschema validation to avoid full repair retries."""
    if not isinstance(schema, dict):
        return value
    schema_type = schema.get("type")
    if isinstance(value, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            out = dict(value)
            required = schema.get("required") if isinstance(schema.get("required"), list) else []
            required_set = set(required)
            for req_key in required:
                if req_key in out or req_key not in props:
                    continue
                prop_schema = props[req_key]
                if not isinstance(prop_schema, dict):
                    continue
                enum_vals = prop_schema.get("enum")
                if isinstance(enum_vals, list) and len(enum_vals) == 1:
                    out[req_key] = enum_vals[0]
                elif req_key == "id" and item_index is not None and prop_schema.get("type") == "integer":
                    out[req_key] = item_index
            for key, prop_schema in props.items():
                if key in out and isinstance(prop_schema, dict):
                    if out[key] is None and key not in required_set:
                        prop_type = prop_schema.get("type")
                        if prop_type != "null" and not (isinstance(prop_type, list) and "null" in prop_type) and not (isinstance(prop_schema.get("enum"), list) and None in prop_schema["enum"]) and not any(isinstance(v, dict) and v.get("type") == "null" for k in ("anyOf", "oneOf") for v in (prop_schema.get(k) or [])):
                            del out[key]
                            continue
                    out[key] = _normalize_lossless_schema_values(out[key], prop_schema)
            return out
        return value
    if isinstance(value, list):
        item_schema = schema.get("items")
        if not isinstance(item_schema, dict):
            return value
        out_list = [_normalize_lossless_schema_values(entry, item_schema, item_index=idx) for idx, entry in enumerate(value, start=1)]
        if item_schema.get("type") == "string" and all(isinstance(entry, str) for entry in out_list):
            non_empty = [entry.strip() for entry in out_list if entry.strip()]
            if non_empty and len(non_empty) < len(out_list):
                return non_empty
        return out_list
    if schema_type == "integer" and isinstance(value, float) and not isinstance(value, bool) and math.isfinite(value):
        return int(round(value))
    return value


def conform_and_validate_response_schema(text: str, response_schema: dict[str, Any] | None) -> tuple[str, bool]:
    """Extract balanced JSON, split packed multi-sentence array entries when needed for sentence schemas, and validate against ``response_schema`` without pre-filling defaults."""
    if not isinstance(response_schema, dict) or not response_schema:
        return text, True
    expect_array = response_schema.get("type") == "array"
    extracted, parsed_ok = _try_extract_balanced_json(text, expect_array=expect_array)
    if not parsed_ok:
        return text, False
    extracted = _normalize_lossless_schema_values(extracted, response_schema)
    extracted = _normalize_packed_sentence_arrays(extracted, response_schema)
    valid = True
    if jsonschema is not None:
        try:
            jsonschema.validate(instance=extracted, schema=response_schema)
        except Exception:
            valid = False
    serialized = json.dumps(extracted, ensure_ascii=False, separators=(",", ":"))
    return serialized, valid


def is_truncated_response_schema_json(text: str, response_schema: dict[str, Any] | None) -> bool:
    """Return True when ``text`` opens a JSON container for ``response_schema`` that never closed before EOF (including mid-key/mid-string cutoffs), and False for balanced or non-JSON outputs."""
    if not isinstance(response_schema, dict) or not response_schema or not text or not text.strip():
        return False
    expect_array = response_schema.get("type") == "array"
    _, complete_ok, _, _ = parse_llm_json(text, expect_array=expect_array, allow_alt_root=True, repair=True, allow_truncated=False)
    if complete_ok:
        return False
    candidate, unstripped_cleaned, _ = strip_llm_json_wrappers(text)
    open_ch = "[" if expect_array else "{"
    for src in (candidate, unstripped_cleaned, text):
        if not src:
            continue
        start, end, unclosed, _in_str = _find_balanced_json_bounds(src, open_ch=open_ch, allow_alt_root=True)
        if start >= 0:
            return bool(end <= start and unclosed)
    return False


def diagnose_response_schema_errors(text: str, response_schema: dict[str, Any] | None, *, max_errors: int = 8) -> list[str]:
    """Return concise formatted JSON schema validation errors (after sentence-array normalization) for logs and repair prompts."""
    if not isinstance(response_schema, dict) or not response_schema:
        return []
    expect_array = response_schema.get("type") == "array"
    extracted, parsed_ok, error_detail, _diagnostics = parse_llm_json(text, expect_array=expect_array, allow_alt_root=True, repair=True, allow_truncated=True)
    if not parsed_ok:
        if error_detail not in ("", "empty", "no_json"):
            return [f"Output contained invalid JSON: {error_detail}."]
        return [f"Output contained no valid JSON {'array' if expect_array else 'object'}."]
    if jsonschema is None:
        return []
    extracted = _normalize_lossless_schema_values(extracted, response_schema)
    extracted = _normalize_packed_sentence_arrays(extracted, response_schema)
    try:
        validator = jsonschema.validators.validator_for(response_schema)(response_schema)
        errors = sorted(validator.iter_errors(extracted), key=lambda e: ([str(p) for p in e.absolute_path], e.message))
    except Exception as exc:
        return [f"Invalid response_schema: {exc}"]
    formatted = []
    for err in errors:
        path = "$"
        for part in err.absolute_path:
            path += f"[{part}]" if isinstance(part, int) else f".{part}"
        if err.validator == "minItems" and isinstance(err.instance, list):
            detail = f"array is too short (got {len(err.instance)} items, minItems={err.validator_value})"
        elif err.validator == "maxItems" and isinstance(err.instance, list):
            detail = f"array is too long (got {len(err.instance)} items, maxItems={err.validator_value})"
        elif err.validator == "minLength" and isinstance(err.instance, str):
            detail = f"string is too short (got length {len(err.instance)}, minLength={err.validator_value})"
        elif err.validator == "maxLength" and isinstance(err.instance, str):
            detail = f"string is too long (got length {len(err.instance)}, maxLength={err.validator_value})"
        else:
            detail = err.message
            if len(detail) > 240:
                detail = detail[:237] + "..."
        formatted.append(f"{path}: {detail}")
        if len(formatted) >= max_errors:
            break
    return formatted


def build_schema_repair_prompt(errors: list[str], temp: dict[str, str], *, expect_array: bool, close_thinking: bool, close_assistant: bool) -> tuple[str, str]:
    """Build a follow-up repair turn prompt without thinking, reusing saved conversation state when available or falling back to a stateless re-prompt when pending chat state is unavailable."""
    repair_prefill = "[" if expect_array else "{"
    user_suffix = temp.get("user_suffix") or ""
    suppress_thinking = temp.get("suppress_thinking") or ""
    close_prefix = ("\n</think>" + user_suffix) if close_thinking else (user_suffix if close_assistant else "")
    error_lines = "\n".join(f"- {msg}" for msg in (errors or ["Output failed response_schema validation."]))
    repair_user = f"Your previous JSON response did not match the required schema:\n{error_lines}\nReturn ONLY the corrected valid JSON matching the schema. Do not include any explanation or markdown fences."
    prompt = close_prefix + (temp.get("user_prefix") or "") + repair_user + user_suffix + (temp.get("assistant_prefix") or "") + suppress_thinking + repair_prefill
    return prompt, repair_prefill


def _resolve_eos_token_id(clip: Any, transformer: Any) -> int:
    cfg = getattr(getattr(transformer, "model", None), "config", None)
    stop_tokens = getattr(cfg, "stop_tokens", None)
    if isinstance(stop_tokens, (list, tuple)):
        int_stops = [int(tok) for tok in stop_tokens if isinstance(tok, int)]
        if int_stops:
            return int_stops[-1]

    stage_tok = getattr(clip, "tokenizer", None)
    inner_name = getattr(stage_tok, "clip", None) if stage_tok is not None else None
    inner_tok = getattr(stage_tok, inner_name, None) if isinstance(inner_name, str) else None
    for candidate in (inner_tok, stage_tok):
        if candidate is None:
            continue
        hf_tok = getattr(candidate, "tokenizer", None)
        if hf_tok is not None:
            vocab = hf_tok.get_vocab() if callable(getattr(hf_tok, "get_vocab", None)) else None
            if isinstance(vocab, dict):
                for tok_text in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>"):
                    tok_val = vocab.get(tok_text)
                    if isinstance(tok_val, int):
                        return tok_val
            eos_id = getattr(hf_tok, "eos_token_id", None)
            if isinstance(eos_id, int):
                return eos_id
        end_tok = getattr(candidate, "end_token", None)
        if isinstance(end_tok, int):
            return end_tok
    return 151645


class GenerationEarlyStop(Exception):
    """Raised from a stream_generated_tokens callback to abort generation early after Core cleanup."""

    def __init__(self, token_ids, reason: str):
        super().__init__(reason)
        self.token_ids = list(token_ids)
        self.reason = reason


def detect_trailing_repetition_loop(ids, min_run: int) -> int | None:
    """Return trimmed length if the trailing token tail repeats >= 3 times across >= min_run tokens."""
    n = len(ids)
    if min_run <= 0 or n < min_run:
        return None
    max_period = min(n // 3, min_run)
    for period in range(1, max_period + 1):
        tail = ids[n - period:n]
        copies = 1
        pos = n - 2 * period
        while pos >= 0 and ids[pos:pos + period] == tail:
            copies += 1
            pos -= period
        if copies >= 3 and copies * period >= min_run:
            return n - (copies - 1) * period
    return None


@contextmanager
def schema_guided_generation_context(clip: Any, response_schema: dict[str, Any] | None, prefilled_open: str = "", thinking_prefilled: bool = False, mtp: Any = False, *, repetition_stop_tokens: int = 0, abort_on_json_close: bool = False, on_tokens: Any = None):
    track_json = isinstance(response_schema, dict) and bool(response_schema)
    repeat_min_run = max(0, int(repetition_stop_tokens)) if repetition_stop_tokens is not None else 0
    model = _qwen_clip_model(clip)
    transformer = getattr(model, "transformer", None) if model is not None else None
    orig_sample_token = getattr(transformer, "sample_token", None) if transformer is not None else None

    # Qwen3.5 speculative MTP drafts tokens without calling sample_token on accepted draft rows
    # or when sampling is off, so per-token brace tracking via sample_token cannot mirror ids.
    mtp_active = mtp not in (False, None, "off", 0) and getattr(transformer, "mtp", None) is not None
    patch_sample_token = track_json and not mtp_active and callable(orig_sample_token)

    if not patch_sample_token and stream_generated_tokens is None:
        yield
        return

    if not track_json:

        def _on_plain_tokens(ids: list[int]) -> None:
            model_management.throw_exception_if_processing_interrupted()
            if on_tokens is not None:
                on_tokens(ids)
            if repeat_min_run > 0:
                trimmed = detect_trailing_repetition_loop(ids, repeat_min_run)
                if trimmed is not None:
                    raise GenerationEarlyStop(ids[:trimmed], "repetition_loop")

        with stream_generated_tokens(_on_plain_tokens):
            yield
        return

    eos_token_id = _resolve_eos_token_id(clip, transformer) if patch_sample_token else None
    start_ch = "[" if response_schema.get("type") == "array" else "{"

    # O(1) incremental JSON brace/string/thinking tracker (avoids O(N^2) full-history decode/scan
    # and avoids GPU->CPU .item() syncs inside llama.py's comfy_aimdo.malloc_graph capture region).
    piece_cache: dict[int, str] = {}
    stack: list[str] = []
    started = False
    in_str = False
    esc = False
    in_thinking = bool(thinking_prefilled)
    tag_tail = ""
    finished = False
    json_close_idx: int | None = None
    post_close_grace_tokens = 16
    stream_consumed = 0
    saw_token_stream = False

    def _feed_json_chars(chunk: str) -> None:
        nonlocal started, in_str, esc, finished
        if finished or not chunk:
            return
        idx = 0
        if not started:
            start_idx = chunk.find(start_ch)
            if start_idx < 0:
                return
            started = True
            idx = start_idx
        for ch in chunk[idx:]:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if stack and stack[-1] == ch:
                    stack.pop()
                    if not stack:
                        finished = True
                        return

    gemma_channel_open_id: int | None = None
    gemma_channel_close_id: int | None = None
    tok_root = getattr(clip, "tokenizer", None)
    if tok_root is not None:
        clip_attr = getattr(tok_root, "clip", None)
        tok_candidates: list[Any] = []
        if isinstance(clip_attr, str):
            sub_by_clip = getattr(tok_root, clip_attr, None)
            if sub_by_clip is not None:
                tok_candidates.append(sub_by_clip)
        for attr in ("gemma4", "gemma4_4b", "gemma4_26b", "gemma4_31b"):
            sub = getattr(tok_root, attr, None)
            if sub is not None and sub not in tok_candidates:
                tok_candidates.append(sub)
        for sub in tok_candidates:
            outer_tok = getattr(sub, "tokenizer", None)
            inner_tok = getattr(outer_tok, "tokenizer", None) if outer_tok is not None else None
            for obj, meth in ((inner_tok, "token_to_id"), (outer_tok, "convert_tokens_to_ids"), (outer_tok, "token_to_id")):
                fn = getattr(obj, meth, None) if obj is not None else None
                if callable(fn):
                    try:
                        open_id = fn("<|channel>")
                        close_id = fn("<channel|>")
                    except Exception:
                        continue
                    if isinstance(open_id, int) and isinstance(close_id, int) and open_id >= 0 and close_id >= 0:
                        gemma_channel_open_id = open_id
                        gemma_channel_close_id = close_id
                        break
            if gemma_channel_close_id is not None:
                break

    def _feed_piece(piece: str) -> None:
        nonlocal in_thinking, tag_tail
        if finished or not piece:
            return
        if in_thinking:
            tag_tail = (tag_tail + piece)[-32:]
            low_tail = tag_tail.lower()
            for closer in ("</think>", "<channel|>"):
                end_pos = low_tail.find(closer)
                if end_pos >= 0:
                    in_thinking = False
                    after = tag_tail[end_pos + len(closer):]
                    tag_tail = ""
                    _feed_json_chars(after)
                    return
            return
        if not started:
            tag_tail = (tag_tail + piece)[-32:]
            low_tail = tag_tail.lower()
            if ("<think>" in low_tail and "</think>" not in low_tail) or ("<|channel>" in low_tail and "<channel|>" not in low_tail):
                in_thinking = True
                return
            for closer in ("</think>", "<channel|>"):
                end_pos = low_tail.rfind(closer)
                if end_pos >= 0:
                    piece = tag_tail[end_pos + len(closer):]
                    tag_tail = ""
                    break
        _feed_json_chars(piece)

    if prefilled_open and not in_thinking:
        _feed_json_chars(prefilled_open)

    def _consume_token_id(tok_id: int) -> None:
        nonlocal in_thinking, tag_tail
        if finished:
            return
        if gemma_channel_close_id is not None and tok_id == gemma_channel_close_id:
            in_thinking = False
            tag_tail = ""
            return
        if gemma_channel_open_id is not None and tok_id == gemma_channel_open_id and not started:
            in_thinking = True
            tag_tail = ""
            return
        piece = piece_cache.get(tok_id)
        if piece is None:
            try:
                piece = clip.decode([tok_id], skip_special_tokens=True)
                if not piece:
                    raw_piece = clip.decode([tok_id], skip_special_tokens=False)
                    low_raw = raw_piece.lower()
                    if any(tag in low_raw for tag in ("<think>", "</think>", "<|channel>", "<channel|>")):
                        piece = raw_piece
            except Exception:
                piece = ""
            piece_cache[tok_id] = piece
        _feed_piece(piece)

    def _on_committed_tokens(ids: list[int]) -> None:
        nonlocal stream_consumed, saw_token_stream, json_close_idx
        model_management.throw_exception_if_processing_interrupted()
        if on_tokens is not None:
            on_tokens(ids)
        saw_token_stream = True
        total = len(ids)
        while stream_consumed < total:
            was_finished = finished
            _consume_token_id(int(ids[stream_consumed]))
            stream_consumed += 1
            if finished and not was_finished and json_close_idx is None:
                json_close_idx = stream_consumed
            if finished and abort_on_json_close and not patch_sample_token:
                raise GenerationEarlyStop(ids[:stream_consumed], "json_closed")
            if finished and not patch_sample_token and json_close_idx is not None and (stream_consumed - json_close_idx) >= post_close_grace_tokens:
                raise GenerationEarlyStop(ids[:json_close_idx], "json_closed")
        if repeat_min_run > 0:
            trimmed = detect_trailing_repetition_loop(ids, repeat_min_run)
            if trimmed is not None:
                raise GenerationEarlyStop(ids[:trimmed], "repetition_loop")

    def guided_sample_token(logits, *args, **kwargs):
        next_tok = orig_sample_token(logits, *args, **kwargs)
        if finished:
            next_tok.fill_(eos_token_id)
            return next_tok
        # Never call .item() on CUDA tensors inside sample_token (breaks comfy_aimdo.malloc_graph);
        # real ComfyUI generation feeds committed token IDs after malloc_graph_end via stream_generated_tokens.
        if not saw_token_stream and (stream_generated_tokens is None or getattr(next_tok.device, "type", "cpu") == "cpu"):
            _consume_token_id(int(next_tok.reshape(-1)[0].item()))
        return next_tok

    if patch_sample_token:
        transformer.sample_token = guided_sample_token
    try:
        if stream_generated_tokens is not None:
            with stream_generated_tokens(_on_committed_tokens):
                yield
        else:
            yield
    finally:
        if patch_sample_token:
            transformer.sample_token = orig_sample_token


_MTP_CUDAGRAPH_PIN_ERROR = "Cannot copy between CPU and CUDA tensors during CUDA graph capture"


def is_mtp_cudagraph_pin_error(exc: Exception) -> bool:
    """Return True when Core fails CUDA graph capture on an unpinned CPU tensor during MTP.

    ComfyUI Core's Qwen3.5 MTPHead uses plain RMSNorm modules without `_v`, so
    `prefetch_queue_pop(..., enable_graph=True)` can enter CUDA graph capture
    while an MTP norm weight is still on unpinned CPU memory.
    """
    return isinstance(exc, RuntimeError) and _MTP_CUDAGRAPH_PIN_ERROR in str(exc)


_SAVED_CACHE_CAPACITY_PREFIX = "The saved cache holds "
_SAVED_CACHE_CAPACITY_MID = " tokens but this generation needs "


def is_saved_cache_capacity_error(exc: Exception) -> bool:
    """Return True when Core rejects a stateful continuation because saved KV cache capacity is exceeded."""
    msg = str(exc)
    return isinstance(exc, ValueError) and _SAVED_CACHE_CAPACITY_PREFIX in msg and _SAVED_CACHE_CAPACITY_MID in msg


def build_empty_continuation_tokens(clip: Any, tokens: Any = None) -> Any:
    """Build a single-sequence zero-token container keyed for ``clip`` so stateful continuation resumes strictly from ``state.metadata['pending']`` without injecting BOS or template tokens."""
    if isinstance(tokens, dict) and tokens:
        return {next(iter(tokens.keys())): [[]]}
    probe = clip.tokenize("", skip_template=True, min_length=0, thinking=False)
    if isinstance(probe, dict) and probe:
        return {next(iter(probe.keys())): [[]]}
    return [[]]


def fit_stateful_repair_max_length(state_metadata: Any, repair_tokens: Any, requested_max_length: int, prior_output_tokens: int = 0, *, slack: int = 32, min_viable_tokens: int | None = None) -> tuple[int | None, int | None, int | None]:
    """Compute a safe ``max_length`` for stateful schema repair against a fixed-capacity saved KV cache.

    Returns ``(fitted_max_length, available_tokens, saved_capacity)``:
    - ``(requested_max_length, None, None)`` when ``state_metadata`` does not declare fixed ``capacity`` and ``length``.
    - ``(requested_max_length, available, capacity)`` when full ``requested_max_length`` fits.
    - ``(available, available, capacity)`` when clamping fits at least ``min_viable`` output tokens without truncation.
    - ``(None, available, capacity)`` when remaining cache headroom is below ``min_viable`` and the caller should switch to a fresh stateless cache.
    """
    if not isinstance(state_metadata, dict):
        return requested_max_length, None, None
    capacity = state_metadata.get("capacity")
    length = state_metadata.get("length")
    if isinstance(capacity, bool) or isinstance(length, bool) or not isinstance(capacity, int) or not isinstance(length, int) or capacity <= 0 or length < 0:
        return requested_max_length, None, None

    prompt_tokens = 0
    if isinstance(repair_tokens, dict):
        first_val = next(iter(repair_tokens.values()), None)
        if isinstance(first_val, (list, tuple)) and first_val:
            prompt_tokens = len(first_val[0]) if isinstance(first_val[0], (list, tuple)) else len(first_val)
    elif isinstance(repair_tokens, (list, tuple)):
        prompt_tokens = len(repair_tokens)

    pending = state_metadata.get("pending")
    pending_tokens = len(pending) if isinstance(pending, (list, tuple)) else 1
    available = capacity - length - prompt_tokens - pending_tokens - max(0, int(slack))
    if available >= requested_max_length:
        return requested_max_length, available, capacity
    if min_viable_tokens is not None:
        min_viable = min(requested_max_length, max(1, int(min_viable_tokens)))
    else:
        min_viable = min(requested_max_length, max(512, max(0, int(prior_output_tokens)) + 256))
    if available >= min_viable:
        return available, available, capacity
    return None, available, capacity


def estimate_thinking_cutoff_capacity(tokens: Any, images_vl: list[Any] | None, max_length: int, past_length: int = 0, video_frames: Any = None, full_prompt: str = "") -> int:
    """Compute a 4096-aligned KV cache capacity upper bound covering Phase 1 thinking plus Phase 2 continuation."""
    text_tokens = 0
    if isinstance(tokens, dict) and tokens:
        first_batch = next(iter(tokens.values()))
        if isinstance(first_batch, (list, tuple)) and first_batch:
            text_tokens = len(first_batch[0])
    if text_tokens == 0 and isinstance(full_prompt, str) and full_prompt:
        text_tokens = max(1, math.ceil(len(full_prompt) / 3.5))
    visual_tokens = sum(max(1, math.ceil(int(img.shape[1]) / 28) * math.ceil(int(img.shape[2]) / 28)) for img in (images_vl or []))
    video_tokens = 0
    if video_frames is not None:
        if isinstance(video_frames, (list, tuple)):
            video_batches = list(video_frames)
        else:
            video_batches = [video_frames]
        for batch in video_batches:
            if batch is not None and hasattr(batch, "shape") and len(batch.shape) >= 3:
                temporal_pairs = max(1, (int(batch.shape[0]) + 1) // 2)
                spatial_tokens = max(1, math.ceil(int(batch.shape[1]) / 28) * math.ceil(int(batch.shape[2]) / 28))
                video_tokens += temporal_pairs * spatial_tokens
    needed = max(0, int(past_length)) + text_tokens + visual_tokens + video_tokens + max(1, int(max_length)) + 256
    return ((needed + 4095) // 4096) * 4096


def resolve_thinking_cutoff_plan(template_name: str, phase1_raw: str, phase1_decoded: str, schema_active: bool, prefill_open: str) -> tuple[bool, str]:
    """Return (thinking_closed, inject_text) after Phase 1 reaches max_thinking_tokens."""
    if template_name == "gemma4":
        closed = ("<channel|>" in phase1_raw) or ("</think>" in phase1_decoded)
        close_tag = "<channel|>\n"
    else:
        closed = ("</think>" in phase1_decoded) or ("</think>" in phase1_raw)
        close_tag = "\n</think>\n"
    if closed:
        return True, ""
    return False, close_tag + (prefill_open if schema_active else "")


def fingerprint_textgen_inputs(prompt="", system_prompt="", vlm_resolution=384, vlm_video_resolution=384, max_length=512, formula="", thinking=False, mtp="auto", escape_parentheses=False, sampling_mode=None, seed=None, video_fps=24.0, sample_fps=2.0, visual_fusion_config=None, response_schema=None, model_state=None, schema_repair_retries=1, repetition_stop_tokens=128, max_thinking_tokens=0, kv_cache_capacity=0) -> str:
    sampling = sampling_mode if isinstance(sampling_mode, dict) else {}
    mode = sampling.get("sampling_mode", "off")
    if mode == "on":
        resolved_seed = seed if seed is not None else sampling.get("seed", 0)
        normalized_sampling = {
            "sampling_mode": "on",
            "temperature": sampling.get("temperature", 0.7),
            "top_k": sampling.get("top_k", 64),
            "top_p": sampling.get("top_p", 0.95),
            "min_p": sampling.get("min_p", 0.05),
            "repetition_penalty": sampling.get("repetition_penalty", 1.05),
            "presence_penalty": sampling.get("presence_penalty", 0.0),
            "empty_response_retries": sampling.get("empty_response_retries", 4),
            "seed": int(resolved_seed) if resolved_seed is not None else 0,
        }
    else:
        normalized_sampling = {"sampling_mode": mode}

    if kv_cache_capacity is not None:
        normalized_kv_cache_capacity = max(0, int(kv_cache_capacity))
    else:
        normalized_kv_cache_capacity = 0

    payload = {
        "prompt": prompt,
        "system_prompt": system_prompt,
        "vlm_resolution": vlm_resolution,
        "vlm_video_resolution": vlm_video_resolution,
        "max_length": max_length,
        "formula": formula,
        "thinking": bool(thinking),
        "mtp": mtp,
        "escape_parentheses": bool(escape_parentheses),
        "sampling": normalized_sampling,
        "video_fps": video_fps,
        "sample_fps": sample_fps,
        "visual_fusion_config": visual_fusion_config if isinstance(visual_fusion_config, dict) else None,
        "response_schema": response_schema if isinstance(response_schema, dict) else None,
        "model_state": _model_state_fingerprint(model_state),
        "schema_repair_retries": int(schema_repair_retries) if schema_repair_retries is not None else 1,
        "repetition_stop_tokens": int(repetition_stop_tokens) if repetition_stop_tokens is not None else 128,
        "max_thinking_tokens": max(0, int(max_thinking_tokens)) if max_thinking_tokens is not None else 0,
        "kv_cache_capacity": normalized_kv_cache_capacity,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=repr).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


CLIP_ATTENTION_CONFIG_KEY = "uc_clip_attention"
CLIP_ATTENTION_BACKENDS = ("auto", "sdpa", "FlashAttention", "SageAttention", "ComfyKitchen")
DEFAULT_CLIP_ATTENTION_MIN_TOKENS = 128

_CLIP_ATTENTION_PATCH_LOCK = threading.RLock()
_ACTIVE_TEXTGEN_ATTENTION: contextvars.ContextVar[tuple[str, int, Any] | None] = contextvars.ContextVar("uc_textgen_attention", default=None)
_TEXTGEN_ATTENTION_INSTALLED: dict[int, list[Any]] = {}
_TEXTGEN_ATTENTION_MODULES = (
    "comfy.ldm.modules.attention",
    "comfy.text_encoders.llama",
    "comfy.text_encoders.qwen_vl",
    "comfy.text_encoders.qwen35",
    "comfy.text_encoders.gemma4",
)


def patch_clip_attention(clip, attention_backend: str = "auto", min_tokens: int = DEFAULT_CLIP_ATTENTION_MIN_TOKENS):
    """Clone ``clip`` and store text-generation attention backend settings on ``patcher.model_options``."""
    if attention_backend not in CLIP_ATTENTION_BACKENDS:
        raise ValueError(f"Unsupported clip attention backend {attention_backend!r}. Expected one of: {', '.join(CLIP_ATTENTION_BACKENDS)}.")
    if isinstance(min_tokens, bool) or not isinstance(min_tokens, numbers.Integral) or int(min_tokens) < 1:
        raise ValueError("min_tokens must be an integer >= 1.")

    patched = clip.clone()
    patcher = getattr(patched, "patcher", None)
    if patcher is None:
        return patched

    model_options = dict(getattr(patcher, "model_options", None) or {})
    if attention_backend == "auto":
        model_options.pop(CLIP_ATTENTION_CONFIG_KEY, None)
    else:
        model_options[CLIP_ATTENTION_CONFIG_KEY] = {
            "backend": attention_backend,
            "min_tokens": int(min_tokens),
        }
    patcher.model_options = model_options
    return patched


def read_clip_attention_config(clip) -> tuple[str, int]:
    """Read ``(backend, min_tokens)`` stored by ``patch_clip_attention`` without mutating ``clip``."""
    patcher = getattr(clip, "patcher", None)
    model_options = getattr(patcher, "model_options", None)
    if not isinstance(model_options, dict):
        return ("auto", DEFAULT_CLIP_ATTENTION_MIN_TOKENS)
    cfg = model_options.get(CLIP_ATTENTION_CONFIG_KEY)
    if not isinstance(cfg, dict):
        return ("auto", DEFAULT_CLIP_ATTENTION_MIN_TOKENS)
    backend = cfg.get("backend", "auto")
    if backend not in CLIP_ATTENTION_BACKENDS:
        backend = "auto"
    raw_min_tokens = cfg.get("min_tokens", DEFAULT_CLIP_ATTENTION_MIN_TOKENS)
    try:
        min_tokens = max(1, int(raw_min_tokens))
    except (TypeError, ValueError):
        min_tokens = DEFAULT_CLIP_ATTENTION_MIN_TOKENS
    return (backend, min_tokens)


def _try_import_sageattn():
    try:
        from sageattention import sageattn
        return sageattn if callable(sageattn) else None
    except Exception:
        return None


def _try_import_flash_attn():
    try:
        import comfy_kitchen
        ck_flash = getattr(comfy_kitchen, "flash_attention", None)
        if callable(ck_flash):
            return ck_flash
    except Exception:
        pass
    try:
        from flash_attn import flash_attn_func
        return flash_attn_func if callable(flash_attn_func) else None
    except Exception:
        return None


def _try_get_comfy_kitchen_int8(device):
    try:
        import comfy_kitchen
        avail = getattr(comfy_kitchen, "int8_attention_is_available", None)
        int8_fn = getattr(comfy_kitchen, "int8_attention", None)
        if callable(avail) and callable(int8_fn) and avail(device):
            return int8_fn
    except Exception:
        pass
    return None


def _resolve_q_len(q, skip_reshape: bool) -> int:
    if not torch.is_tensor(q) or q.ndim not in (3, 4):
        return 0
    if q.ndim == 4:
        return int(q.shape[2] if skip_reshape else q.shape[1])
    return int(q.shape[1])


def _wrap_textgen_attention_fn(backend: str, min_tokens: int, original_fn, fallback_fn=None):
    """Wrap a Core attention callable with backend dispatch while keeping decode/MTP/mask calls on ``original_fn``."""
    threshold = max(1, int(min_tokens))
    if backend == "auto":
        return original_fn

    def _wrapped(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        if mask is not None or not torch.is_tensor(q) or q.device.type == "cpu":
            return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        if backend == "sdpa":
            target = fallback_fn if callable(fallback_fn) else original_fn
            return target(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        if kwargs.get("enable_gqa") or kwargs.get("scale") is not None:
            return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        if _resolve_q_len(q, skip_reshape) < threshold:
            return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        if backend == "SageAttention":
            if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
                return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            sageattn = _try_import_sageattn()
            if sageattn is None:
                return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            if skip_reshape and q.ndim == 4:
                out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
                if not skip_output_reshape:
                    b, h, n, d = out.shape
                    out = out.transpose(1, 2).reshape(b, n, h * d)
                return out
            if not skip_reshape and q.ndim == 3:
                b, n_q, dim = q.shape
                d = dim // heads
                if dim != heads * d:
                    return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
                q4 = q.view(b, n_q, heads, d)
                k4 = k.view(b, k.shape[1], heads, d)
                v4 = v.view(b, v.shape[1], heads, d)
                out = sageattn(q4, k4, v4, tensor_layout="NHD", is_causal=False)
                return out.transpose(1, 2) if skip_output_reshape else out.reshape(b, n_q, dim)
            return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        if backend == "ComfyKitchen":
            if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
                return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            int8_fn = _try_get_comfy_kitchen_int8(q.device)
            if int8_fn is None:
                return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            if skip_reshape and q.ndim == 4:
                out = int8_fn(q, k, v)
                if not skip_output_reshape:
                    b, h, n, d = out.shape
                    out = out.transpose(1, 2).reshape(b, n, h * d)
                return out
            if not skip_reshape and q.ndim == 3:
                b, n_q, dim = q.shape
                d = dim // heads
                if dim != heads * d:
                    return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
                q4 = q.view(b, n_q, heads, d).transpose(1, 2)
                k4 = k.view(b, k.shape[1], heads, d).transpose(1, 2)
                v4 = v.view(b, v.shape[1], heads, d).transpose(1, 2)
                out = int8_fn(q4, k4, v4)
                return out if skip_output_reshape else out.transpose(1, 2).reshape(b, n_q, dim)
            return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        if backend == "FlashAttention":
            if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
                return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            flash_fn = _try_import_flash_attn()
            if flash_fn is None:
                return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            if skip_reshape and q.ndim == 4:
                out = flash_fn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                if skip_output_reshape:
                    return out.transpose(1, 2)
                b, n, h, d = out.shape
                return out.reshape(b, n, h * d)
            if not skip_reshape and q.ndim == 3:
                b, n_q, dim = q.shape
                d = dim // heads
                if dim != heads * d:
                    return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
                q4 = q.view(b, n_q, heads, d)
                k4 = k.view(b, k.shape[1], heads, d)
                v4 = v.view(b, v.shape[1], heads, d)
                out = flash_fn(q4, k4, v4)
                return out.transpose(1, 2) if skip_output_reshape else out.reshape(b, n_q, dim)
            return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        return original_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    return _wrapped


def _make_textgen_attention_dispatcher(orig_getter):

    def _scoped_getter(device, mask=False, small_input=False):
        orig_fn = orig_getter(device, mask=mask, small_input=small_input)
        active = _ACTIVE_TEXTGEN_ATTENTION.get()
        if active is None:
            return orig_fn
        # Do not skip small_input: Core text/vision encoders (qwen_vl, qwen35 vision,
        # llama, gemma4) pass small_input=True even for long unmasked vision/prefill calls.
        # _wrap_textgen_attention_fn keeps short decode/MTP steps (q_len < min_tokens),
        # masked causal calls, GQA, and custom-scale calls on orig_fn.
        if mask or (device is not None and getattr(device, "type", None) == "cpu"):
            return orig_fn
        active_backend, active_min_tokens, active_fallback = active
        return _wrap_textgen_attention_fn(active_backend, active_min_tokens, orig_fn, fallback_fn=active_fallback)

    return _scoped_getter


@contextmanager
def scoped_textgen_attention_backend(backend: str, min_tokens: int = DEFAULT_CLIP_ATTENTION_MIN_TOKENS):
    """Temporarily route text-encoder prefill attention to ``backend`` for the current context without disturbing other threads, streaming, or MTP CUDA graphs."""
    if not backend or backend == "auto":
        yield
        return

    core_attn = sys.modules.get("comfy.ldm.modules.attention")
    sdpa_fallback = getattr(core_attn, "attention_pytorch", None) if core_attn is not None else None
    touched: list[tuple[int, Any, Any]] = []

    with _CLIP_ATTENTION_PATCH_LOCK:
        for mod_name in _TEXTGEN_ATTENTION_MODULES:
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            mod_id = id(mod)
            entry = _TEXTGEN_ATTENTION_INSTALLED.get(mod_id)
            cur_getter = getattr(mod, "optimized_attention_for_device", None)
            if entry is not None and entry[0] is mod and cur_getter is entry[2]:
                entry[3] += 1
                touched.append((mod_id, mod, entry[2]))
                continue
            if not callable(cur_getter):
                continue
            dispatcher = _make_textgen_attention_dispatcher(cur_getter)
            _TEXTGEN_ATTENTION_INSTALLED[mod_id] = [mod, cur_getter, dispatcher, 1]
            mod.optimized_attention_for_device = dispatcher
            touched.append((mod_id, mod, dispatcher))

    token = _ACTIVE_TEXTGEN_ATTENTION.set((backend, int(min_tokens), sdpa_fallback))
    try:
        yield
    finally:
        _ACTIVE_TEXTGEN_ATTENTION.reset(token)
        with _CLIP_ATTENTION_PATCH_LOCK:
            for mod_id, mod, dispatcher in reversed(touched):
                entry = _TEXTGEN_ATTENTION_INSTALLED.get(mod_id)
                if entry is None or entry[0] is not mod or entry[2] is not dispatcher:
                    continue
                entry[3] -= 1
                if entry[3] <= 0:
                    _TEXTGEN_ATTENTION_INSTALLED.pop(mod_id, None)
                    if getattr(mod, "optimized_attention_for_device", None) is dispatcher:
                        mod.optimized_attention_for_device = entry[1]


def _count_text_tokens(tokens: Any) -> int:
    if tokens is None:
        return 0
    if isinstance(tokens, dict):
        first_val = next(iter(tokens.values()), None)
        if isinstance(first_val, (list, tuple)):
            total = 0
            for item in first_val:
                if isinstance(item, (list, tuple)):
                    total += len(item)
                else:
                    total += 1
            return total
        if isinstance(first_val, torch.Tensor):
            return int(first_val.numel())
        return 0
    if isinstance(tokens, (list, tuple)):
        return len(tokens)
    if isinstance(tokens, torch.Tensor):
        return int(tokens.numel())
    return 0


def _count_visual_tokens(images_vl: list[Any] | None) -> int:
    if not images_vl:
        return 0
    total = 0
    for img in images_vl:
        shape = getattr(img, "shape", None)
        if shape is not None and len(shape) >= 3:
            h_patches = math.ceil(int(shape[1]) / 28)
            w_patches = math.ceil(int(shape[2]) / 28)
            patch_count = h_patches * w_patches
            if patch_count < 1:
                patch_count = 1
            total += patch_count
    return total


def _measure_growing_token_count(token_ids: Any) -> int:
    if token_ids is None:
        return 0
    if isinstance(token_ids, int):
        return 1
    if isinstance(token_ids, torch.Tensor):
        return int(token_ids.numel())
    if isinstance(token_ids, (list, tuple)):
        return len(token_ids)
    return 0


class TextGenTokenTracker:
    """1 Hz throttled live token/KV-cache telemetry tracker for UC_TextGenerate."""

    EVENT_NAME = "uc.textgen.token_stats"

    def __init__(self, node_id: Any = None, turn_count: int = 1, emit_interval_s: float = 1.0, emit_enabled: bool = True):
        if node_id is None:
            self.node_id = None
        else:
            self.node_id = str(node_id)
        if turn_count is None or int(turn_count) < 1:
            self.turn_count = 1
        else:
            self.turn_count = int(turn_count)
        self.turn_index = 0
        self.phase = "prefill"
        self.prefill_tokens = 0
        self.text_tokens = 0
        self.visual_tokens = 0
        self._prior_pass_tokens = 0
        self._pass_tokens = 0
        self.generated_tokens = 0
        self.max_length = 0
        self.kv_used = 0
        self.kv_capacity = 0
        self.tokens_per_sec = 0.0
        self.elapsed_s = 0.0
        self._emit_interval_s = float(emit_interval_s)
        self._emit_enabled = bool(emit_enabled)
        self._start_ts = time.monotonic()
        self._gen_start_ts: float | None = None
        self._last_emit_ts = 0.0

    def begin_turn(self, turn_index: int) -> None:
        self.turn_index = int(turn_index)
        self.phase = "prefill"
        self.prefill_tokens = 0
        self.text_tokens = 0
        self.visual_tokens = 0
        self._prior_pass_tokens = 0
        self._pass_tokens = 0
        self.generated_tokens = 0
        self.max_length = 0
        self.tokens_per_sec = 0.0
        self.elapsed_s = 0.0
        self._start_ts = time.monotonic()
        self._gen_start_ts = None

    def record_prefill(self, tokens: Any, images_vl: list[Any] | None = None, max_length: int = 0, state: Any = None) -> None:
        self.text_tokens = _count_text_tokens(tokens)
        self.visual_tokens = _count_visual_tokens(images_vl)
        self.prefill_tokens = self.text_tokens + self.visual_tokens
        if max_length is not None and int(max_length) > 0:
            self.max_length = int(max_length)
        self.update_kv_from_state(state)
        self.set_phase("prefill")

    def update_kv_from_state(self, state: Any) -> None:
        if state is None:
            return
        metadata = getattr(state, "metadata", None)
        if not isinstance(metadata, dict):
            return
        for used_key in ("past_length", "kv_used", "length", "seq_len"):
            raw_used = metadata.get(used_key)
            if raw_used is not None:
                self.kv_used = max(0, int(raw_used))
                break
        for cap_key in ("capacity", "max_capacity", "kv_capacity"):
            raw_cap = metadata.get(cap_key)
            if raw_cap is not None:
                self.kv_capacity = max(0, int(raw_cap))
                break

    def begin_pass(self, phase: str, max_length: int | None = None, state: Any = None) -> None:
        self._prior_pass_tokens += self._pass_tokens
        self._pass_tokens = 0
        self.update_kv_from_state(state)
        self.set_phase(phase, max_length=max_length)

    def set_phase(self, phase: str, max_length: int | None = None) -> None:
        self.phase = str(phase)
        if max_length is not None and int(max_length) > 0:
            self.max_length = int(max_length)
        if self.phase in ("generating", "thinking_cutoff", "repair") and self._gen_start_ts is None:
            self._gen_start_ts = time.monotonic()
        self._emit(force=True)

    def on_tokens(self, token_ids: Any) -> None:
        count = _measure_growing_token_count(token_ids)
        if count <= self._pass_tokens:
            return
        if self._gen_start_ts is None:
            self._gen_start_ts = time.monotonic()
        self._pass_tokens = count
        self.generated_tokens = self._prior_pass_tokens + self._pass_tokens
        self._emit(force=False)

    def finish(self, state: Any = None) -> dict[str, Any]:
        self.update_kv_from_state(state)
        self.phase = "done"
        return self._emit(force=True)

    def build_payload(self) -> dict[str, Any]:
        now = time.monotonic()
        elapsed = now - self._start_ts
        if elapsed < 0.0:
            elapsed = 0.0
        self.elapsed_s = round(elapsed, 2)
        if self._gen_start_ts is not None and self.generated_tokens > 0:
            gen_elapsed = now - self._gen_start_ts
            if gen_elapsed > 0.0:
                self.tokens_per_sec = round(self.generated_tokens / gen_elapsed, 2)
            else:
                self.tokens_per_sec = 0.0
        else:
            self.tokens_per_sec = 0.0
        kv_used_est = self.kv_used
        if kv_used_est <= 0:
            kv_used_est = self.prefill_tokens + self.generated_tokens
        return {
            "node_id": self.node_id,
            "turn_index": self.turn_index,
            "turn_count": self.turn_count,
            "phase": self.phase,
            "prefill_tokens": self.prefill_tokens,
            "text_tokens": self.text_tokens,
            "visual_tokens": self.visual_tokens,
            "generated_tokens": self.generated_tokens,
            "max_length": self.max_length,
            "kv_used": kv_used_est,
            "kv_capacity": self.kv_capacity,
            "tokens_per_sec": self.tokens_per_sec,
            "elapsed_s": self.elapsed_s,
        }

    def _emit(self, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force and (now - self._last_emit_ts) < self._emit_interval_s:
            return {}
        payload = self.build_payload()
        self._last_emit_ts = now
        if not self._emit_enabled or not self.node_id:
            return payload
        try:
            from server import PromptServer
        except Exception:
            return payload
        server_instance = getattr(PromptServer, "instance", None)
        if server_instance is None:
            return payload
        send_sync = getattr(server_instance, "send_sync", None)
        if callable(send_sync):
            try:
                send_sync(self.EVENT_NAME, payload)
            except Exception:
                pass
        return payload

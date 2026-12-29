import logging
import math
import os
import re
import sys
import types

import comfy
import folder_paths
import node_helpers
import torch
from comfy_api.latest import io

import nodes

from ..helpers.encoder_helpers import (
    MINIMAX_H3_MEDIA_STRUCTURE,
    MOSS_IMAGE_EDIT_FORMATS,
    VISION_BLOCK,
    ImageInputMapping,
    blend_text_vectors,
    build_context_attention_bias,
    build_minimax_h3_media_config,
    build_token_to_conditioning_map,
    encode_embedding_classical_scaled_bias,
    encode_embedding_scaled_bias,
    evaluate_conditioning_consensus_blend,
    evaluate_conditioning_formula,
    evaluate_formula,
    execute_advanced_minimax_h3_image_to_video,
    execute_advanced_visual_consensus,
    execute_batch_minimax_h3_image_to_video,
    execute_minimax_h3_vlm_frame_guide,
    execute_minimax_h3_vlm_guide,
    execute_token_fusion_visual_conditioning,
    extract_and_flatten_images,
    find_subsequence,
    find_visual_token_range,
    format_flux3_prompt,
    format_minimax_h3_prompt,
    format_moss_image_prompt,
    format_qwen_image21_prompt,
    get_list_batch_size,
    is_flux3_text_encoder,
    is_klein_vl_text_encoder,
    is_list_batch_call,
    is_minimax_h3_text_encoder,
    is_moss_image_text_encoder,
    is_qwen_image21_text_encoder,
    krea2_attn_forward_weight,
    krea2_token_ids,
    krea2_user_content_span,
    load_vlm_image_tensor,
    normalize_h3_fusion_method,
    normalize_visual_fusion_method,
    prepare_image_placeholder_prompt,
    prepare_qwen_image21_image,
    prepare_vae_reference_image,
    prepare_vlm_image,
    qwen3vl_visual_encoder_path,
    resolve_embedding_output_path,
    resolve_moss_edit_format,
    resolve_reference_latent_output,
    save_source_visual_embeddings,
    save_uel_embedding_safetensors,
    slice_item_inputs,
    strip_contextual_weight_syntax,
    tokenize_minimax_h3_prompt,
    visual_fusion_grid,
)
from ..helpers.helper_functions import resize_nchw
from ..helpers.minimax_h3_cache_helpers import H3_CACHE_MODES
from ..helpers.minimax_h3_reference_media_helpers import H3_REF_IMAGE_PRUNE_MODES, execute_advanced_minimax_h3_reference_media_image_to_video, execute_batch_minimax_h3_reference_media_image_to_video


def apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode, reference_latents_method=None):
    if not ref_latents:
        return conditioning

    if is_qwen_image21_text_encoder(clip):
        return node_helpers.conditioning_set_values(conditioning, {"reference_latents": list(ref_latents)}, append=True)

    ref_values = {"reference_latents": list(ref_latents)}
    if reference_latents_method:
        ref_values["reference_latents_method"] = reference_latents_method

    stage = getattr(clip, "cond_stage_model", None)
    stage_names = " ".join(type(value).__name__ for value in (stage, getattr(stage, "clip_model", None), getattr(stage, "clip", None)) if value is not None).lower()
    if "parallel" in ref_latent_mode and "krea2" not in stage_names:
        # Keep semantic conditioning and reference-latent conditioning as separate
        # Comfy conditioning entries. Sequence concatenation is not a parallel stream.
        tokens_neutral = clip.tokenize("")
        conditioning_neutral = clip.encode_from_tokens_scheduled(tokens_neutral)
        out = [[tensor, metadata.copy()] for tensor, metadata in conditioning]
        for tensor, metadata in conditioning_neutral:
            neutral_meta = metadata.copy()
            neutral_meta["reference_latents"] = list(ref_latents)
            if reference_latents_method:
                neutral_meta["reference_latents_method"] = reference_latents_method
            out.append([tensor, neutral_meta])
        return out
    else:
        # Standard append mode
        return node_helpers.conditioning_set_values(conditioning, ref_values, append=True)


def multiply_conditioning(conditioning, multiplier):
    if multiplier == 1.0:
        return conditioning
    output = []
    for tensor, metadata in conditioning:
        new_metadata = metadata.copy()
        pooled = new_metadata.get("pooled_output")
        if pooled is not None:
            new_metadata["pooled_output"] = pooled * multiplier
        output.append([tensor * multiplier, new_metadata])
    return output


class UC_AttentionBiasTextEncode(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_AttentionBiasTextEncode", category="advanced/conditioning", display_name="Attention Bias Encode", inputs=[io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."), io.String.Input("text", multiline=True, dynamic_prompts=True, tooltip="Prompt text to encode with attention bias weighting.")], outputs=[io.Conditioning.Output(display_name="conditioning", tooltip="Encoded prompt guidance ready for sampling.")], is_experimental=True)

    @classmethod
    def execute(cls, clip, text) -> io.NodeOutput:
        if clip is None:
            raise RuntimeError("ERROR: clip input is invalid: None\n\nIf the clip is from a checkpoint loader node your checkpoint does not contain a valid clip or text encoder model.")

        if "<" not in text and ">" not in text and "=" not in text:
            tokens = clip.tokenize(text)
            return io.NodeOutput(clip.encode_from_tokens_scheduled(tokens))

        bias_pattern = re.compile(r"<([^>]+)=([0-9.-]+)>")
        split_pattern = re.compile(r"(<[^>]+=[0-9.-]+>)")
        segments = split_pattern.split(text)

        clean_text = ""
        biases_to_apply = []

        for segment in segments:
            if not segment:
                continue

            match = bias_pattern.fullmatch(segment)
            if match:
                bias_text, strength_str = match.groups()
                before = clip.tokenize(clean_text)
                key = next(iter(before))
                start_index = len(before[key][0])
                strength = float(strength_str)
                clean_text += bias_text
                after = clip.tokenize(clean_text)
                end_index = len(after[key][0])
                if end_index > start_index:
                    biases_to_apply.append({"start": start_index, "end": end_index, "strength": strength})
            else:
                clean_text += segment

        tokens = clip.tokenize(clean_text)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        if not biases_to_apply:
            return io.NodeOutput(conditioning)

        output = []
        for cond, metadata in conditioning:
            seq_len = cond.shape[1]
            key = next(iter(tokens))
            mapping = build_token_to_conditioning_map(tokens[key][0], cond)
            attn_mask = torch.zeros((1, seq_len, seq_len), dtype=cond.dtype, device=cond.device)
            for bias in biases_to_apply:
                strength = bias["strength"]
                if not math.isfinite(strength) or strength < 0:
                    raise ValueError("Attention weights must be finite and non-negative.")
                value = math.log(max(strength, 1e-6))
                if bias["start"] >= len(mapping):
                    continue
                start = mapping[bias["start"]][0]
                end = mapping[min(bias["end"] - 1, len(mapping) - 1)][1]
                if start < end:
                    # Key-column odds scaling. Row scaling would square the
                    # weighted intersection and is intentionally not applied.
                    attn_mask[:, :, start:end] += value
            new_metadata = metadata.copy()
            existing = new_metadata.get("attention_mask")
            if existing is not None and torch.is_tensor(existing):
                if existing.shape[-1] != seq_len:
                    raise ValueError("Existing attention mask does not match the encoded sequence length.")
                existing = existing.to(device=cond.device)
                if existing.dtype == torch.bool:
                    additive = torch.zeros(existing.shape, device=cond.device, dtype=cond.dtype)
                    additive.masked_fill_(~existing, -torch.finfo(cond.dtype).max)
                else:
                    additive = existing.to(dtype=cond.dtype)
                while additive.ndim < attn_mask.ndim:
                    additive = additive.unsqueeze(-2)
                attn_mask = attn_mask + additive
            new_metadata["attention_mask"] = attn_mask
            new_metadata["attention_mask_img_shape"] = (1, 1)
            output.append([cond, new_metadata])
        return io.NodeOutput(output)


# --- Type Definitions for Modular Configurations ---
TextBlendConfig = io.Custom("TEXT_BLEND_CONFIG")
VisualFusionConfig = io.Custom("VISUAL_FUSION_CONFIG")
VisualFusionImages = io.Custom("VISUAL_FUSION_IMAGES")
AdvancedConsensusConfig = io.Custom("ADVANCED_CONSENSUS_CONFIG")
VisualConsensusConfig = io.Custom("VISUAL_CONSENSUS_CONFIG")
MiniMaxH3MediaConfig = io.Custom("MINIMAX_H3_MEDIA_CONFIG")
MiniMaxH3ContextConfig = io.Custom("MINIMAX_H3_CONTEXT_CONFIG")
MiniMaxH3ClipContinuationMedia = io.Custom("MINIMAX_H3_CLIP_CONTINUATION_MEDIA")
MiniMaxH3ReferenceMedia = io.Custom("MINIMAX_H3_REFERENCE_MEDIA")


class UC_TextConsensusBlendConfig(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_TextConsensusBlendConfig",
            display_name="Text Consensus Blend Configurator",
            category="advanced/conditioning",
            inputs=[
                io.Combo.Input(
                    "blend_preset",
                    options=["off", "custom", "baseline", "power_blend", "high_clarity", "smooth", "varied_merge", "diverse_concept", "high_diversity_concept", "dsc_baseline", "dsc_high_clarity", "dsc_smooth", "dsc_varied_merge", "dsc_diverse_concept", "dsc_high_diversity_concept"],
                    default="baseline",
                    tooltip="Ready-made blend mode for combining multiple prompts. Set to 'off' to skip blending, or 'custom' to use the manual settings below.",
                ),
                io.Combo.Input("blend_method", options=["linear", "consensus"], default="consensus", tooltip="Used only when preset is 'custom'. 'consensus' lines up matching words and reduces noisy differences; 'linear' blends them straight together."),
                io.Combo.Input("consensus_type", options=["mean", "median"], default="median", tooltip="Used only when preset is 'custom'. 'median' ignores oddball differences across prompts; 'mean' takes a smooth average."),
                io.Combo.Input("alignment_method", options=["index", "similarity"], default="similarity", tooltip="Used only when preset is 'custom'. 'similarity' matches related words even in different order; 'index' matches words strictly by position."),
                io.Float.Input("alignment_threshold", default=0.4, min=0.0, max=1.0, step=0.01, tooltip="Used with 'similarity' alignment. How close two words must be in meaning to be paired together (higher = stricter matching)."),
                io.Float.Input("similarity_threshold", default=0.0, min=-1.0, max=1.0, step=0.01, tooltip="Drops words that disagree too much with the shared group meaning (higher = stricter filtering)."),
                io.Float.Input("power_alpha", default=2.0, min=0.0, max=10.0, step=0.1, tooltip="How strongly oddball words are pushed down. Higher values ignore disagreeing words more sharply (default 2.0)."),
                io.Float.Input("diversity_beta", default=0.0, min=0.0, max=10.0, step=0.1, tooltip="Turns down repeated common details so unique details stand out more. 0 turns it off."),
                io.Boolean.Input("rescale_norm", default=True, tooltip="When on, keeps the blended prompt strength balanced so images do not look faded or washed out."),
                io.Float.Input("global_scale", default=1.0, min=0.0, max=10.0, step=0.01, tooltip="Overall strength of the blended prompt. 1.0 keeps normal strength; lower weakens it; higher strengthens it."),
                io.Boolean.Input("dynamic_similarity_contrast", default=False, tooltip="When on, widens small agreement differences so matching and non-matching words separate more clearly."),
                io.Boolean.Input("soft_comfort_bandpass", default=False, tooltip="When on, softens the variety filter limit to avoid harsh jumps in prompt strength."),
                io.Float.Input("position_weight", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="Prefers matching words that sit near the same spot in each prompt. 0 matches purely by meaning."),
                io.Boolean.Input("preserve_common_prefix", default=False, tooltip="When on, keeps the identical opening section of the first prompt completely unchanged."),
            ],
            outputs=[TextBlendConfig.Output("text_blend_config", display_name="blend_config", tooltip="Prompt blending settings to connect to a Consensus or H3 Video Configurator node.")],
        )

    @classmethod
    def execute(
        cls,
        blend_preset: str,
        blend_method: str,
        consensus_type: str,
        alignment_method: str,
        alignment_threshold: float,
        similarity_threshold: float,
        power_alpha: float,
        diversity_beta: float,
        rescale_norm: bool,
        global_scale: float,
        dynamic_similarity_contrast: bool = False,
        soft_comfort_bandpass: bool = False,
        position_weight: float = 0.0,
        preserve_common_prefix: bool = False,
    ) -> io.NodeOutput:
        config = {
            "blend_preset": blend_preset,
            "blend_method": blend_method,
            "consensus_type": consensus_type,
            "alignment_method": alignment_method,
            "alignment_threshold": alignment_threshold,
            "similarity_threshold": similarity_threshold,
            "power_alpha": power_alpha,
            "diversity_beta": diversity_beta,
            "rescale_norm": rescale_norm,
            "global_scale": global_scale,
            "dynamic_similarity_contrast": dynamic_similarity_contrast,
            "soft_comfort_bandpass": soft_comfort_bandpass,
            "position_weight": position_weight,
            "preserve_common_prefix": preserve_common_prefix,
        }
        return io.NodeOutput(config)


class UC_VisualFusionConfig(io.ComfyNode):
    """
    Configuration node for visual component fusion.
    Specifies methods for blending or spatially interleaving isolated visual token vectors,
    and provides controls to save dynamically blended visual embeddings directly to disk.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_VisualFusionConfig",
            display_name="Visual Component Fusion Configurator",
            category="advanced/conditioning",
            inputs=[
                io.Combo.Input(
                    "visual_fusion_method",
                    options=["off", "linear", "spatial-checkerboard", "spatial-block-interleave", "spatial-dither-random"],
                    default="spatial-checkerboard",
                    tooltip="How to mix multiple images together inside the vision encoder. Spatial methods weave pieces from each image in a repeatable grid pattern.",
                ),
                io.Int.Input("visual_block_size", default=2, min=1, max=8, step=1, tooltip="Used by spatial-block-interleave. Sets how large each woven square patch is (higher = bigger chunks from each image)."),
                io.Float.Input("dither_ratio", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="Active for spatial-dither-random. Probability of selecting the first image. Remaining images are selected with a checkerboard pattern."),
                io.Boolean.Input("save_blended_embeds", default=False, tooltip="When on, saves the combined visual data to a .safetensors file so you can reuse it later. Skipped plain areas are left out when pruning is on."),
                io.String.Input("save_path", default="blended_visual_embeds.safetensors", tooltip="File name (or subfolder/name) inside models/embeddings where the saved file will be written."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True, tooltip="Random number seed that controls the dither mixing pattern."),
                io.Combo.Input("visual_encoder_path", options=["grid-deepstack", "legacy-flat"], default="grid-deepstack", tooltip="Which vision encoding style to use. grid-deepstack (default) uses the newer standard layout; legacy-flat keeps the older flat layout for reproducing past workflows."),
                io.Combo.Input(
                    "dither_secondary_pattern",
                    options=["checkerboard", "block-interleave", "dither-random-reverse", "dither-random-forward"],
                    default="checkerboard",
                    tooltip="Order used to mix images 2 and up in spatial-dither-random. reverse blends from the last image back to image 1; forward starts with images 1 and 2 and adds the rest.",
                ),
                io.Boolean.Input("dither_mask_cleanup", default=False, tooltip="When on, smooths out tiny single-dot specks in the mixing pattern without changing how much of each image is kept."),
                io.Float.Input("spatial_perturbation", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="Adds random spot swaps between images without changing each image's share. Higher values scatter pieces more loosely."),
                io.Boolean.Input("combine_video_embeds", default=True, tooltip="Save all MiniMax H3 video visual blocks as one ordered embedding. Disable to save one embedding per two-frame video block."),
            ],
            outputs=[VisualFusionConfig.Output("visual_fusion_config", display_name="fusion_config", tooltip="Image-blending settings to connect to a fusion-capable encoder node.")],
        )

    @classmethod
    def execute(
        cls,
        visual_fusion_method: str,
        visual_block_size: int,
        dither_ratio: float,
        save_blended_embeds: bool = False,
        save_path: str = "blended_visual_embeds.safetensors",
        seed: int = 0,
        visual_encoder_path: str = "grid-deepstack",
        dither_secondary_pattern: str = "checkerboard",
        dither_mask_cleanup: bool = False,
        spatial_perturbation: float = 0.0,
        combine_video_embeds: bool = True,
    ) -> io.NodeOutput:
        config = {
            "visual_fusion_method": visual_fusion_method,
            "visual_block_size": visual_block_size,
            "dither_ratio": dither_ratio,
            "seed": seed,
            "visual_encoder_path": visual_encoder_path,
            "dither_secondary_pattern": dither_secondary_pattern,
            "dither_mask_cleanup": dither_mask_cleanup,
            "spatial_perturbation": spatial_perturbation,
            "combine_video_embeds": combine_video_embeds,
            "save_blended_embeds": save_blended_embeds,
            "save_path": save_path,
        }
        return io.NodeOutput(config)


class UC_VisualFusionImages(io.ComfyNode):
    """
    Isolated container for visual fusion image inputs.
    Extracts autogrow inputs into a single dedicated output to avoid multiple autogrows on complex nodes.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        fusion_template = io.Autogrow.TemplateNames(io.Image.Input("fusion_image", tooltip="Extra image fed into the vision model for blending with other images."), names=[f"fusion_image_{index}" for index in range(1, 33)], min=0)
        return io.Schema(
            node_id="UC_VisualFusionImages",
            display_name="Visual Fusion Images",
            category="advanced/conditioning",
            description="Groups multiple images in order so they can be blended together in supported encoder nodes.",
            inputs=[io.Autogrow.Input("fusion_images", template=fusion_template, optional=True, tooltip="Connect images to blend together in socket order.")],
            outputs=[VisualFusionImages.Output("fusion_images", display_name="fusion_images", tooltip="Grouped images ready to connect to a fusion_images input.")],
        )

    @classmethod
    def execute(cls, fusion_images: io.Autogrow.Type = None) -> io.NodeOutput:
        return io.NodeOutput(fusion_images)


class UC_MiniMaxH3ReferenceMedia(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        video_template = io.Autogrow.TemplateNames(io.Image.Input("reference_video", tooltip="Reference video frames at 24 fps to guide motion, look, or layout in MiniMax H3."), names=[f"reference_video_{index}" for index in range(1, 33)], min=0)
        video_audio_template = io.Autogrow.TemplateNames(
            io.Audio.Input("reference_video_audio", tooltip="Audio track paired with reference video by matching slot number (e.g. reference_video_audio_1 pairs with reference_video_1). Video soundtracks are numbered first in prompt <Audio N> tags (<Audio 1>, etc.)."),
            names=[f"reference_video_audio_{index}" for index in range(1, 33)],
            min=0,
        )
        audio_template = io.Autogrow.TemplateNames(
            io.Audio.Input("reference_audio", tooltip="Standalone reference audio clip. Numbered in <Audio N> tags after all video soundtracks (so if video audio 1 is connected, this becomes <Audio 2>)."),
            names=[f"reference_audio_{index}" for index in range(1, 33)],
            min=0,
        )
        return io.Schema(
            node_id="UC_MiniMaxH3ReferenceMedia",
            display_name="MiniMax H3 Reference Media",
            category="advanced/conditioning",
            description="Bundles multiple reference videos, their matching soundtracks, and standalone audio clips into one connection for MiniMax H3.",
            inputs=[
                io.Autogrow.Input("reference_videos", template=video_template, optional=True, tooltip="Connect reference videos (at 24 fps) to guide motion and visuals in MiniMax H3."),
                io.Autogrow.Input("reference_video_audios", template=video_audio_template, optional=True, tooltip="Connect soundtracks that belong to each reference video (matched by slot number). Numbered first in <Audio N> tags."),
                io.Autogrow.Input("reference_audios", template=audio_template, optional=True, tooltip="Connect standalone audio clips (voices, music, or effects). Numbered in <Audio N> tags after all video soundtracks."),
            ],
            outputs=[MiniMaxH3ReferenceMedia.Output("reference_media", display_name="reference_media", tooltip="Combined videos and audio clips ready for Advanced MiniMax H3 Reference Media to Video.")],
        )

    @classmethod
    def execute(cls, reference_videos: io.Autogrow.Type = None, reference_video_audios: io.Autogrow.Type = None, reference_audios: io.Autogrow.Type = None, **kwargs) -> io.NodeOutput:
        vids = {k.split(".")[-1]: v for k, v in dict(reference_videos).items() if v is not None} if isinstance(reference_videos, dict) else {}
        vid_auds = {k.split(".")[-1]: v for k, v in dict(reference_video_audios).items() if v is not None} if isinstance(reference_video_audios, dict) else {}
        auds = {k.split(".")[-1]: v for k, v in dict(reference_audios).items() if v is not None} if isinstance(reference_audios, dict) else {}

        for k, v in kwargs.items():
            if v is None:
                continue
            clean_k = k.split(".")[-1]
            if clean_k.startswith("reference_video_audio_"):
                vid_auds[clean_k] = v
            elif clean_k.startswith("reference_video_"):
                vids[clean_k] = v
            elif clean_k.startswith("reference_audio_"):
                auds[clean_k] = v

        return io.NodeOutput({"reference_videos": vids, "reference_video_audios": vid_auds, "reference_audios": auds})


class UC_AdvancedConsensusConfiguration(UC_TextConsensusBlendConfig):
    _EXPERIMENTAL = None
    # Core fills these together; this subclass has a different output socket.
    _RETURN_TYPES = None
    _RETURN_NAMES = None
    _OUTPUT_IS_LIST = None
    _OUTPUT_TOOLTIPS = None

    @classmethod
    def define_schema(cls) -> io.Schema:
        schema = super().define_schema()
        schema.node_id = "UC_AdvancedConsensusConfiguration"
        schema.is_experimental = True
        schema.display_name = "Advanced Consensus Configuration"
        schema.inputs.append(io.Int.Input("resolution_samples", default=1, min=1, max=15, step=2, tooltip="How many nearby image sizes to test and blend together (must be odd). 1 uses a single size with no multi-size blending."))
        schema.inputs.append(io.Int.Input("sample_offset", default=32, min=32, max=512, step=32, tooltip="Equivalent-square resolution distance between adjacent samples. Larger values create more distinct visual grids at greater scale separation."))
        schema.outputs = [AdvancedConsensusConfig.Output("advanced_consensus_config", display_name="advanced_consensus_config", tooltip="Multi-size consensus blending settings to connect to Visual Consensus Configuration.")]
        return schema

    @classmethod
    def execute(cls, blend_preset, blend_method, consensus_type, alignment_method, alignment_threshold, similarity_threshold, power_alpha, diversity_beta, rescale_norm, global_scale, dynamic_similarity_contrast, soft_comfort_bandpass, position_weight, preserve_common_prefix, resolution_samples, sample_offset) -> io.NodeOutput:
        config = super().execute(blend_preset, blend_method, consensus_type, alignment_method, alignment_threshold, similarity_threshold, power_alpha, diversity_beta, rescale_norm, global_scale, dynamic_similarity_contrast, soft_comfort_bandpass, position_weight, preserve_common_prefix).args[0]
        config["resolution_samples"] = resolution_samples
        config["sample_offset"] = sample_offset
        return io.NodeOutput(config)


class UC_VisualConsensusConfiguration(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_VisualConsensusConfiguration",
            display_name="Visual Consensus Configuration",
            category="advanced/conditioning",
            inputs=[
                VisualFusionConfig.Input("visual_fusion_config", display_name="visual_fusion_configuration", tooltip="Image-blending settings from Visual Component Fusion Configurator. Set its method to off to turn image blending off."),
                AdvancedConsensusConfig.Input("consensus_config", display_name="consensus_configuration", tooltip="Multi-size blending settings from Advanced Consensus Configuration. Set its preset to off to turn it off."),
            ],
            outputs=[VisualConsensusConfig.Output("visual_consensus_config", display_name="visual_consensus_config", tooltip="Combined image-blending and consensus settings ready for Advanced Visual Consensus Encoder.")],
        )

    @classmethod
    def execute(cls, visual_fusion_config, consensus_config) -> io.NodeOutput:
        visual = dict(visual_fusion_config)
        consensus = dict(consensus_config)
        return io.NodeOutput({"enable_spatial_fusion": visual.get("visual_fusion_method") != "off", "enable_consensus": consensus.get("blend_preset") != "off", "visual": visual, "consensus": consensus})


class UC_ConditioningConsensusBlend(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        autogrow_template = io.Autogrow.TemplatePrefix(io.Conditioning.Input("conditioning", optional=True, tooltip="Prompt guidance to include in the blend."), prefix="conditioning_")
        return io.Schema(
            node_id="UC_ConditioningConsensusBlend",
            display_name="Conditioning Consensus",
            category="advanced/conditioning",
            inputs=[
                TextBlendConfig.Input("text_blend_config", display_name="blend_config", optional=True, tooltip="Optional blending settings from Text Consensus Blend Configurator. Leave unconnected to use balanced default blending."),
                io.Autogrow.Input("conditioning_inputs", template=autogrow_template, tooltip="Connect two or more prompts to blend in socket order. Empty sockets are skipped."),
            ],
            outputs=[io.Conditioning.Output("conditioning", tooltip="Combined prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, conditioning_inputs: io.Autogrow.Type, text_blend_config: dict = None) -> io.NodeOutput:
        """
        Blends stock or custom ComfyUI conditioning outputs post-encoder using CWB math.
        """
        if not conditioning_inputs:
            raise ValueError("At least one conditioning input must be connected to UC_ConditioningConsensusBlend.")

        active_conds = []
        if conditioning_inputs is not None:
            for k in sorted(conditioning_inputs.keys(), key=lambda x: int("".join(filter(str.isdigit, x)) or 0)):
                v = conditioning_inputs[k]
                if v is not None:
                    active_conds.append(v)

        if not active_conds:
            raise ValueError("All connected conditioning inputs to UC_ConditioningConsensusBlend are empty or None.")

        if len(active_conds) == 1:
            return io.NodeOutput(active_conds[0])

        if text_blend_config is None:
            text_blend_config = {"blend_preset": "baseline"}

        if text_blend_config.get("blend_preset") == "off":
            return io.NodeOutput(active_conds[0])

        schedule_lengths = {len(conditioning) for conditioning in active_conds}
        if len(schedule_lengths) != 1:
            raise ValueError("All conditioning inputs must have the same number of scheduled entries.")

        def compatible_metadata(metadata_items):
            layout_keys = {"attention_mask", "attention_mask_img_shape", "embeds_info"}
            result = {}
            common_keys = set.intersection(*(set(item) for item in metadata_items)) - layout_keys - {"pooled_output"}
            for key in common_keys:
                values = [item[key] for item in metadata_items]
                first = values[0]
                if torch.is_tensor(first):
                    if all(torch.is_tensor(value) and value.shape == first.shape and torch.equal(value, first) for value in values[1:]):
                        result[key] = first
                elif all(value is first for value in values[1:]):
                    result[key] = first
                elif isinstance(first, (str, int, float, bool, type(None))) and all(value == first for value in values[1:]):
                    result[key] = first
            return result

        device = comfy.model_management.get_torch_device()
        compute_dtype = comfy.model_management.intermediate_dtype()
        blended_conditioning = []
        for schedule_index in range(next(iter(schedule_lengths))):
            entries = [conditioning[schedule_index] for conditioning in active_conds]
            sequence_tensors = {}
            pooled_tensors = {}
            for index, (tensor, metadata) in enumerate(entries):
                key = chr(97 + index)
                sequence_tensors[key] = tensor
                pooled = metadata.get("pooled_output") if metadata else None
                pooled_tensors[key] = pooled
            C_blended, P_blended = blend_text_vectors(sequence_tensors, text_blend_config, pooled_tensors=pooled_tensors, device=device, compute_dtype=compute_dtype)
            metadata = compatible_metadata([entry[1] for entry in entries])
            if P_blended is not None:
                metadata["pooled_output"] = P_blended
            blended_conditioning.append([C_blended, metadata])
        return io.NodeOutput(blended_conditioning)


class UC_ScaledBiasTextEncodeFlux2SystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_ScaledBiasTextEncodeFlux2SystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Flux2 dev System Prompt (Scaled Bias)",
            inputs=[io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."), io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."), io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, tooltip="Optional background instruction guiding how the text encoder reads the prompt.")],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt=None) -> io.NodeOutput:
        if len(system_prompt) > 0:
            template_prefix = r"[SYSTEM_PROMPT]"
            template_suffix = r"[/SYSTEM_PROMPT][INST]{}[/INST]"
            llama_template = f"{template_prefix}{system_prompt}{template_suffix}"
            conditioning = encode_embedding_scaled_bias(clip, prompt, llama_template=llama_template)
        else:
            conditioning = encode_embedding_scaled_bias(clip, prompt)

        return io.NodeOutput(conditioning)


class UC_ScaledBiasTextEncodeKleinSystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_ScaledBiasTextEncodeKleinSystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Flux2 Klein System Prompt (Scaled Bias)",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.String.Input("thinking_content", multiline=True, dynamic_prompts=True, default="", tooltip="Custom thinking content to inject. Leave empty for default."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt="", thinking_content="") -> io.NodeOutput:
        # Build template with string concat (ComfyUI pattern)
        if len(system_prompt) > 0:
            llama_template = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n" + "<|im_start|>user\n{}<|im_end|>\n" + "<|im_start|>assistant\n<think>\n" + thinking_content + "\n</think>\n\n"
        else:
            llama_template = "<|im_start|>user\n{}<|im_end|>\n" + "<|im_start|>assistant\n<think>\n" + thinking_content + "\n</think>\n\n"

        conditioning = encode_embedding_scaled_bias(clip, prompt, llama_template=llama_template, skip_template=True)
        return io.NodeOutput(conditioning)


class UC_ScaledBiasTextEncodeLtxv2SystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_ScaledBiasTextEncodeLtxv2SystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with LTXV 2 System Prompt (Scaled Bias)",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input(
                    "ref_latent_mode",
                    options=["off", "single", "multi", "parallel-single", "parallel-multi"],
                    default="off",
                    tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt. MiniMax H3 must stay on 'off'.",
                ),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Image.Input("image", optional=True, tooltip="Optional reference image."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt="", vae_resolution=1024, ref_latent_mode="off", vae=None, image=None, vae_dimension_multiple=8) -> io.NodeOutput:
        # Build template with string concat (ComfyUI pattern)
        if image is not None:
            llama_template = "<start_of_turn>system\n" + system_prompt + "<end_of_turn>\n" + "<start_of_turn>user\n\n<image_soft_token>{}<end_of_turn>\n\n<start_of_turn>model\n"
        elif len(system_prompt) > 0:
            llama_template = "<start_of_turn>system\n" + system_prompt + "<end_of_turn>\n" + "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n"
        else:
            llama_template = "<start_of_turn>system\nYou are a helpful assistant.<end_of_turn>\n<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n"

        conditioning = encode_embedding_scaled_bias(clip, prompt, llama_template=llama_template, image=image)

        ref_latents = []
        if vae is not None and ref_latent_mode != "off" and image is not None:
            samples = image.movedim(-1, 1)
            target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
            s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
            ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)

        return io.NodeOutput(conditioning)


class UC_ScaledBiasTextEncodeZITSystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_ScaledBiasTextEncodeZITSystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Z-Image System Prompt (Scaled Bias)",
            inputs=[io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."), io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."), io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, tooltip="Optional background instruction guiding how the text encoder reads the prompt.")],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt=None) -> io.NodeOutput:
        if len(system_prompt) > 0:
            template_prefix = "<|im_start|>system\n"
            template_suffix = "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
            llama_template = f"{template_prefix}{system_prompt}{template_suffix}"
            conditioning = encode_embedding_scaled_bias(clip, prompt, llama_template=llama_template)
        else:
            conditioning = encode_embedding_scaled_bias(clip, prompt)

        return io.NodeOutput(conditioning)


class UC_ScaledBiasTextEncodeZImageThinkPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_ScaledBiasTextEncodeZImageThinkPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Z-Image Thinking Prompt (Scaled Bias)",
            inputs=[io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."), io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."), io.String.Input("thinking", multiline=True, dynamic_prompts=True, tooltip="Optional custom thinking text placed before the prompt.")],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, thinking=None) -> io.NodeOutput:
        if len(thinking) > 0:
            template_prefix = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            template_suffix = "\n</think>\n\n"
            llama_template = f"{template_prefix}{thinking}{template_suffix}"
            conditioning = encode_embedding_scaled_bias(clip, prompt, llama_template=llama_template)
        else:
            conditioning = encode_embedding_scaled_bias(clip, prompt)

        return io.NodeOutput(conditioning)


class UC_ScaledBiasTextEncodeSystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_ScaledBiasTextEncodeSystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode System Prompt (Scaled Bias)",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.Combo.Input("model_type", options=["flux2dev", "klein", "z-image"], default="flux2dev", tooltip="Select the model type to use the correct template format."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.String.Input("thinking_content", multiline=True, dynamic_prompts=True, default="", tooltip="(Klein only) Custom thinking content to inject. Leave empty for default."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, model_type, prompt, system_prompt="", thinking_content="") -> io.NodeOutput:
        skip_template = False
        if model_type == "klein" and len(thinking_content) > 0:
            # Klein with custom thinking content
            if len(system_prompt) > 0:
                llama_template = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" + "<|im_start|>user\n{}<|im_end|>\n" + f"<|im_start|>assistant\n<think>\n{thinking_content}\n</think>\n\n"
            else:
                llama_template = "<|im_start|>user\n{}<|im_end|>\n" + f"<|im_start|>assistant\n<think>\n{thinking_content}\n</think>\n\n"
            skip_template = True
        elif len(system_prompt) > 0:
            template = SYSTEM_PROMPT_TEMPLATES.get(model_type, SYSTEM_PROMPT_TEMPLATES["flux2dev"])
            llama_template = f"{template['prefix']}{system_prompt}{template['suffix']}"
            skip_template = model_type == "klein"
        else:
            llama_template = None

        conditioning = encode_embedding_scaled_bias(clip, prompt, llama_template=llama_template, skip_template=skip_template)
        return io.NodeOutput(conditioning)


class UC_TextEncodeFlux2SystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_TextEncodeFlux2SystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Flux2 dev System Prompt",
            inputs=[io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."), io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."), io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, tooltip="Optional background instruction guiding how the text encoder reads the prompt.")],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt=None) -> io.NodeOutput:
        if len(system_prompt) > 0:
            template_prefix = r"[SYSTEM_PROMPT]"
            template_suffix = r"[/SYSTEM_PROMPT][INST]{}[/INST]"
            llama_template = f"{template_prefix}{system_prompt}{template_suffix}"
            tokens = clip.tokenize(prompt, llama_template=llama_template)
        else:
            tokens = clip.tokenize(prompt)

        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return io.NodeOutput(conditioning)


class UC_TextEncodeKleinSystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_TextEncodeKleinSystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Flux2 Klein System Prompt",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.String.Input("thinking_content", multiline=True, dynamic_prompts=True, default="", tooltip="Custom thinking content to inject. Leave empty for default."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt="", thinking_content="") -> io.NodeOutput:
        # Build template with string concat (ComfyUI pattern)
        if len(system_prompt) > 0:
            llama_template = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n" + "<|im_start|>user\n{}<|im_end|>\n" + "<|im_start|>assistant\n<think>\n" + thinking_content + "\n</think>\n\n"
        else:
            llama_template = "<|im_start|>user\n{}<|im_end|>\n" + "<|im_start|>assistant\n<think>\n" + thinking_content + "\n</think>\n\n"

        tokens = clip.tokenize(prompt, llama_template=llama_template, skip_template=True)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return io.NodeOutput(conditioning)


class UC_TextEncodeKrea2SystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_TextEncodeKrea2SystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Krea2 System Prompt",
            inputs=[io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."), io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."), io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt.")],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt="") -> io.NodeOutput:
        # Build template with string concat (ComfyUI pattern)
        if len(system_prompt) > 0:
            llama_template = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n" + "<|im_start|>user\n{}<|im_end|>\n" + "<|im_start|>assistant\n"
        else:
            llama_template = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n" + "<|im_start|>user\n{}<|im_end|>\n" + "<|im_start|>assistant\n"

        tokens = clip.tokenize(prompt, llama_template=llama_template)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return io.NodeOutput(conditioning)


class TextEncodeSystemEditPlus(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TextEncodeSystemEditPlus",
            display_name="TextEncodeSystemEditPlus",
            category="model/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.Combo.Input(
                    "vlm_resolution",
                    options=["Fast (384)", "Balanced (512)", "Detailed (768)", "Large (1024)", "X-Large (1280)", "XX-Large (1536)", "Original"],
                    default="Fast (384)",
                    tooltip="Size the vision model uses to read reference images. Higher sizes keep more detail but use more memory; 'Original' keeps the image's own size.",
                ),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Image.Input("image1", optional=True, tooltip="Optional reference image."),
                io.Image.Input("image2", optional=True, tooltip="Optional reference image."),
                io.Image.Input("image3", optional=True, tooltip="Optional reference image."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt, vlm_resolution, vae_resolution=1024, ref_latent_mode="off", vae=None, image1=None, image2=None, image3=None, vae_dimension_multiple=8) -> io.NodeOutput:
        ref_latents = []
        images = [image1, image2, image3]
        images_vl = []
        image_prompt = ""

        VLM_RESOLUTIONS = {"Fast (384)": 384, "Balanced (512)": 512, "Detailed (768)": 768, "Large (1024)": 1024, "X-Large (1280)": 1280, "XX-Large (1536)": 1536}

        for i, image in enumerate(images):
            if image is not None:
                samples = image.movedim(-1, 1)

                # 1. Semantic Path Scaling (VLM)
                if vlm_resolution == "Original":
                    images_vl.append(image)
                else:
                    vlm_size = VLM_RESOLUTIONS[vlm_resolution]
                    total_vlm = vlm_size * vlm_size
                    scale_by_vlm = math.sqrt(total_vlm / (samples.shape[3] * samples.shape[2]))
                    width_vlm = round(samples.shape[3] * scale_by_vlm)
                    height_vlm = round(samples.shape[2] * scale_by_vlm)

                    s_vlm = resize_nchw(samples, width_vlm, height_vlm, "bicubic")
                    images_vl.append(s_vlm.movedim(1, -1))

                # 2. Structural Path Scaling (VAE)
                if vae is not None and ref_latent_mode != "off":
                    if "multi" in ref_latent_mode or len(ref_latents) == 0:
                        target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
                        s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                        ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

                image_prompt += "Picture {}: <|vision_start|><|image_pad|><|vision_end|>".format(i + 1)

        # Construct the complete template string via safe concatenation to prevent formatting errors
        if len(system_prompt) > 0:
            full_prompt = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n" + "<|im_start|>user\n" + image_prompt + prompt + "<|im_end|>\n" + "<|im_start|>assistant\n"
        else:
            full_prompt = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n" + "<|im_start|>user\n" + image_prompt + prompt + "<|im_end|>\n" + "<|im_start|>assistant\n"

        # Pass skip_template=True so the tokenizer doesn't try to wrap or append extra blocks
        tokens = clip.tokenize(full_prompt, images=images_vl, skip_template=True)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)
        return io.NodeOutput(conditioning)


class TextEncodeSystemEditPlusAdvanced(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        autogrow_template = io.Autogrow.TemplatePrefix(io.Image.Input("image", optional=True), prefix="image", min=1, max=16)
        return io.Schema(
            node_id="TextEncodeSystemEditPlusAdvanced",
            display_name="TextEncodeSystemEditPlusAdvanced",
            category="model/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.Combo.Input(
                    "vlm_resolution",
                    options=["Fast (384)", "Balanced (512)", "Detailed (768)", "Large (1024)", "X-Large (1280)", "XX-Large (1536)", "Original"],
                    default="Fast (384)",
                    tooltip="Size the vision model uses to read reference images. Higher sizes keep more detail but use more memory; 'Original' keeps the image's own size.",
                ),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
                io.Autogrow.Input("image_inputs", template=autogrow_template, tooltip="Connect reference images in order. If a socket holds a batch, each frame becomes the next image in sequence."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt, vlm_resolution, image_inputs: io.Autogrow.Type, vae_resolution=1024, ref_latent_mode="off", vae=None, vae_dimension_multiple=8) -> io.NodeOutput:
        # Collect, extract, and parse all autogrow keys (including batched images)
        raw_images, flat_images, is_zero_indexed = extract_and_flatten_images(image_inputs)

        # Check if the prompt has any image_input_ keyword matches (case-insensitive)
        pattern = re.compile(r"image_input_(\d+)", re.IGNORECASE)

        images_vl = []

        def process_vlm_image(image, res):
            if image is None:
                return None
            VLM_RESOLUTIONS = {"Fast (384)": 384, "Balanced (512)": 512, "Detailed (768)": 768, "Large (1024)": 1024, "X-Large (1280)": 1280, "XX-Large (1536)": 1536}
            samples = image.movedim(-1, 1)
            if res == "Original":
                return image
            else:
                vlm_size = VLM_RESOLUTIONS[res]
                total_vlm = vlm_size * vlm_size
                scale_by_vlm = math.sqrt(total_vlm / (samples.shape[3] * samples.shape[2]))
                width_vlm = round(samples.shape[3] * scale_by_vlm)
                height_vlm = round(samples.shape[2] * scale_by_vlm)

                s_vlm = resize_nchw(samples, width_vlm, height_vlm, "bicubic")
                return s_vlm.movedim(1, -1)

        # Create dict of preprocessed VLM images for math evaluation
        processed_images = {}
        for num, img in raw_images.items():
            name = ImageInputMapping.get_display_name(num, is_zero_indexed)
            processed_images[name] = process_vlm_image(img, vlm_resolution)

        # Parse and replace any math formulas enclosed in pipes |formula|
        math_pattern = re.compile(r"\|([^|]+)\|")

        def replace_formula(match):
            expression = match.group(1).strip()
            result_tensor = evaluate_formula(expression, processed_images)
            images_vl.append(result_tensor)
            return "<|vision_start|><|image_pad|><|vision_end|>"

        modified_prompt = math_pattern.sub(replace_formula, prompt)

        # Re-check for keywords in the modified prompt
        has_keywords = bool(pattern.search(modified_prompt)) or len(images_vl) > 0

        if has_keywords:
            # Replace keywords dynamically and build images_vl in order of appearance
            def replace_keyword(match):
                num = int(match.group(1))
                dict_key = ImageInputMapping.get_dict_key(num, is_zero_indexed)
                if dict_key in raw_images:
                    img = raw_images[dict_key]
                    processed_img = processed_images.get(ImageInputMapping.get_display_name(dict_key, is_zero_indexed), process_vlm_image(img, vlm_resolution))
                    images_vl.append(processed_img)
                    return "<|vision_start|><|image_pad|><|vision_end|>"
                return ""

            modified_prompt = pattern.sub(replace_keyword, modified_prompt)
        else:
            # Fallback: prepend all connected images in numerical order of their slots
            image_prompt = ""
            for num in sorted(raw_images.keys()):
                name = ImageInputMapping.get_display_name(num, is_zero_indexed)
                processed_img = processed_images[name]
                images_vl.append(processed_img)
                image_prompt += "<|vision_start|><|image_pad|><|vision_end|>"

            modified_prompt = image_prompt + modified_prompt

        # Construct the complete template string via safe concatenation
        if len(system_prompt) > 0:
            full_prompt = "<|im_start|>user\n" + "<|im_end|>\n" + "<|im_start|>system\n" + system_prompt + "<|im_end|>\n" + "<|im_start|>user\n" + modified_prompt + "<|im_end|>\n" + "<|im_start|>assistant\n"
        else:
            full_prompt = "<|im_start|>user\n" + "<|im_end|>\n" + "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n" + "<|im_start|>user\n" + modified_prompt + "<|im_end|>\n" + "<|im_start|>assistant\n"

        # Pass skip_template=True so the tokenizer doesn't try to wrap or append extra blocks
        tokens = clip.tokenize(full_prompt, images=images_vl, skip_template=True)
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        ref_latents = []
        if vae is not None and ref_latent_mode != "off":
            target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
            # Process in sorted order of raw_images keys
            for num in sorted(raw_images.keys()):
                if "single" in ref_latent_mode and len(ref_latents) > 0:
                    break
                image = raw_images[num]
                if image is not None:
                    samples = image.movedim(-1, 1)
                    s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                    ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)
        return io.NodeOutput(conditioning)


class TextEncodeKrea2SystemEditPlusAdvanced(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        autogrow_template = io.Autogrow.TemplatePrefix(io.Image.Input("image", optional=True), prefix="image", min=1, max=16)
        return io.Schema(
            node_id="TextEncodeKrea2SystemEditPlusAdvanced",
            display_name="TextEncodeKrea2SystemEditPlusAdvanced",
            category="model/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip="Main text prompt. You can blend images inline with |formula| (for example, |((image_input_1 * 1.075) + (image_input_2 * 1.025)) / 1.5|). Supported operations: +, -, *, /, clamp, min, max, abs on image_input_1 through image_input_16.",
                ),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.Combo.Input(
                    "vlm_resolution",
                    options=["Fast (384)", "Balanced (512)", "Detailed (768)", "Large (1024)", "X-Large (1280)", "XX-Large (1536)", "Original"],
                    default="Fast (384)",
                    tooltip="Size the vision model uses to read reference images. Higher sizes keep more detail but use more memory; 'Original' keeps the image's own size.",
                ),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
                io.Autogrow.Input("image_inputs", template=autogrow_template, tooltip="Connect reference images in order. If a socket holds a batch, each frame becomes the next image in sequence."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt, vlm_resolution, image_inputs: io.Autogrow.Type, vae_resolution=1024, ref_latent_mode="off", vae=None, vae_dimension_multiple=8) -> io.NodeOutput:
        # Collect, extract, and parse all autogrow keys (including batched images)
        raw_images, flat_images, is_zero_indexed = extract_and_flatten_images(image_inputs)

        # Check if the prompt has any image_input_ keyword matches (case-insensitive)
        pattern = re.compile(r"image_input_(\d+)", re.IGNORECASE)

        images_vl = []

        def process_vlm_image(image, res):
            if image is None:
                return None
            VLM_RESOLUTIONS = {"Fast (384)": 384, "Balanced (512)": 512, "Detailed (768)": 768, "Large (1024)": 1024, "X-Large (1280)": 1280, "XX-Large (1536)": 1536}
            samples = image.movedim(-1, 1)
            if res == "Original":
                return image
            else:
                vlm_size = VLM_RESOLUTIONS[res]
                total_vlm = vlm_size * vlm_size
                scale_by_vlm = math.sqrt(total_vlm / (samples.shape[3] * samples.shape[2]))
                width_vlm = round(samples.shape[3] * scale_by_vlm)
                height_vlm = round(samples.shape[2] * scale_by_vlm)

                s_vlm = resize_nchw(samples, width_vlm, height_vlm, "bicubic")
                return s_vlm.movedim(1, -1)

        # Create dict of preprocessed VLM images for math evaluation
        processed_images = {}
        for num, img in raw_images.items():
            name = ImageInputMapping.get_display_name(num, is_zero_indexed)
            processed_images[name] = process_vlm_image(img, vlm_resolution)

        # Parse and replace any math formulas enclosed in pipes |formula|
        math_pattern = re.compile(r"\|([^|]+)\|")

        def replace_formula(match):
            expression = match.group(1).strip()
            result_tensor = evaluate_formula(expression, processed_images)
            images_vl.append(result_tensor)
            return "<|vision_start|><|image_pad|><|vision_end|>"

        modified_prompt = math_pattern.sub(replace_formula, prompt)

        # Re-check for keywords in the modified prompt
        has_keywords = bool(pattern.search(modified_prompt)) or len(images_vl) > 0

        if has_keywords:
            # Replace keywords dynamically and build images_vl in order of appearance
            def replace_keyword(match):
                num = int(match.group(1))
                dict_key = ImageInputMapping.get_dict_key(num, is_zero_indexed)
                if dict_key in raw_images:
                    img = raw_images[dict_key]
                    processed_img = processed_images.get(ImageInputMapping.get_display_name(dict_key, is_zero_indexed), process_vlm_image(img, vlm_resolution))
                    images_vl.append(processed_img)
                    return "<|vision_start|><|image_pad|><|vision_end|>"
                return ""

            modified_prompt = pattern.sub(replace_keyword, modified_prompt)
        else:
            # Fallback: prepend all connected images in numerical order of their slots
            image_prompt = ""
            for num in sorted(raw_images.keys()):
                name = ImageInputMapping.get_display_name(num, is_zero_indexed)
                processed_img = processed_images[name]
                images_vl.append(processed_img)
                image_prompt += "<|vision_start|><|image_pad|><|vision_end|>"

            modified_prompt = image_prompt + modified_prompt

        # Construct the complete template string via safe concatenation
        if len(system_prompt) > 0:
            full_prompt = "<|im_start|>user\n" + "<|im_end|>\n" + "<|im_start|>system\n" + system_prompt + "<|im_end|>\n" + "<|im_start|>user\n" + modified_prompt + "<|im_end|>\n" + "<|im_start|>assistant\n"
        else:
            full_prompt = "<|im_start|>user\n" + "<|im_end|>\n" + "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n" + "<|im_start|>user\n" + modified_prompt + "<|im_end|>\n" + "<|im_start|>assistant\n"

        # Pass skip_template=True so the tokenizer doesn't try to wrap or append extra blocks
        tokens = clip.tokenize(full_prompt, images=images_vl, skip_template=True)
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        ref_latents = []
        if vae is not None and ref_latent_mode != "off":
            target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
            # Process in sorted order of raw_images keys
            for num in sorted(raw_images.keys()):
                if "single" in ref_latent_mode and len(ref_latents) > 0:
                    break
                image = raw_images[num]
                if image is not None:
                    samples = image.movedim(-1, 1)
                    s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                    ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)
        return io.NodeOutput(conditioning)


class TextEncodeEditPlusAdvanced(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        autogrow_template = io.Autogrow.TemplatePrefix(io.Image.Input("image", optional=True), prefix="image", min=1, max=16)
        return io.Schema(
            node_id="TextEncodeEditPlusAdvanced",
            display_name="TextEncodeEditPlusAdvanced",
            category="model/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip="Main text prompt. You can blend images inline with |formula| (for example, |((image_input_1 * 1.075) + (image_input_2 * 1.025)) / 1.5|). Supported operations: +, -, *, /, clamp, min, max, abs on image_input_1 through image_input_16.",
                ),
                io.Combo.Input(
                    "vlm_resolution",
                    options=["Fast (384)", "Balanced (512)", "Detailed (768)", "Large (1024)", "X-Large (1280)", "XX-Large (1536)", "Original"],
                    default="Fast (384)",
                    tooltip="Size the vision model uses to read reference images. Higher sizes keep more detail but use more memory; 'Original' keeps the image's own size.",
                ),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
                io.Autogrow.Input("image_inputs", template=autogrow_template, tooltip="Connect reference images in order. If a socket holds a batch, each frame becomes the next image in sequence."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, vlm_resolution, image_inputs: io.Autogrow.Type, vae_resolution=1024, ref_latent_mode="off", vae=None, vae_dimension_multiple=8) -> io.NodeOutput:
        # Collect, extract, and parse all autogrow keys (including batched images)
        raw_images, flat_images, is_zero_indexed = extract_and_flatten_images(image_inputs)

        # Check if the prompt has any image_input_ keyword matches (case-insensitive)
        pattern = re.compile(r"image_input_(\d+)", re.IGNORECASE)

        images_vl = []

        def process_vlm_image(image, res):
            if image is None:
                return None
            VLM_RESOLUTIONS = {"Fast (384)": 384, "Balanced (512)": 512, "Detailed (768)": 768, "Large (1024)": 1024, "X-Large (1280)": 1280, "XX-Large (1536)": 1536}
            samples = image.movedim(-1, 1)
            if res == "Original":
                return image
            else:
                vlm_size = VLM_RESOLUTIONS[res]
                total_vlm = vlm_size * vlm_size
                scale_by_vlm = math.sqrt(total_vlm / (samples.shape[3] * samples.shape[2]))
                width_vlm = round(samples.shape[3] * scale_by_vlm)
                height_vlm = round(samples.shape[2] * scale_by_vlm)

                s_vlm = resize_nchw(samples, width_vlm, height_vlm, "bicubic")
                return s_vlm.movedim(1, -1)

        # Create dict of preprocessed VLM images for math evaluation
        processed_images = {}
        for num, img in raw_images.items():
            name = ImageInputMapping.get_display_name(num, is_zero_indexed)
            processed_images[name] = process_vlm_image(img, vlm_resolution)

        # Parse and replace any math formulas enclosed in pipes |formula|
        math_pattern = re.compile(r"\|([^|]+)\|")

        def replace_formula(match):
            expression = match.group(1).strip()
            result_tensor = evaluate_formula(expression, processed_images)
            images_vl.append(result_tensor)
            return "<|vision_start|><|image_pad|><|vision_end|>"

        modified_prompt = math_pattern.sub(replace_formula, prompt)

        # Re-check for keywords in the modified prompt
        has_keywords = bool(pattern.search(modified_prompt)) or len(images_vl) > 0

        if has_keywords:
            # Replace keywords dynamically and build images_vl in order of appearance
            def replace_keyword(match):
                num = int(match.group(1))
                dict_key = ImageInputMapping.get_dict_key(num, is_zero_indexed)
                if dict_key in raw_images:
                    img = raw_images[dict_key]
                    processed_img = processed_images.get(ImageInputMapping.get_display_name(dict_key, is_zero_indexed), process_vlm_image(img, vlm_resolution))
                    images_vl.append(processed_img)
                    return "<|vision_start|><|image_pad|><|vision_end|>"
                return ""

            modified_prompt = pattern.sub(replace_keyword, modified_prompt)
        else:
            # Fallback: prepend all connected images in numerical order of their slots
            image_prompt = ""
            for num in sorted(raw_images.keys()):
                name = ImageInputMapping.get_display_name(num, is_zero_indexed)
                processed_img = processed_images[name]
                images_vl.append(processed_img)
                image_prompt += "<|vision_start|><|image_pad|><|vision_end|>"

            modified_prompt = image_prompt + modified_prompt

        # Pass standard tokens to tokenize (with images mapped to tags) and encode
        tokens = clip.tokenize(modified_prompt, images=images_vl)
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        ref_latents = []
        if vae is not None and ref_latent_mode != "off":
            target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
            # Process in sorted order of raw_images keys
            for num in sorted(raw_images.keys()):
                if "single" in ref_latent_mode and len(ref_latents) > 0:
                    break
                image = raw_images[num]
                if image is not None:
                    samples = image.movedim(-1, 1)
                    s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                    ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)
        return io.NodeOutput(conditioning)


class TextEncodeGemmaSystemEditPlusAdvanced(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        autogrow_template = io.Autogrow.TemplatePrefix(io.Image.Input("image", optional=True), prefix="image", min=1, max=16)
        return io.Schema(
            node_id="TextEncodeGemmaSystemEditPlusAdvanced",
            display_name="TextEncodeGemmaSystemEditPlusAdvanced",
            category="model/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.Combo.Input(
                    "vlm_resolution",
                    options=["Fast (384)", "Balanced (512)", "Detailed (768)", "Large (1024)", "X-Large (1280)", "XX-Large (1536)", "Original"],
                    default="Fast (384)",
                    tooltip="Size the vision model uses to read reference images. Higher sizes keep more detail but use more memory; 'Original' keeps the image's own size.",
                ),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
                io.Autogrow.Input("image_inputs", template=autogrow_template, tooltip="Connect reference images in order. If a socket holds a batch, each frame becomes the next image in sequence."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt, vlm_resolution, image_inputs: io.Autogrow.Type, vae_resolution=1024, ref_latent_mode="off", vae=None, vae_dimension_multiple=8) -> io.NodeOutput:
        # Collect, extract, and parse all autogrow keys (including batched images)
        raw_images, flat_images, is_zero_indexed = extract_and_flatten_images(image_inputs)

        # Check if the prompt has any image_input_ keyword matches (case-insensitive)
        pattern = re.compile(r"image_input_(\d+)", re.IGNORECASE)
        has_keywords = bool(pattern.search(prompt))

        images_vl_raw = []

        if has_keywords:
            # Replace keywords dynamically and build images_vl_raw in order of appearance
            def replace_keyword(match):
                num = int(match.group(1))
                dict_key = num - 1 if is_zero_indexed else num
                if dict_key in raw_images:
                    img = raw_images[dict_key]
                    images_vl_raw.append(img)
                    return "<img><image_soft_token><end_of_image>"
                return ""

            modified_prompt = pattern.sub(replace_keyword, prompt)
        else:
            # Fallback: prepend all connected images in numerical order of their slots
            image_prompt = ""
            for num in sorted(raw_images.keys()):
                img = raw_images[num]
                images_vl_raw.append(img)
                display_num = num + 1 if is_zero_indexed else num
                image_prompt += "<img><image_soft_token><end_of_image>"

            modified_prompt = image_prompt + prompt

        # Construct the complete template string via safe concatenation
        if len(system_prompt) > 0:
            full_prompt = "<start_of_turn>system\n" + system_prompt + "<end_of_turn>\n" + "<start_of_turn>user\n" + modified_prompt + "<end_of_turn>\n<start_of_turn>model\n"
        else:
            full_prompt = "<start_of_turn>system\nYou are a helpful assistant.<end_of_turn>\n" + "<start_of_turn>user\n" + modified_prompt + "<end_of_turn>\n<start_of_turn>model\n"

        # 1. First tokenize the text without passing images, getting raw 262144 token IDs
        tokens = clip.tokenize(full_prompt, skip_template=True)

        # 2. Helper to process image for VLM
        def process_vlm_image(image, res):
            if image is None:
                return None
            if res == "Original":
                return image[:, :, :, :3]
            VLM_RESOLUTIONS = {"Fast (384)": 384, "Balanced (512)": 512, "Detailed (768)": 768, "Large (1024)": 1024, "X-Large (1280)": 1280, "XX-Large (1536)": 1536}
            samples = image.movedim(-1, 1)
            vlm_size = VLM_RESOLUTIONS[res]
            total_vlm = vlm_size * vlm_size
            scale_by_vlm = math.sqrt(total_vlm / (samples.shape[3] * samples.shape[2]))
            width_vlm = round(samples.shape[3] * scale_by_vlm)
            height_vlm = round(samples.shape[2] * scale_by_vlm)

            s_vlm = resize_nchw(samples, width_vlm, height_vlm, "bicubic")
            return s_vlm.movedim(1, -1)[:, :, :, :3]

        # 3. Process the images and manually inject them sequentially into the 262144 tokens
        if len(images_vl_raw) > 0:
            processed_images = [process_vlm_image(img, vlm_resolution) for img in images_vl_raw]

            # Loop over all tokenizer sections (e.g. 'gemma3_12b')
            for key, val in tokens.items():
                if isinstance(val, list):
                    embed_count = 0
                    for r in val:
                        if isinstance(r, list):
                            for i, token in enumerate(r):
                                if isinstance(token, tuple) and len(token) > 0:
                                    if token[0] == 262144 and embed_count < len(processed_images):
                                        # Replace the token ID (index 0 of the tuple) with the visual payload dict
                                        r[i] = ({"type": "image", "data": processed_images[embed_count]}, ) + token[1:]
                                        embed_count += 1

        # 4. Encode from the modified tokens dict
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        ref_latents = []
        if vae is not None and ref_latent_mode != "off":
            target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
            # Process in order of images_vl_raw
            for i, image in enumerate(images_vl_raw):
                if "single" in ref_latent_mode and len(ref_latents) > 0:
                    break
                if image is not None:
                    samples = image.movedim(-1, 1)
                    s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                    ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)
        return io.NodeOutput(conditioning)


class UC_TextEncodeLtxv2SystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_TextEncodeLtxv2SystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with LTXV 2 System Prompt",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Image.Input("image", optional=True, tooltip="Optional reference image."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt="", vae_resolution=1024, ref_latent_mode="off", vae=None, image=None, vae_dimension_multiple=8) -> io.NodeOutput:
        # Build template with string concat (ComfyUI pattern)
        if image is not None:
            llama_template = "<start_of_turn>system\n" + system_prompt + "<end_of_turn>\n" + "<start_of_turn>user\n\n<image_soft_token>{}<end_of_turn>\n\n<start_of_turn>model\n"
        elif len(system_prompt) > 0:
            llama_template = "<start_of_turn>system\n" + system_prompt + "<end_of_turn>\n" + "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n"
        else:
            llama_template = "<start_of_turn>system\nYou are a helpful assistant.<end_of_turn>\n<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n"

        if image is not None:
            tokens = clip.tokenize(prompt, llama_template=llama_template, image=image)
        else:
            tokens = clip.tokenize(prompt, llama_template=llama_template)
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        ref_latents = []
        if vae is not None and ref_latent_mode != "off" and image is not None:
            samples = image.movedim(-1, 1)
            target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
            s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
            ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)

        return io.NodeOutput(conditioning)


class UC_TextEncodeZITSystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_TextEncodeZITSystemPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Z-Image System Prompt",
            inputs=[io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."), io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."), io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, tooltip="Optional background instruction guiding how the text encoder reads the prompt.")],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt=None) -> io.NodeOutput:
        if len(system_prompt) > 0:
            template_prefix = "<|im_start|>system\n"
            template_suffix = "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
            llama_template = f"{template_prefix}{system_prompt}{template_suffix}"
            tokens = clip.tokenize(prompt, llama_template=llama_template)
        else:
            tokens = clip.tokenize(prompt)

        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return io.NodeOutput(conditioning)


class UC_TextEncodeZImageThinkPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_TextEncodeZImageThinkPrompt",
            category="advanced/conditioning",
            display_name="Text Encode with Z-Image Thinking Prompt",
            inputs=[io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."), io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."), io.String.Input("thinking", multiline=True, dynamic_prompts=True, tooltip="Optional custom thinking text placed before the prompt.")],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, thinking=None) -> io.NodeOutput:
        if len(thinking) > 0:
            template_prefix = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            template_suffix = "\n</think>\n\n"
            llama_template = f"{template_prefix}{thinking}{template_suffix}"
            tokens = clip.tokenize(prompt, llama_template=llama_template)
        else:
            tokens = clip.tokenize(prompt)

        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return io.NodeOutput(conditioning)


# Template definitions for unified node
SYSTEM_PROMPT_TEMPLATES = {
    "flux2dev": {
        "prefix": r"[SYSTEM_PROMPT]",
        "suffix": r"[/SYSTEM_PROMPT][INST]{}[/INST]"
    },
    "klein": {
        "prefix": "<|im_start|>system\n",
        "suffix": "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    },
    "z-image": {
        "prefix": "<|im_start|>system\n",
        "suffix": "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    },
    "krea2": {
        "prefix": "<|im_start|>system\n",
        "suffix": "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    },
}


def system_prompt_template(model_type, system_prompt, thinking_content=""):
    if model_type == "klein" and thinking_content:
        if system_prompt:
            return (f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n<think>\n{thinking_content}\n</think>\n\n"), True
        return (f"<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n<think>\n{thinking_content}\n</think>\n\n"), True
    if model_type == "z-image-thinking" and thinking_content:
        system_block = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt else ""
        return (system_block + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n" + f"{thinking_content}\n</think>\n\n"), False
    if system_prompt:
        template_key = "z-image" if model_type == "z-image-thinking" else model_type
        template = SYSTEM_PROMPT_TEMPLATES.get(template_key, SYSTEM_PROMPT_TEMPLATES["flux2dev"])
        return f"{template['prefix']}{system_prompt}{template['suffix']}", model_type == "klein"
    return None, False


class UC_TextEncodeSystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_TextEncodeSystemPrompt",
            display_name="System Prompt Encode",
            category="advanced/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.Combo.Input("model_type", options=["flux2dev", "klein", "krea2", "z-image", "z-image-thinking"], default="flux2dev", tooltip="Select the model type to use the correct template format."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.String.Input("thinking_content", multiline=True, dynamic_prompts=True, default="", tooltip="Custom thinking content for Klein or the z-image-thinking profile. Leave empty for the model default."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, model_type, prompt, system_prompt="", thinking_content="") -> io.NodeOutput:
        llama_template, skip_template = system_prompt_template(model_type, system_prompt, thinking_content)
        if llama_template is None:
            tokens = clip.tokenize(prompt)
        else:
            tokens = clip.tokenize(prompt, llama_template=llama_template, skip_template=skip_template)

        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return io.NodeOutput(conditioning)


class UC_WeightedTextEncodeSystemPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_WeightedTextEncodeSystemPrompt",
            display_name="Weighted System Prompt Text Encode",
            category="advanced/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt."),
                io.Combo.Input("model_type", options=["flux2dev", "klein", "krea2", "z-image", "z-image-thinking"], default="flux2dev", tooltip="Model format template to use."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.String.Input("thinking_content", multiline=True, dynamic_prompts=True, default="", tooltip="Optional custom thinking text. Leave empty for the model default."),
                io.Float.Input("multiplier", default=1.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Overall strength of the encoded prompt (1.0 is normal)."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, model_type, prompt, system_prompt="", thinking_content="", multiplier=1.0):
        llama_template, skip_template = system_prompt_template(model_type, system_prompt, thinking_content)
        conditioning = encode_embedding_classical_scaled_bias(clip, prompt, llama_template=llama_template, skip_template=skip_template)
        return io.NodeOutput(multiply_conditioning(conditioning, multiplier))


class UC_AdvancedVisualConditioningEncode(io.ComfyNode):
    DEFAULT_FUSION_METHOD = "conds_fusion"

    @classmethod
    def define_schema(cls):
        autogrow_template = io.Autogrow.TemplatePrefix(
            io.Image.Input("image", optional=True, tooltip="Optional reference image sent to the text encoder and optional VAE. Leave disconnected for text-only encoding; extra image slots appear automatically as you connect more images."),
            prefix="image",
            min=1,
            max=16,
        )
        return io.Schema(
            node_id="UC_AdvancedVisualConditioningEncode",
            display_name="Advanced Visual Conditioning Encode",
            category="advanced/conditioning",
            description="Encodes your text prompt with one or more optional reference images into sampler conditioning and optional VAE reference latents, with controls for reference image emphasis, multi-image blending, and MOSS-Image edit LoRA layouts.",
            is_input_list=True,
            inputs=[
                # --- Primary Inputs ---
                io.Clip.Input("clip", tooltip="Text encoder model that reads your prompt. Use a vision-capable encoder whenever you connect reference images."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing the image or edit. When blending is off, write image_input_1, image_input_2, etc. to place images inline; if you omit tags, connected images are placed automatically (or combined using the blend formula). When blending is on, write image_input_fusion (or image_input_1) for the combined image."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction placed ahead of your main prompt to steer editing style or model role. Leave empty (default) to use the model's normal prompt template."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target pixel size used when the vision encoder reads connected images. Default 384 balances fine detail and memory; raising keeps sharper small details at higher VRAM cost, lowering runs faster with softer visual reading, and setting 0 (or below 256) keeps the original image size."),
                # --- Modular Configurations ---
                VisualFusionConfig.Input("visual_fusion_config", display_name="fusion_config", optional=True, tooltip="Optional blending settings from Visual Component Fusion Configurator. Leave disconnected (default) to encode reference images individually or with a blend formula; connect when combining multiple reference images into one unified visual guide."),
                # --- Fallback Controls ---
                io.String.Input("formula", default="", multiline=False, tooltip="Optional weighted blend rule using letters a, b, c for connected images (for example, '0.6*a + 0.4*b'). Used only when visual blending is off and no inline image tags are written. Leave empty (default) to use automatic multi-image handling (or the first image on formula-only models)."),
                io.Combo.Input("padding_method", options=["zero-pad", "interpolate"], default="zero-pad", tooltip="How images of different shapes are matched when combining them with a blend formula (ignored when visual blending is active). Default zero-pad preserves aspect ratio with blank padding; interpolate stretches images to match dimensions."),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Target pixel size for reference images encoded by the connected VAE (ignored if no VAE is connected). Default 1024 balances sharpness and VRAM; raising preserves finer reference detail at higher memory cost, lowering is faster and softer, and 0 keeps the incoming image size."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="Controls whether and how VAE-encoded reference images are attached to conditioning (requires a connected VAE). Default off skips reference latents; single attaches only the first image, multi attaches every connected image, and parallel-single or parallel-multi place reference latents in a separate conditioning branch so they do not drown out your text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode connected reference images into latents. Connect this whenever you use reference latents, the latent output, or a MOSS-Image edit LoRA format; leave disconnected for text-encoder-only visual guidance."),
                io.Float.Input("multiplier", default=1.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Overall strength of the finished prompt and image conditioning. Default 1.0 leaves strength unchanged; raising increases guidance (very high values can cause artifacts), lowering toward 0 weakens influence, and negative values invert it."),
                io.Float.Input("image_strength", default=1.0, min=0.0, max=100.0, step=0.05, advanced=True, tooltip="Controls how strongly the model pays attention to connected reference images read by the text encoder (such as MOSS-Image). Default 1.0 is balanced; lowering toward 0 gives text edits more control (0 ignores text-encoder images completely on MOSS-Image), and raising above 1 pushes the generation to copy the reference images more closely."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this pixel step before VAE encoding (only used when a VAE is connected). Default 8 fits standard VAEs; raise to 16, 32, or 64 if your model's VAE requires larger alignment."),
                VisualFusionImages.Input("fusion_images", display_name="fusion_images", optional=True, tooltip="Optional separate image list from Visual Fusion Images used only for visual blending while your main connected reference images stay clean for VAE reference latents. Leave disconnected (default) to blend your main connected reference images directly."),
                io.Boolean.Input("semantic_anchor", default=False, tooltip="When turned on, inserts a numbered Picture 1, Picture 2 label before each image so multi-image prompts can refer to specific inputs clearly (MOSS-Image uses plain 'Picture N:' markers matching ComfyUI Core). Leave off (default) for unlabelled single-image or automatic placement."),
                io.Autogrow.Input("image_inputs", template=autogrow_template, tooltip="Optional reference images read in order (image 1, image 2, and so on; also mapped to a, b, c in blend formulas and image_input_1, image_input_2 in prompts). Leave disconnected for text-only encoding; extra slots grow automatically as you connect images."),
                io.Combo.Input("fusion_method", options=["conds_fusion", "token_fusion", "disabled", "off"], default=cls.DEFAULT_FUSION_METHOD, optional=True, tooltip="Controls when multiple images are blended when visual blending is active. Default conds_fusion reads each image first then blends them; token_fusion merges them before reading (faster); disabled or off turns blending off."),
                io.Combo.Input("moss_edit_format", options=list(MOSS_IMAGE_EDIT_FORMATS), default="auto", optional=True, advanced=True, tooltip="Selects the reference-image layout used by a MOSS-Image edit LoRA (ignored by non-MOSS models). Default auto leaves layout tags unset for standard workflows and the MOSS-Image Edit Patcher; choose ai-toolkit or ai-toolkit (kv_cache off) for ai-toolkit edit LoRAs (sends 384px Picture N images to the text encoder plus VAE reference latents), or Moss-Image-Edit for reference-latent-only edit LoRAs (skips text-encoder vision tokens whenever a VAE is connected). Selecting a non-auto format with a connected VAE automatically enables multi-image reference latents when ref_latent_mode is off."),
            ],
            outputs=[
                io.Conditioning.Output(id="conditioning", display_name="conditioning", is_output_list=True, tooltip="Encoded prompt and optional reference-image guidance. Connect to your sampler's positive or negative conditioning input (outputs a list when batched inputs are connected)."),
                io.Latent.Output(id="latent", display_name="latent", is_output_list=True, tooltip="VAE-encoded reference image latent for downstream sampler or patcher inputs. Empty unless both a VAE and at least one reference image are connected with reference latents enabled."),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        prompt,
        system_prompt,
        vlm_resolution,
        image_inputs: io.Autogrow.Type = None,
        fusion_images=None,
        visual_fusion_config: dict = None,
        formula: str = "",
        padding_method: str = "zero-pad",
        vae_resolution=1024,
        ref_latent_mode="off",
        vae=None,
        multiplier: float = 1.0,
        image_strength: float = 1.0,
        vae_dimension_multiple=8,
        semantic_anchor: bool = False,
        fusion_method=None,
        moss_edit_format: str = "auto",
    ) -> io.NodeOutput:
        raw_args = dict(locals())
        raw_args.pop("cls", None)
        raw_kwargs = raw_args.pop("kwargs", {})
        raw_args.update(raw_kwargs)
        is_list = is_list_batch_call(raw_args)
        batch_size = get_list_batch_size(raw_args) if is_list else 1

        all_conds = []
        all_latents = []

        for entry_id in range(batch_size):
            item = slice_item_inputs(raw_args, entry_id) if is_list else raw_args
            method = normalize_visual_fusion_method(item.get("fusion_method"), default=cls.DEFAULT_FUSION_METHOD)
            execute = cls._execute_token_fusion if method == "token_fusion" else cls._execute_conds_fusion
            out = execute(
                clip=item.get("clip"),
                prompt=item.get("prompt"),
                system_prompt=item.get("system_prompt"),
                vlm_resolution=item.get("vlm_resolution"),
                image_inputs=item.get("image_inputs"),
                fusion_images=item.get("fusion_images"),
                visual_fusion_config=item.get("visual_fusion_config"),
                formula=item.get("formula", ""),
                padding_method=item.get("padding_method", "zero-pad"),
                vae_resolution=item.get("vae_resolution", 1024),
                ref_latent_mode=item.get("ref_latent_mode", "off"),
                vae=item.get("vae"),
                multiplier=item.get("multiplier", 1.0),
                image_strength=item.get("image_strength", 1.0),
                vae_dimension_multiple=item.get("vae_dimension_multiple", 8),
                semantic_anchor=item.get("semantic_anchor", False),
                moss_edit_format=item.get("moss_edit_format", "auto"),
            )
            cond = out.args[0] if hasattr(out, "args") else (out[0] if isinstance(out, (tuple, list)) else out)
            latent = out.args[1] if hasattr(out, "args") and len(out.args) > 1 else (out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else None)
            all_conds.append(cond)
            all_latents.append(latent)

        if is_list:
            return io.NodeOutput(all_conds, all_latents)
        return io.NodeOutput(all_conds[0], all_latents[0])

    @classmethod
    def _execute_conds_fusion(
        cls,
        clip,
        prompt,
        system_prompt,
        vlm_resolution,
        image_inputs: io.Autogrow.Type = None,
        fusion_images=None,
        visual_fusion_config: dict = None,
        formula: str = "",
        padding_method: str = "zero-pad",
        vae_resolution=1024,
        ref_latent_mode="off",
        vae=None,
        multiplier: float = 1.0,
        image_strength: float = 1.0,
        vae_dimension_multiple=8,
        semantic_anchor: bool = False,
        moss_edit_format: str = "auto",
        **kwargs,
    ) -> io.NodeOutput:
        # Collect, extract, and parse all active (non-null) connected images sequentially (including batched images)
        _, active_images, _ = extract_and_flatten_images(image_inputs)
        _, active_fusion, _ = extract_and_flatten_images(fusion_images)
        minimax_h3 = is_minimax_h3_text_encoder(clip)
        klein_vl = is_klein_vl_text_encoder(clip)
        flux3 = is_flux3_text_encoder(clip)
        moss_image = is_moss_image_text_encoder(clip)
        qwen_image21 = is_qwen_image21_text_encoder(clip)
        moss_ref_method, moss_vision_enabled = resolve_moss_edit_format(moss_edit_format) if moss_image else (None, True)
        effective_ref_latent_mode = "multi" if (moss_image and moss_ref_method and vae is not None and ref_latent_mode == "off") else ref_latent_mode
        skip_moss_vision = moss_image and ((not moss_vision_enabled and vae is not None) or image_strength <= 0.0)
        if minimax_h3 and ref_latent_mode != "off":
            raise ValueError("MiniMax H3 reference latents require Core's MiniMax H3 reference conditioning node. Set ref_latent_mode to off.")

        def format_krea_prompt(user_prompt):
            if qwen_image21:
                return format_qwen_image21_prompt(user_prompt, system_prompt)
            if minimax_h3:
                return format_minimax_h3_prompt(user_prompt, system_prompt)
            if flux3:
                return format_flux3_prompt(user_prompt, system_prompt)
            if moss_image:
                return format_moss_image_prompt(user_prompt, system_prompt)
            if klein_vl and not system_prompt:
                return user_prompt
            if system_prompt or active_images:
                return f"<|im_start|>user\n<|im_end|>\n<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            return f"<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

        def add_semantic_anchors(user_prompt, picture_numbers):
            if not semantic_anchor or minimax_h3:
                return user_prompt
            prompt_segments = user_prompt.split(VISION_BLOCK)
            anchored_prompt = [prompt_segments[0]]
            for index, segment in enumerate(prompt_segments[1:]):
                if index < len(picture_numbers):
                    marker = f"Picture {picture_numbers[index]}: {VISION_BLOCK}" if moss_image else f"<Picture {picture_numbers[index]}>: {VISION_BLOCK}"
                    anchored_prompt.append(marker)
                else:
                    anchored_prompt.append(VISION_BLOCK)
                anchored_prompt.append(segment)
            return "".join(anchored_prompt)

        if not active_images and not active_fusion:
            # Fallback if no images are connected: encode prompt as plain text
            logging.warning("AdvancedVisualConditioning: no images are connected; encoding the prompt as text only.")
            clean_prompt, _ = prepare_image_placeholder_prompt(prompt, image_count=0, fusion_active=False, context="AdvancedVisualConditioning")
            full_prompt = format_krea_prompt(clean_prompt)
            conditioning = multiply_conditioning(encode_embedding_classical_scaled_bias(clip, full_prompt, skip_template=True), multiplier)
            return io.NodeOutput(conditioning, None)

        if skip_moss_vision:
            clean_prompt, _ = prepare_image_placeholder_prompt(prompt, image_count=0, fusion_active=False, context="AdvancedVisualConditioning")
            full_prompt = format_krea_prompt(clean_prompt)
            conditioning = multiply_conditioning(encode_embedding_classical_scaled_bias(clip, full_prompt, skip_template=True), multiplier)
            ref_latents = []
            if vae is not None and effective_ref_latent_mode != "off":
                target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
                for image in active_images or active_fusion:
                    if "single" in effective_ref_latent_mode and len(ref_latents) > 0:
                        break
                    if image is not None:
                        samples = image.movedim(-1, 1)
                        s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                        ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))
            if ref_latents:
                conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, effective_ref_latent_mode, reference_latents_method=moss_ref_method)
            return io.NodeOutput(conditioning, resolve_reference_latent_output(ref_latents))

        # Map active images sequentially to letter variables (a, b, c, ...) and encode each pass
        sequence_tensors = {}
        pooled_tensors = {}
        visual_ranges = {}
        visual_grids = {}
        tokens_dict = {}
        reference_cond_dict = None
        ref_latents = []

        if visual_fusion_config is None:
            visual_fusion_config = {"visual_fusion_method": "off"}
        visual_method = visual_fusion_config.get("visual_fusion_method", "off")
        visual_encoder_path = visual_fusion_config.get("visual_encoder_path", "grid-deepstack")
        save_visual_embedding = bool(visual_fusion_config.get("save_blended_embeds", False))

        qwen_vae_images = None
        if qwen_image21:
            qwen_res = max(0, int(vae_resolution))
            qwen_keep_vision = vae is None or ref_latent_mode == "off"
            qwen_pairs = [prepare_qwen_image21_image(image, qwen_res) for image in active_images]
            processed_active_images = [p[0] for p in qwen_pairs]
            qwen_vae_images = [p[1] for p in qwen_pairs]
        else:
            qwen_keep_vision = True
            processed_active_images = [prepare_vlm_image(image, vlm_resolution) for image in active_images]
        prepared_prompt, inline_numbers = prepare_image_placeholder_prompt(prompt, image_count=len(processed_active_images), fusion_active=visual_method != "off", context="AdvancedVisualConditioning")
        if klein_vl:
            prepared_prompt = prepared_prompt.replace(VISION_BLOCK, "")

        inline_mode = False
        if visual_method == "off" and (inline_numbers or ((qwen_image21 or moss_image) and not active_fusion and formula.strip() in ("", "a"))):
            if inline_numbers:
                inline_images = [processed_active_images[number - 1] for number in inline_numbers]
                inline_vae_source = [qwen_vae_images[number - 1] for number in inline_numbers] if qwen_vae_images else None
                if qwen_image21:
                    prompt_segments = prepared_prompt.split(VISION_BLOCK)
                    anchored_prompt = [prompt_segments[0]]
                    for index, segment in enumerate(prompt_segments[1:]):
                        pic_num = inline_numbers[index] if index < len(inline_numbers) else index + 1
                        anchored_prompt.append(f"<image{pic_num}>{VISION_BLOCK}")
                        anchored_prompt.append(segment)
                    inline_prompt = format_krea_prompt("".join(anchored_prompt))
                else:
                    inline_prompt = format_krea_prompt(add_semantic_anchors(prepared_prompt, inline_numbers))
            else:
                inline_images = processed_active_images
                inline_vae_source = qwen_vae_images
                if moss_image:
                    refs = "".join(f"Picture {i + 1}: {VISION_BLOCK}" for i in range(len(processed_active_images)))
                    inline_prompt = format_krea_prompt(refs + prepared_prompt)
                else:
                    refs = " ".join(f"<image{i + 1}>{VISION_BLOCK}" for i in range(len(processed_active_images)))
                    inline_prompt = format_krea_prompt(f"{refs} {prepared_prompt}".strip())
            if strip_contextual_weight_syntax(inline_prompt) != inline_prompt:
                logging.warning("AdvancedVisualConditioning: custom contextual vector scaling is disabled for native multi-image inline encoding.")
            try:
                with qwen3vl_visual_encoder_path(clip, visual_encoder_path):
                    inline_tokens = tokenize_minimax_h3_prompt(clip, inline_prompt, inline_images) if minimax_h3 else clip.tokenize(inline_prompt, images=inline_images, skip_template=True, **({"keep_vision": qwen_keep_vision} if qwen_image21 else {}))
                    inline_cond = clip.encode_from_tokens_scheduled(inline_tokens)
                if len(inline_cond) != 1:
                    raise ValueError("Inline image encoding requires a single conditioning schedule entry.")
                if qwen_image21 and inline_vae_source and vae is not None and ref_latent_mode != "off":
                    ref_latents_qwen = []
                    for s_vae in inline_vae_source:
                        if "single" in ref_latent_mode and len(ref_latents_qwen) > 0:
                            break
                        ref_latents_qwen.append(vae.encode(s_vae))
                    ref_latents = ref_latents_qwen
                    inline_cond = apply_parallel_ref_latents(clip, inline_cond, ref_latents_qwen, ref_latent_mode)
            except (TypeError, ValueError) as exc:
                logging.warning("AdvancedVisualConditioning: inline placeholder encoding failed (%s); falling back to per-image formula encoding.", exc)
                prepared_prompt, _ = prepare_image_placeholder_prompt(prompt, image_count=0, fusion_active=False, context="AdvancedVisualConditioning fallback")
            except Exception:
                logging.exception("AdvancedVisualConditioning: inline image encoding failed and cannot be safely recovered.")
                raise
            else:
                inline_mode = True
                sequence_tensors["a"] = inline_cond[0][0]
                pooled_output = inline_cond[0][1].get("pooled_output")
                if pooled_output is not None:
                    pooled_tensors["a"] = pooled_output
                reference_cond_dict = inline_cond[0][1]
                if save_visual_embedding or image_strength != 1.0:
                    tokens_dict["a"] = inline_tokens
                    visual_ranges["a"] = find_visual_token_range(inline_tokens, sequence_tensors["a"], qwen_image21=qwen_image21)
                if formula.strip() not in {"", "a"}:
                    logging.warning("AdvancedVisualConditioning: numbered inline placeholders encode one native multimodal sequence; formula '%s' was ignored.", formula)
                formula = "a"

        multipass_images = [] if inline_mode else (active_fusion or active_images)
        for idx, source_image in enumerate(multipass_images):
            letter = chr(97 + idx)  # 0 -> 'a', 1 -> 'b', 2 -> 'c', ...

            # Ensure prompt has image pad tokens so tokenizer knows where to inject the image
            modified_prompt = prepared_prompt
            if not klein_vl and not any(tag in modified_prompt for tag in ["<|image_pad|>", "<|image|>", "<|vision_start|>"]):
                modified_prompt = VISION_BLOCK + modified_prompt
            picture_number = 1 if visual_method != "off" else idx + 1
            modified_prompt = add_semantic_anchors(modified_prompt, (picture_number, ))
            full_prompt = format_krea_prompt(modified_prompt)

            if qwen_image21:
                processed_img, _ = prepare_qwen_image21_image(source_image, qwen_res)
            else:
                processed_img = prepare_vlm_image(source_image, vlm_resolution)
            tokenize_callback = None
            encode_kwargs = {"images": [processed_img]}
            if not klein_vl:
                encode_kwargs["skip_template"] = True
            if minimax_h3:
                tokenize_callback = lambda text, image=processed_img: tokenize_minimax_h3_prompt(clip, text, [image])
                encode_kwargs = {}
            cond_X = encode_embedding_classical_scaled_bias(clip, full_prompt, tokenize_callback=tokenize_callback, visual_encoder_path=(visual_encoder_path if visual_method != "off" else "grid-deepstack"), **encode_kwargs)
            if len(cond_X) != 1:
                raise ValueError("Advanced visual fusion requires a single conditioning schedule entry.")
            C_X = cond_X[0][0]
            P_X = cond_X[0][1].get("pooled_output")
            cond_metadata = cond_X[0][1]

            if visual_method != "off" or save_visual_embedding or image_strength != 1.0:
                try:
                    tokens = tokenize_minimax_h3_prompt(clip, full_prompt, [processed_img]) if minimax_h3 else clip.tokenize(full_prompt, images=[processed_img], skip_template=True, **({"keep_vision": qwen_keep_vision} if qwen_image21 else {}))
                    tokens_dict[letter] = tokens
                    visual_ranges[letter] = find_visual_token_range(tokens, C_X, legacy_krea_spatial=(visual_method != "off" and visual_encoder_path == "legacy-flat"), qwen_image21=qwen_image21)
                    if visual_method != "off":
                        visual_grids[letter] = visual_fusion_grid(processed_img, visual_ranges[letter][1] - visual_ranges[letter][0], visual_encoder_path == "legacy-flat")
                except Exception as exc:
                    raise ValueError(f"Could not locate the visual token range for image {idx + 1}: {exc}") from exc

            sequence_tensors[letter] = C_X
            if P_X is not None:
                pooled_tensors[letter] = P_X

            if reference_cond_dict is None:
                reference_cond_dict = cond_metadata

        # Evaluate mathematical formula or consensus on sequence and pooled tensors
        fusion_mask_cache = {}
        if visual_method != "off":
            device = comfy.model_management.get_torch_device()

            key_name = "qwen3vl_8b"
            if "tokens" in locals() and tokens:
                key_name = next(iter(tokens.keys()))

            C_blended, P_blended = evaluate_conditioning_consensus_blend(sequence_tensors, pooled_tensors, visual_fusion_config=visual_fusion_config, device=device, visual_ranges=visual_ranges, embedding_key=key_name, clip=clip, tokens_dict=tokens_dict, mask_cache=fusion_mask_cache, visual_grids=visual_grids)
        else:
            C_blended, P_blended = evaluate_conditioning_formula(formula.strip() or "a", sequence_tensors, pooled_tensors, padding_method=padding_method)
            if save_visual_embedding:
                default_key = "a"
                source_tokens = tokens_dict.get(default_key)
                if source_tokens is None or default_key not in visual_ranges:
                    raise ValueError("Saving an unfused visual embedding requires the default visual input.")
                save_source_visual_embeddings(clip, source_tokens, visual_fusion_config, next(iter(source_tokens.keys())), comfy.model_management.get_torch_device())

        # Build final conditioning dictionary
        final_cond_dict = reference_cond_dict.copy()
        attention_mask = final_cond_dict.get("attention_mask")
        if torch.is_tensor(attention_mask) and attention_mask.shape[-1] != C_blended.shape[1]:
            final_cond_dict.pop("attention_mask", None)
            final_cond_dict.pop("attention_mask_img_shape", None)
        if P_blended is not None:
            final_cond_dict["pooled_output"] = P_blended
        minimax_tags = final_cond_dict.get("minimax_token_tags")
        if minimax_h3 and (not torch.is_tensor(minimax_tags) or minimax_tags.numel() != C_blended.shape[1]):
            raise ValueError("MiniMax H3 modality tags do not match the fused conditioning sequence length.")

        if multiplier != 1.0:
            C_blended *= multiplier
            if "pooled_output" in final_cond_dict and final_cond_dict["pooled_output"] is not None:
                final_cond_dict["pooled_output"] *= multiplier

        if image_strength != 1.0 and active_images:
            source_tokens = inline_tokens if inline_mode else tokens_dict.get("a")
            ctx_bias = build_context_attention_bias(source_tokens, C_blended, image_strength=image_strength, visual_ranges=visual_ranges)
            if ctx_bias is not None:
                final_cond_dict["context_attention_bias"] = ctx_bias

        conditioning = [[C_blended, final_cond_dict]]

        if vae is not None and effective_ref_latent_mode != "off" and not (inline_mode and qwen_image21):
            ref_latents = []
            if qwen_image21 and qwen_vae_images:
                for s_vae in qwen_vae_images:
                    if "single" in effective_ref_latent_mode and len(ref_latents) > 0:
                        break
                    ref_latents.append(vae.encode(s_vae))
            else:
                target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
                # Process sequentially from active_images
                for i, image in enumerate(active_images):
                    if "single" in effective_ref_latent_mode and len(ref_latents) > 0:
                        break
                    if image is not None:
                        samples = image.movedim(-1, 1)
                        s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                        ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        if ref_latents and not (inline_mode and qwen_image21):
            conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, effective_ref_latent_mode, reference_latents_method=moss_ref_method)
        return io.NodeOutput(conditioning, resolve_reference_latent_output(ref_latents))

    @classmethod
    def _execute_token_fusion(cls, clip, prompt, vlm_resolution, image_inputs=None, fusion_images=None, visual_fusion_config=None, formula="", padding_method="zero-pad", vae_resolution=1024, ref_latent_mode="off", vae=None, multiplier=1.0, image_strength=1.0, vae_dimension_multiple=8, semantic_anchor=False, system_prompt="", moss_edit_format="auto", **kwargs):
        config = visual_fusion_config or {"visual_fusion_method": "off"}
        moss_image = is_moss_image_text_encoder(clip)
        moss_ref_method, moss_vision_enabled = resolve_moss_edit_format(moss_edit_format) if moss_image else (None, True)
        skip_moss_vision = moss_image and ((not moss_vision_enabled and vae is not None) or image_strength <= 0.0)
        if config.get("visual_fusion_method", "off") == "off" or skip_moss_vision:
            kwargs = dict(
                clip=clip,
                prompt=prompt,
                vlm_resolution=vlm_resolution,
                image_inputs=image_inputs,
                fusion_images=fusion_images,
                visual_fusion_config=visual_fusion_config,
                formula=formula,
                padding_method=padding_method,
                vae_resolution=vae_resolution,
                ref_latent_mode=ref_latent_mode,
                vae=vae,
                multiplier=multiplier,
                image_strength=image_strength,
                vae_dimension_multiple=vae_dimension_multiple,
                semantic_anchor=semantic_anchor,
                moss_edit_format=moss_edit_format,
            )
            kwargs["system_prompt"] = system_prompt
            return cls._execute_conds_fusion(**kwargs)

        _, active_images, _ = extract_and_flatten_images(image_inputs)
        _, active_fusion, _ = extract_and_flatten_images(fusion_images)
        token_sources = active_fusion or active_images
        if not token_sources:
            kwargs = dict(
                clip=clip,
                prompt=prompt,
                vlm_resolution=vlm_resolution,
                image_inputs=image_inputs,
                fusion_images=fusion_images,
                visual_fusion_config=visual_fusion_config,
                formula=formula,
                padding_method=padding_method,
                vae_resolution=vae_resolution,
                ref_latent_mode=ref_latent_mode,
                vae=vae,
                multiplier=multiplier,
                image_strength=image_strength,
                vae_dimension_multiple=vae_dimension_multiple,
                semantic_anchor=semantic_anchor,
                moss_edit_format=moss_edit_format,
            )
            kwargs["system_prompt"] = system_prompt
            return cls._execute_conds_fusion(**kwargs)
        if is_minimax_h3_text_encoder(clip) and ref_latent_mode != "off":
            raise ValueError("MiniMax H3 reference latents require Core's MiniMax H3 reference conditioning node; set ref_latent_mode to off.")
        conditioning, token_sources = execute_token_fusion_visual_conditioning(clip, prompt, token_sources, config, vlm_resolution, system_prompt, multiplier, True)
        if image_strength != 1.0 and token_sources:
            t_src = token_sources[0] if token_sources else None
            for item in conditioning:
                c_tensor = item[0]
                c_meta = item[1]
                ctx_bias = build_context_attention_bias(t_src, c_tensor, image_strength=image_strength)
                if ctx_bias is not None:
                    c_meta["context_attention_bias"] = ctx_bias
        ref_latents = []
        effective_ref_latent_mode = "multi" if (moss_image and moss_ref_method and vae is not None and ref_latent_mode == "off") else ref_latent_mode
        if vae is not None and effective_ref_latent_mode != "off":
            target_res = max(0, int(vae_resolution))
            target = None if target_res <= 0 else target_res
            ref_sources = active_images or active_fusion
            for image in ref_sources:
                if "single" in effective_ref_latent_mode and ref_latents:
                    break
                if is_qwen_image21_text_encoder(clip):
                    _, s_vae = prepare_qwen_image21_image(image, target_res)
                    ref_latents.append(vae.encode(s_vae))
                else:
                    samples = image.movedim(-1, 1)
                    prepared = prepare_vae_reference_image(samples, target, vae_dimension_multiple)
                    ref_latents.append(vae.encode(prepared.movedim(1, -1)[:, :, :, :3]))
        return io.NodeOutput(apply_parallel_ref_latents(clip, conditioning, ref_latents, effective_ref_latent_mode, reference_latents_method=moss_ref_method), resolve_reference_latent_output(ref_latents))


class TextEncodeEditScaledAdv(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        autogrow_template = io.Autogrow.TemplatePrefix(io.Image.Input("image", optional=True), prefix="image", min=1, max=16)
        return io.Schema(
            node_id="TextEncodeEditScaledAdv",
            display_name="Text Scaled Encoder (Advanced)",
            category="advanced/conditioning",
            inputs=[
                # --- Primary Inputs ---
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt and images."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt. Supports emphasis weights like (sunset:1.2)."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for the vision model to read images. Larger keeps more detail but uses more memory. Values outside 256-4096 keep the original size."),
                # --- Modular Configurations ---
                VisualFusionConfig.Input("visual_fusion_config", display_name="fusion_config", optional=True, tooltip="Optional image-blending settings from Visual Component Fusion Configurator. Combines image pieces cleanly without smearing details."),
                # --- Fallback Controls ---
                io.String.Input("formula", default="", multiline=False, tooltip="Optional blend rule used only when visual fusion is off. Leave empty to use the first image."),
                io.Combo.Input("padding_method", options=["zero-pad", "interpolate"], default="zero-pad", tooltip="How images of different shapes are matched in size. Used only when fusion_config is off or disconnected."),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Float.Input("multiplier", default=1.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Overall strength of the encoded prompt (1.0 is normal; higher is stronger)."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
                io.Autogrow.Input("image_inputs", template=autogrow_template, tooltip="Reference images connected in order, named a, b, c, ... for use in formulas."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, vlm_resolution, image_inputs: io.Autogrow.Type, visual_fusion_config: dict = None, formula: str = "", padding_method: str = "zero-pad", vae_resolution=1024, ref_latent_mode="off", vae=None, multiplier: float = 1.0, vae_dimension_multiple=8) -> io.NodeOutput:
        # Collect, extract, and parse all active (non-null) connected images sequentially (including batched images)
        _, active_images, _ = extract_and_flatten_images(image_inputs)

        if not active_images:
            # Fallback if no images are connected: encode prompt as plain text
            conditioning = multiply_conditioning(encode_embedding_classical_scaled_bias(clip, prompt), multiplier)
            return io.NodeOutput(conditioning)

        # Map active images sequentially to letter variables (a, b, c, ...) and encode each pass
        sequence_tensors = {}
        pooled_tensors = {}
        visual_ranges = {}
        visual_grids = {}
        tokens_dict = {}
        reference_cond_dict = None

        if visual_fusion_config is None:
            visual_fusion_config = {"visual_fusion_method": "off"}
        visual_method = visual_fusion_config.get("visual_fusion_method", "off")
        visual_encoder_path = visual_fusion_config.get("visual_encoder_path", "grid-deepstack")

        for idx, img in enumerate(active_images):
            letter = chr(97 + idx)  # 0 -> 'a', 1 -> 'b', 2 -> 'c', ...

            # Ensure prompt has image pad tokens so tokenizer knows where to inject the image
            modified_prompt = prompt
            if not any(tag in prompt for tag in ["<|image_pad|>", "<|image|>", "<|vision_start|>", "image_input_"]):
                modified_prompt = "<|vision_start|><|image_pad|><|vision_end|>" + modified_prompt

            processed_img = prepare_vlm_image(img, vlm_resolution)
            cond_X = encode_embedding_classical_scaled_bias(clip, modified_prompt, images=[processed_img], visual_encoder_path=(visual_encoder_path if visual_method != "off" else "grid-deepstack"))
            if len(cond_X) != 1:
                raise ValueError("Advanced visual fusion requires a single conditioning schedule entry.")
            C_X = cond_X[0][0]
            P_X = cond_X[0][1].get("pooled_output")
            cond_metadata = cond_X[0][1]

            if visual_method != "off":
                try:
                    tokens = clip.tokenize(modified_prompt, images=[processed_img], skip_template=True)
                    tokens_dict[letter] = tokens
                    visual_ranges[letter] = find_visual_token_range(tokens, C_X, legacy_krea_spatial=visual_encoder_path == "legacy-flat")
                    visual_grids[letter] = visual_fusion_grid(processed_img, visual_ranges[letter][1] - visual_ranges[letter][0], visual_encoder_path == "legacy-flat")
                except Exception as exc:
                    raise ValueError(f"Could not locate the visual token range for image {idx + 1}: {exc}") from exc

            sequence_tensors[letter] = C_X
            if P_X is not None:
                pooled_tensors[letter] = P_X

            if reference_cond_dict is None:
                reference_cond_dict = cond_metadata

        # Evaluate mathematical formula or consensus on sequence and pooled tensors
        fusion_mask_cache = {}
        if visual_method != "off":
            device = comfy.model_management.get_torch_device()

            key_name = "qwen3vl_8b"
            if "tokens" in locals() and tokens:
                key_name = next(iter(tokens.keys()))

            C_blended, P_blended = evaluate_conditioning_consensus_blend(sequence_tensors, pooled_tensors, visual_fusion_config=visual_fusion_config, device=device, visual_ranges=visual_ranges, embedding_key=key_name, clip=clip, tokens_dict=tokens_dict, mask_cache=fusion_mask_cache, visual_grids=visual_grids)
        else:
            C_blended, P_blended = evaluate_conditioning_formula(formula.strip() or "a", sequence_tensors, pooled_tensors, padding_method=padding_method)

        # Build final conditioning dictionary
        final_cond_dict = reference_cond_dict.copy()
        attention_mask = final_cond_dict.get("attention_mask")
        if torch.is_tensor(attention_mask) and attention_mask.shape[-1] != C_blended.shape[1]:
            final_cond_dict.pop("attention_mask", None)
            final_cond_dict.pop("attention_mask_img_shape", None)
        if P_blended is not None:
            final_cond_dict["pooled_output"] = P_blended

        if multiplier != 1.0:
            C_blended *= multiplier
            if "pooled_output" in final_cond_dict and final_cond_dict["pooled_output"] is not None:
                final_cond_dict["pooled_output"] *= multiplier

        conditioning = [[C_blended, final_cond_dict]]

        ref_latents = []
        if vae is not None and ref_latent_mode != "off":
            target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
            # Process sequentially from active_images
            for i, image in enumerate(active_images):
                if "single" in ref_latent_mode and len(ref_latents) > 0:
                    break
                if image is not None:
                    samples = image.movedim(-1, 1)
                    s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                    ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)
        return io.NodeOutput(conditioning)


class UC_Krea2InputEmbeds(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_Krea2InputEmbeds",
            display_name="Krea 2 Input Embeddings",
            category="advanced/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Vision/text model used to turn images and text into saved embeddings."),
                io.String.Input("prompt", multiline=True, default="", tooltip="Raw text prompt sent as-is without adding extra chat framing."),
                io.String.Input("image_paths", multiline=True, default="", placeholder="C:/paths/to/image1.png\nC:/paths/to/image2.png", tooltip="One image file path per line. Must have the same number of lines as file_names."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for the vision model to read images. Larger keeps more detail but uses more memory. Values outside 256-4096 keep the original size."),
                io.String.Input("file_names", multiline=True, default="", placeholder="bulbasaur\nivysaur", tooltip="One output file name per line (without .safetensors). You can include subfolders. Must match the order and count of image_paths."),
                io.Boolean.Input("slice_visual_tokens", default=False, tooltip="When on, saves only the image data without start/end markers or prompt text. When off, saves everything together."),
            ],
            outputs=[io.AnyType.Output("state_dict", display_name="state_dict", tooltip="Saved embedding data packaged under its model key name."), io.AnyType.Output("tensor_2d", display_name="embeddings", tooltip="Raw saved embedding values for advanced custom nodes.")],
        )

    @classmethod
    def execute(cls, clip, prompt, image_paths, vlm_resolution, file_names, slice_visual_tokens=False) -> io.NodeOutput:
        # 1. Parse image paths and file names
        img_paths_list = [p.strip() for p in image_paths.split("\n") if p.strip()]
        file_names_list = [n.strip() for n in file_names.split("\n") if n.strip()]

        if not img_paths_list and not file_names_list:
            raise ValueError("Both image_paths and file_names are empty.")

        # If only text prompt encoding is desired (no images)
        if not img_paths_list:
            if not file_names_list:
                raise ValueError("No file_names specified to save the text embedding.")
            img_paths_list = [None] * len(file_names_list)
        elif not file_names_list:
            raise ValueError("No file_names specified for the provided image paths.")

        if len(img_paths_list) != len(file_names_list):
            raise ValueError(f"Count mismatch: Got {len(img_paths_list)} image paths and {len(file_names_list)} file names.")

        # 2. Pre-Execution Path Validation
        for path in img_paths_list:
            if path is not None:
                normalized_path = path.strip().replace("\\", "/")
                normalized_path = os.path.normpath(normalized_path)
                if not os.path.isabs(normalized_path):
                    normalized_path = os.path.abspath(normalized_path)
                if not os.path.isfile(normalized_path):
                    raise FileNotFoundError(f"Validation aborted: Image file does not exist: '{path}' (resolved to: '{normalized_path}'). No processing has started, ensuring safe memory state.")

        # 3. Call clip.load_model() once to register the model as active for comfy-aimdo
        clip.load_model()
        cond_stage = clip.cond_stage_model
        clip_model = None

        if hasattr(cond_stage, "clip") and isinstance(cond_stage.clip, str) and hasattr(cond_stage, cond_stage.clip):
            clip_model = getattr(cond_stage, cond_stage.clip)
        elif hasattr(cond_stage, "clip_model"):
            clip_model = cond_stage.clip_model
        elif hasattr(cond_stage, "clip_d"):
            clip_model = cond_stage.clip_d
        else:
            clip_model = cond_stage

        if clip_model is None or not hasattr(clip_model, "process_tokens"):
            raise AttributeError("Could not locate underlying model wrapper with 'process_tokens' method in cond_stage_model.")

        # Locate ComfyUI embeddings directory
        try:
            embed_paths = folder_paths.get_folder_paths("embeddings")
            if embed_paths:
                embeddings_dir = embed_paths[0]
            else:
                embeddings_dir = os.path.join(folder_paths.models_dir, "embeddings")
        except Exception as exc:
            embeddings_dir = os.path.join(folder_paths.models_dir, "embeddings")
            logging.warning("[UtilsCollection] Failed to resolve embeddings folder via folder_paths (%s); falling back to '%s'.", exc, embeddings_dir)

        os.makedirs(embeddings_dir, exist_ok=True)

        last_state_dict = None
        last_tensor_2d = None

        # 4. Process loop under inference_mode
        for img_path, f_name in zip(img_paths_list, file_names_list):
            # Load and preprocess image if present
            images_vl = []
            if img_path is not None:
                image_tensor = load_vlm_image_tensor(img_path)
                processed_img = prepare_vlm_image(image_tensor, vlm_resolution)
                images_vl.append(processed_img)

            # Tokenize prompt using skip_template=True so no template wrapping is saved
            modified_prompt = prompt
            if img_path is not None and not is_klein_vl_text_encoder(clip):
                if not any(tag in prompt for tag in ["<|image_pad|>", "<|image|>", "<|vision_start|>"]):
                    modified_prompt = "<|vision_start|><|image_pad|><|vision_end|>" + modified_prompt

            # Prepend <|im_start|> to trigger skip_template internally
            modified_prompt = "<|im_start|>" + modified_prompt
            tokens = clip.tokenize(modified_prompt, images=images_vl, skip_template=True)

            key_name = next(iter(tokens.keys()))
            token_list = tokens[key_name]
            # Slice off the first token (the <|im_start|> trigger token) to match skip_template behavior
            for i in range(len(token_list)):
                token_list[i] = token_list[i][1:]
                if is_flux3_text_encoder(clip):
                    while token_list[i] and isinstance(token_list[i][-1][0], int) and token_list[i][-1][0] == 151643:
                        token_list[i].pop()
            tokens_only = [[t[0] for t in b] for b in token_list]
            device = comfy.model_management.get_torch_device()

            with torch.inference_mode():
                embeds, _, _, embeds_info = clip_model.process_tokens(tokens_only, device)

                if slice_visual_tokens:
                    image_spans = [(int(entry["index"]), int(entry["index"]) + int(entry["size"])) for entry in (embeds_info or ()) if isinstance(entry, dict) and entry.get("type") == "image" and int(entry.get("size", 0)) > 0]
                    if image_spans:
                        embeds_sliced = torch.cat([embeds[:, s:e, :] for s, e in image_spans], dim=1)
                    else:
                        vis_start, vis_end = find_visual_token_range(tokens, embeds)
                        if vis_start < vis_end:
                            embeds_sliced = embeds[:, vis_start:vis_end, :]
                        else:
                            embeds_sliced = embeds
                else:
                    embeds_sliced = embeds

                tensor_2d = embeds_sliced.squeeze(0).clone().cpu()

            state_dict = {key_name: tensor_2d}

            # Save the safetensors file (ensure nested directories exist)
            target_path = resolve_embedding_output_path(embeddings_dir, f"{f_name}.safetensors")
            save_uel_embedding_safetensors(target_path, state_dict)

            last_state_dict = state_dict
            last_tensor_2d = tensor_2d

            # Clean VRAM loop references
            del embeds, embeds_sliced, tokens, tokens_only
            if img_path is not None:
                del image_tensor, processed_img

        return io.NodeOutput(last_state_dict, last_tensor_2d)


class UC_Qwen3VLInputEmbeds(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_Qwen3VLInputEmbeds",
            display_name="Qwen3-VL Unified Input Embeddings",
            category="advanced/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Vision/text model used to turn images and text into saved embeddings."),
                io.String.Input("prompt", multiline=True, default="", tooltip="Raw text prompt sent as-is without adding extra chat framing."),
                io.String.Input("image_paths", multiline=True, default="", placeholder="C:/paths/to/image1.png\nC:/paths/to/image2.png", tooltip="One image file path per line. Must have the same number of lines as file_names."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for the vision model to read images. Larger keeps more detail but uses more memory. Values outside 256-4096 keep the original size."),
                io.String.Input("file_names", multiline=True, default="", placeholder="bulbasaur\nivysaur", tooltip="One output file name per line (without .safetensors). You can include subfolders. Must match the order and count of image_paths."),
                io.Boolean.Input("slice_visual_tokens", default=False, tooltip="When on, saves only the image data without start/end markers or prompt text. When off, saves everything together."),
            ],
            outputs=[io.AnyType.Output("state_dict", display_name="state_dict", tooltip="Saved embedding data packaged under its model key name."), io.AnyType.Output("tensor_2d", display_name="embeddings", tooltip="Raw saved embedding values for advanced custom nodes.")],
        )

    @classmethod
    def execute(cls, clip, prompt, image_paths, vlm_resolution, file_names, slice_visual_tokens=False) -> io.NodeOutput:
        # 1. Parse image paths and file names
        img_paths_list = [p.strip() for p in image_paths.split("\n") if p.strip()]
        file_names_list = [n.strip() for n in file_names.split("\n") if n.strip()]

        if not img_paths_list and not file_names_list:
            raise ValueError("Both image_paths and file_names are empty.")

        # If only text prompt encoding is desired (no images)
        if not img_paths_list:
            if not file_names_list:
                raise ValueError("No file_names specified to save the text embedding.")
            img_paths_list = [None] * len(file_names_list)
        elif not file_names_list:
            raise ValueError("No file_names specified for the provided image paths.")

        if len(img_paths_list) != len(file_names_list):
            raise ValueError(f"Count mismatch: Got {len(img_paths_list)} image paths and {len(file_names_list)} file names.")

        # 2. Pre-Execution Path Validation
        for path in img_paths_list:
            if path is not None:
                normalized_path = path.strip().replace("\\", "/")
                normalized_path = os.path.normpath(normalized_path)
                if not os.path.isabs(normalized_path):
                    normalized_path = os.path.abspath(normalized_path)
                if not os.path.isfile(normalized_path):
                    raise FileNotFoundError(f"Validation aborted: Image file does not exist: '{path}' (resolved to: '{normalized_path}'). No processing has started, ensuring safe memory state.")

        # 3. Call clip.load_model() once to register the model as active for comfy-aimdo
        clip.load_model()
        cond_stage = clip.cond_stage_model
        clip_model = None

        if hasattr(cond_stage, "clip") and isinstance(cond_stage.clip, str) and hasattr(cond_stage, cond_stage.clip):
            clip_model = getattr(cond_stage, cond_stage.clip)
        elif hasattr(cond_stage, "clip_model"):
            clip_model = cond_stage.clip_model
        elif hasattr(cond_stage, "clip_d"):
            clip_model = cond_stage.clip_d
        else:
            clip_model = cond_stage

        if clip_model is None or not hasattr(clip_model, "process_tokens"):
            raise AttributeError("Could not locate underlying model wrapper with 'process_tokens' method in cond_stage_model.")

        # Locate ComfyUI embeddings directory
        try:
            embed_paths = folder_paths.get_folder_paths("embeddings")
            if embed_paths:
                embeddings_dir = embed_paths[0]
            else:
                embeddings_dir = os.path.join(folder_paths.models_dir, "embeddings")
        except Exception as exc:
            embeddings_dir = os.path.join(folder_paths.models_dir, "embeddings")
            logging.warning("[UtilsCollection] Failed to resolve embeddings folder via folder_paths (%s); falling back to '%s'.", exc, embeddings_dir)

        os.makedirs(embeddings_dir, exist_ok=True)

        last_state_dict = None
        last_tensor_2d = None

        # 4. Process loop under inference_mode
        for img_path, f_name in zip(img_paths_list, file_names_list):
            # Load and preprocess image if present
            images_vl = []
            if img_path is not None:
                image_tensor = load_vlm_image_tensor(img_path)
                processed_img = prepare_vlm_image(image_tensor, vlm_resolution)
                images_vl.append(processed_img)

            # Tokenize prompt using skip_template=True so no template wrapping is saved
            modified_prompt = prompt
            if img_path is not None and not is_klein_vl_text_encoder(clip):
                if not any(tag in prompt for tag in ["<|image_pad|>", "<|image|>", "<|vision_start|>"]):
                    modified_prompt = "<|vision_start|><|image_pad|><|vision_end|>" + modified_prompt

            # Prepend <|im_start|> to trigger skip_template internally
            modified_prompt = "<|im_start|>" + modified_prompt
            tokens = clip.tokenize(modified_prompt, images=images_vl, skip_template=True)

            # Retrieve the key name dynamically (typically "qwen3vl_4b" or "qwen3vl_8b")
            key_name = "qwen3vl_8b"
            if tokens:
                key_name = next(iter(tokens.keys()))
            token_list = tokens.get(key_name, [])
            # Slice off the first token (the <|im_start|> trigger token) to match skip_template behavior
            for i in range(len(token_list)):
                token_list[i] = token_list[i][1:]
                if is_flux3_text_encoder(clip):
                    while token_list[i] and isinstance(token_list[i][-1][0], int) and token_list[i][-1][0] == 151643:
                        token_list[i].pop()
            tokens_only = [[t[0] for t in b] for b in token_list]
            device = comfy.model_management.get_torch_device()

            with torch.inference_mode():
                embeds, _, _, embeds_info = clip_model.process_tokens(tokens_only, device)

                if slice_visual_tokens:
                    image_spans = [(int(entry["index"]), int(entry["index"]) + int(entry["size"])) for entry in (embeds_info or ()) if isinstance(entry, dict) and entry.get("type") == "image" and int(entry.get("size", 0)) > 0]
                    if image_spans:
                        embeds_sliced = torch.cat([embeds[:, s:e, :] for s, e in image_spans], dim=1)
                    else:
                        vis_start, vis_end = find_visual_token_range(tokens, embeds)
                        if vis_start < vis_end:
                            embeds_sliced = embeds[:, vis_start:vis_end, :]
                        else:
                            embeds_sliced = embeds
                else:
                    embeds_sliced = embeds

                tensor_2d = embeds_sliced.squeeze(0).clone().cpu()

            state_dict = {key_name: tensor_2d}

            # Save the safetensors file (ensure nested directories exist)
            target_path = resolve_embedding_output_path(embeddings_dir, f"{f_name}.safetensors")
            save_uel_embedding_safetensors(target_path, state_dict)

            last_state_dict = state_dict
            last_tensor_2d = tensor_2d

            # Clean VRAM loop references
            del embeds, embeds_sliced, tokens, tokens_only
            if img_path is not None:
                del image_tensor, processed_img

        return io.NodeOutput(state_dict, tensor_2d)


_QWEN_IM_START, _QWEN_USER, _QWEN_NL, _QWEN_IM_END = 151644, 872, 198, 151645


class Krea2WeightPatch:

    def __get__(self, obj, objtype=None):
        return types.MethodType(krea2_attn_forward_weight, obj)


class UC_Krea2TokenAttentionWeight(io.ComfyNode):
    DEFAULT_FUSION_METHOD = "conds_fusion"

    @classmethod
    def define_schema(cls):
        autogrow_template = io.Autogrow.TemplatePrefix(io.Image.Input("image", optional=True), prefix="image", min=1, max=16)
        return io.Schema(
            node_id="UC_Krea2TokenAttentionWeight",
            display_name="Krea2 Token Attention Weight",
            category="advanced/conditioning",
            inputs=[
                # --- Primary Inputs ---
                io.Model.Input("model", tooltip="Generation model to adjust word-focus strength on."),
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt and images."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main prompt. When fusion is on, use image_input_fusion or image_input_1 for the blended image. Numbered inline image tags are not supported here."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction placed before your main prompt."),
                io.String.Input("attention_weights", multiline=False, default="", tooltip="Words to boost or weaken, separated by spaces. Example: (arms:1.5) (painting:0) (photo:2)."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for the vision model to read images. Larger keeps more detail but uses more memory. Values outside 256-4096 keep the original size."),
                io.Float.Input("strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="Overall strength of the word-focus adjustment. Higher values push harder across every model layer."),
                # --- Modular Configurations ---
                VisualFusionConfig.Input("visual_fusion_config", display_name="fusion_config", optional=True, tooltip="Optional image-blending settings from Visual Component Fusion Configurator. Combines image pieces cleanly without smearing details."),
                # --- Fallback Controls ---
                io.String.Input("formula", default="", multiline=False, tooltip="Optional blend rule used only when visual fusion is off. Leave empty to use the first image."),
                io.Combo.Input("padding_method", options=["zero-pad", "interpolate"], default="zero-pad", tooltip="How images of different shapes are matched in size. Used only when fusion_config is off or disconnected."),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. 'single'/'multi' add them directly; 'parallel-*' keep them in a separate lane so they do not overpower the text prompt."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Float.Input("multiplier", default=1.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Overall strength of the encoded prompt (1.0 is normal; higher is stronger)."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
                io.Autogrow.Input("image_inputs", template=autogrow_template, tooltip="Reference images connected in order, named a, b, c, ... for use in formulas."),
                io.Combo.Input("fusion_method", options=["conds_fusion", "token_fusion", "disabled", "off"], default=cls.DEFAULT_FUSION_METHOD, optional=True, tooltip="Choose whether to blend images before or after reading them (conds_fusion or token_fusion)."),
            ],
            outputs=[io.Model.Output(tooltip="Model with word-focus weighting applied."), io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
            is_experimental=True,
        )

    @classmethod
    def execute(
        cls,
        model,
        clip,
        prompt,
        system_prompt,
        attention_weights,
        image_inputs: io.Autogrow.Type,
        vlm_resolution: int,
        visual_fusion_config: dict = None,
        formula: str = "",
        padding_method: str = "zero-pad",
        vae_resolution=1024,
        ref_latent_mode="off",
        vae=None,
        multiplier: float = 1.0,
        strength: float = 1.0,
        vae_dimension_multiple=8,
        fusion_method=None,
    ) -> io.NodeOutput:
        method = normalize_visual_fusion_method(fusion_method, default=cls.DEFAULT_FUSION_METHOD)
        execute = cls._execute_token_fusion if method == "token_fusion" else cls._execute_conds_fusion
        return execute(
            model=model,
            clip=clip,
            prompt=prompt,
            system_prompt=system_prompt,
            attention_weights=attention_weights,
            image_inputs=image_inputs,
            vlm_resolution=vlm_resolution,
            visual_fusion_config=visual_fusion_config,
            formula=formula,
            padding_method=padding_method,
            vae_resolution=vae_resolution,
            ref_latent_mode=ref_latent_mode,
            vae=vae,
            multiplier=multiplier,
            strength=strength,
            vae_dimension_multiple=vae_dimension_multiple,
        )

    @classmethod
    def _execute_conds_fusion(
        cls,
        model,
        clip,
        prompt,
        system_prompt,
        attention_weights,
        image_inputs: io.Autogrow.Type,
        vlm_resolution: int,
        visual_fusion_config: dict = None,
        formula: str = "",
        padding_method: str = "zero-pad",
        vae_resolution=1024,
        ref_latent_mode="off",
        vae=None,
        multiplier: float = 1.0,
        strength: float = 1.0,
        vae_dimension_multiple=8,
    ) -> io.NodeOutput:
        # Collect, extract, and parse all active (non-null) connected images sequentially (including batched images)
        _, active_images, _ = extract_and_flatten_images(image_inputs)

        # 1. Parse weights from the attention_weights widget using regex
        pattern = re.compile(r"\(([^():]+):(-?\d*\.?\d+)\)")
        terms = [(m.group(1).strip(), float(m.group(2))) for m in pattern.finditer(attention_weights)]
        if any(not math.isfinite(weight) or weight < 0 for _, weight in terms):
            raise ValueError("Krea2 attention weights must be finite and non-negative.")

        weighted_prompt = prompt
        weighted_system_prompt = system_prompt

        def format_krea_prompt(user_text, system_text):
            if system_text:
                return f"<|im_start|>user\n<|im_end|>\n<|im_start|>system\n{system_text}<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
            return f"<|im_start|>user\n<|im_end|>\n<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"

        def add_image_marker(user_text):
            if any(tag in user_text for tag in ["<|image_pad|>", "<|image|>", "<|vision_start|>", "image_input_"]):
                return user_text
            return "<|vision_start|><|image_pad|><|vision_end|>" + user_text

        if visual_fusion_config is None:
            visual_fusion_config = {"visual_fusion_method": "off"}
        visual_method = visual_fusion_config.get("visual_fusion_method", "off")
        visual_encoder_path = visual_fusion_config.get("visual_encoder_path", "grid-deepstack")

        if active_images and visual_method != "off":
            weighted_prompt, _ = prepare_image_placeholder_prompt(weighted_prompt, image_count=len(active_images), fusion_active=True, context="Krea2TokenAttentionWeight")
        elif re.search(r"\bimage_input_(?:fusion|\d+)\b", weighted_prompt, re.IGNORECASE):
            logging.warning("Krea2TokenAttentionWeight: numbered inline images are not supported because attention positions cannot be mapped safely across multiple visual spans; using the existing per-image path.")
            weighted_prompt, _ = prepare_image_placeholder_prompt(weighted_prompt, image_count=0, fusion_active=False, context="Krea2TokenAttentionWeight")

        clean_prompt = strip_contextual_weight_syntax(weighted_prompt)
        clean_system_prompt = strip_contextual_weight_syntax(weighted_system_prompt)

        # 2. Get tokens mapping on clean prompt with representative (first) image or fallback
        if active_images:
            first_img = active_images[0]
            processed_first_img = prepare_vlm_image(first_img, vlm_resolution)

            modified_clean_prompt = add_image_marker(clean_prompt)
            modified_weighted_prompt = add_image_marker(weighted_prompt)
            clean_full_prompt = format_krea_prompt(modified_clean_prompt, clean_system_prompt)
            weighted_full_prompt = format_krea_prompt(modified_weighted_prompt, weighted_system_prompt)
            tok = clip.tokenize(clean_full_prompt, images=[processed_first_img], skip_template=True)
        else:
            clean_full_prompt = format_krea_prompt(clean_prompt, clean_system_prompt)
            weighted_full_prompt = format_krea_prompt(weighted_prompt, weighted_system_prompt)
            tok = clip.tokenize(clean_full_prompt, skip_template=True)

        key = next(iter(tok))
        token_list = tok[key][0]
        ids = []
        for t in token_list:
            if isinstance(t, tuple) and len(t) > 0:
                ids.append(t[0])
            elif isinstance(t, dict):
                ids.append(-1)
            else:
                ids.append(t)

        cond = clip.encode_from_tokens_scheduled(tok)
        cond_len = cond[0][0].shape[1]

        mapping = build_token_to_conditioning_map(token_list, cond[0][0])

        weight_pairs = []
        for phrase, w in terms:
            k_bias = math.log(max(w, 1e-6)) * strength
            positions = []
            for variant in (" " + phrase, phrase):
                sub = krea2_token_ids(clip, variant)
                ps, pe = krea2_user_content_span(sub)
                if ps is not None:
                    sub = sub[ps:pe]
                matches = find_subsequence(ids, sub, 0, len(ids))
                if matches:
                    for mi in matches:
                        for off in range(len(sub)):
                            t_idx = mi + off
                            if t_idx < len(mapping):
                                positions.append(mapping[t_idx][0])
                    break
            if not positions:
                logging.warning(f"Krea2PromptWeight: phrase '{phrase}' not found in prompt or system prompt; skipped.")
                continue
            for cp in positions:
                if 0 <= cp < cond_len:
                    weight_pairs.append((cp, k_bias))

        # 3. Patch model
        model_clone = model.clone()
        if weight_pairs:
            logging.info(f"Krea2PromptWeight (Attn): weighting {weight_pairs}")
            diffusion_model = model_clone.get_model_object("diffusion_model")
            transformer_options = model_clone.model_options.get("transformer_options", {}).copy()
            transformer_options["krea2_token_weights"] = weight_pairs
            model_clone.model_options["transformer_options"] = transformer_options

            for idx, block in enumerate(diffusion_model.blocks):
                if hasattr(block, "attn"):
                    patched_attn = Krea2WeightPatch().__get__(block.attn, block.attn.__class__)
                    model_clone.add_object_patch(f"diffusion_model.blocks.{idx}.attn.forward", patched_attn)

        # 4. Multipass encoding and blending
        if active_images:
            sequence_tensors = {}
            pooled_tensors = {}
            visual_ranges = {}
            visual_grids = {}
            tokens_dict = {}
            reference_cond_dict = None
            for idx, img in enumerate(active_images):
                letter = chr(97 + idx)

                clean_pass_prompt = format_krea_prompt(add_image_marker(clean_prompt), clean_system_prompt)
                weighted_pass_prompt = format_krea_prompt(add_image_marker(weighted_prompt), weighted_system_prompt)

                processed_img = prepare_vlm_image(img, vlm_resolution)
                cond_X = encode_embedding_classical_scaled_bias(clip, weighted_pass_prompt, images=[processed_img], skip_template=True, visual_encoder_path=visual_encoder_path)
                if len(cond_X) != 1:
                    raise ValueError("Krea2 attention visual fusion requires a single conditioning schedule entry.")
                C_X = cond_X[0][0]
                P_X = cond_X[0][1].get("pooled_output")
                cond_metadata = cond_X[0][1]

                if visual_method != "off":
                    try:
                        tokens = clip.tokenize(clean_pass_prompt, images=[processed_img], skip_template=True)
                        tokens_dict[letter] = tokens
                        visual_ranges[letter] = find_visual_token_range(tokens, C_X, legacy_krea_spatial=visual_encoder_path == "legacy-flat")
                        visual_grids[letter] = visual_fusion_grid(processed_img, visual_ranges[letter][1] - visual_ranges[letter][0], visual_encoder_path == "legacy-flat")
                    except Exception as exc:
                        raise ValueError(f"Could not locate the visual token range for image {idx + 1}: {exc}") from exc

                sequence_tensors[letter] = C_X
                if P_X is not None:
                    pooled_tensors[letter] = P_X

                if reference_cond_dict is None:
                    reference_cond_dict = cond_metadata

            fusion_mask_cache = {}
            if visual_method != "off":
                device = comfy.model_management.get_torch_device()

                key_name = "qwen3vl_8b"
                if "tokens" in locals() and tokens:
                    key_name = next(iter(tokens.keys()))

                C_blended, P_blended = evaluate_conditioning_consensus_blend(sequence_tensors, pooled_tensors, visual_fusion_config=visual_fusion_config, device=device, visual_ranges=visual_ranges, embedding_key=key_name, clip=clip, tokens_dict=tokens_dict, mask_cache=fusion_mask_cache, visual_grids=visual_grids)
            else:
                C_blended, P_blended = evaluate_conditioning_formula(formula.strip() or "a", sequence_tensors, pooled_tensors, padding_method=padding_method)

            # Build final conditioning dictionary
            final_cond_dict = reference_cond_dict.copy()
            attention_mask = final_cond_dict.get("attention_mask")
            if torch.is_tensor(attention_mask) and attention_mask.shape[-1] != C_blended.shape[1]:
                final_cond_dict.pop("attention_mask", None)
                final_cond_dict.pop("attention_mask_img_shape", None)
            if P_blended is not None:
                final_cond_dict["pooled_output"] = P_blended

            if multiplier != 1.0:
                C_blended *= multiplier
                if "pooled_output" in final_cond_dict and final_cond_dict["pooled_output"] is not None:
                    final_cond_dict["pooled_output"] *= multiplier

            conditioning = [[C_blended, final_cond_dict]]
        else:
            conditioning = encode_embedding_classical_scaled_bias(clip, weighted_full_prompt, skip_template=True)
            if multiplier != 1.0:
                for i in range(len(conditioning)):
                    conditioning[i][0] *= multiplier
                    if "pooled_output" in conditioning[i][1] and conditioning[i][1]["pooled_output"] is not None:
                        conditioning[i][1]["pooled_output"] *= multiplier

        ref_latents = []
        if vae is not None and ref_latent_mode != "off":
            target_size = None if int(vae_resolution) <= 0 else int(vae_resolution)
            # Process sequentially from active_images
            for i, image in enumerate(active_images):
                if "single" in ref_latent_mode and len(ref_latents) > 0:
                    break
                if image is not None:
                    samples = image.movedim(-1, 1)
                    s_vae = prepare_vae_reference_image(samples, target_size, vae_dimension_multiple)
                    ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))

        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)

        return io.NodeOutput(model_clone, conditioning)

    @classmethod
    def _execute_token_fusion(cls, model, clip, prompt, system_prompt, attention_weights, image_inputs, vlm_resolution, visual_fusion_config=None, formula="", padding_method="zero-pad", vae_resolution=1024, ref_latent_mode="off", vae=None, multiplier=1.0, strength=1.0, vae_dimension_multiple=8):
        config = visual_fusion_config or {"visual_fusion_method": "off"}
        if config.get("visual_fusion_method", "off") == "off":
            return cls._execute_conds_fusion(model, clip, prompt, system_prompt, attention_weights, image_inputs, vlm_resolution, visual_fusion_config, formula, padding_method, vae_resolution, ref_latent_mode, vae, multiplier, strength, vae_dimension_multiple)
        _, active_images, _ = extract_and_flatten_images(image_inputs)
        if not active_images:
            return cls._execute_conds_fusion(model, clip, prompt, system_prompt, attention_weights, image_inputs, vlm_resolution, visual_fusion_config, formula, padding_method, vae_resolution, ref_latent_mode, vae, multiplier, strength, vae_dimension_multiple)
        terms = [(match.group(1).strip(), float(match.group(2))) for match in re.finditer(r"\(([^():]+):(-?\d*\.?\d+)\)", attention_weights)]
        if any(not math.isfinite(weight) or weight < 0 for _, weight in terms):
            raise ValueError("Krea2 attention weights must be finite and non-negative.")
        conditioning, token_sources = execute_token_fusion_visual_conditioning(clip, prompt, active_images, config, vlm_resolution, system_prompt, multiplier, True)
        token_list = token_sources[0][next(iter(token_sources[0]))][0]
        ids = [-1 if isinstance(token, dict) else int(token[0] if isinstance(token, tuple) else token) for token in token_list]
        mapping = build_token_to_conditioning_map(token_list, conditioning[0][0])
        weight_pairs = []
        for phrase, weight in terms:
            bias = math.log(max(weight, 1e-6)) * strength
            for variant in (" " + phrase, phrase):
                sub = krea2_token_ids(clip, variant)
                start, end = krea2_user_content_span(sub)
                if start is not None:
                    sub = sub[start:end]
                matches = find_subsequence(ids, sub, 0, len(ids))
                if matches:
                    for match in matches:
                        for offset in range(len(sub)):
                            index = match + offset
                            if index < len(mapping) and mapping[index][0] >= 0:
                                weight_pairs.append((mapping[index][0], bias))
                    break
        model_clone = model.clone()
        if weight_pairs:
            diffusion_model = model_clone.get_model_object("diffusion_model")
            transformer_options = model_clone.model_options.get("transformer_options", {}).copy()
            transformer_options["krea2_token_weights"] = weight_pairs
            model_clone.model_options["transformer_options"] = transformer_options
            for index, block in enumerate(diffusion_model.blocks):
                if hasattr(block, "attn"):
                    patched = Krea2WeightPatch().__get__(block.attn, block.attn.__class__)
                    model_clone.add_object_patch(f"diffusion_model.blocks.{index}.attn.forward", patched)
        ref_latents = []
        if vae is not None and ref_latent_mode != "off":
            target = None if int(vae_resolution) <= 0 else int(vae_resolution)
            for image in active_images:
                if "single" in ref_latent_mode and ref_latents:
                    break
                samples = image.movedim(-1, 1)
                prepared = prepare_vae_reference_image(samples, target, vae_dimension_multiple)
                ref_latents.append(vae.encode(prepared.movedim(1, -1)[:, :, :, :3]))
        conditioning = apply_parallel_ref_latents(clip, conditioning, ref_latents, ref_latent_mode)
        return io.NodeOutput(model_clone, conditioning)


# Canonical 0.10 node IDs. Compatibility classes below remain registered for
# one release and delegate to the same execution implementations.
class UC_TextEncodeSystemEditAdvanced(TextEncodeSystemEditPlusAdvanced):

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_TextEncodeSystemEditAdvanced"
        schema.display_name = "System Edit Text Encode (Advanced)"
        schema.is_deprecated = False
        return schema


class UC_TextEncodeGemmaSystemEditAdvanced(TextEncodeGemmaSystemEditPlusAdvanced):

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_TextEncodeGemmaSystemEditAdvanced"
        schema.display_name = "Gemma System Edit Text Encode (Advanced)"
        schema.is_deprecated = False
        return schema


class TextEncodeKrea2SystemEditScaledAdv(UC_AdvancedVisualConditioningEncode):

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "TextEncodeKrea2SystemEditScaledAdv"
        schema.display_name = "Krea2 System Prompt Scaled Encoder (Advanced)"
        schema.is_deprecated = True
        return schema


class UC_MiniMaxH3MediaConfig(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3MediaConfig",
            display_name="H3 Video Configurator",
            category="advanced/conditioning",
            is_input_list=True,
            description="Controls how MiniMax H3 reads reference videos, saves GPU memory on motion guidance, skips still areas, and blends nearby frames.",
            inputs=[
                io.Int.Input(
                    "video_reference_resolution",
                    display_name="video_reference_resolution",
                    default=512,
                    min=32,
                    step=32,
                    optional=True,
                    tooltip="Target pixel size for reference videos in pooled/refined modes (default 256). Higher keeps more detail; lower saves GPU memory.",
                ),
                io.Float.Input("video_latent_fps", display_name="video_reference_fps", default=24.0, min=0.1, max=24.0, step=0.1, optional=True, tooltip="Frames per second kept from the reference video in pooled mode (for example 1, 2, or 4). Lower values save a lot of GPU memory."),
                io.Int.Input("video_fps", default=2, min=1, max=24, step=1, tooltip="Frames per second shown to the vision model when reading your reference video. Does not change the motion-guidance video frames."),
                io.Combo.Input(
                    "video_latent_mode",
                    options=["full video", "pooled", "refined", "off"],
                    default="full video",
                    tooltip="Controls how much memory reference-video motion uses. full_video keeps full quality; pooled shrinks video in size and time to save GPU memory; refined sharpens the shrunk version; off sends the video only to the text/vision encoder.",
                ),
                io.Int.Input("refine_steps", default=200, min=1, max=1000, step=1, optional=True, tooltip="Number of polish steps used by 'refined' mode to keep sharper detail from the original video. More steps take longer."),
                io.Int.Input("temporal_density", default=1, min=1, max=24, step=1, tooltip="How many slightly shifted video frames to blend together when temporal fusion is on (1 to 24). 1 is normal speed; higher values smooth motion across nearby frames."),
                io.Combo.Input("temporal_fusion_method", options=["consensus", "spatial"], default="consensus", tooltip="How shifted video frames are mixed when temporal_density is above 1. consensus (default) blends what agrees across frames; spatial mixes frame pieces in a grid using fusion_config."),
                io.Combo.Input(
                    "ref_video_size",
                    options=["core", "match"],
                    default="core",
                    optional=True,
                    tooltip="Sets the pixel size of a reference video before encoding. core (default): uses the standard 768p reference size (up to 768x1344). match: scales down to match your output width and height to save GPU memory at smaller sizes.",
                ),
                io.Combo.Input(
                    "ref_token_pruning",
                    options=["off", "adaptive", "fixed_rate", "threshold"],
                    default="off",
                    optional=True,
                    tooltip="Skips still or plain parts of a reference video to save GPU memory and run faster while keeping moving subjects and details. Pair with MiniMax H3 Reference Token Pruner on the model. off: keep all; adaptive: skip at least drop_rate% (more on still clips); fixed_rate: skip exactly drop_rate%; threshold: skip still areas automatically.",
                ),
                io.Int.Input(
                    "prune_drop_rate",
                    default=70,
                    min=5,
                    max=95,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="Percent of the reference video to skip in adaptive and fixed_rate modes. Default 70 gives faster generation and lower memory use with small quality change. Higher = faster and less memory, less detail. Lower = keeps more detail, slower and more memory.",
                ),
                io.Float.Input(
                    "prune_motion_threshold",
                    default=5.0,
                    min=0.0,
                    max=64.0,
                    step=0.5,
                    optional=True,
                    advanced=True,
                    tooltip="Motion cutoff used by threshold and adaptive modes. Areas moving less than this can be skipped if their detail also stays flat. Default 5.0. Higher = skips more slow motion. Lower = keeps more subtle motion.",
                ),
                io.Float.Input(
                    "prune_detail_threshold",
                    default=1.0,
                    min=0.0,
                    max=32.0,
                    step=0.1,
                    optional=True,
                    advanced=True,
                    tooltip="Detail-change cutoff used by threshold and adaptive modes. Flat or unchanged areas below this value can be skipped. Default 1.0. Higher = skips more soft or plain areas. Lower = keeps more fine texture.",
                ),
                io.Boolean.Input(
                    "prune_vlm_tokens",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Also skips the same still video parts inside the text encoder to encode faster, across full video, pooled, refined, and off video latent modes. On (default): faster encoding and matches pruning LoRAs. Off: text encoder reads the full reference video.",
                ),
                io.Combo.Input(
                    "temporal_fusion_mode",
                    options=["off", "conds_fusion", "token_fusion"],
                    default="off",
                    optional=True,
                    tooltip="Blends shifted video frames together when temporal_density is above 1. off: normal single pass; conds_fusion: blends after reading each pass (stronger, slower); token_fusion: blends before one shared pass (much faster).",
                ),
                TextBlendConfig.Input(
                    "text_blend_config",
                    optional=True,
                    tooltip="Optional blending settings from Text Consensus Blend Configurator when temporal_fusion_method is consensus. Leave unconnected for balanced defaults.",
                ),
                VisualFusionConfig.Input(
                    "visual_fusion_config",
                    optional=True,
                    tooltip="Optional image-blending settings from Visual Component Fusion Configurator when temporal_fusion_method is spatial.",
                ),
            ],
            outputs=[MiniMaxH3MediaConfig.Output(display_name="media_config", tooltip="Video settings ready to connect to the media_config input of Advanced MiniMax H3 encoder nodes.")],
        )

    @classmethod
    def execute(
        cls,
        timestamps=None,
        timestamp_format="0.0s",
        structure=MINIMAX_H3_MEDIA_STRUCTURE,
        video_fps=2,
        video_latent_mode="full video",
        temporal_density=1,
        temporal_fusion_method="consensus",
        video_reference_resolution=512,
        video_latent_fps=24.0,
        refine_steps=200,
        ref_video_size="core",
        ref_token_pruning="off",
        prune_drop_rate=70,
        prune_motion_threshold=5.0,
        prune_detail_threshold=1.0,
        prune_vlm_tokens=True,
        temporal_fusion_mode="off",
        text_blend_config=None,
        visual_fusion_config=None,
        **kwargs,
    ):
        return io.NodeOutput(build_minimax_h3_media_config(
            timestamps,
            timestamp_format,
            structure,
            video_fps,
            video_latent_mode,
            temporal_density=temporal_density,
            temporal_fusion_method=temporal_fusion_method,
            video_reference_resolution=video_reference_resolution,
            video_latent_fps=video_latent_fps,
            refine_steps=refine_steps,
            ref_video_size=ref_video_size,
            ref_token_pruning=ref_token_pruning,
            prune_drop_rate=prune_drop_rate,
            prune_motion_threshold=prune_motion_threshold,
            prune_detail_threshold=prune_detail_threshold,
            prune_vlm_tokens=prune_vlm_tokens,
            temporal_fusion_mode=temporal_fusion_mode,
            text_blend_config=text_blend_config,
            visual_fusion_config=visual_fusion_config,
        ))


class UC_MiniMaxH3VLMGuide(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3VLMGuide",
            display_name="MiniMax H3 VLM Guide",
            category="advanced/conditioning",
            is_experimental=True,
            inputs=[
                io.Conditioning.Input("conditioning", tooltip="MiniMax H3 conditioning to add the guide image into."),
                io.Clip.Input("clip", tooltip="MiniMax H3 text/vision encoder."),
                io.Image.Input("image", tooltip="Guide image to insert before the prompt."),
                io.Float.Input("timestamp", default=0.0, min=0.0, step=0.1, tooltip="Guide time in seconds."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for reading the guide image; values outside keep original size."),
                io.Combo.Input("enable_caching", options=list(H3_CACHE_MODES), default="all", tooltip="Saves the encoded guide image on disk to reuse on later runs. 'images only' and 'all' save it; 'video only' skips saving."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Updated conditioning with the guide image added.")],
        )

    @classmethod
    def execute(cls, conditioning, clip, image, timestamp, vlm_resolution=384, enable_caching="all"):
        return io.NodeOutput(execute_minimax_h3_vlm_guide(conditioning, clip, image, timestamp, vlm_resolution, enable_caching=enable_caching))


class UC_MiniMaxH3VLMFrameGuide(UC_MiniMaxH3VLMGuide):

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_MiniMaxH3VLMFrameGuide"
        schema.display_name = "MiniMax H3 VLM Frame Guide"
        schema.description = "Experimental: adds a timed guide image before a MiniMax H3 prompt at a specific frame number."
        new_inputs = []
        for inp in schema.inputs:
            if inp.id == "timestamp":
                new_inputs.append(io.Int.Input("frame_index", default=0, min=-9999, max=9999, step=1, tooltip="Guide target frame index (0 is first frame, 1 is second frame, -1 is last frame). Negative values count backward from the end."))
                new_inputs.append(io.Latent.Input("latent", optional=True, tooltip="Optional empty video latent so negative frame numbers (like -1 for the last frame) know the total video length."))
            else:
                new_inputs.append(inp)
        schema.inputs = new_inputs
        for inp in schema.inputs:
            if inp.id == "conditioning":
                inp.tooltip = "MiniMax H3 conditioning to insert the guide into."
            elif inp.id == "clip":
                inp.tooltip = "MiniMax H3 Qwen3-VL 32B text encoder."
            elif inp.id == "image":
                inp.tooltip = "Guide image to encode and insert before the prompt."
            elif inp.id == "vlm_resolution":
                inp.tooltip = "Target size (256 to 4096) for reading the guide image; values outside keep original size."
            elif inp.id == "enable_caching":
                inp.tooltip = "Saves the encoded guide image on disk to reuse on later runs. 'images only' and 'all' save it; 'video only' skips saving."
        for out in schema.outputs:
            out.tooltip = "Conditioning with the VLM frame guide inserted before the prompt."
        return schema

    @classmethod
    def execute(cls, conditioning, clip, image, frame_index, latent=None, vlm_resolution=384, enable_caching="all"):
        return io.NodeOutput(execute_minimax_h3_vlm_frame_guide(conditioning, clip, image, frame_index, latent=latent, vlm_resolution=vlm_resolution, enable_caching=enable_caching))


class UC_AdvancedMiniMaxH3ImageToVideo(io.ComfyNode):
    DEFAULT_FUSION_METHOD = "conds_fusion"

    @classmethod
    def define_schema(cls):
        reference_template = io.Autogrow.TemplateNames(io.Image.Input("reference_image", tooltip="Reference image passed to both MiniMax H3 and its vision encoder in order."), names=[f"reference_image_{index}" for index in range(1, 33)], min=0)
        return io.Schema(
            node_id="UC_AdvancedMiniMaxH3ImageToVideo",
            display_name="Advanced MiniMax H3 Image to Video",
            category="advanced/conditioning",
            is_input_list=True,
            description=("Builds MiniMax H3 prompt, image, video, and audio guidance plus a matching blank video/audio canvas from your inputs and optional H3 Video Configurator."),
            inputs=[
                io.Clip.Input("clip", tooltip="MiniMax H3 text and vision encoder (Qwen3-VL 32B)."),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE that encodes first/last frames, reference images, and video clips. Not needed if ref_image_size is 'none' and no video/frames are connected."),
                io.Image.Input("first_frame", optional=True, tooltip="Optional starting image (first frame) for the generated video."),
                io.Image.Input("last_frame", optional=True, tooltip="Optional ending image (last frame) for the generated video."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="MiniMax H3 prompt text. Picture numbers are added automatically based on which image inputs you connect."),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32, tooltip="Output video width in pixels (steps of 32)."),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32, tooltip="Output video height in pixels (steps of 32)."),
                io.Int.Input("length", default=124, min=0, max=3600, step=1, tooltip="Video length in frames at 24 fps (rounded up to the 17n+5 grid). Set to 0 to read the length from timestamps in your prompt (defaults to 124 if none found)."),
                VisualFusionConfig.Input(
                    "visual_fusion_config",
                    display_name="fusion_config",
                    optional=True,
                    tooltip="Optional image-blending settings from Visual Component Fusion Configurator. When off or disconnected, fusion images stay separate.",
                ),
                io.Float.Input("multiplier", default=1.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Overall strength of the encoded prompt guidance (1.0 is normal). Does not change first/last frame images or video size."),
                io.Combo.Input(
                    "ref_image_size",
                    options=["match", "max", "none"],
                    default="match",
                    tooltip="Controls reference image size while keeping aspect ratio (final rounding to 32 pixels may slightly enlarge an edge). match fits each image to the output video area; max keeps more detail up to a 2048-pixel short edge; none skips VAE encoding and sends images only to the text/vision encoder.",
                ),
                io.Combo.Input(
                    "ref_image_pruning",
                    options=list(H3_REF_IMAGE_PRUNE_MODES),
                    default="off",
                    optional=True,
                    advanced=True,
                    tooltip="Skips flat or plain background areas of reference images to save GPU memory and run faster (faces, subjects, and details are kept). off: keep all (default). prune_latent: skip plain areas in the model only (needs MiniMax H3 Reference Token Pruner on the model). prune_vlm: skip plain areas in the text encoder and saved visual embeddings only. prune_both: skip plain areas in the model, text encoder, and saved visual embeddings.",
                ),
                io.Float.Input(
                    "ref_image_prune_threshold",
                    default=1.5,
                    min=0.0,
                    max=32.0,
                    step=0.1,
                    optional=True,
                    advanced=True,
                    tooltip="Plain-area cutoff for reference image pruning. Flat background areas below this value are skipped while faces and fine details stay. Default 1.5. Higher = skips more background. Lower = keeps more soft shading.",
                ),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for reading images. Values outside keep original size."),
                io.Int.Input("vlm_video_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for reading video frames. Higher keeps more detail but uses more memory."),
                io.Combo.Input(
                    "enable_caching",
                    options=list(H3_CACHE_MODES),
                    default="all",
                    tooltip="Saves encoded prompt and media on disk so reruns skip re-encoding until you change the prompt or inputs. Pick images, video, or all (includes audio).",
                ),
                MiniMaxH3MediaConfig.Input("media_config", optional=True, tooltip="Optional settings from H3 Video Configurator to control reference video speed, memory use, skipping still areas, and frame blending."),
                MiniMaxH3ContextConfig.Input("context_config", optional=True, tooltip="Optional link from MiniMax H3 Context Patcher. For long videos, automatically splits a timed prompt to match each sliding window."),
                io.Image.Input("video", optional=True, tooltip="Reference video frames at 24 fps. Use H3 Video Configurator to adjust how many frames are read and how motion guidance works."),
                io.Audio.Input("audio", optional=True, tooltip="Optional H3 reference audio. Connect one clip for Audio 1, or a batched audio output from List to Audio Batch for multiple sequential Audio 1..N references."),
                io.Vae.Input("audio_vae", optional=True, lazy=True, tooltip="Audio VAE needed only when you connect an audio clip."),
                io.Combo.Input(
                    "fusion_method",
                    options=["conds_fusion", "token_fusion", "disabled", "off"],
                    default=cls.DEFAULT_FUSION_METHOD,
                    optional=True,
                    tooltip="conds_fusion blends images after reading them; token_fusion blends them before reading together (faster). Choose the blend style in fusion_config.",
                ),
                io.Autogrow.Input("reference_images", template=reference_template, optional=True, tooltip="Reference images in order. Do not connect together with first_frame or last_frame."),
                VisualFusionImages.Input(
                    "fusion_images",
                    display_name="fusion_images",
                    optional=True,
                    tooltip="Optional extra images from Visual Fusion Images used only by the text/vision encoder. When fusion is active: with first/last frames, socket N blends into Picture N (extras error); with one reference image, all combine into it; with multiple references, a single fusion_image_1 applies to all of them, otherwise they pair by order and extras are ignored; with no frames or references, all combine into Picture 1. When fusion is off, they stay separate (ignored in reference-image mode). Video clips are never blended.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive", is_output_list=True, tooltip="Encoded prompt, visual, and audio guidance ready to connect to your guider or continuation sampler."),
                io.Latent.Output(is_output_list=True, tooltip="Blank video and audio canvas sized to your selected width, height, and frame length."),
            ],
        )

    @classmethod
    def check_lazy_status(cls, audio=None, audio_vae=None, continuation_media=None, **kwargs):
        audio_list = audio if isinstance(audio, (list, tuple)) else [audio]
        cont_list = continuation_media if isinstance(continuation_media, (list, tuple)) else [continuation_media]
        vae_list = audio_vae if isinstance(audio_vae, (list, tuple)) else [audio_vae]

        has_audio = any(a is not None for a in audio_list)
        has_cont_audio = any(isinstance(c, dict) and c.get("audio") is not None and c.get("latent") is None for c in cont_list)
        has_vae = any(v is not None for v in vae_list)
        return ["audio_vae"] if (has_audio or has_cont_audio) and not has_vae else []

    @staticmethod
    def _normalize_fusion_args(method, default):
        raw = method
        while isinstance(raw, list) and len(raw) > 0:
            raw = raw[0]
        is_disabled = raw in ("off", "disabled", "none", "false", "False")
        norm_method = normalize_h3_fusion_method(raw, default=default)
        return norm_method, is_disabled

    @staticmethod
    def _merge_reference_images(reference_images, extra_kwargs):
        ref_extra = {k: v for k, v in extra_kwargs.items() if k.split(".")[-1].startswith("reference_image_")}
        remaining = {k: v for k, v in extra_kwargs.items() if k not in ref_extra}
        merged = UC_AdvancedMiniMaxH3RefMediaImageToVideo._collect_reference_images(reference_images, ref_extra)
        return merged, remaining

    @classmethod
    def execute(
        cls,
        clip,
        vae=None,
        prompt=None,
        width=None,
        height=None,
        length=None,
        first_frame=None,
        last_frame=None,
        reference_images: io.Autogrow.Type = None,
        fusion_images=None,
        visual_fusion_config=None,
        multiplier=1.0,
        ref_image_size="match",
        ref_image_pruning="off",
        ref_image_prune_threshold=1.5,
        vlm_resolution=384,
        vlm_video_resolution=384,
        media_config=None,
        context_config=None,
        video=None,
        audio=None,
        audio_vae=None,
        enable_caching="all",
        fusion_method=None,
        **kwargs,
    ) -> io.NodeOutput:
        raw_args = dict(locals())
        raw_args.pop("cls", None)
        raw_kwargs = raw_args.pop("kwargs", {})
        raw_args.update(raw_kwargs)
        is_list = is_list_batch_call(raw_args)

        if not is_list:
            norm_fusion_method, fusion_disabled = cls._normalize_fusion_args(fusion_method, cls.DEFAULT_FUSION_METHOD)
            call_ref_images, call_kwargs = cls._merge_reference_images(reference_images, kwargs)
            conditioning, latent = execute_advanced_minimax_h3_image_to_video(
                clip,
                vae,
                prompt,
                width,
                height,
                length,
                first_frame=first_frame,
                last_frame=last_frame,
                reference_images=call_ref_images,
                fusion_images=None if fusion_disabled else fusion_images,
                visual_fusion_config=visual_fusion_config,
                multiplier=multiplier,
                ref_image_size=ref_image_size,
                ref_image_pruning=ref_image_pruning,
                ref_image_prune_threshold=ref_image_prune_threshold,
                vlm_resolution=vlm_resolution,
                vlm_video_resolution=vlm_video_resolution,
                media_config=media_config,
                context_config=context_config,
                video=video,
                audio=audio,
                audio_vae=audio_vae,
                enable_caching=enable_caching,
                token_fusion=(not fusion_disabled) and (norm_fusion_method == "token_fusion"),
                **call_kwargs,
            )
            return io.NodeOutput(conditioning, latent)

        batch_size = get_list_batch_size(raw_args)
        items = []
        for entry_id in range(batch_size):
            item = slice_item_inputs(raw_args, entry_id)
            merged_refs, item = cls._merge_reference_images(item.get("reference_images"), item)
            item["reference_images"] = merged_refs
            norm_fusion_method, fusion_disabled = cls._normalize_fusion_args(item.get("fusion_method"), cls.DEFAULT_FUSION_METHOD)
            if fusion_disabled:
                item["fusion_images"] = None
            item["token_fusion"] = (not fusion_disabled) and (norm_fusion_method == "token_fusion")
            items.append(item)

        mod = sys.modules.get(cls.__module__)
        custom_exec = getattr(mod, "execute_advanced_minimax_h3_image_to_video", None) or globals().get("execute_advanced_minimax_h3_image_to_video")
        if custom_exec is not None and custom_exec is not execute_advanced_minimax_h3_image_to_video:
            outs = [custom_exec(**it) for it in items]
            all_conds = [o[0] if isinstance(o, (tuple, list)) else o.args[0] for o in outs]
            all_latents = [o[1] if isinstance(o, (tuple, list)) else o.args[1] for o in outs]
            return io.NodeOutput(all_conds, all_latents)

        all_conds, all_latents, _ = execute_batch_minimax_h3_image_to_video(items, enable_caching=items[0].get("enable_caching") or "all")
        return io.NodeOutput(all_conds, all_latents)


class UC_MiniMaxH3ClipContinuationEncoder(UC_AdvancedMiniMaxH3ImageToVideo):
    """Advanced H3 encoder with a saved target-frame continuation head."""

    _RETURN_TYPES = None
    _RETURN_NAMES = None
    _OUTPUT_IS_LIST = None
    _OUTPUT_TOOLTIPS = None
    _DESCRIPTION = None
    _DEPRECATED = None
    _EXPERIMENTAL = None

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_MiniMaxH3ClipContinuationEncoder"
        schema.display_name = "MiniMax H3 Clip Continuation Encoder"
        schema.description = "Prepares MiniMax H3 prompt and media while locking in the end of a previous clip so motion and sound continue smoothly."
        video_index = next(index for index, value in enumerate(schema.inputs) if value.id == "video")
        schema.inputs.insert(
            video_index + 1,
            MiniMaxH3ClipContinuationMedia.Input("continuation_media", optional=True, tooltip="Optional ending from a previous clip (from MiniMax H3 Clip Continuation Load) so the new clip picks up smoothly from where it stopped."),
        )
        schema.inputs.append(io.Combo.Input(
            "audio_merge_mode",
            options=["replace", "keep_reference"],
            default="replace",
            optional=True,
            advanced=True,
            tooltip="When continuing from a previous clip: 'replace' (default) trims the overlapping start of your connected soundtrack; 'keep_reference' keeps your connected audio clips full length as voice/sound references.",
        ))
        schema.outputs = [*schema.outputs, io.Int.Output("trim_frames", display_name="trim_frames", is_output_list=True, tooltip="Number of leading pinned frames to remove with MiniMax H3 Clip Continuation Trim after decoding (0 when no continuation is active).")]
        return schema

    @classmethod
    def execute(
        cls,
        clip,
        vae=None,
        prompt=None,
        width=None,
        height=None,
        length=None,
        first_frame=None,
        last_frame=None,
        reference_images: io.Autogrow.Type = None,
        fusion_images=None,
        visual_fusion_config=None,
        multiplier=1.0,
        ref_image_size="match",
        ref_image_pruning="off",
        ref_image_prune_threshold=1.5,
        vlm_resolution=384,
        vlm_video_resolution=384,
        media_config=None,
        context_config=None,
        video=None,
        continuation_media=None,
        audio=None,
        audio_vae=None,
        enable_caching="all",
        fusion_method=None,
        audio_merge_mode="replace",
        **kwargs,
    ) -> io.NodeOutput:
        raw_args = dict(locals())
        raw_args.pop("cls", None)
        raw_kwargs = raw_args.pop("kwargs", {})
        raw_args.update(raw_kwargs)
        is_list = is_list_batch_call(raw_args)

        if not is_list:
            norm_fusion_method, fusion_disabled = cls._normalize_fusion_args(fusion_method, cls.DEFAULT_FUSION_METHOD)
            call_ref_images, extra_kwargs = cls._merge_reference_images(reference_images, kwargs)
            if audio_merge_mode != "replace":
                extra_kwargs["audio_merge_mode"] = audio_merge_mode
            conditioning, latent = execute_advanced_minimax_h3_image_to_video(
                clip,
                vae,
                prompt,
                width,
                height,
                length,
                first_frame=first_frame,
                last_frame=last_frame,
                reference_images=call_ref_images,
                fusion_images=None if fusion_disabled else fusion_images,
                visual_fusion_config=visual_fusion_config,
                multiplier=multiplier,
                ref_image_size=ref_image_size,
                ref_image_pruning=ref_image_pruning,
                ref_image_prune_threshold=ref_image_prune_threshold,
                vlm_resolution=vlm_resolution,
                vlm_video_resolution=vlm_video_resolution,
                media_config=media_config,
                context_config=context_config,
                video=video,
                continuation_media=continuation_media,
                audio=audio,
                audio_vae=audio_vae,
                enable_caching=enable_caching,
                token_fusion=(not fusion_disabled) and (norm_fusion_method == "token_fusion"),
                **extra_kwargs,
            )
            cond_meta = conditioning[0][1] if conditioning and len(conditioning[0]) > 1 and isinstance(conditioning[0][1], dict) else {}
            trim_frames = int(cond_meta.get("minimax_trim_frames", cond_meta.get("uc_overlap_frames", latent.get("uc_overlap_frames", 0) if isinstance(latent, dict) else 0)))
            return io.NodeOutput(conditioning, latent, trim_frames)

        batch_size = get_list_batch_size(raw_args)
        items = []
        for entry_id in range(batch_size):
            item = slice_item_inputs(raw_args, entry_id)
            merged_refs, item = cls._merge_reference_images(item.get("reference_images"), item)
            item["reference_images"] = merged_refs
            norm_fusion_method, fusion_disabled = cls._normalize_fusion_args(item.get("fusion_method"), cls.DEFAULT_FUSION_METHOD)
            if fusion_disabled:
                item["fusion_images"] = None
            item["token_fusion"] = (not fusion_disabled) and (norm_fusion_method == "token_fusion")
            items.append(item)

        mod = sys.modules.get(cls.__module__)
        custom_exec = getattr(mod, "execute_advanced_minimax_h3_image_to_video", None) or globals().get("execute_advanced_minimax_h3_image_to_video")
        if custom_exec is not None and custom_exec is not execute_advanced_minimax_h3_image_to_video:
            all_conds, all_latents, all_trim_frames = [], [], []
            for it in items:
                mock_it = dict(it)
                if mock_it.get("audio_merge_mode") in (None, "replace"):
                    mock_it.pop("audio_merge_mode", None)
                out = custom_exec(**mock_it)
                c = out[0] if isinstance(out, (tuple, list)) else out.args[0]
                l = out[1] if isinstance(out, (tuple, list)) else out.args[1]
                t = 0
                if isinstance(out, (tuple, list)) and len(out) > 2:
                    t = out[2]
                elif hasattr(out, "args") and len(out.args) > 2:
                    t = out.args[2]
                elif isinstance(c, list) and c and len(c[0]) > 1 and isinstance(c[0][1], dict):
                    t = c[0][1].get("minimax_trim_frames", 0)
                all_conds.append(c)
                all_latents.append(l)
                all_trim_frames.append(t)
            return io.NodeOutput(all_conds, all_latents, all_trim_frames)

        all_conds, all_latents, all_trim_frames = execute_batch_minimax_h3_image_to_video(items, enable_caching=items[0].get("enable_caching") or "all")
        return io.NodeOutput(all_conds, all_latents, all_trim_frames)


class UC_AdvancedVisConEncoder(io.ComfyNode):
    NODE_ID = "UC_AdvancedVisConEncoder"
    DISPLAY_NAME = "Advanced Visual Consensus Encoder"
    DEFAULT_FUSION_METHOD = "conds_fusion"
    CONFIG_TOOLTIP = "Required joint configuration. The selected fusion_method completes spatial fusion independently at every resolution before complete-conditioning consensus."

    @classmethod
    def define_schema(cls):
        autogrow_template = io.Autogrow.TemplatePrefix(io.Image.Input("image", optional=True), prefix="image", min=1, max=16)
        return io.Schema(
            node_id=cls.NODE_ID,
            display_name=cls.DISPLAY_NAME,
            category="advanced/conditioning",
            inputs=[
                io.Clip.Input("clip", tooltip="Text encoder model used to read the prompt and images."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Main text prompt describing what to generate."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=True, default="", tooltip="Optional background instruction guiding how the text encoder reads the prompt."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for the vision model to read images. Larger keeps more detail but uses more memory. Values outside 256-4096 keep the original size."),
                VisualConsensusConfig.Input("visual_consensus_config", display_name="visual_consensus_configuration", tooltip=cls.CONFIG_TOOLTIP),
                io.Int.Input("vae_resolution", default=1024, min=0, max=16384, step=32, tooltip="Size used when encoding reference images with the VAE (0 keeps original size), rounded to the chosen pixel step."),
                io.Combo.Input("ref_latent_mode", options=["off", "single", "multi", "parallel-single", "parallel-multi"], default="off", tooltip="How reference images are attached. Leave on 'off' for MiniMax H3."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE used to encode reference images."),
                io.Float.Input("multiplier", default=1.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Overall strength of the encoded prompt (1.0 is normal)."),
                io.Float.Input("image_strength", default=1.0, min=0.0, max=100.0, step=0.05, advanced=True, tooltip="Scales attention allocated to visual tokens encoded for reference image(s) via context_attention_bias (e.g. MOSS-Image): 0 ignores them, 1 is unchanged, above 1 emphasizes them."),
                io.Int.Input("vae_dimension_multiple", default=8, min=4, max=256, step=4, advanced=True, tooltip="Rounds reference image width and height to multiples of this number before VAE encoding."),
                io.Boolean.Input("semantic_anchor", default=False, tooltip="When on, adds a numbered '<Picture N>:' label before each image so the model can tell them apart."),
                io.Combo.Input("fusion_method", options=["conds_fusion", "token_fusion", "disabled", "off"], default=cls.DEFAULT_FUSION_METHOD, optional=True, tooltip="Choose whether images blend before or after reading them at each size. Final multi-size blending works the same either way."),
                io.Autogrow.Input("image_inputs", template=autogrow_template, tooltip="Connect images to blend. One batch splits into separate images; multiple batches pair by position; a single image repeats across all pairs."),
            ],
            outputs=[io.Conditioning.Output(tooltip="Encoded prompt guidance ready for sampling.")],
        )

    @classmethod
    def execute(cls, clip, prompt, system_prompt, vlm_resolution, visual_consensus_config, image_inputs: io.Autogrow.Type, vae_resolution=1024, ref_latent_mode="off", vae=None, multiplier=1.0, image_strength=1.0, vae_dimension_multiple=8, semantic_anchor=False, fusion_method=None) -> io.NodeOutput:
        method = normalize_visual_fusion_method(fusion_method, default=cls.DEFAULT_FUSION_METHOD)
        conditioning = execute_advanced_visual_consensus(clip, prompt, system_prompt, vlm_resolution, image_inputs, visual_consensus_config, vae_resolution, ref_latent_mode, vae, multiplier, vae_dimension_multiple, apply_parallel_ref_latents, token_fusion=method == "token_fusion", semantic_anchor=semantic_anchor, image_strength=image_strength)
        return io.NodeOutput(conditioning)


class UC_AdvancedVisConEncoderTokenFusion(UC_AdvancedVisConEncoder):
    NODE_ID = "UC_AdvancedVisConEncoderTokenFusion"
    DISPLAY_NAME = "Advanced Visual Consensus Encoder (TokenFusion)"
    DEFAULT_FUSION_METHOD = "token_fusion"
    CONFIG_TOOLTIP = "Required joint configuration. At each resolution, TokenFusion fuses visual and DeepStack tokens before one conditioning encode; complete-conditioning consensus then combines the encoded resolution samples."

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.is_deprecated = True
        schema.description = "Older node kept for saved workflows. Use Advanced Visual Consensus Encoder with fusion_method set to token_fusion instead."
        return schema


class UC_VLMInputEmbeds(UC_Qwen3VLInputEmbeds):

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_VLMInputEmbeds"
        schema.display_name = "VLM Input Embedding Export"
        schema.is_deprecated = False
        return schema


class TextEncodeKrea2SysEditScaledAdvAttn(UC_Krea2TokenAttentionWeight):

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "TextEncodeKrea2SysEditScaledAdvAttn"
        schema.display_name = "Krea2 System Prompt Scaled Attention Encoder (Advanced)"
        schema.is_deprecated = True
        return schema


def _mark_deprecated_node(node_class):
    original = node_class.define_schema.__func__

    @classmethod
    def deprecated_schema(cls):
        schema = original(cls)
        schema.is_deprecated = True
        return schema

    node_class.define_schema = deprecated_schema


for _deprecated_node in (
    UC_TextEncodeFlux2SystemPrompt,
    UC_TextEncodeKleinSystemPrompt,
    UC_TextEncodeKrea2SystemPrompt,
    UC_TextEncodeZITSystemPrompt,
    UC_TextEncodeZImageThinkPrompt,
    UC_ScaledBiasTextEncodeFlux2SystemPrompt,
    UC_ScaledBiasTextEncodeKleinSystemPrompt,
    UC_ScaledBiasTextEncodeLtxv2SystemPrompt,
    UC_ScaledBiasTextEncodeZITSystemPrompt,
    UC_ScaledBiasTextEncodeZImageThinkPrompt,
    UC_ScaledBiasTextEncodeSystemPrompt,
    TextEncodeSystemEditPlus,
    TextEncodeSystemEditPlusAdvanced,
    TextEncodeKrea2SystemEditPlusAdvanced,
    TextEncodeEditPlusAdvanced,
    TextEncodeKrea2SystemEditScaledAdv,
    TextEncodeEditScaledAdv,
    TextEncodeGemmaSystemEditPlusAdvanced,
    UC_Krea2InputEmbeds,
    UC_Qwen3VLInputEmbeds,
    TextEncodeKrea2SysEditScaledAdvAttn,
):
    _mark_deprecated_node(_deprecated_node)


class UC_AdvancedVisualConditioningEncodeTokenFusion(UC_AdvancedVisualConditioningEncode):
    DEFAULT_FUSION_METHOD = "token_fusion"
    NODE_ID = "UC_AdvancedVisualConditioningEncodeTokenFusion"
    DISPLAY_NAME = "Advanced Visual Conditioning Encode (TokenFusion)"

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = cls.NODE_ID
        schema.display_name = cls.DISPLAY_NAME
        schema.is_deprecated = True
        schema.description = "Older node kept for saved workflows. Use Advanced Visual Conditioning Encode with fusion_method set to token_fusion instead."
        return schema

    @classmethod
    def execute(
        cls,
        clip,
        prompt,
        vlm_resolution,
        image_inputs=None,
        visual_fusion_config=None,
        formula="",
        padding_method="zero-pad",
        vae_resolution=1024,
        ref_latent_mode="off",
        vae=None,
        multiplier=1.0,
        image_strength=1.0,
        vae_dimension_multiple=8,
        semantic_anchor=False,
        system_prompt="",
        fusion_method=None,
        fusion_images=None,
        **kwargs,
    ):
        return super().execute(
            clip=clip,
            prompt=prompt,
            system_prompt=system_prompt,
            vlm_resolution=vlm_resolution,
            image_inputs=image_inputs,
            fusion_images=fusion_images,
            visual_fusion_config=visual_fusion_config,
            formula=formula,
            padding_method=padding_method,
            vae_resolution=vae_resolution,
            ref_latent_mode=ref_latent_mode,
            vae=vae,
            multiplier=multiplier,
            image_strength=image_strength,
            vae_dimension_multiple=vae_dimension_multiple,
            semantic_anchor=semantic_anchor,
            fusion_method=fusion_method,
            **kwargs,
        )


class UC_Krea2TokenAttentionWeightTokenFusion(UC_Krea2TokenAttentionWeight):
    DEFAULT_FUSION_METHOD = "token_fusion"
    NODE_ID = "UC_Krea2TokenAttentionWeightTokenFusion"
    DISPLAY_NAME = "Krea2 Token Attention Weight (TokenFusion)"
    DEPRECATED = True

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = cls.NODE_ID
        schema.display_name = cls.DISPLAY_NAME
        schema.is_deprecated = cls.DEPRECATED
        schema.is_experimental = True
        schema.description = "Older node kept for saved workflows. Use Krea2 Token Attention Weight with fusion_method set to token_fusion instead. Attention weighting remains experimental."
        return schema


class UC_AdvMiniMaxH3ImageToVideoTokenFusion(UC_AdvancedMiniMaxH3ImageToVideo):
    DEFAULT_FUSION_METHOD = "token_fusion"
    _RETURN_TYPES = None
    _RETURN_NAMES = None
    _OUTPUT_IS_LIST = None
    _OUTPUT_TOOLTIPS = None
    _DESCRIPTION = None
    _DEPRECATED = None
    _EXPERIMENTAL = None

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_AdvMiniMaxH3ImageToVideoTokenFusion"
        schema.display_name = "Adv MiniMax H3 Image to Video (TokenFusion)"
        schema.is_deprecated = True
        schema.description = "Older node kept for saved workflows. Use Advanced MiniMax H3 Image to Video with fusion_method set to token_fusion instead."
        for value in schema.inputs:
            if value.id == "enable_caching":
                value.tooltip = "Saves encoded prompt and media on disk to reuse until your prompt or inputs change. Pick images, video, or all (includes audio)."
        return schema


class UC_AdvMiniMaxH3ImageToVideoTemporalFusion(UC_AdvancedMiniMaxH3ImageToVideo):
    _RETURN_TYPES = None
    _RETURN_NAMES = None
    _OUTPUT_IS_LIST = None
    _OUTPUT_TOOLTIPS = None
    _DESCRIPTION = None
    _DEPRECATED = None
    _EXPERIMENTAL = None

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_AdvMiniMaxH3ImageToVideoTemporalFusion"
        schema.is_deprecated = True
        schema.is_experimental = False
        schema.display_name = "Adv MiniMax H3 Image to Video (Temporal Fusion)"
        schema.description = "Older node kept for saved workflows. Use Advanced MiniMax H3 Image to Video with temporal_fusion_mode on H3 Video Configurator instead."
        selector = next(value for value in schema.inputs if value.id == "fusion_method")
        selector.tooltip = "Chooses when nearby video frames blend: conds_fusion blends after reading them separately; token_fusion blends before one shared read (faster)."
        autogrow = [value for value in schema.inputs if value.id == "reference_images"]
        schema.inputs = [value for value in schema.inputs if value.id not in ("fusion_images", "fusion_method", "reference_images")]
        schema.inputs.append(TextBlendConfig.Input("text_blend_config", optional=True, tooltip="Optional frame-blending settings from Text Consensus Blend Configurator. Leave unconnected for default blending."))
        schema.inputs.append(selector)
        schema.inputs.extend(autogrow)
        return schema

    @classmethod
    def execute(
        cls,
        clip,
        vae=None,
        prompt=None,
        width=None,
        height=None,
        length=None,
        first_frame=None,
        last_frame=None,
        reference_images=None,
        visual_fusion_config=None,
        multiplier=1.0,
        ref_image_size="match",
        ref_image_pruning="off",
        ref_image_prune_threshold=1.5,
        vlm_resolution=384,
        vlm_video_resolution=384,
        media_config=None,
        context_config=None,
        video=None,
        audio=None,
        audio_vae=None,
        text_blend_config=None,
        enable_caching="all",
        fusion_method=None,
        **kwargs,
    ):
        raw_args = dict(locals())
        raw_args.pop("cls", None)
        raw_kwargs = raw_args.pop("kwargs", {})
        raw_args.update(raw_kwargs)
        is_list = is_list_batch_call(raw_args)

        if not is_list:
            norm_fusion_method, fusion_disabled = cls._normalize_fusion_args(fusion_method, cls.DEFAULT_FUSION_METHOD)
            call_ref_images, _ = cls._merge_reference_images(reference_images, kwargs)
            conditioning, latent = execute_advanced_minimax_h3_image_to_video(
                clip,
                vae,
                prompt,
                width,
                height,
                length,
                first_frame=first_frame,
                last_frame=last_frame,
                reference_images=call_ref_images,
                visual_fusion_config=visual_fusion_config,
                multiplier=multiplier,
                ref_image_size=ref_image_size,
                ref_image_pruning=ref_image_pruning,
                ref_image_prune_threshold=ref_image_prune_threshold,
                vlm_resolution=vlm_resolution,
                vlm_video_resolution=vlm_video_resolution,
                media_config=media_config,
                context_config=context_config,
                video=video,
                audio=audio,
                audio_vae=audio_vae,
                temporal_fusion=not fusion_disabled,
                temporal_token_fusion=(not fusion_disabled) and (norm_fusion_method == "token_fusion"),
                text_blend_config=text_blend_config,
                enable_caching=enable_caching,
            )
            return io.NodeOutput(conditioning, latent)

        batch_size = get_list_batch_size(raw_args)
        items = []
        for entry_id in range(batch_size):
            item = slice_item_inputs(raw_args, entry_id)
            merged_refs, item = cls._merge_reference_images(item.get("reference_images"), item)
            item["reference_images"] = merged_refs
            norm_fusion_method, fusion_disabled = cls._normalize_fusion_args(item.get("fusion_method"), cls.DEFAULT_FUSION_METHOD)
            item["temporal_fusion"] = not fusion_disabled
            item["temporal_token_fusion"] = (not fusion_disabled) and (norm_fusion_method == "token_fusion")
            items.append(item)

        mod = sys.modules.get(cls.__module__)
        custom_exec = getattr(mod, "execute_advanced_minimax_h3_image_to_video", None) or globals().get("execute_advanced_minimax_h3_image_to_video")
        if custom_exec is not None and custom_exec is not execute_advanced_minimax_h3_image_to_video:
            outs = [custom_exec(**it) for it in items]
            all_conds = [o[0] if isinstance(o, (tuple, list)) else o.args[0] for o in outs]
            all_latents = [o[1] if isinstance(o, (tuple, list)) else o.args[1] for o in outs]
            return io.NodeOutput(all_conds, all_latents)

        all_conds, all_latents, _ = execute_batch_minimax_h3_image_to_video(items, enable_caching=items[0].get("enable_caching") or "all")
        return io.NodeOutput(all_conds, all_latents)


class UC_AdvMiniMaxH3ImageToVideoTemporalTokenFusion(UC_AdvMiniMaxH3ImageToVideoTemporalFusion):
    DEFAULT_FUSION_METHOD = "token_fusion"
    _RETURN_TYPES = None
    _RETURN_NAMES = None
    _OUTPUT_IS_LIST = None
    _OUTPUT_TOOLTIPS = None
    _DESCRIPTION = None
    _DEPRECATED = None
    _EXPERIMENTAL = None

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_AdvMiniMaxH3ImageToVideoTemporalTokenFusion"
        schema.display_name = "Adv MiniMax H3 Image to Video (Temporal TokenFusion)"
        schema.is_deprecated = True
        schema.is_experimental = False
        for value in schema.inputs:
            if value.id == "enable_caching":
                value.tooltip = "Saves encoded prompt and media on disk to reuse until your prompt or inputs change. Pick images, video, or all (includes audio)."
        schema.description = "Older node kept for saved workflows. Use Advanced MiniMax H3 Image to Video with temporal_fusion_mode set to token_fusion on H3 Video Configurator instead."
        return schema


class UC_AdvancedMiniMaxH3RefMediaImageToVideo(io.ComfyNode):
    """Encodes MiniMax H3 prompt conditioning, multi-video and audio references from a Reference Media container.

    This node accepts a bundled MiniMaxH3ReferenceMedia container (holding multiple reference
    videos, video soundtracks, and standalone audio tracks) along with native reference images,
    first/last keyframe anchors, and text prompts. It coordinates Qwen3-VL VLM token presentations
    and VAE latent structures.
    """

    @classmethod
    def define_schema(cls):
        reference_template = io.Autogrow.TemplateNames(io.Image.Input("reference_image", tooltip="Reference image passed to both MiniMax H3 and its vision encoder in order."), names=[f"reference_image_{index}" for index in range(1, 33)], min=0)
        return io.Schema(
            node_id="UC_AdvancedMiniMaxH3RefMediaImageToVideo",
            display_name="Advanced MiniMax H3 Reference Media to Video",
            category="advanced/conditioning",
            is_input_list=True,
            description="Prepares MiniMax H3 prompt, reference videos, images, and audio clips from a Reference Media bundle.",
            inputs=[
                io.Clip.Input("clip", tooltip="MiniMax H3 text and vision encoder (Qwen3-VL 32B)."),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE for encoding reference videos, frames, and images."),
                io.Image.Input("first_frame", optional=True, tooltip="Optional starting image (first frame)."),
                io.Image.Input("last_frame", optional=True, tooltip="Optional ending image (last frame)."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="MiniMax H3 prompt."),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32, tooltip="Output video width in pixels (steps of 32)."),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32, tooltip="Output video height in pixels (steps of 32)."),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip="Frame count at 24 fps."),
                MiniMaxH3ReferenceMedia.Input("reference_media", optional=True, tooltip="Connect the bundle from MiniMax H3 Reference Media."),
                io.Vae.Input("audio_vae", optional=True, lazy=True, tooltip="Audio VAE for encoding reference audio tracks."),
                io.Float.Input("multiplier", default=1.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Overall strength of the encoded prompt guidance (1.0 is normal). Does not change first/last frame images or video size."),
                io.Combo.Input("ref_image_size", options=["match", "max", "none"], default="match", tooltip="Controls reference image size while keeping aspect ratio (final rounding to 32 pixels may slightly enlarge an edge). match fits each image to the output video area; max keeps more detail up to a 2048-pixel short edge; none skips VAE encoding and sends images only to the text/vision encoder."),
                io.Combo.Input(
                    "ref_image_pruning",
                    options=list(H3_REF_IMAGE_PRUNE_MODES),
                    default="off",
                    optional=True,
                    advanced=True,
                    tooltip="Skips flat or plain background areas of reference images to save GPU memory and run faster (faces, subjects, and details are kept). off: keep all (default). prune_latent: skip plain areas in the model only (needs MiniMax H3 Reference Token Pruner on the model). prune_vlm: skip plain areas in the text encoder only. prune_both: skip plain areas in both the model and text encoder.",
                ),
                io.Float.Input(
                    "ref_image_prune_threshold",
                    default=1.5,
                    min=0.0,
                    max=32.0,
                    step=0.1,
                    optional=True,
                    advanced=True,
                    tooltip="Plain-area cutoff for reference image pruning. Flat background areas below this value are skipped while faces and fine details stay. Default 1.5. Higher = skips more background. Lower = keeps more soft shading.",
                ),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for reading images. Values outside keep original size."),
                io.Int.Input("vlm_video_resolution", default=384, min=0, max=4096, step=32, tooltip="Target size (256 to 4096) for reading video frames. Higher keeps more detail but uses more memory."),
                io.Combo.Input("enable_caching", options=list(H3_CACHE_MODES), default="all", tooltip="Saves encoded prompt and media on disk so reruns skip re-encoding until you change the prompt or inputs. Pick images, video, or all (includes audio)."),
                MiniMaxH3MediaConfig.Input("media_config", optional=True, tooltip="Optional settings from H3 Video Configurator for reference video speed, memory use, skipping still areas, and frame blending."),
                io.Audio.Input("target_audio", optional=True, tooltip="Optional target audio track to lock into the output audio stream while generating video."),
                io.Autogrow.Input("reference_images", template=reference_template, optional=True, tooltip="Ordered reference images (Picture 1, Picture 2, ...) used by both the video model and text/vision encoder."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive", is_output_list=True, tooltip="Encoded prompt, image, video, and audio guidance ready to connect to your sampler."),
                io.Latent.Output(is_output_list=True, tooltip="Video and audio canvas sized to your chosen width, height, and length (24 fps). Connecting target_audio populates the audio stream and attaches a noise_mask locking the supplied audio frames."),
            ],
        )

    @classmethod
    def check_lazy_status(cls, reference_media=None, audio_vae=None, target_audio=None, **kwargs):
        ref_list = reference_media if isinstance(reference_media, (list, tuple)) else [reference_media]
        ta_list = target_audio if isinstance(target_audio, (list, tuple)) else [target_audio]
        vae_list = audio_vae if isinstance(audio_vae, (list, tuple)) else [audio_vae]
        has_audio = any(isinstance(r, dict) and bool(r.get("reference_audios") or r.get("reference_video_audios")) for r in ref_list) or any(t is not None for t in ta_list)
        has_vae = any(v is not None for v in vae_list)
        return ["audio_vae"] if has_audio and not has_vae else []

    @staticmethod
    def _collect_reference_images(reference_images, extra_kwargs=None):
        ref_imgs = {}
        direct_entries = []
        prefixed_entries = []
        if isinstance(reference_images, dict):
            for k, v in reference_images.items():
                if v is None:
                    continue
                clean_k = k.split(".")[-1]
                (direct_entries if k == clean_k else prefixed_entries).append((k, clean_k, v))
        if extra_kwargs:
            for k, v in extra_kwargs.items():
                if v is None:
                    continue
                clean_k = k.split(".")[-1]
                if clean_k.startswith("reference_image_"):
                    (direct_entries if k == clean_k else prefixed_entries).append((k, clean_k, v))
        for _, clean_k, v in direct_entries:
            ref_imgs[clean_k] = v
        for k, clean_k, v in prefixed_entries:
            ref_imgs[clean_k if ref_imgs.get(clean_k) is None else k] = v
        if not ref_imgs and not isinstance(reference_images, dict):
            return reference_images
        return ref_imgs

    @classmethod
    def execute(cls, clip, vae=None, prompt="", width=1344, height=768, length=124, first_frame=None, last_frame=None, reference_media=None, audio_vae=None, multiplier=1.0, ref_image_size="match", ref_image_pruning="off", ref_image_prune_threshold=1.5, vlm_resolution=384, vlm_video_resolution=384, enable_caching="all", media_config=None, target_audio=None, reference_images=None, **kwargs) -> io.NodeOutput:
        raw_args = dict(locals())
        raw_args.pop("cls", None)
        raw_kwargs = raw_args.pop("kwargs", {})
        raw_args.update(raw_kwargs)
        is_list = is_list_batch_call(raw_args)
        base_keys = {"clip", "vae", "prompt", "width", "height", "length", "first_frame", "last_frame", "reference_media", "audio_vae", "multiplier", "ref_image_size", "ref_image_pruning", "ref_image_prune_threshold", "vlm_resolution", "vlm_video_resolution", "enable_caching", "media_config", "target_audio", "reference_images"}

        if not is_list:
            extra_kwargs = {k: v for k, v in raw_args.items() if k not in base_keys}
            ref_imgs = cls._collect_reference_images(reference_images, extra_kwargs)

            conditioning, latent = execute_advanced_minimax_h3_reference_media_image_to_video(
                clip=clip,
                vae=vae,
                prompt=prompt,
                width=width,
                height=height,
                length=length,
                first_frame=first_frame,
                last_frame=last_frame,
                reference_media=reference_media,
                audio_vae=audio_vae,
                multiplier=multiplier,
                ref_image_size=ref_image_size,
                ref_image_pruning=ref_image_pruning,
                ref_image_prune_threshold=ref_image_prune_threshold,
                vlm_resolution=vlm_resolution,
                vlm_video_resolution=vlm_video_resolution,
                enable_caching=enable_caching,
                media_config=media_config,
                target_audio=target_audio,
                reference_images=ref_imgs,
                **extra_kwargs,
            )
            return io.NodeOutput(conditioning, latent)

        batch_size = get_list_batch_size(raw_args)
        items = []
        for entry_id in range(batch_size):
            item = slice_item_inputs(raw_args, entry_id)
            extra_kwargs = {k: v for k, v in item.items() if k not in base_keys}
            item["reference_images"] = cls._collect_reference_images(item.get("reference_images"), extra_kwargs)
            items.append(item)

        mod = sys.modules.get(cls.__module__)
        custom_exec = getattr(mod, "execute_advanced_minimax_h3_reference_media_image_to_video", None) or globals().get("execute_advanced_minimax_h3_reference_media_image_to_video")
        if custom_exec is not None and custom_exec is not execute_advanced_minimax_h3_reference_media_image_to_video:
            outs = [custom_exec(**it) for it in items]
            all_conds = [o[0] if isinstance(o, (tuple, list)) else o.args[0] for o in outs]
            all_latents = [o[1] if isinstance(o, (tuple, list)) else o.args[1] for o in outs]
            return io.NodeOutput(all_conds, all_latents)

        all_conds, all_latents = execute_batch_minimax_h3_reference_media_image_to_video(items, enable_caching=items[0].get("enable_caching") or "all")
        return io.NodeOutput(all_conds, all_latents)


class UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion(UC_AdvancedMiniMaxH3RefMediaImageToVideo):
    """Temporal fusion child node for Reference Media MiniMax H3 video generation.

    Fuses corresponding video visual blocks from reference media before or after Qwen encoding,
    preserving the standard video token budget.

    Architecture & Configuration:
        - fusion_method:
            - 'conds_fusion': Blends conditioning tensors post-Qwen after separate encoding
              passes for each temporal lane.
            - 'token_fusion': Blends visual token embeddings and DeepStack layers pre-Qwen,
              running only one Qwen encoding pass per schedule.
        - media_config (from UC_MiniMaxH3MediaConfig):
            - temporal_density (1-24): Number of temporal sampling offsets to evaluate.
              Density 1 bypasses multi-lane fusion.
            - temporal_fusion_method:
                - 'consensus': Mathematical consensus across temporal lanes (configured via
                  text_blend_config).
                - 'spatial': Spatial token-grid interleaving across temporal lanes (configured
                  via visual_fusion_config).
        - text_blend_config (optional, from UC_TextConsensusBlendConfig):
            Provides consensus hyperparameters (blend_preset, alignment_method, power_alpha,
            diversity_beta, rescale_norm, global_scale).
        - visual_fusion_config (optional, from UC_VisualFusionConfig):
            Provides spatial fusion settings when temporal_fusion_method is 'spatial'.
    """

    _DESCRIPTION = None
    _DEPRECATED = None
    _EXPERIMENTAL = None
    DEFAULT_FUSION_METHOD = "conds_fusion"

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion"
        schema.is_deprecated = True
        schema.is_experimental = False
        schema.display_name = "Adv MiniMax H3 Reference Media to Video (Temporal Fusion)"
        schema.description = "Older node kept for saved workflows. Use Advanced MiniMax H3 Reference Media to Video with temporal_fusion_mode on H3 Video Configurator instead."
        autogrow = [value for value in schema.inputs if value.id == "reference_images"]
        schema.inputs = [value for value in schema.inputs if value.id != "reference_images"]
        schema.inputs.append(VisualFusionConfig.Input("visual_fusion_config", optional=True, display_name="fusion_config", tooltip="Optional image-blending settings from Visual Component Fusion Configurator when temporal_fusion_method is spatial."))
        schema.inputs.append(TextBlendConfig.Input("text_blend_config", optional=True, tooltip="Optional frame-blending settings from Text Consensus Blend Configurator. Leave unconnected for default blending."))
        schema.inputs.append(io.Combo.Input(
            "fusion_method",
            options=["conds_fusion", "token_fusion"],
            default=cls.DEFAULT_FUSION_METHOD,
            optional=True,
            tooltip="Chooses when nearby video frames blend: conds_fusion blends after reading them separately; token_fusion blends before one shared read (faster).",
        ))
        schema.inputs.extend(autogrow)
        return schema

    @classmethod
    def execute(
        cls,
        clip,
        vae=None,
        prompt="",
        width=1344,
        height=768,
        length=124,
        first_frame=None,
        last_frame=None,
        reference_media=None,
        audio_vae=None,
        multiplier=1.0,
        ref_image_size="match",
        ref_image_pruning="off",
        ref_image_prune_threshold=1.5,
        vlm_resolution=384,
        vlm_video_resolution=384,
        enable_caching="all",
        media_config=None,
        reference_images=None,
        visual_fusion_config=None,
        text_blend_config=None,
        fusion_method=None,
        **kwargs,
    ) -> io.NodeOutput:
        raw_args = dict(locals())
        raw_args.pop("cls", None)
        raw_kwargs = raw_args.pop("kwargs", {})
        raw_args.update(raw_kwargs)
        is_list = is_list_batch_call(raw_args)

        if not is_list:
            norm_fusion_method, fusion_disabled = UC_AdvancedMiniMaxH3ImageToVideo._normalize_fusion_args(fusion_method, cls.DEFAULT_FUSION_METHOD)
            ref_imgs = cls._collect_reference_images(reference_images, kwargs)

            conditioning, latent = execute_advanced_minimax_h3_reference_media_image_to_video(
                clip=clip,
                vae=vae,
                prompt=prompt,
                width=width,
                height=height,
                length=length,
                first_frame=first_frame,
                last_frame=last_frame,
                reference_media=reference_media,
                audio_vae=audio_vae,
                multiplier=multiplier,
                ref_image_size=ref_image_size,
                ref_image_pruning=ref_image_pruning,
                ref_image_prune_threshold=ref_image_prune_threshold,
                vlm_resolution=vlm_resolution,
                vlm_video_resolution=vlm_video_resolution,
                enable_caching=enable_caching,
                media_config=media_config,
                reference_images=ref_imgs,
                visual_fusion_config=visual_fusion_config,
                temporal_fusion=not fusion_disabled,
                temporal_token_fusion=(not fusion_disabled) and (norm_fusion_method == "token_fusion"),
                text_blend_config=text_blend_config,
                **kwargs,
            )
            return io.NodeOutput(conditioning, latent)

        batch_size = get_list_batch_size(raw_args)
        base_keys = {"clip", "vae", "prompt", "width", "height", "length", "first_frame", "last_frame", "reference_media", "audio_vae", "multiplier", "ref_image_size", "ref_image_pruning", "ref_image_prune_threshold", "vlm_resolution", "vlm_video_resolution", "enable_caching", "media_config", "target_audio", "reference_images", "visual_fusion_config", "text_blend_config", "fusion_method"}
        items = []
        for entry_id in range(batch_size):
            item = slice_item_inputs(raw_args, entry_id)
            norm_fusion_method, fusion_disabled = UC_AdvancedMiniMaxH3ImageToVideo._normalize_fusion_args(item.get("fusion_method"), cls.DEFAULT_FUSION_METHOD)
            extra_kwargs = {k: v for k, v in item.items() if k not in base_keys}
            item["reference_images"] = cls._collect_reference_images(item.get("reference_images"), extra_kwargs)
            item["temporal_fusion"] = not fusion_disabled
            item["temporal_token_fusion"] = (not fusion_disabled) and (norm_fusion_method == "token_fusion")
            items.append(item)

        mod = sys.modules.get(cls.__module__)
        custom_exec = getattr(mod, "execute_advanced_minimax_h3_reference_media_image_to_video", None) or globals().get("execute_advanced_minimax_h3_reference_media_image_to_video")
        if custom_exec is not None and custom_exec is not execute_advanced_minimax_h3_reference_media_image_to_video:
            outs = [custom_exec(**it) for it in items]
            all_conds = [o[0] if isinstance(o, (tuple, list)) else o.args[0] for o in outs]
            all_latents = [o[1] if isinstance(o, (tuple, list)) else o.args[1] for o in outs]
            return io.NodeOutput(all_conds, all_latents)

        all_conds, all_latents = execute_batch_minimax_h3_reference_media_image_to_video(items, enable_caching=items[0].get("enable_caching") or "all")
        return io.NodeOutput(all_conds, all_latents)

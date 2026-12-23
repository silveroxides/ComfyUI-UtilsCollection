"""ComfyUI nodes for model-scoped diffusion-model patches."""

import folder_paths
from comfy_api.latest import io

from ..helpers.minimax_h3_timeline_helpers import MINIMAX_H3_CONTEXT_CONFIG_TYPE
from ..helpers.patcher_helpers import (
    CUSTOM_SAGE_MODES,
    H3_CONTEXT_FUSE_METHODS,
    H3_CONTEXT_MAX_FRAMES,
    H3_SPATIAL_BLEND_PROFILES,
    KREA2_EDIT_BOOST_MODES,
    KREA2_EDIT_ROPE_POSITIONS,
    MOSS_IMAGE_EDIT_PRESETS,
    SLA_DENSE_BACKENDS,
    SLA_REFERENCE_PROTECTION_MODES,
    SOL_SINK_CONDITIONING_MODES,
    MiniMaxH3RadialAttentionConfig,
    MiniMaxH3SlaAttentionConfig,
    build_minimax_h3_context_config,
    list_minimax_h3_projections,
    patch_ideogram4_debanner,
    patch_krea2_edit_model,
    patch_krea2_nag_model,
    patch_minimax_h3_cache_model,
    patch_minimax_h3_clip_projection,
    patch_minimax_h3_context_windows,
    patch_minimax_h3_diffusion_cache_model,
    patch_minimax_h3_keyframe_until,
    patch_minimax_h3_pdd_model,
    patch_minimax_h3_ref_token_pruner,
    patch_minimax_h3_spatial_tiles,
    patch_moss_image_edit_model,
    patch_unified_attention_model,
)
from ..helpers.textgen_helpers import CLIP_ATTENTION_BACKENDS, DEFAULT_CLIP_ATTENTION_MIN_TOKENS, patch_clip_attention
from ..helpers.vlm_token_prune_helpers import (
    DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD,
    DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT,
    DEFAULT_VLM_PRUNE_KEEP_RATIO,
    DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
    DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
    DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS,
    DEFAULT_VLM_PRUNE_MOTION_THRESHOLD,
    DEFAULT_VLM_PRUNE_SCORER,
    VLM_TOKEN_PRUNE_MODES,
    VLM_TOKEN_PRUNE_SCORERS,
    patch_vlm_token_pruner,
)

MiniMaxH3RadialAttentionConfigType = io.Custom("MINIMAX_H3_RADIAL_ATTENTION_CONFIG")
MiniMaxH3SlaAttentionConfigType = io.Custom("MINIMAX_H3_SLA_ATTENTION_CONFIG")
MiniMaxH3ContextConfigType = io.Custom(MINIMAX_H3_CONTEXT_CONFIG_TYPE)


class UC_MiniMaxH3RadialAttentionConfig(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3RadialAttentionConfig",
            display_name="MiniMax H3 Radial Attention Config",
            category="advanced/model/patches",
            description="Sets speed-up options for MiniMax H3 video generation by limiting how strongly distant frames interact.",
            inputs=[
                io.Int.Input("dense_blocks", default=1, min=0, max=56, step=1, tooltip="Keep this many early model layers running at full quality. Higher values look safer but give less speed-up."),
                io.Int.Input("dense_start_steps", default=1, min=0, max=100, step=1, tooltip="Keep this many early sampling steps unchanged. Helps protect the initial composition."),
                io.Int.Input("dense_end_steps", default=1, min=0, max=100, step=1, tooltip="Keep this many final sampling steps unchanged. Helps protect finishing detail."),
                io.Combo.Input("block_size", options=[64, 128], default=128, tooltip="128 usually runs faster. 64 uses smaller pieces for finer detail."),
                io.Float.Input("decay_factor", default=0.2, min=0.0, max=1.0, step=0.1, tooltip="How much far-apart video frames influence each other. Lower is faster; higher keeps motion more consistent across the clip."),
                io.Boolean.Input("allow_compile", default=False, tooltip="May speed up later runs after a slower first run. Leave off if compilation causes problems."),
            ],
            outputs=[MiniMaxH3RadialAttentionConfigType.Output("minimax_h3_radial_config", display_name="radial_config", tooltip="Connect to Unified Attention Patcher when using Sparse / MiniMax H3 Radial.")],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, dense_blocks, dense_start_steps, dense_end_steps, block_size, decay_factor, allow_compile) -> io.NodeOutput:
        return io.NodeOutput(MiniMaxH3RadialAttentionConfig(dense_blocks=dense_blocks, dense_start_steps=dense_start_steps, dense_end_steps=dense_end_steps, block_size=block_size, decay_factor=decay_factor, allow_compile=allow_compile).validate())


class UC_MiniMaxH3SlaAttentionConfig(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3SlaAttentionConfig",
            display_name="MiniMax H3 SLA Attention Config",
            category="advanced/model/patches",
            description="Sets advanced speed-up options for MiniMax H3 sparse attention.",
            inputs=[
                io.Int.Input("minimum_sequence_length", default=8192, min=0, max=1000000, step=1024, tooltip="Short videos or small images below this size stay at full quality instead of using the speed-up."),
                io.String.Input("dense_steps", default="0", multiline=False, tooltip="Which steps stay at full quality (counting from 0), separated by commas or ranges like 0,3-5."),
                io.Boolean.Input("protect_audio", default=True, tooltip="Keep prompt text and audio at full quality during every sped-up step."),
                io.Boolean.Input("disable_fp16_accumulation", default=True, tooltip="Turn off lower-precision math shortcuts during this run for safer quality and fewer artifacts."),
                io.Boolean.Input("stabilize_routing", default=False, tooltip="Carry over borderline choices from the previous step to help prevent flickering motion."),
            ],
            outputs=[MiniMaxH3SlaAttentionConfigType.Output("minimax_h3_sla_config", display_name="sla_config", tooltip="Connect to Unified Attention Patcher when using Sparse / MiniMax H3 SLA.")],
        )

    @classmethod
    def execute(cls, minimum_sequence_length, dense_steps, protect_audio, disable_fp16_accumulation, stabilize_routing) -> io.NodeOutput:
        return io.NodeOutput(MiniMaxH3SlaAttentionConfig(minimum_sequence_length=minimum_sequence_length, dense_steps=dense_steps, protect_audio=protect_audio, disable_fp16_accumulation=disable_fp16_accumulation, stabilize_routing=stabilize_routing).validate())


class UC_MiniMaxH3ClipProjectionPatcher(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3ClipProjectionPatcher",
            display_name="MiniMax H3 CLIP Projection Patcher",
            category="advanced/model/patches",
            description="Lets a smaller Qwen3-VL 4B or 8B text encoder work with the larger MiniMax H3 model.",
            inputs=[
                io.Clip.Input("clip", tooltip="Connect the smaller Qwen3-VL 4B or 8B text encoder to adapt."),
                io.Combo.Input("projection", options=list_minimax_h3_projections(), tooltip=("Choose the matching 4B or 8B adapter file placed in ComfyUI/models/clip_projections.")),
            ],
            outputs=[io.Clip.Output("clip", tooltip="Adapted text encoder ready to connect to your MiniMax H3 prompt encoding node.")],
        )

    @classmethod
    def execute(cls, clip, projection) -> io.NodeOutput:
        return io.NodeOutput(patch_minimax_h3_clip_projection(clip, projection))


class UC_UnifiedAttentionPatcher(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        modes = [
            io.DynamicCombo.Option(key="disabled", inputs=[]),
            io.DynamicCombo.Option(key="ComfyKitchen", inputs=[]),
            io.DynamicCombo.Option(key="FlashAttention", inputs=[io.Boolean.Input("allow_compile", default=False, tooltip="May speed up later runs after a slower first run. Leave off if compilation causes problems.")]),
            io.DynamicCombo.Option(
                key="SageAttention",
                inputs=[
                    io.Combo.Input("sage_mode", options=list(CUSTOM_SAGE_MODES), default="auto", tooltip="SageAttention version to use. Auto is the normal choice; select another only when your GPU or installed SageAttention version needs it."),
                    io.Boolean.Input("allow_compile", default=False, tooltip="May speed up later runs after a slower first run. Leave off if compilation causes problems."),
                    io.Boolean.Input("h3_memory_optimizations", default=False, tooltip="MiniMax H3 only. Uses less GPU memory while generating. Requires an NVIDIA GPU with a supported SageAttention install."),
                ],
            ),
            io.DynamicCombo.Option(
                key="Sparse / Spark-Attn",
                inputs=[
                    io.Float.Input(
                        "keep_percent",
                        default=20.0,
                        min=0.5,
                        max=95.0,
                        step=0.5,
                        tooltip="How much of the image or video gets full, exact detail at each step (the rest is summarized to save time). Default 20% is a balanced starting point. Raise it for sharper, closer-to-original quality; lower it for faster generation.",
                    ),
                    io.Float.Input(
                        "start_percent",
                        default=0.0,
                        min=0.0,
                        max=1.0,
                        step=0.01,
                        tooltip="When the speedup turns on during generation (0.0 = from the very first step). Raise to around 0.15-0.25 if early scene layout or motion looks off, so the first steps run at full quality.",
                    ),
                    io.Float.Input(
                        "end_percent",
                        default=1.0,
                        min=0.0,
                        max=1.0,
                        step=0.01,
                        tooltip="When the speedup turns off during generation (1.0 = stays on until the final step). Lower to around 0.80-0.90 to run the last finishing steps at full quality for cleaner fine detail.",
                    ),
                    io.Int.Input(
                        "min_tokens",
                        default=0,
                        min=0,
                        max=1 << 20,
                        step=512,
                        advanced=True,
                        tooltip="Minimum clip or image size before Spark-Attn turns on (0 always runs it). Raise to skip small jobs (around 4,000 for a 1024x1024 image, 30,000+ for a 5s 768p video).",
                    ),
                    io.String.Input(
                        "dense_blocks",
                        default="",
                        advanced=True,
                        tooltip="Optional list of model layers to keep at full quality for safety (for example '0, 1, 47-49'). Leave empty (default) to speed up every layer. Keeping the first or last layers full-quality can fix visual glitches at a small speed cost.",
                    ),
                    io.Combo.Input(
                        "sink_conditioning",
                        options=list(SOL_SINK_CONDITIONING_MODES),
                        default="exact_kv_and_rows",
                        advanced=True,
                        tooltip="MiniMax H3 only. Picks which inputs stay at full quality instead of being sped up: exact_kv_and_rows protects prompt, references, and audio; text_and_audio protects prompt and audio while speeding up large references; exact_kv protects reference info only; off is fastest.",
                    ),
                    io.Combo.Input(
                        "dense_backend",
                        options=list(SLA_DENSE_BACKENDS),
                        default="pytorch",
                        advanced=True,
                        tooltip="Which speed engine to use on full-quality steps or when Spark-Attn cannot run. 'pytorch' (default) keeps full quality; 'auto' uses ComfyUI's normal setting.",
                    ),
                ],
            ),
            io.DynamicCombo.Option(
                key="Sparse / MiniMax H3 SLA",
                inputs=[
                    io.Float.Input("sparsity", default=0.9, min=0.0, max=0.95, step=0.05, tooltip="Share of less-important areas skipped for speed (higher = faster, lower = more exact quality)."),
                    io.Combo.Input("block_size", options=[32, 64, 128], default=32, tooltip="Size of each chunk handled at a time. Smaller chunks keep finer detail; larger chunks can run faster."),
                    io.Int.Input("dense_tail_steps", default=1, min=0, max=8, tooltip="How many final steps run at full quality to sharpen finishing details."),
                    io.Combo.Input("protect_reference_media", options=list(SLA_REFERENCE_PROTECTION_MODES), default="Light", tooltip="How much of your reference images or videos stay at full quality: Off skips protection, Light protects part of them, Heavy Enforcement protects all of them."),
                    io.Combo.Input("dense_backend", options=list(SLA_DENSE_BACKENDS), default="comfy_kitchen", tooltip="Which engine to use on full-quality steps or when SLA cannot run."),
                    MiniMaxH3SlaAttentionConfigType.Input("minimax_h3_sla_config", display_name="sla_config", tooltip="Optional connection from MiniMax H3 SLA Attention Config to replace the default settings above.", optional=True),
                ],
            ),
            io.DynamicCombo.Option(
                key="Sparse / MiniMax H3 Sol",
                inputs=[
                    io.Float.Input("tau", default=1.3, min=0.0, max=4.0, step=0.05, tooltip="How aggressively to skip less-important areas during generation. Default 1.3 balances speed and quality. Higher runs faster with softer detail; lower stays closer to full quality."),
                    io.Combo.Input("block_size", options=[64, 128], default=64, tooltip="Size of each attention region. 64 (default) keeps finer detail; 128 can run faster on long clips."),
                    io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="When speedup begins during generation. Default 0.0 speeds up from the first step (best for 2-step and 4-step pi-H3). Raise to around 0.2 on longer runs to protect early scene layout at full quality."),
                    io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="When speedup ends during generation. Default 1.0 keeps it active through the final step. Lower it to run the final finishing steps at full quality."),
                    io.Combo.Input("sink_conditioning", options=list(SOL_SINK_CONDITIONING_MODES), default="exact_kv_and_rows", tooltip="How strictly to protect the prompt, reference media, and audio at full quality. exact_kv_and_rows (default) protects references and generated audio; text_and_audio protects prompt and all audio in full while speeding up reference images and reference videos; exact_kv protects references only; off disables protection for maximum speed."),
                    io.Combo.Input("dense_backend", options=list(SLA_DENSE_BACKENDS), default="auto", tooltip="Attention engine used on full-quality steps or when speedup does not apply. Auto (default) uses ComfyUI's normal attention."),
                ],
            ),
            # io.DynamicCombo.Option(
            #     key="Sparse / MiniMax H3 Radial",
            #     inputs=[
            #         MiniMaxH3RadialAttentionConfigType.Input("minimax_h3_radial_config", display_name="Radial Config", tooltip="Connect MiniMax H3 Radial Attention Config. Radial attention is experimental and applies only to MiniMax H3 video generation."),
            #     ],
            # ),
        ]
        return io.Schema(
            node_id="UC_UnifiedAttentionPatcher",
            display_name="Unified Attention Patcher",
            category="advanced/model/patches",
            description="Applies one selected attention backend (such as ComfyKitchen, FlashAttention, SageAttention, Spark-Attn, MiniMax H3 SLA, or MiniMax H3 Sol) to speed up generation.",
            inputs=[
                io.Model.Input("model", tooltip="Model to speed up with the selected attention backend."),
                io.DynamicCombo.Input("attention_mode", options=modes, display_name="attention_mode", tooltip="Pick the speed-up method. ComfyKitchen uses ComfyUI's built-in option; Sparse / Spark-Attn speeds up long videos or large images on supported NVIDIA or AMD GPUs; other choices need their matching add-on installed."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="Model patched with the selected attention backend.")],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, attention_mode) -> io.NodeOutput:
        return io.NodeOutput(patch_unified_attention_model(model, attention_mode))


class UC_ClipAttentionPatcher(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ClipAttentionPatcher",
            display_name="CLIP Attention Patcher",
            category="advanced/model/patches",
            description="Sets which fast attention backend a CLIP or vision-language model uses for large prompt, image, or video reads during UC_TextGenerate. Short token generation steps stay on ComfyUI's normal path for stability.",
            search_aliases=["clip attention", "vlm attention", "text encoder attention", "textgen attention", "sage attention", "comfy kitchen", "flash attention", "sdpa"],
            inputs=[
                io.Clip.Input("clip", tooltip="CLIP or vision-language model to configure for UC_TextGenerate."),
                io.Combo.Input(
                    "attention_backend",
                    options=list(CLIP_ATTENTION_BACKENDS),
                    default="auto",
                    tooltip="Attention backend for long prompt and image reads. auto leaves ComfyUI's default unchanged. sdpa uses PyTorch scaled dot-product attention. FlashAttention, SageAttention, and ComfyKitchen speed up long reads when their matching package is available and fall back automatically otherwise.",
                ),
                io.Int.Input(
                    "min_tokens",
                    default=DEFAULT_CLIP_ATTENTION_MIN_TOKENS,
                    min=1,
                    max=65536,
                    step=64,
                    optional=True,
                    advanced=True,
                    tooltip="Minimum prompt or visual token count before switching to the selected backend. Default 128 keeps short decode steps on ComfyUI's normal path. Raise it to skip medium prompts; lower it only if you want earlier switching.",
                ),
            ],
            outputs=[io.Clip.Output("clip", display_name="clip", tooltip="CLIP model carrying the selected attention backend setting for downstream UC_TextGenerate nodes.")],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, clip, attention_backend="auto", min_tokens=DEFAULT_CLIP_ATTENTION_MIN_TOKENS) -> io.NodeOutput:
        return io.NodeOutput(patch_clip_attention(clip, attention_backend=attention_backend, min_tokens=min_tokens))


class UC_VlmTokenPruner(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_VlmTokenPruner",
            display_name="VLM Token Pruner",
            category="advanced/model/patches",
            description="Reduces image and video token counts before a supported vision-language model reads them in Text Generate. Drops flat or static patches while keeping detailed and moving regions.",
            search_aliases=["vlm token pruner", "token pruning", "visual token pruner", "qwen vl prune", "textgen prune", "drop static frames", "speed up vlm"],
            inputs=[
                io.Clip.Input("clip", tooltip="CLIP or vision-language model to configure for visual token pruning in Text Generate."),
                io.Combo.Input(
                    "mode",
                    options=list(VLM_TOKEN_PRUNE_MODES),
                    default="adaptive",
                    tooltip="How to select visual tokens to keep. off disables pruning. adaptive keeps detailed or moving patches up to keep_ratio. keep_ratio always keeps the top fraction of patches. threshold keeps every patch above the detail or motion threshold.",
                ),
                io.Float.Input(
                    "keep_ratio",
                    default=DEFAULT_VLM_PRUNE_KEEP_RATIO,
                    min=0.05,
                    max=1.0,
                    step=0.05,
                    tooltip="Target maximum fraction of visual tokens to keep per image or video pair in adaptive and keep_ratio modes. Default 0.5 halves visual tokens; raise to preserve more background detail or lower for faster reads.",
                ),
                io.Float.Input(
                    "detail_threshold",
                    default=DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD,
                    min=0.0,
                    max=1.0,
                    step=0.005,
                    optional=True,
                    advanced=True,
                    tooltip="Minimum patch detail score needed to keep a visual patch in adaptive and threshold modes. Default 0.02 drops flat backgrounds; lower to keep subtler textures.",
                ),
                io.Float.Input(
                    "motion_threshold",
                    default=DEFAULT_VLM_PRUNE_MOTION_THRESHOLD,
                    min=0.0,
                    max=1.0,
                    step=0.005,
                    optional=True,
                    advanced=True,
                    tooltip="Minimum frame-to-frame motion score needed to keep a video patch in adaptive and threshold modes. Default 0.015 keeps moving subjects even when soft or low-contrast.",
                ),
                io.Int.Input(
                    "min_keep_tokens",
                    default=DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS,
                    min=1,
                    max=1024,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="Minimum visual tokens always kept per image or video pair, even on flat or blank frames. Default 16 prevents empty visual reads.",
                ),
                io.Boolean.Input(
                    "apply_to_images",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Prune still image tokens in Text Generate. Turn off to keep all still image patches unchanged while pruning video.",
                ),
                io.Boolean.Input(
                    "apply_to_video",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Prune video pair tokens in Text Generate. Turn off to keep all video patches unchanged while pruning images.",
                ),
                io.Boolean.Input(
                    "log_stats",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Print a summary line showing how many visual tokens were kept and dropped on each Text Generate run.",
                ),
                io.Combo.Input(
                    "scoring_method",
                    options=list(VLM_TOKEN_PRUNE_SCORERS),
                    default=DEFAULT_VLM_PRUNE_SCORER,
                    optional=True,
                    advanced=True,
                    tooltip="Method used to pick which visual patches to keep. hybrid_diversity blends uniqueness and standout variation with video motion. cosine_novelty keeps patches least similar to neighbors. divprune picks a varied spread of patches. leverage_score keeps the most standout patches. pixel_detail uses image edge detail and motion.",
                ),
                io.Boolean.Input(
                    "strip_formatting_filler",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Remove excessive Markdown and formatting noise (code fence markers, inline backticks, heading symbols, bold/italic markers, numeric list prefixes, table dividers, extra blank lines, and trailing spaces) from text prompts before tokenizing while preserving prose, URLs, math, and code contents.",
                ),
                io.Float.Input(
                    "hybrid_novelty_weight",
                    default=DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    advanced=True,
                    tooltip="Balance between neighbor uniqueness and standout variation when scoring_method is hybrid_diversity. Default 0.5 weights both equally. Raise toward 1.0 to favor unique patches or lower toward 0.0 to favor standout patches.",
                ),
                io.Int.Input(
                    "leverage_rank",
                    default=DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
                    min=1,
                    max=256,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="Number of top variation directions used by leverage_score and hybrid_diversity. Default 16 balances detail capture and speed. Raise to separate finer visual patterns or lower to focus on broad layout.",
                ),
                io.Int.Input(
                    "leverage_subsample_cap",
                    default=DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
                    min=16,
                    max=16384,
                    step=16,
                    optional=True,
                    advanced=True,
                    tooltip="Patch count where leverage_score and hybrid_diversity switch from exact scoring to a faster approximate method. Default 512 keeps small images exact and large frames fast. Raise for exact scoring on larger inputs or lower for faster runs.",
                ),
            ],
            outputs=[io.Clip.Output("clip", display_name="clip", tooltip="CLIP model carrying the visual token pruning settings for downstream Text Generate nodes.")],
            is_experimental=True,
        )

    @classmethod
    def execute(
        cls,
        clip,
        mode="adaptive",
        keep_ratio=DEFAULT_VLM_PRUNE_KEEP_RATIO,
        detail_threshold=DEFAULT_VLM_PRUNE_DETAIL_THRESHOLD,
        motion_threshold=DEFAULT_VLM_PRUNE_MOTION_THRESHOLD,
        min_keep_tokens=DEFAULT_VLM_PRUNE_MIN_KEEP_TOKENS,
        apply_to_images=True,
        apply_to_video=True,
        log_stats=True,
        scoring_method=DEFAULT_VLM_PRUNE_SCORER,
        strip_formatting_filler=True,
        hybrid_novelty_weight=DEFAULT_VLM_PRUNE_HYBRID_NOVELTY_WEIGHT,
        leverage_rank=DEFAULT_VLM_PRUNE_LEVERAGE_RANK,
        leverage_subsample_cap=DEFAULT_VLM_PRUNE_LEVERAGE_SUBSAMPLE_CAP,
    ) -> io.NodeOutput:
        return io.NodeOutput(patch_vlm_token_pruner(
            clip,
            mode=mode,
            keep_ratio=keep_ratio,
            detail_threshold=detail_threshold,
            motion_threshold=motion_threshold,
            min_keep_tokens=min_keep_tokens,
            apply_to_images=apply_to_images,
            apply_to_video=apply_to_video,
            log_stats=log_stats,
            scoring_method=scoring_method,
            strip_formatting_filler=strip_formatting_filler,
            hybrid_novelty_weight=hybrid_novelty_weight,
            leverage_rank=leverage_rank,
            leverage_subsample_cap=leverage_subsample_cap,
        ))


class UC_Ideogram4DebannerPatch(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_Ideogram4DebannerPatch",
            display_name="Ideogram 4 Debanner Patch",
            category="advanced/model/patches",
            description="Applies a banner-removal fix on every step of this model. Use it only for the first part of sampling, then switch back to the original model.",
            inputs=[
                io.Model.Input("model", tooltip="Connect the Ideogram 4 model to apply the banner-removal fix to."),
                io.Float.Input("strength", default=0.6, min=0.0, max=2.0, step=0.01, tooltip="How strongly to apply the banner-removal fix. Default 0.6 is a balanced start; raise if banners remain or lower if image quality shifts."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="Model with the banner-removal fix applied. Use for the first part of sampling.")],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, strength) -> io.NodeOutput:
        if strength == 0.0:
            return io.NodeOutput(model)
        return io.NodeOutput(patch_ideogram4_debanner(model, strength))


class UC_Krea2NAG(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_Krea2NAG",
            display_name="Krea2 Normalized Attention Guidance",
            category="advanced/model/patches",
            description="Lets negative prompts work on Krea2 even with guidance set to 1.0, pushing images away from unwanted things.",
            inputs=[
                io.Model.Input("model", tooltip="Krea2 model to guide. Connect the output to your sampler with CFG set to 1.0."),
                io.Float.Input("nag_scale", default=5.0, min=0.0, max=50.0, step=0.1, tooltip="How strongly to push away from the negative prompt. Higher values remove unwanted elements more aggressively; 1.0 or lower turns guidance off."),
                io.Float.Input("nag_tau", default=2.5, min=1.0, max=10.0, step=0.01, tooltip="Safety limit that prevents strong guidance from causing color burn or visual artifacts. Lower values keep the image safer; higher values allow stronger changes."),
                io.Float.Input("nag_alpha", default=0.25, min=0.0, max=1.0, step=0.01, tooltip="How much of the guided result is blended into the original image features. 0.25 keeps natural Krea2 quality while applying negative guidance; 0.0 turns guidance off."),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="Point in sampling where negative guidance begins (0.0 starts from the very first step)."),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="Point in sampling where negative guidance stops. Lowering this (for example to 0.5) speeds up generation while keeping most of the negative prompt effect."),
                io.Conditioning.Input("nag_negative", optional=True, tooltip="Optional negative prompt conditioning. Leave disconnected to automatically use the negative input on your sampler."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="Krea2 model with Normalized Attention Guidance enabled.")],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, nag_scale: float = 5.0, nag_tau: float = 2.5, nag_alpha: float = 0.25, start_percent: float = 0.0, end_percent: float = 1.0, nag_negative=None) -> io.NodeOutput:
        if nag_alpha == 0.0 or nag_scale <= 1.0 or start_percent >= end_percent:
            return io.NodeOutput(model)
        return io.NodeOutput(patch_krea2_nag_model(model=model, nag_scale=nag_scale, nag_tau=nag_tau, nag_alpha=nag_alpha, start_percent=start_percent, end_percent=end_percent, nag_negative=nag_negative))


class UC_MiniMaxH3PDDAcc(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3PDDAcc",
            display_name="MiniMax H3 PDD Acc (Experimental)",
            category="advanced/model/patches",
            description=("Speeds up MiniMax H3 so it finishes in 4–8 steps. Connect the sigmas output to your sampler and use the Euler sampler."),
            inputs=[
                io.Model.Input("model", tooltip="Connect the MiniMax H3 model to speed up."),
                io.Combo.Input(
                    "pdd_lora",
                    options=folder_paths.get_filename_list("loras"),
                    tooltip=("Pick the speed-up file matching your MiniMax H3 model: FL2VA for first/last-frame videos, or Ref2VA for reference-image videos."),
                ),
                io.Combo.Input("nfe", options=["8", "7", "6", "5", "4"], default="8", tooltip=("How many steps to run: 8 gives the best quality, 5–7 are balanced, and 4 is fastest. You can add 1 extra step if using cache. Connect this node's sigmas output.")),
                io.String.Input("partition", default="", tooltip=("Advanced custom sampling schedule. Leave empty for the selected step count; otherwise enter comma-separated groups of 4 or 8 that total 32.")),
                io.Float.Input("lora_strength", default=1.0, min=-2.0, max=2.0, step=0.01, tooltip=("Strength of the PDD changes inside the model. Keep 1.0 for the intended result; lower values weaken acceleration tuning and higher values may distort output.")),
                io.Float.Input("head_strength", default=1.0, min=0.0, max=2.0, step=0.01, tooltip=("Strength of the PDD output correction. Keep 1.0 for the intended result; lower values blend toward the original model output.")),
                io.Combo.Input("on_off_grid", options=["error", "clamp"], default="error", tooltip=("Error stops sampling when the sampler uses unsupported steps. Clamp forces the nearest supported step but can reduce quality.")),
            ],
            outputs=[
                io.Model.Output("model", display_name="model", tooltip="Sped-up MiniMax H3 model. Connect to your sampler."),
                io.Sigmas.Output("sigmas", display_name="sigmas", tooltip="Step schedule made for this speed-up. Connect to your sampler's sigmas input."),
            ],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, pdd_lora: str, nfe: str, partition: str, lora_strength: float, head_strength: float, on_off_grid: str) -> io.NodeOutput:
        patched, sigmas = patch_minimax_h3_pdd_model(model, pdd_lora, int(nfe), partition, lora_strength, head_strength, on_off_grid)
        return io.NodeOutput(patched, sigmas)


class UC_MiniMaxH3Cache(io.ComfyNode):
    """Apply the MiniMax H3 whole-block-stack cache to a cloned model patcher.

    Implementation invariant: Core runs the complete H3 block stack in
    ``MiniMaxH3Model._run_blocks`` but exposes only per-block replacements. The cache
    wraps that one method through ``ModelPatcher.add_object_patch`` and calls Core's
    own ``_run_blocks`` inside it, so Core ``_forward`` (masks, PDD grids, final layer),
    block replacements and prefetch stay Core's. Core installs the patch only while
    the output clone is patched and restores the original bound method when
    unpatching; this is not a global class monkey-patch.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3Cache",
            display_name="MiniMax H3 Cache",
            category="advanced/model/patches",
            description=("Speeds up MiniMax H3 by reusing work between similar steps without changing other models."),
            inputs=[
                io.Model.Input("model", tooltip="Connect the MiniMax H3 model you want to speed up with caching."),
                io.Float.Input("reuse_threshold", default=0.05, min=0.0, max=1.0, step=0.01, tooltip=("How much change is allowed before the model stops reusing the previous step. Higher values skip more steps for speed but can soften detail.")),
                io.Float.Input("start_percent", default=0.15, min=0.0, max=1.0, step=0.01, tooltip="When caching turns on (0.0 = first step, 1.0 = last step). Default 0.15 protects early layout and motion."),
                io.Float.Input("end_percent", default=0.90, min=0.0, max=1.0, step=0.01, tooltip="When caching turns off (0.0 = first step, 1.0 = last step). Default 0.90 protects final fine details."),
                io.Int.Input("max_steps", default=2, min=1, max=10, step=1, tooltip="Most steps in a row that can reuse cached work before running a fresh full step."),
                io.Combo.Input("device", options=["auto", "cuda", "cpu"], default="auto", tooltip=("Where to store saved step data: 'auto' keeps it with the model, 'cuda' keeps it in GPU memory, and 'cpu' moves it to system RAM to save GPU memory.")),
                io.Boolean.Input("verbose", default=False, tooltip="Print per-step cache decisions and a final skip summary."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="MiniMax H3 model with step caching turned on. Connect to your sampler.")],
        )

    @classmethod
    def execute(cls, model, reuse_threshold: float, start_percent: float, end_percent: float, max_steps: int, device: str, verbose: bool) -> io.NodeOutput:
        return io.NodeOutput(patch_minimax_h3_cache_model(model=model, reuse_threshold=reuse_threshold, start_percent=start_percent, end_percent=end_percent, max_steps=max_steps, device=device, verbose=verbose))


class UC_MiniMaxH3DiffusionCache(io.ComfyNode):
    """Applies a diffusion-aware residual cache to a cloned MiniMax H3 model.

    Unlike loop-counter caching which counts arbitrary step indices, this node
    anchors cache reuse directly to physical diffusion noise phases (sigma).
    This ensures identical, predictable caching behavior regardless of whether
    a normal, karras, exponential, or custom scheduler is selected.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3DiffusionCache",
            display_name="MiniMax H3 Diffusion-Aware Cache",
            category="advanced/model/patches",
            description=("Speeds up MiniMax H3 by reusing work between similar steps based on how much noise is left rather than step numbers."),
            inputs=[
                io.Model.Input("model", tooltip="Connect the MiniMax H3 model you want to speed up with caching."),
                io.Combo.Input(
                    "preset",
                    options=["balanced", "high_fidelity", "high_speed", "custom"],
                    default="balanced",
                    tooltip=("Pick a speed preset: 'balanced' (~1.5x faster with almost no quality drop), 'high_fidelity' (safest quality), 'high_speed' (~2x faster), or 'custom' to set the noise limits yourself."),
                ),
                io.Float.Input(
                    "composition_cutoff",
                    default=0.75,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=("How low the noise must drop (0.0 = clean, 1.0 = full noise) before caching starts. Keep at 0.80 or lower so early layout and motion stay clean. Only used in 'custom' mode."),
                ),
                io.Float.Input(
                    "detail_protection",
                    default=0.15,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=("Noise level (0.0 = clean, 1.0 = full noise) where caching stops so fine textures and crisp sounds finish cleanly. Only used in 'custom' mode."),
                ),
                io.Float.Input(
                    "drift_tolerance",
                    default=1.0,
                    min=0.1,
                    max=5.0,
                    step=0.1,
                    tooltip=("How picky caching is about changes (1.0 = normal). Lower values run more fresh steps during fast motion; higher values skip more steps in calm scenes."),
                ),
                io.Float.Input(
                    "max_noise_span",
                    default=0.20,
                    min=0.01,
                    max=0.60,
                    step=0.01,
                    tooltip=("Maximum noise drop allowed before forcing a fresh full step. Automatically adjusts for short or long step counts. Only used in 'custom' mode."),
                ),
                io.Combo.Input(
                    "device",
                    options=["auto", "cuda", "cpu"],
                    default="auto",
                    tooltip=("Where to store saved step data: 'auto' keeps it with the model, 'cuda' uses GPU memory, and 'cpu' moves it to system RAM to save GPU memory."),
                ),
                io.Boolean.Input("verbose", default=False, tooltip="Print step-by-step caching decisions, noise levels, and total speed-up in the console log."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="MiniMax H3 model with noise-based caching turned on. Connect to your sampler.")],
        )

    @classmethod
    def execute(cls, model, preset: str, composition_cutoff: float, detail_protection: float, drift_tolerance: float, max_noise_span: float, device: str, verbose: bool) -> io.NodeOutput:
        return io.NodeOutput(patch_minimax_h3_diffusion_cache_model(model=model, preset=preset, composition_cutoff=composition_cutoff, detail_protection=detail_protection, drift_tolerance=drift_tolerance, max_noise_span=max_noise_span, device=device, verbose=verbose))


class UC_MOSSImageEditPatcher(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MOSSImageEditPatcher",
            display_name="MOSS-Image Edit Patcher",
            category="advanced/model/patches",
            description=("Sets up a MOSS-Image model for editing with a reference image, copying a character or style, or painting inside a mask."),
            inputs=[
                io.Model.Input("model", tooltip="MOSS-Image diffusion model to configure for reference-guided image editing. Connect the output to your sampler."),
                io.Combo.Input(
                    "preset",
                    options=list(MOSS_IMAGE_EDIT_PRESETS.keys()),
                    default="balanced_edit",
                    tooltip=("Pick an edit style: 'balanced_edit' mixes prompt changes with reference look; 'preserve_structure' locks layout tightly; 'subject_reference' moves a subject into a new scene; 'style_reference' copies colors and look; 'inpaint_only' edits only inside the mask."),
                ),
                io.Float.Input(
                    "strength",
                    default=0.65,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip=("How strongly the reference image influences the result. Default 0.65 balances your prompt and the reference; raise for closer look and texture, or set to 0.0 to turn off."),
                ),
                io.Float.Input(
                    "structure_retention",
                    default=0.50,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip=("How tightly to keep the reference image's layout, pose, and background. Default 0.50 allows clothing or object edits; raise to 1.0 to lock layout, or set to 0.0 for a totally new pose."),
                ),
                io.Boolean.Input("uncond_skip_layer_22", default=True, tooltip=("Skips one middle layer during the negative prompt pass for sharper results without slowing sampling down. Turn off to run every layer.")),
                io.Latent.Input(
                    "reference_latent",
                    optional=True,
                    tooltip=("Optional VAE-encoded reference or source image latent (encoded with the Flux 2 VAE). You can also attach reference images to conditioning with ReferenceLatent or Advanced Visual Conditioning Encode, or pass the encoded image directly into your sampler's latent_image input at denoise 1.0."),
                ),
                io.Mask.Input("mask", optional=True, tooltip=("Optional edit mask where white (1.0) marks regions to edit according to the prompt and black (0.0) preserves the reference image. Leave disconnected to edit across the full image.")),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="MOSS-Image model configured for reference-guided image editing.")],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, preset: str = "balanced_edit", strength: float = 0.65, structure_retention: float = 0.50, uncond_skip_layer_22: bool = True, reference_latent=None, mask=None, **kwargs) -> io.NodeOutput:
        return io.NodeOutput(patch_moss_image_edit_model(model=model, preset=preset, strength=strength, structure_retention=structure_retention, uncond_skip_layer_22=uncond_skip_layer_22, reference_latent=reference_latent, mask=mask, **kwargs))


class UC_Krea2EditPatcher(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_Krea2EditPatcher",
            display_name="Krea2 Edit Patcher",
            category="advanced/model/patches",
            description="Sets up a Krea2 model for editing images, copying characters, and combining scenes using reference images.",
            inputs=[
                io.Model.Input("model", tooltip="Krea2 model to configure for reference-guided editing. Connect the output to your sampler."),
                io.Latent.Input("reference_latent", optional=True, tooltip="Optional primary reference latent (subject or scene image)."),
                io.Latent.Input("reference_latent_b", optional=True, tooltip="Optional secondary reference latent (subject photo in two-image composition)."),
                io.Image.Input("source_image", optional=True, tooltip="Optional main source image. When a VAE is connected, it is prepared once upfront to avoid GPU memory slowdowns during sampling."),
                io.Image.Input("source_image_b", optional=True, tooltip="Optional secondary source image."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE for pre-encoding source images cleanly before sampling begins."),
                io.Float.Input("ref_boost", default=1.0, min=0.0, max=20.0, step=0.05, tooltip="How strongly to copy the look and likeness of the main reference image (1.0 = normal; higher = stronger match)."),
                io.Float.Input("ref_boost_a", default=1.0, min=0.0, max=20.0, step=0.05, tooltip="How strongly to copy the scene reference in two-image edits (1.0 = normal; higher = stronger match)."),
                io.Combo.Input(
                    "boost_mode",
                    options=list(KREA2_EDIT_BOOST_MODES),
                    default="Fast / Key Scaling (FlashAttention)",
                    tooltip="How to boost the reference: 'Fast / Key Scaling' is faster and uses less memory while working with fast attention add-ons; 'Exact / Logit Bias' matches training more closely.",
                ),
                io.Combo.Input("ref_position", options=list(KREA2_EDIT_ROPE_POSITIONS), default="aligned (trained)", tooltip="Where the main reference lines up with the output: 'aligned' matches the canvas layout; 'beside' places it to the side for new poses; 'bag of features' ignores layout and keeps only look and style."),
                io.Combo.Input("ref_position_a", options=list(KREA2_EDIT_ROPE_POSITIONS), default="aligned (trained)", tooltip="Where the scene reference lines up with the output in two-image edits."),
                io.Combo.Input("fit_mode", options=["fit", "crop"], default="fit", tooltip="How source images adjust to match the output shape before generating: 'fit' keeps the whole image; 'crop' fills the frame and trims edges."),
                io.Int.Input("target_width", default=1024, min=64, max=4096, step=16, tooltip="Target generation width in pixels (used for pre-sampling image fitting)."),
                io.Int.Input("target_height", default=1024, min=64, max=4096, step=16, tooltip="Target generation height in pixels."),
                io.Boolean.Input("cache_text_fusion", default=True, tooltip="Saves repeated prompt work after the first step so the rest of the run finishes faster with the same result."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="Krea2 model configured for reference-guided editing.")],
            is_experimental=True,
        )

    @classmethod
    def execute(
        cls,
        model,
        reference_latent=None,
        reference_latent_b=None,
        source_image=None,
        source_image_b=None,
        vae=None,
        ref_boost: float = 1.0,
        ref_boost_a: float = 1.0,
        boost_mode: str = "Fast / Key Scaling (FlashAttention)",
        ref_position: str = "aligned (trained)",
        ref_position_a: str = "aligned (trained)",
        fit_mode: str = "fit",
        target_width: int = 1024,
        target_height: int = 1024,
        cache_text_fusion: bool = True,
        **kwargs,
    ) -> io.NodeOutput:
        return io.NodeOutput(patch_krea2_edit_model(
            model=model,
            reference_latent=reference_latent,
            reference_latent_b=reference_latent_b,
            source_image=source_image,
            source_image_b=source_image_b,
            vae=vae,
            ref_boost=ref_boost,
            ref_boost_a=ref_boost_a,
            boost_mode=boost_mode,
            ref_position=ref_position,
            ref_position_a=ref_position_a,
            fit_mode=fit_mode,
            target_width=target_width,
            target_height=target_height,
            cache_text_fusion=cache_text_fusion,
            **kwargs,
        ))


class UC_MiniMaxH3ContextPatcher(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3ContextPatcher",
            display_name="MiniMax H3 Context Patcher",
            category="advanced/model/patches",
            description="Lets MiniMax H3 generate longer videos by working in overlapping time windows, with options to carry motion smoothly across windows.",
            search_aliases=["minimax context", "h3 context windows", "context patcher", "sliding window", "long video patcher"],
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model to configure with sliding temporal context windows."),
                io.Int.Input(
                    "context_length",
                    default=124,
                    min=22,
                    max=H3_CONTEXT_MAX_FRAMES,
                    step=17,
                    tooltip="Number of video frames processed in each window (snaps up to MiniMax H3's valid frame sizes). Default 124 (~5.2s) fits typical GPU memory; raise for smoother long scenes or lower to save memory.",
                ),
                io.Int.Input(
                    "context_overlap",
                    default=5,
                    min=5,
                    max=H3_CONTEXT_MAX_FRAMES,
                    step=17,
                    tooltip="Number of video frames shared between neighboring windows (snaps to valid MiniMax H3 sizes). Default 5 works best for timed prompts; raise to 22 for smoother blending on looser prompts.",
                ),
                io.Combo.Input(
                    "fuse_method",
                    options=list(H3_CONTEXT_FUSE_METHODS),
                    default="pyramid",
                    advanced=True,
                    tooltip="How overlapping window predictions are blended. Pyramid (default) tapers window edges smoothly; relative weights by distance from boundaries; overlap-linear ramps only the overlap zone; flat averages evenly.",
                ),
                io.Int.Input(
                    "sequential_steps",
                    default=0,
                    min=0,
                    max=10000,
                    optional=True,
                    tooltip="Early denoising steps run window-by-window in sequence before switching to joint overlapping windows. Each window continues from the previous window's carried tail for stronger long-shot continuity and replaces FreeNoise when above 0. Default 0 samples every step jointly.",
                ),
                io.Int.Input(
                    "carry_frames",
                    default=5,
                    min=5,
                    max=H3_CONTEXT_MAX_FRAMES,
                    step=17,
                    optional=True,
                    advanced=True,
                    tooltip="Frames at the end of the previous window locked in place during sequential warmup (snaps to valid sizes). Default 5 (~0.2s) keeps the join steady while letting nearby frames blend.",
                ),
                io.Boolean.Input("freenoise", default=True, optional=True, advanced=True, tooltip="Shuffles initial noise across sliding windows so longer clips avoid repeating motion patterns. Leave enabled (default) for joint sampling; ignored automatically when sequential_steps is above 0."),
                io.Boolean.Input("split_conds_to_windows", default=False, optional=True, advanced=True, tooltip="Sends combined prompts (from ConditioningCombine) to each window in order. Leave off to use the same prompt across the whole video."),
                io.Boolean.Input("slice_ref_video", default=True, optional=True, advanced=True, tooltip="Slices full-length reference videos (matching the target clip duration) and their audio per window instead of passing the entire reference clip into every window. Leave enabled (default) for video-to-video and upscaling; disable to keep full reference clips in every window."),
                io.Boolean.Input("enabled", default=True, optional=True, advanced=True, tooltip="Enables sliding context window patching. Turn off to pass the model through untouched and evaluate the full clip in one pass."),
                MiniMaxH3ContextConfigType.Input("context_config", optional=True, tooltip="Optional settings from H3 Timeline Window Splitter. When connected, it shares window length, overlap, and prompt-splitting settings so both nodes stay matched."),
            ],
            outputs=[
                io.Model.Output("model", display_name="model", tooltip="MiniMax H3 model set up for overlapping window generation. Connect to your next model node or sampler."),
                MiniMaxH3ContextConfigType.Output(
                    "context_config",
                    display_name="context_config",
                    tooltip="Connect directly to the MiniMax H3 encoder's context_config input so one full-length latent (longer than context_length) gets per-window prompts automatically. Do not chain through Timeline Window Splitter's window_lengths when using Context Patcher.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, context_length=124, context_overlap=5, fuse_method="pyramid", sequential_steps=0, carry_frames=5, freenoise=True, split_conds_to_windows=False, slice_ref_video=True, enabled=True, context_config=None) -> io.NodeOutput:
        eff_enabled = bool(enabled)
        eff_len = context_length
        eff_ov = context_overlap
        eff_rezero = True
        eff_anchors = True
        eff_min_seg_ov = 0.25
        eff_prune = False
        eff_segments = None
        eff_tail = None
        eff_trim = None
        if isinstance(context_config, dict):
            eff_enabled = eff_enabled and bool(context_config.get("enabled", True))
            eff_len = context_config.get("context_length", context_length)
            eff_ov = context_config.get("context_overlap", context_overlap)
            eff_rezero = bool(context_config.get("rezero_timestamps", True))
            eff_anchors = bool(context_config.get("preserve_subject_anchors", True))
            eff_min_seg_ov = float(context_config.get("min_segment_overlap_seconds", 0.25))
            eff_prune = bool(context_config.get("prune_summary_prose", False))
            eff_segments = context_config.get("segment_lengths")
            eff_tail = context_config.get("tail_frames")
            eff_trim = context_config.get("trim_trailing_frames")
        patched = patch_minimax_h3_context_windows(
            model=model,
            context_length=eff_len,
            context_overlap=eff_ov,
            fuse_method=fuse_method,
            freenoise=freenoise,
            split_conds_to_windows=split_conds_to_windows,
            sequential_steps=sequential_steps,
            carry_frames=carry_frames,
            slice_ref_video=slice_ref_video,
            enabled=eff_enabled,
            segment_lengths=eff_segments,
            tail_frames=eff_tail,
            trim_trailing_frames=eff_trim,
        )
        out_config = build_minimax_h3_context_config(
            context_length=eff_len,
            context_overlap=eff_ov,
            fuse_method=fuse_method,
            freenoise=freenoise,
            split_conds_to_windows=split_conds_to_windows,
            sequential_steps=sequential_steps,
            carry_frames=carry_frames,
            slice_ref_video=slice_ref_video,
            enabled=eff_enabled,
            rezero_timestamps=eff_rezero,
            preserve_subject_anchors=eff_anchors,
            min_segment_overlap_seconds=eff_min_seg_ov,
            prune_summary_prose=eff_prune,
            segment_lengths=eff_segments,
            tail_frames=eff_tail,
            trim_trailing_frames=eff_trim,
        )
        return io.NodeOutput(patched, out_config)


class UC_MiniMaxH3SpatialTilePatcher(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3SpatialTilePatcher",
            display_name="MiniMax H3 Spatial Tile Patcher",
            category="advanced/model/patches",
            description="Splits each video frame into overlapping tiles during generation so high-resolution MiniMax H3 runs fit in GPU memory without visible seams.",
            search_aliases=["minimax spatial tiles", "h3 tiled diffusion", "spatial tile patcher", "mmh3 split upscale", "h3 hires patcher"],
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model to patch with per-step 2D spatial tiling. Can be stacked directly with MiniMax H3 Context Patcher, Unified Attention Patcher, and MiniMax H3 Cache."),
                io.Int.Input("tile_width", default=768, min=128, max=16384, step=32, tooltip="Maximum width of each tile in pixels (rounded to multiples of 32). If the video already fits inside one tile, no splitting happens."),
                io.Int.Input("tile_height", default=768, min=128, max=16384, step=32, tooltip="Maximum height of each tile in pixels (rounded to multiples of 32). Lower to 512 to save GPU memory; raise to 960 or 1024 for fewer, faster tiles."),
                io.Float.Input("overlap_ratio", default=0.25, min=0.05, max=0.75, step=0.05, tooltip="Fraction of each tile shared with neighboring tiles and blended at every denoising step (0.25 shares 25% of tile width and height for seamless borders)."),
                io.Int.Input("min_tile_size", default=256, min=0, max=16384, step=32, tooltip="Minimum edge-tile width or height in pixels so narrow remainder strips are pulled inward instead of evaluated as tiny slivers (0 disables)."),
                io.Combo.Input("blend_profile", options=list(H3_SPATIAL_BLEND_PROFILES), default="cosine", optional=True, advanced=True, tooltip="How overlapping tile edges blend together: 'cosine' uses a smooth fade; 'pyramid' uses a straight even fade."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="Spatially tiled MiniMax H3 model ready for BasicGuider, CFGGuider, SamplerCustomAdvanced, or MiniMax H3 Clip Continuation Sampler.")],
        )

    @classmethod
    def execute(cls, model, tile_width: int = 768, tile_height: int = 768, overlap_ratio: float = 0.25, min_tile_size: int = 256, blend_profile: str = "cosine") -> io.NodeOutput:
        patched = patch_minimax_h3_spatial_tiles(model=model, tile_width=tile_width, tile_height=tile_height, overlap_ratio=overlap_ratio, min_tile_size=min_tile_size, blend_profile=blend_profile)
        return io.NodeOutput(patched)


class UC_MiniMaxH3RefTokenPruner(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3RefTokenPruner",
            display_name="MiniMax H3 Reference Token Pruner",
            category="advanced/model/patches",
            description="Makes MiniMax H3 skip still, unchanged, or plain areas of a reference video during generation for faster speed and lower GPU memory. Use with ref_token_pruning on H3 Video Configurator.",
            search_aliases=["minimax ref prune", "h3 token pruning", "ref2va prune", "reference compression"],
            inputs=[
                io.Model.Input("model", tooltip="Your MiniMax H3 model. Connect this in your model chain alongside LoRA loaders, Context Patcher, Unified Attention Patcher, or MiniMax H3 Cache."),
                io.Boolean.Input("enabled", default=True, optional=True, advanced=True, tooltip="On (default): skip unused parts of the reference video for faster speed and lower GPU memory. Off: bypass this node with no change."),
            ],
            outputs=[
                io.Model.Output("model", display_name="model", tooltip="MiniMax H3 model ready to skip unused reference video parts. Connect to your sampler or next model node."),
            ],
        )

    @classmethod
    def execute(cls, model, enabled: bool = True) -> io.NodeOutput:
        patched = patch_minimax_h3_ref_token_pruner(model=model, enabled=enabled)
        return io.NodeOutput(patched)


class UC_MiniMaxH3KeyframeUntil(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3KeyframeUntil",
            display_name="MiniMax H3 Keyframe Until",
            category="advanced/model/patches",
            description="Stops MiniMax H3 keyframe guidance (first frame, last frame, or pinned keyframes) after the early high-noise steps so later denoising steps follow your prompt and reference media more freely.",
            search_aliases=["minimax keyframe until", "h3 keyframe cutoff", "keyframe release", "keyframe schedule"],
            inputs=[
                io.Model.Input("model", tooltip="Your MiniMax H3 model. Place MiniMax H3 Keyframe Until after MiniMax H3 Radial Attention Config or MiniMax H3 Diffusion-Aware Cache in the model chain so it wraps outside them and strips keyframes before attention layouts and masks are built."),
                io.Float.Input("until", default=0.9, min=0.0, max=1.0, step=0.01, tooltip="Noise level below which keyframe guidance turns off (default 0.9 keeps keyframes active for the highest-noise early steps, then releases them). Lower values hold keyframes longer; 0.0 keeps keyframes active through the end, and 1.0 turns them off immediately."),
            ],
            outputs=[
                io.Model.Output("model", display_name="model", tooltip="MiniMax H3 model patched to release keyframe guidance below the chosen noise level. Connect to your sampler or next model node."),
            ],
        )

    @classmethod
    def execute(cls, model, until: float = 0.9) -> io.NodeOutput:
        patched = patch_minimax_h3_keyframe_until(model=model, until=until)
        return io.NodeOutput(patched)

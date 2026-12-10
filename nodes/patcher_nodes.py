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
    patch_minimax_h3_pdd_model,
    patch_minimax_h3_ref_token_pruner,
    patch_minimax_h3_spatial_tiles,
    patch_moss_image_edit_model,
    patch_unified_attention_model,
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
            description="Configures sparse radial attention for the target video rows of a MiniMax H3 model.",
            inputs=[
                io.Int.Input("dense_blocks", default=1, min=0, max=56, step=1, tooltip="Keep this many early transformer blocks unchanged. Higher values are safer but reduce the speed gain."),
                io.Int.Input("dense_start_steps", default=1, min=0, max=100, step=1, tooltip="Keep this many early sampling steps unchanged. Helps protect the initial composition."),
                io.Int.Input("dense_end_steps", default=1, min=0, max=100, step=1, tooltip="Keep this many final sampling steps unchanged. Helps protect finishing detail."),
                io.Combo.Input("block_size", options=[64, 128], default=128, tooltip="128 usually runs faster. 64 keeps a finer sparse-attention pattern."),
                io.Float.Input("decay_factor", default=0.2, min=0.0, max=1.0, step=0.1, tooltip="How much distant video frames stay connected. Lower is faster; higher keeps more temporal detail."),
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
            description="Configures block-selected sparse attention for MiniMax H3.",
            inputs=[
                io.Int.Input("minimum_sequence_length", default=8192, min=0, max=1000000, step=1024, tooltip="Sequences below this length keep the existing dense attention path."),
                io.String.Input("dense_steps", default="0", multiline=False, tooltip="Comma-separated zero-based sampling steps or inclusive ranges kept dense, for example 0,3-5."),
                io.Boolean.Input("protect_audio", default=True, tooltip="Keep text and audio token ranges in every sparse attention selection."),
                io.Boolean.Input("disable_fp16_accumulation", default=True, tooltip="Disable FP16 and BF16 reduced-precision matmul accumulation for this SLA sampling run."),
                io.Boolean.Input("stabilize_routing", default=False, tooltip="Bias near-cutoff routing toward the prior sampling step to reduce unstable motion detail."),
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
            description="Projects a Qwen3-VL 4B or 8B encoder into MiniMax H3's 32B conditioning space.",
            inputs=[io.Clip.Input("clip"), io.Combo.Input("projection", options=list_minimax_h3_projections(), tooltip=("Download one matching 4B or 8B .safetensors projection into ComfyUI/models/clip_projections. If none are listed, see README.md for model links and loader settings."))],
            outputs=[io.Clip.Output("clip")],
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
                    io.Boolean.Input("h3_memory_optimizations", default=False, tooltip="MiniMax H3 only. Reduces peak VRAM use during attention. Requires CUDA and a compatible SageAttention install."),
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
                        tooltip="Minimum sequence size before Spark-Attn runs. Default 0 always runs Spark-Attn without skipping. Raise to e.g. 12288 if you want short clips or small images to use dense_backend instead (roughly 4,000 tokens for a 1024x1024 image, 30,000+ for a 5s 768p video; check the console log for your run's exact token count).",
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
                        tooltip="MiniMax H3 only (safely ignored on other models). Controls which inputs stay at full quality instead of sparse speedup. exact_kv_and_rows (default) protects prompt, reference media, and audio in full; text_and_audio protects prompt and all audio in full while speeding up large reference images or reference videos alongside generated frames; exact_kv protects reference keys only; off disables protection for maximum speed.",
                    ),
                    io.Combo.Input(
                        "dense_backend",
                        options=list(SLA_DENSE_BACKENDS),
                        default="pytorch",
                        advanced=True,
                        tooltip="Attention engine used on full-quality steps or when Spark-Attn cannot run. pytorch (default) uses full-precision PyTorch attention so dense fallbacks never drop into quantized INT8 attention on pi-H3. Choose auto to use ComfyUI's global attention backend, or pick a faster backend explicitly.",
                    ),
                ],
            ),
            io.DynamicCombo.Option(
                key="Sparse / MiniMax H3 SLA",
                inputs=[
                    io.Float.Input("sparsity", default=0.9, min=0.0, max=0.95, step=0.05, tooltip="Fraction of ordinary key blocks skipped after protected media is retained."),
                    io.Combo.Input("block_size", options=[32, 64, 128], default=32, tooltip="Tokens represented by each SLA routing block. 128 uses 128-token query blocks and 64-token key blocks."),
                    io.Int.Input("dense_tail_steps", default=1, min=0, max=8, tooltip="Final sampler steps that keep dense attention for detail recovery."),
                    io.Combo.Input("protect_reference_media", options=list(SLA_REFERENCE_PROTECTION_MODES), default="Light", tooltip="Off keeps no visual-reference quota; Light keeps the reference SLA quota; Heavy Enforcement keeps every reference block."),
                    io.Combo.Input("dense_backend", options=list(SLA_DENSE_BACKENDS), default="comfy_kitchen", tooltip="Dense attention backend used for deliberate dense steps and SLA fallbacks."),
                    MiniMaxH3SlaAttentionConfigType.Input("minimax_h3_sla_config", display_name="sla_config", tooltip="Connect MiniMax H3 SLA Attention Config to override the documented defaults.", optional=True),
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
                io.DynamicCombo.Input("attention_mode", options=modes, display_name="attention_mode", tooltip="Choose how the model runs attention to speed up generation. ComfyKitchen uses ComfyUI's built-in fast attention; Sparse / Spark-Attn speeds up long video or image runs on supported CUDA or AMD ROCm GPUs without needing special model weights; other modes require their matching installed package."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="Model patched with the selected attention backend.")],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, attention_mode) -> io.NodeOutput:
        return io.NodeOutput(patch_unified_attention_model(model, attention_mode))


class UC_Ideogram4DebannerPatch(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_Ideogram4DebannerPatch",
            display_name="Ideogram 4 Debanner Patch",
            category="advanced/model/patches",
            description="Applies correction on every invocation of this patched model. Use it only for the first split-sigma segment, then continue with the original conditional model.",
            inputs=[io.Model.Input("model"), io.Float.Input("strength", default=0.6, min=0.0, max=2.0, step=0.01)],
            outputs=[io.Model.Output("model", display_name="model")],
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
            description="Enables negative prompts on Krea2 even at CFG 1.0 by steering attention away from unwanted concepts without breaking image quality.",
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
            description=("Applies a MiniMax H3 PDD Acc trunk LoRA and Core-managed step-conditioned output heads. Use the SIGMAS output with Euler."),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "pdd_lora",
                    options=folder_paths.get_filename_list("loras"),
                    tooltip=("Choose the PDD Acc file matching your MiniMax H3 model: FL2VA for first/last-frame generation or Ref2VA for reference-image generation. Download links and installation instructions are in README.md under MiniMax H3 PDD Acc models."),
                ),
                io.Combo.Input("nfe", options=["8", "7", "6", "5", "4"], default="8", tooltip=("Sampling steps: 8 gives the intended quality, 5-7 provide trained-envelope middle grounds, and 4 is fastest. An extra step can compensate when using cache. Use this node's sigmas output.")),
                io.String.Input("partition", default="", tooltip=("Advanced custom sampling schedule. Leave empty for the selected step count; otherwise enter comma-separated groups of 4 or 8 that total 32.")),
                io.Float.Input("lora_strength", default=1.0, min=-2.0, max=2.0, step=0.01, tooltip=("Strength of the PDD changes inside the model. Keep 1.0 for the intended result; lower values weaken acceleration tuning and higher values may distort output.")),
                io.Float.Input("head_strength", default=1.0, min=0.0, max=2.0, step=0.01, tooltip=("Strength of the PDD output correction. Keep 1.0 for the intended result; lower values blend toward the original model output.")),
                io.Combo.Input("on_off_grid", options=["error", "clamp"], default="error", tooltip=("Error stops sampling when the sampler uses unsupported steps. Clamp forces the nearest supported step but can reduce quality.")),
            ],
            outputs=[io.Model.Output("model", display_name="model"), io.Sigmas.Output("sigmas", display_name="sigmas")],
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
            description=("Applies an approximate block-stack residual cache to a cloned MiniMax H3 model without globally modifying the Core model class."),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("reuse_threshold", default=0.05, min=0.0, max=1.0, step=0.01, tooltip=("Maximum accumulated relative feature change allowed for reuse. Higher values skip more work and may reduce fidelity.")),
                io.Float.Input("start_percent", default=0.15, min=0.0, max=1.0, step=0.01, tooltip="Sampling progress at which cache reuse may begin."),
                io.Float.Input("end_percent", default=0.90, min=0.0, max=1.0, step=0.01, tooltip="Sampling progress after which cache reuse stops."),
                io.Int.Input("max_steps", default=2, min=1, max=10, step=1, tooltip="Maximum number of consecutive block-stack skips."),
                io.Combo.Input("device", options=["auto", "cuda", "cpu"], default="auto", tooltip=("auto keeps the residual with the model, cuda requires CUDA, and cpu offloads the cached residual.")),
                io.Boolean.Input("verbose", default=False, tooltip="Print per-step cache decisions and a final skip summary."),
            ],
            outputs=[io.Model.Output("model", display_name="model")],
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
            description=("Applies a scheduler-invariant residual cache to MiniMax H3 by coupling cache reuse directly to physical diffusion noise phases (sigma) instead of arbitrary step indices."),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "preset",
                    options=["balanced", "high_fidelity", "high_speed", "custom"],
                    default="balanced",
                    tooltip=("Physical diffusion profile presets.\n"
                             "• 'balanced' (Recommended): ~1.5x speedup with negligible perceptual loss; "
                             "caches during middle semantic formation (sigma 0.75 -> 0.15).\n"
                             "• 'high_fidelity': Restricts caching to deep mid-steps (sigma 0.65 -> 0.25) "
                             "with tight drift tolerance to protect subtle motion and textures.\n"
                             "• 'high_speed': Aggressive ~2.0x speedup caching across a wider window "
                             "(sigma 0.85 -> 0.10).\n"
                             "• 'custom': Unlocks the specific noise thresholds below."),
                ),
                io.Float.Input(
                    "composition_cutoff",
                    default=0.75,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=("Normalized noise level (0.0 = clean, 1.0 = pure noise) below which cache reuse may begin. "
                             "During early high-noise steps (> cutoff), the model establishes global composition, "
                             "character anatomy, and camera motion; keeping this at or below 0.80 prevents double "
                             "heads, anatomical warping, and motion jitter. Active in 'custom' preset."),
                ),
                io.Float.Input(
                    "detail_protection",
                    default=0.15,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=("Normalized noise level (0.0 = clean, 1.0 = pure noise) below which cache reuse stops. "
                             "During late low-noise steps (< protection), the model renders micro-textures, fine hair, "
                             "skin pores, and sharp audio transients; setting this above 0.10 prevents smearing and blurriness. "
                             "Setting to 0.0 caches until the very last step. Active in 'custom' preset."),
                ),
                io.Float.Input(
                    "drift_tolerance",
                    default=1.0,
                    min=0.1,
                    max=5.0,
                    step=0.1,
                    tooltip=("Sensitivity multiplier for feature drift (1.0 = standard calibrated tolerance). "
                             "Lower values (< 1.0) enforce strict feature matching, forcing fresh transformer runs "
                             "whenever fast motion or sudden visual changes occur. Higher values (> 1.0) permit more "
                             "skips in static or slow-motion scenes. Scales preset thresholds as well."),
                ),
                io.Float.Input(
                    "max_noise_span",
                    default=0.20,
                    min=0.01,
                    max=0.60,
                    step=0.01,
                    tooltip=("Maximum cumulative noise distance (delta-sigma fraction) the cache may skip consecutively "
                             "before forcing a full model refresh. Automatically adapts across step counts: on a 15-step "
                             "run it limits skips to 1-2 steps, while on a 50-step run it safely allows skipping 7-8 micro-steps. "
                             "Active in 'custom' preset."),
                ),
                io.Combo.Input(
                    "device",
                    options=["auto", "cuda", "cpu"],
                    default="auto",
                    tooltip=("Storage location for the cached block residual tensor.\n• 'auto': Keeps residual in VRAM alongside the model for maximum speed.\n• 'cuda': Requires CUDA VRAM.\n• 'cpu': Offloads residual to system RAM between steps to conserve VRAM (small transfer overhead)."),
                ),
                io.Boolean.Input("verbose", default=False, tooltip="Print detailed per-step cache decisions, physical noise values (sigma), and cumulative speedup to the console."),
            ],
            outputs=[io.Model.Output("model", display_name="model")],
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
            description=("Configures a MOSS-Image diffusion model for reference-guided image editing, character/style transfer, and masked inpainting using clean reference attention across all 42 transformer blocks and spatial structure retention."),
            inputs=[
                io.Model.Input("model", tooltip="MOSS-Image diffusion model to configure for reference-guided image editing. Connect the output to your sampler."),
                io.Combo.Input(
                    "preset",
                    options=list(MOSS_IMAGE_EDIT_PRESETS.keys()),
                    default="balanced_edit",
                    tooltip=("Editing profile. 'balanced_edit' combines prompt-driven edits with reference layout and appearance preservation; "
                             "'preserve_structure' locks pose, framing, and composition tightly to the reference image; "
                             "'subject_reference' transfers a reference character or object into a new pose or scene using the reference index axis; "
                             "'style_reference' transfers color palette and brushwork into a new composition; "
                             "and 'inpaint_only' edits inside a connected mask while keeping unmasked areas locked to the reference."),
                ),
                io.Float.Input(
                    "strength",
                    default=0.65,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip=("Overall reference guidance strength across the 42 transformer blocks. The default 0.65 balances prompt changes with reference details; raising it pulls stronger appearance and texture from the reference image, while 0.0 disables reference attention."),
                ),
                io.Float.Input(
                    "structure_retention",
                    default=0.50,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip=("How strongly the reference image's spatial layout, pose, and unedited background are preserved during the early composition steps. "
                             "The default 0.50 keeps the overall composition while allowing object or clothing edits; raise toward 1.0 to lock layout tightly, "
                             "or set to 0.0 when placing a reference subject into a completely new pose or scene."),
                ),
                io.Boolean.Input("uncond_skip_layer_22", default=True, tooltip=("Bypasses transformer block 22 on the negative prompt pass, matching OpenMOSS's recommended two-pass guidance setting for sharper structure without adding a third sampling pass. Turn off to run all blocks on the negative pass.")),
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
            description="Configures a Krea2 diffusion model for reference-guided image editing, character transfer, and scene composition using clean ModelPatcher object patches and comfy-kitchen kernel integration.",
            inputs=[
                io.Model.Input("model", tooltip="Krea2 model to configure for reference-guided editing. Connect the output to your sampler."),
                io.Latent.Input("reference_latent", optional=True, tooltip="Optional primary reference latent (subject or scene image)."),
                io.Latent.Input("reference_latent_b", optional=True, tooltip="Optional secondary reference latent (subject photo in two-image composition)."),
                io.Image.Input("source_image", optional=True, tooltip="Optional primary source image (pre-encoded at node execution time when VAE is connected, avoiding mid-sampling VRAM eviction)."),
                io.Image.Input("source_image_b", optional=True, tooltip="Optional secondary source image."),
                io.Vae.Input("vae", optional=True, tooltip="Optional VAE for pre-encoding source images cleanly before sampling begins."),
                io.Float.Input("ref_boost", default=1.0, min=0.0, max=20.0, step=0.05, tooltip="Reference attention fidelity dial for the primary/subject reference (1.0 = standard, >1.0 strengthens appearance and likeness)."),
                io.Float.Input("ref_boost_a", default=1.0, min=0.0, max=20.0, step=0.05, tooltip="Reference attention fidelity dial for the scene reference in two-image workflows (1.0 = standard)."),
                io.Combo.Input(
                    "boost_mode",
                    options=list(KREA2_EDIT_BOOST_MODES),
                    default="Fast / Key Scaling (FlashAttention)",
                    tooltip="Attention boosting method. 'Fast / Key Scaling' scales keys directly without an attention mask, keeping FlashAttention and SageAttention active with zero memory overhead. 'Exact / Logit Bias' reproduces training logit bias with session-cached masks.",
                ),
                io.Combo.Input("ref_position", options=list(KREA2_EDIT_ROPE_POSITIONS), default="aligned (trained)", tooltip="RoPE position space placement for the primary reference. 'aligned' pins onto the output layout; 'beside' shifts right of the canvas for flexible restaging; 'bag of features' collapses spatial coordinates."),
                io.Combo.Input("ref_position_a", options=list(KREA2_EDIT_ROPE_POSITIONS), default="aligned (trained)", tooltip="RoPE position space placement for the scene reference in two-image workflows."),
                io.Combo.Input("fit_mode", options=["fit", "crop"], default="fit", tooltip="How source images fit output aspect ratio in pixel space before sampling."),
                io.Int.Input("target_width", default=1024, min=64, max=4096, step=16, tooltip="Target generation width in pixels (used for pre-sampling image fitting)."),
                io.Int.Input("target_height", default=1024, min=64, max=4096, step=16, tooltip="Target generation height in pixels."),
                io.Boolean.Input("cache_text_fusion", default=True, tooltip="Caches invariant TextFusion transformer output on step 0 to eliminate redundant compute across remaining sampling steps."),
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
            description="Sets sliding temporal context windows for a MiniMax H3 model on its 17-frame chunk grid, with optional sequential carry-over warmup and per-window reference video slicing.",
            search_aliases=["minimax context", "h3 context windows", "context patcher", "sliding window", "long video patcher"],
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model to configure with sliding temporal context windows."),
                io.Int.Input(
                    "context_length",
                    default=124,
                    min=22,
                    max=H3_CONTEXT_MAX_FRAMES,
                    step=17,
                    tooltip="Number of real video frames evaluated per sliding window (17n + 5 grid; intermediate values snap up automatically). Default 124 (~5.2s) fits typical GPU memory; raise for longer temporal coherence on higher-VRAM GPUs or lower to reduce memory use.",
                ),
                io.Int.Input(
                    "context_overlap",
                    default=5,
                    min=5,
                    max=H3_CONTEXT_MAX_FRAMES,
                    step=17,
                    tooltip="Number of real video frames shared between adjacent windows (17n + 5 grid; capped below context_length). Default 5 is ideal for precisely timed prompts and video references with minimal quality loss; raise to 22 for looser prompts without tight timing control.",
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
                    tooltip="Real frames at the end of the previous window held fixed during sequential steps (17n + 5 grid; values at or above context_overlap hold the full overlap). Default 5 (~0.2s) anchors the boundary while letting the rest of the overlap adapt.",
                ),
                io.Boolean.Input("freenoise", default=True, optional=True, advanced=True, tooltip="Shuffles initial noise across sliding windows so longer clips avoid repeating motion patterns. Leave enabled (default) for joint sampling; ignored automatically when sequential_steps is above 0."),
                io.Boolean.Input("split_conds_to_windows", default=False, optional=True, advanced=True, tooltip="Routes combined regional conditionings (from ConditioningCombine) to matching windows in sequence. Leave disabled (default) to apply the same prompt across every window."),
                io.Boolean.Input("slice_ref_video", default=True, optional=True, advanced=True, tooltip="Slices full-length reference videos (matching the target clip duration) and their audio per window instead of passing the entire reference clip into every window. Leave enabled (default) for video-to-video and upscaling; disable to keep full reference clips in every window."),
                io.Boolean.Input("enabled", default=True, optional=True, advanced=True, tooltip="Enables sliding context window patching. Turn off to pass the model through untouched and evaluate the full clip in one pass."),
                MiniMaxH3ContextConfigType.Input("context_config", optional=True, tooltip="Optional splitting configuration from H3 Timeline Window Splitter. When connected, inherits chunk_frames, chunk_overlap, and prompt-slicing options so model windowing and encoder prompt slicing stay synchronized."),
            ],
            outputs=[
                io.Model.Output("model", display_name="model", tooltip="MiniMax H3 model configured for sliding context window sampling, ready to connect to downstream patchers, guiders, or samplers."),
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
            description="Patches a MiniMax H3 model to evaluate overlapping 2D spatial tiles at every denoising step, preventing out-of-memory errors during high-resolution refinement without tile seams or color drift.",
            search_aliases=["minimax spatial tiles", "h3 tiled diffusion", "spatial tile patcher", "mmh3 split upscale", "h3 hires patcher"],
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model to patch with per-step 2D spatial tiling. Can be stacked directly with MiniMax H3 Context Patcher, Unified Attention Patcher, and MiniMax H3 Cache."),
                io.Int.Input("tile_width", default=768, min=128, max=16384, step=32, tooltip="Maximum spatial tile width in pixels evaluated per pass (snapped to 32-pixel multiples). If the video is already at or below tile_width x tile_height, no tiling overhead is added."),
                io.Int.Input("tile_height", default=768, min=128, max=16384, step=32, tooltip="Maximum spatial tile height in pixels evaluated per pass (snapped to 32-pixel multiples). Lower to 512 on tighter VRAM; raise to 960 or 1024 to run fewer tiles per step."),
                io.Float.Input("overlap_ratio", default=0.25, min=0.05, max=0.75, step=0.05, tooltip="Fraction of each tile shared with neighboring tiles and blended at every denoising step (0.25 shares 25% of tile width and height for seamless borders)."),
                io.Int.Input("min_tile_size", default=256, min=0, max=16384, step=32, tooltip="Minimum edge-tile width or height in pixels so narrow remainder strips are pulled inward instead of evaluated as tiny slivers (0 disables)."),
                io.Combo.Input("blend_profile", options=list(H3_SPATIAL_BLEND_PROFILES), default="cosine", optional=True, advanced=True, tooltip="Spatial overlap weighting curve: cosine uses a smooth raised-cosine blend across shared borders; pyramid uses a linear ramp."),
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

import logging

from comfy_api.latest import io

from ..helpers.minimax_h3_response_schema_helpers import MINIMAX_H3_AUDIO_MODES, build_minimax_h3_response_schema, collect_minimax_h3_vlm_presets, project_h3_instruction_for_json_schema, resolve_minimax_h3_preset_settings
from ..helpers.minimax_h3_timeline_helpers import H3_STRADDLING_SPEECH_MODES, H3_TIMELINE_MODES, MINIMAX_H3_CONTEXT_CONFIG_TYPE, format_h3_window_preview_markdown, slice_h3_timeline_prompt_for_windows
from ..helpers.patcher_helpers import build_minimax_h3_context_config
from ..minimax_h3_vlm_experimental_presets import minimax_h3_system_instructions_vlm_experimental
from ..minimax_h3_vlm_presets import minimax_h3_system_instructions_vlm, minimax_h3_vlm_jailbreak_prefix, minimax_h3_vlm_jailbreak_suffix
from ..vlm_local_presets import local_system_instructions_vlm
from ..vlm_motion_local_presets import motion_local_system_instructions_vlm
from ..vlm_motion_presets import motion_system_instructions_vlm
from ..vlm_presets import additional_instructions_vlm, system_instructions_vlm
from .vlm_nodes import ResponseSchema

MiniMaxH3CoordinatorConfig = io.Custom("MINIMAX_H3_COORDINATOR_CONFIG")
MiniMaxH3ContextConfig = io.Custom(MINIMAX_H3_CONTEXT_CONFIG_TYPE)


class UC_MiniMaxH3VLMSysInstrPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        return minimax_h3_system_instructions_vlm

    @classmethod
    def define_schema(cls):
        options = list(cls.get_presets())
        return io.Schema(
            node_id="UC_MiniMaxH3VLMSysInstrPresets",
            display_name="MiniMax H3 VLM System Instruction Presets",
            category="advanced/text",
            inputs=[io.Combo.Input("preset", display_name="minimax_h3_vlm_system_instruction_preset", options=options, default=options[0] if options else "", tooltip="Pick a ready-made MiniMax H3 instruction preset for the vision/text model.")],
            outputs=[io.String.Output(display_name="system_instruction", tooltip="The selected instruction text to guide the vision/text model.")],
        )

    @classmethod
    def execute(cls, preset) -> io.NodeOutput:
        return io.NodeOutput(cls.get_presets().get(preset, ""))


class UC_MiniMaxH3VLMSysInstrAdvPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        return minimax_h3_system_instructions_vlm

    @classmethod
    def define_schema(cls):
        options = list(cls.get_presets())
        return io.Schema(
            node_id="UC_MiniMaxH3VLMSysInstrAdvPresets",
            display_name="MiniMax H3 VLM System Instruction Advanced Presets",
            category="advanced/text",
            inputs=[
                io.Combo.Input("preset", display_name="minimax_h3_vlm_system_instruction_advanced_preset", options=options, default=options[0] if options else "", tooltip="Pick a ready-made MiniMax H3 instruction preset."),
                io.String.Input("system_query", multiline=True, default="", tooltip="Optional extra must-follow rules added to the preset instruction."),
                io.String.Input("user_query", multiline=True, default="", tooltip="Optional extra request details added to the preset instruction."),
                io.Boolean.Input("jailbreak", default=False, tooltip="When on, adds extra wording before and after the instruction to reduce unnecessary refusals."),
                io.String.Input("system_query_additional", multiline=True, default="", tooltip="Extra optional must-follow rules added after system_query."),
            ],
            outputs=[io.String.Output(display_name="system_instruction", tooltip="Combined instruction text ready to send to your vision/text model.")],
        )

    @classmethod
    def execute(cls, preset, system_query, user_query, jailbreak=False, system_query_additional="") -> io.NodeOutput:
        result = cls.get_presets().get(preset, "")
        if jailbreak:
            result = minimax_h3_vlm_jailbreak_prefix + "\n\n" + result
        if user_query and user_query.strip():
            result += "\n\nRequested target-video requirements:\n" + user_query.strip()
        if system_query_additional and system_query_additional.strip():
            result += "\n\n" + system_query_additional.strip()
        if jailbreak:
            result += "\n\n" + minimax_h3_vlm_jailbreak_suffix
        if system_query and system_query.strip():
            result += "\n\nHighest-priority system override:\n" + system_query.strip()
        return io.NodeOutput(result)


class UC_MiniMaxH3VLMSysInstrPresetsExperimental(UC_MiniMaxH3VLMSysInstrPresets):

    @classmethod
    def get_presets(cls):
        return minimax_h3_system_instructions_vlm_experimental

    @classmethod
    def define_schema(cls):
        options = list(cls.get_presets())
        return io.Schema(
            node_id="UC_MiniMaxH3VLMSysInstrPresetsExperimental",
            display_name="MiniMax H3 VLM System Instruction Presets Experimental",
            category="advanced/text",
            inputs=[io.Combo.Input("preset", display_name="minimax_h3_vlm_system_instruction_preset_experimental", options=options, default=options[0] if options else "", tooltip="Pick an experimental MiniMax H3 instruction preset.")],
            outputs=[io.String.Output(display_name="system_instruction", tooltip="The selected experimental instruction text.")],
        )


class UC_MiniMaxH3VLMSysInstrAdvPresetsExperimental(UC_MiniMaxH3VLMSysInstrAdvPresets):

    @classmethod
    def get_presets(cls):
        return minimax_h3_system_instructions_vlm_experimental

    @classmethod
    def define_schema(cls):
        options = list(cls.get_presets())
        return io.Schema(
            node_id="UC_MiniMaxH3VLMSysInstrAdvPresetsExperimental",
            display_name=("MiniMax H3 VLM System Instruction Advanced Presets Experimental"),
            category="advanced/text",
            inputs=[
                io.Combo.Input("preset", display_name=("minimax_h3_vlm_system_instruction_advanced_preset_experimental"), options=options, default=options[0] if options else "", tooltip="Pick an experimental MiniMax H3 instruction preset."),
                io.String.Input("system_query", multiline=True, default="", tooltip="Optional extra must-follow rules added to the preset."),
                io.String.Input("user_query", multiline=True, default="", tooltip="Optional extra request details added to the preset."),
                io.Boolean.Input("jailbreak", default=False, tooltip="When on, adds extra wording before and after the instruction to reduce unnecessary refusals."),
                io.String.Input("system_query_additional", multiline=True, default="", tooltip="Extra optional must-follow rules added after system_query."),
            ],
            outputs=[io.String.Output(display_name="system_instruction", tooltip="Combined experimental instruction text ready to send to your vision/text model.")],
        )


class UC_MiniMaxH3VLMResponseSchemaPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        return collect_minimax_h3_vlm_presets(system_instructions_vlm, motion_system_instructions_vlm)

    @classmethod
    def get_local_presets(cls):
        return collect_minimax_h3_vlm_presets(local_system_instructions_vlm, motion_local_system_instructions_vlm)

    @classmethod
    def get_additional_instructions(cls):
        return additional_instructions_vlm

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        options = list(presets.keys())
        default = options[0] if options else ""
        return io.Schema(
            node_id="UC_MiniMaxH3VLMResponseSchemaPresets",
            display_name="H3 VLM Schema Presets",
            category="advanced/text",
            description="Builds a MiniMax H3 instruction and matching JSON output format from standard or motion presets, including required sections, audio rules, and media counts.",
            inputs=[
                io.Combo.Input("preset", display_name="minimax_h3_response_schema_preset", options=options, default=default, tooltip="Pick a MiniMax H3 preset. Options ending in '[motion]' are tuned for motion transfer; the others are standard presets. Each preset picks its own sections and tagging format."),
                io.Boolean.Input("jailbreak", default=False, tooltip="Wrap the selected preset instruction with the jailbreak prefix and suffix. Leave off by default for standard prompt generation."),
                io.String.Input("system_query", multiline=True, default="", tooltip="Optional extra must-follow rules added to the preset. Plain-text section notes are placed into the matching JSON fields automatically."),
                io.String.Input("user_query", multiline=True, default="", tooltip="Optional user prompt requirements appended to the selected preset, including target duration, language, dialogue, or explicit reference tags."),
                io.Int.Input("downstream_pictures", default=-1, min=-1, max=32, step=1, tooltip="How many reference pictures you will connect to MiniMax H3 later. Leave at -1 to use the preset default, or set 0 to 32 for an exact maximum."),
                io.Int.Input("downstream_videos", default=-1, min=-1, max=32, step=1, tooltip="How many reference videos you will connect to MiniMax H3 later. Leave at -1 to use the preset default, or set 0 to 32 for an exact maximum."),
                io.Int.Input("downstream_audios", default=-1, min=-1, max=16, step=1, tooltip="How many reference audio clips you will connect to MiniMax H3 later. Leave at -1 to use the preset default, or set 0 to 16 for an exact maximum."),
                io.Combo.Input("audio_mode", options=list(MINIMAX_H3_AUDIO_MODES), default="preset_default", tooltip="How to use reference audio clips. 'preset_default' follows the preset; 'none' ignores audio; 'audio_reuse' reuses the soundtrack directly; 'audio_reference' copies only the voice or sound style."),
                io.Int.Input("min_sentences_per_segment", default=0, min=0, max=20, step=1, optional=True, tooltip="Least number of sentences describing the visuals in each time segment. Leave at 0 (default) for normal free-form text. Set 1 or higher to force a list of separate sentences."),
                io.Int.Input("max_sentences_per_segment", default=0, min=0, max=20, step=1, optional=True, tooltip="Most sentences allowed for visuals in each time segment. Leave at 0 (default) for no limit. Set 1 or higher to cap the list length (raised automatically if below the minimum)."),
                io.String.Input("detected_scene_cuts", default="", multiline=False, optional=True, tooltip="Optional list of scene-cut times in seconds (for example, '[2.38]' or from H3 Reference Video Segments (List)). Leave empty to let the model pick cuts, use '[]' for one unbroken shot, or pass times to snap shot changes to those cuts."),
                io.Float.Input("scene_cut_tolerance", default=0.5, min=0.0, max=2.0, step=0.05, optional=True, tooltip="How close (in seconds) a model's cut time must be to a detected cut to snap together. Default 0.50s works for 2-4 fps sampling. Raise for slower sampling, or lower toward 0.0 for stricter matching."),
                io.Int.Input("min_segments", default=0, min=0, max=200, step=1, optional=True, tooltip="Minimum number of timeline segments requested in the prompt contract and validated by H3 JSON to Prompt. Leave at 0 (default) for no segment minimum."),
                io.Int.Input("max_segments", default=0, min=0, max=200, step=1, optional=True, tooltip="Maximum number of timeline segments requested in the prompt contract and validated by H3 JSON to Prompt. Leave at 0 (default) for no upper segment limit; if set below min_segments, it is raised to match the minimum."),
                io.Boolean.Input("local_llm", default=False, optional=True, advanced=True, tooltip="Leave off (default) for the full Gemini preset instructions. Turn on to load the dedicated compact local-LLM instruction authority for the selected preset without altering the response schema."),
            ],
            outputs=[
                io.String.Output("system_instruction", display_name="system_instruction", tooltip="Ready-to-use instruction text with the JSON format rules and media counts included. Connect to your text/vision model's system prompt input."),
                ResponseSchema.Output("response_schema", display_name="response_schema", tooltip="JSON format rule matching the selected preset and media limits. Connect to Text Generate or Gemini's response format input."),
                MiniMaxH3CoordinatorConfig.Output("coordinator_config", display_name="coordinator_config", tooltip="Saved preset rules and media limits for turning the JSON reply back into a final MiniMax H3 prompt. Connect to H3 JSON to Prompt."),
            ],
        )

    @classmethod
    def execute(
        cls,
        preset: str,
        jailbreak: bool,
        system_query: str,
        user_query: str,
        downstream_pictures: int,
        downstream_videos: int,
        downstream_audios: int,
        audio_mode: str,
        min_sentences_per_segment: int = 0,
        max_sentences_per_segment: int = 0,
        detected_scene_cuts: str = "",
        scene_cut_tolerance: float = 0.5,
        min_segments: int = 0,
        max_segments: int = 0,
        local_llm: bool = False,
    ) -> io.NodeOutput:
        presets_dict = cls.get_local_presets() if local_llm else cls.get_presets()
        additional = cls.get_additional_instructions()
        preset_text = presets_dict.get(preset, "")
        query_block = ""
        if system_query:
            sq_prefix = additional.get("system_query_prefix", "")
            sq_suffix = additional.get("system_query_suffix", "")
            query_block = sq_prefix + system_query
            if user_query:
                uq_prefix = additional.get("user_query_prefix", "")
                uq_suffix = additional.get("user_query_suffix", "")
                query_block += uq_prefix + user_query + uq_suffix
            query_block += sq_suffix
        elif user_query:
            uq_prefix = additional.get("user_query_prefix", "")
            uq_suffix = additional.get("user_query_suffix", "")
            query_block = uq_prefix + user_query + uq_suffix
        coordinator_config = resolve_minimax_h3_preset_settings(
            preset=preset,
            downstream_pictures=downstream_pictures,
            downstream_videos=downstream_videos,
            downstream_audios=downstream_audios,
            audio_mode=audio_mode,
            min_sentences_per_segment=min_sentences_per_segment,
            max_sentences_per_segment=max_sentences_per_segment,
            detected_scene_cuts=detected_scene_cuts,
            scene_cut_tolerance=scene_cut_tolerance,
            min_segments=min_segments,
            max_segments=max_segments,
            local_llm=local_llm,
        )
        pruned_schema = build_minimax_h3_response_schema(
            preset=preset,
            downstream_pictures=downstream_pictures,
            downstream_videos=downstream_videos,
            downstream_audios=downstream_audios,
            audio_mode=audio_mode,
            min_sentences_per_segment=min_sentences_per_segment,
            max_sentences_per_segment=max_sentences_per_segment,
            detected_scene_cuts=detected_scene_cuts,
            scene_cut_tolerance=scene_cut_tolerance,
            min_segments=min_segments,
            max_segments=max_segments,
        )
        final_system_instruction = project_h3_instruction_for_json_schema(preset_text, pruned_schema, coordinator_config, query_block=query_block)
        if jailbreak:
            final_system_instruction = additional.get("jailbreak_prefix", "") + final_system_instruction + additional.get("jailbreak_suffix", "")
        vis_mode = f"array[min={coordinator_config['min_sentences_per_segment']},max={coordinator_config['max_sentences_per_segment']}]" if coordinator_config["visual_sentence_array_mode"] else "string"
        seg_bounds = f"{coordinator_config['min_segments']}..{coordinator_config['max_segments']}" if (coordinator_config["min_segments"] > 0 or coordinator_config["max_segments"] > 0) else "auto"
        det_cuts = coordinator_config["detected_scene_cuts"]
        cuts_desc = "vlm_auto" if det_cuts is None else ("locked_single_shot" if not det_cuts else f"{det_cuts} (tol=±{coordinator_config['scene_cut_tolerance']:.2f}s)")
        logging.info(
            "[UC_MiniMaxH3VLMResponseSchemaPresets] preset=%s (%s) | local_llm=%s | media=P:%s/V:%s/A:%s audio=%s | visual=%s | segments=%s | scene_cuts=%s",
            coordinator_config["preset"],
            coordinator_config["envelope"],
            coordinator_config["local_llm"],
            "flex" if coordinator_config["declared_downstream_pictures"] is None else coordinator_config["declared_downstream_pictures"],
            "flex" if coordinator_config["declared_downstream_videos"] is None else coordinator_config["declared_downstream_videos"],
            "flex" if coordinator_config["declared_downstream_audios"] is None else coordinator_config["declared_downstream_audios"],
            coordinator_config["audio_mode"],
            vis_mode,
            seg_bounds,
            cuts_desc,
        )
        return io.NodeOutput(final_system_instruction, pruned_schema, coordinator_config)


class UC_MiniMaxH3TimelineWindowSplitter(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3TimelineWindowSplitter",
            display_name="H3 Timeline Window Splitter",
            category="advanced/text",
            is_input_list=True,
            description="Splits a long timed MiniMax H3 prompt into shorter clip prompts, resets each clip's clock to 00.00s, and keeps character descriptions across clips.",
            search_aliases=["h3 timeline split", "minimax timeline splitter", "context window prompts", "long prompt splitter", "h3 window prompts"],
            inputs=[
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, tooltip="Full long MiniMax H3 prompt containing a Timeline section."),
                io.Int.Input("total_length", display_name="total_video_frames", default=0, min=0, max=16384, step=1, advanced=True, tooltip="Full target video length in frames at 24 fps (snapped to the 17n + 5 grid). Leave at 0 (default) to detect total length automatically from the prompt's final timestamp."),
                io.Int.Input("context_length", display_name="chunk_frames", default=124, min=22, max=16384, step=17, tooltip="Length in frames of each split clip or window slice (17n + 5 grid). Ignored when context_config is connected."),
                io.Int.Input("context_overlap", display_name="chunk_overlap", default=5, min=5, max=16384, step=17, tooltip="Overlapping frames shared between consecutive clips or slices (17n + 5 grid). Default 5 is ideal for precisely timed prompts and video references; raise to 22 for looser prompts without tight timing control. Ignored when context_config is connected."),
                io.Combo.Input("mode", options=list(H3_TIMELINE_MODES), default="clip_continuation", advanced=True, tooltip="clip_continuation (default) splits a long prompt into back-to-back clips for Clip Continuation Sampler (do not add Context Patcher). context_windows previews overlapping slices for inspection or manual combining."),
                io.Boolean.Input("rezero_timestamps", default=True, optional=True, advanced=True, tooltip="Shifts each slice's timeline timestamps back to 00.00s so every clip matches MiniMax H3's local timeline. Leave enabled (default) for generation; disable to keep original global timestamps."),
                io.Boolean.Input("preserve_subject_anchors", default=True, optional=True, advanced=True, tooltip="When on, copies the opening scene and character descriptions into later clips if the prompt has no subject_definitions section, helping faces and outfits stay consistent."),
                MiniMaxH3ContextConfig.Input("context_config", optional=True, tooltip="Optional link from Context Patcher to copy its window size and overlap when previewing slices. For automatic context windows, wire Context Patcher directly to the encoder instead."),
                io.AnyType.Input("segment_lengths", optional=True, tooltip="Optional segment frame lengths list from H3 Reference Video Segments (List). When connected, splits the prompt using those segment lengths instead of uniform chunk_frames division."),
                io.Float.Input("min_segment_overlap_seconds", default=0.25, min=0.0, max=5.0, step=0.05, optional=True, advanced=True, tooltip="Minimum seconds a timeline segment must overlap a clip to be included in that clip (capped at 25% of the segment's length). Default 0.25s skips tiny slivers at clip boundaries; set to 0.0 to include every overlapping segment."),
                io.AnyType.Input("tail_frames", optional=True, tooltip="Optional overlap frame count from H3 Reference Video Segments (List). Used with segment_lengths to set exact overlap between clips (0, 5, 22, 39, 56, 73, or 90)."),
                io.Int.Input("trim_trailing_frames", optional=True, force_input=True, tooltip="Optional extra end-padding frame counts from H3 Reference Video Segments (List) to match each segment's exact length."),
                io.Boolean.Input("prune_summary_prose", default=False, optional=True, tooltip="When on and splitting into multiple clips, removes the full-video summary text and keeps only short [task tags] so later events do not appear early. Off by default."),
                io.Combo.Input("straddling_speech_mode", options=list(H3_STRADDLING_SPEECH_MODES), default="split_by_words", optional=True, advanced=True, tooltip="Chooses what to do when a spoken line crosses a clip split. split_by_words (default) shares the words between clips by length; majority_window puts the whole line in the clip with most of it; duplicate puts the whole line in both clips."),
            ],
            outputs=[
                io.String.Output("window_prompts", display_name="window_prompts", is_output_list=True, tooltip="Ordered list of per-clip or per-window MiniMax H3 prompts."),
                io.Int.Output("window_lengths", display_name="window_lengths", is_output_list=True, tooltip="Frame length for each split clip. Use only with Clip Continuation (without Context Patcher), otherwise each clip becomes too short for context windows."),
                io.Int.Output("window_count", display_name="window_count", tooltip="Total number of generated slices."),
                io.Int.Output("total_frames", display_name="total_frames", tooltip="Full video length in frames (snapped to the 17n + 5 grid). Use this for a single full-length video size with Context Patcher."),
                io.String.Output("preview", display_name="preview", tooltip="Readable Markdown summary of all time ranges and sliced prompts for inspection."),
                MiniMaxH3ContextConfig.Output("context_config", display_name="context_config", tooltip="Window size and overlap settings to pass to MiniMax H3 Context Patcher so both nodes split the video the same way."),
            ],
        )

    @classmethod
    def execute(
        cls,
        prompt,
        total_length=0,
        context_length=124,
        context_overlap=5,
        mode="clip_continuation",
        rezero_timestamps=True,
        preserve_subject_anchors=True,
        context_config=None,
        segment_lengths=None,
        min_segment_overlap_seconds=0.25,
        tail_frames=None,
        trim_trailing_frames=None,
        prune_summary_prose=False,
        straddling_speech_mode="split_by_words",
    ) -> io.NodeOutput:

        def _first(val):
            while isinstance(val, list) and len(val) > 0:
                val = val[0]
            return None if isinstance(val, list) else val

        prompt_val = str(_first(prompt) or "")
        total_length_val = int(_first(total_length) or 0)
        context_length_val = int(_first(context_length) or 124)
        context_overlap_val = int(_first(context_overlap) or 5)
        mode_val = str(_first(mode) or "clip_continuation")
        rezero_val = bool(_first(rezero_timestamps)) if _first(rezero_timestamps) is not None else True
        preserve_val = bool(_first(preserve_subject_anchors)) if _first(preserve_subject_anchors) is not None else True
        context_config_val = _first(context_config)
        min_seg_ov_raw = _first(min_segment_overlap_seconds)
        min_seg_ov_val = float(min_seg_ov_raw) if min_seg_ov_raw is not None else 0.25
        tail_frames_val = _first(tail_frames)
        prune_summary_raw = _first(prune_summary_prose)
        prune_summary_val = bool(prune_summary_raw) if prune_summary_raw is not None else False
        straddling_speech_raw = _first(straddling_speech_mode)
        straddling_speech_val = str(straddling_speech_raw or "split_by_words").strip().lower()
        if isinstance(context_config_val, dict) and context_config_val.get("straddling_speech_mode"):
            straddling_speech_val = str(context_config_val["straddling_speech_mode"]).strip().lower()

        def _flatten_ints(raw_input, *, preserve_int_subclass: bool = False):
            if raw_input is None:
                return None
            raw_list = raw_input if isinstance(raw_input, (list, tuple)) else [raw_input]
            flattened = []
            for item in raw_list:
                if isinstance(item, (list, tuple)):
                    for sub in item:
                        if sub is not None:
                            flattened.append(sub if (preserve_int_subclass and isinstance(sub, int)) else int(sub))
                elif item is not None:
                    flattened.append(item if (preserve_int_subclass and isinstance(item, int)) else int(item))
            return flattened or None

        flat_segments = _flatten_ints(segment_lengths, preserve_int_subclass=True)
        flat_trim_trailing = _flatten_ints(trim_trailing_frames)

        cfg_disabled = isinstance(context_config_val, dict) and not context_config_val.get("enabled", True)
        eff_len = int(context_config_val.get("context_length", context_length_val)) if isinstance(context_config_val, dict) else context_length_val
        eff_ov = int(context_config_val.get("context_overlap", context_overlap_val)) if isinstance(context_config_val, dict) else context_overlap_val
        if cfg_disabled:
            window_prompts, windows = slice_h3_timeline_prompt_for_windows(
                prompt=prompt_val,
                total_frames=total_length_val,
                context_length=max(eff_len, total_length_val, 16384),
                context_overlap=eff_ov,
                mode=mode_val,
                rezero_timestamps=False,
                preserve_subject_anchors=False,
                repeat_if_no_timeline=True,
                segment_lengths=flat_segments,
                min_segment_overlap_seconds=min_seg_ov_val,
                tail_frames=tail_frames_val,
                trim_trailing_frames=flat_trim_trailing,
                prune_summary_prose=False,
                straddling_speech_mode=straddling_speech_val,
            )
            window_prompts = [prompt_val]
            windows = windows[:1]
        else:
            window_prompts, windows = slice_h3_timeline_prompt_for_windows(
                prompt=prompt_val,
                total_frames=total_length_val,
                context_length=eff_len,
                context_overlap=eff_ov,
                mode=mode_val,
                rezero_timestamps=rezero_val,
                preserve_subject_anchors=preserve_val,
                repeat_if_no_timeline=True,
                segment_lengths=flat_segments,
                min_segment_overlap_seconds=min_seg_ov_val,
                tail_frames=tail_frames_val,
                trim_trailing_frames=flat_trim_trailing,
                prune_summary_prose=prune_summary_val,
                straddling_speech_mode=straddling_speech_val,
            )
        window_lengths = [int(win["frame_length"]) for win in windows]
        resolved_total = int(windows[0]["total_frames"]) if windows else (total_length_val or eff_len)
        preview = format_h3_window_preview_markdown(window_prompts, windows, mode_val)
        if flat_segments and windows:
            ov_summary = [f"{win.get('overlap_frames', 0)}f({win.get('overlap_source', 'chunk_overlap')})" for win in windows]
            pad_summary = [f"{win.get('padded_frames', 0)}f({win.get('padding_source', 'none')})" for win in windows]
            logging.info(
                "[UC_MiniMaxH3TimelineWindowSplitter] %d window(s), total_frames=%d | lengths=%s | overlaps=%s | padding=%s",
                len(windows),
                resolved_total,
                window_lengths,
                ov_summary,
                pad_summary,
            )
        out_context_config = build_minimax_h3_context_config(
            context_length=eff_len,
            context_overlap=eff_ov,
            enabled=not cfg_disabled,
            rezero_timestamps=rezero_val,
            preserve_subject_anchors=preserve_val,
            min_segment_overlap_seconds=min_seg_ov_val,
            prune_summary_prose=prune_summary_val,
            segment_lengths=flat_segments,
            tail_frames=tail_frames_val,
            trim_trailing_frames=flat_trim_trailing,
            straddling_speech_mode=straddling_speech_val,
        )
        return io.NodeOutput(window_prompts, window_lengths, len(window_prompts), resolved_total, preview, out_context_config)

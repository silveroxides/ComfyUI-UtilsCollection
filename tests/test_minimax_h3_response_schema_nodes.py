import contextlib
import json
import pathlib
import sys
import types

import jsonschema
import pytest

CUSTOM_NODE_ROOT = pathlib.Path(__file__).parents[1]
PACKAGE_NAME = "utils_collection_h3_schema_test"
package = types.ModuleType(PACKAGE_NAME)
package.__path__ = [str(CUSTOM_NODE_ROOT)]
sys.modules.setdefault(PACKAGE_NAME, package)

from utils_collection_h3_schema_test import vlm_local_presets, vlm_motion_local_presets, vlm_motion_presets, vlm_presets  # noqa: E402
from utils_collection_h3_schema_test.helpers import minimax_h3_autocorrect_helpers as h3_autocorrect  # noqa: E402
from utils_collection_h3_schema_test.helpers import minimax_h3_response_schema_helpers as h3_helpers  # noqa: E402
from utils_collection_h3_schema_test.helpers import text_helpers, textgen_helpers  # noqa: E402
from utils_collection_h3_schema_test.nodes import minimax_h3_vlm_nodes, textgen_nodes, utils_nodes, vlm_nodes  # noqa: E402


def test_minimax_h3_vlm_response_schema_presets_contract():
    node = minimax_h3_vlm_nodes.UC_MiniMaxH3VLMResponseSchemaPresets
    schema = node.define_schema()

    assert schema.node_id == "UC_MiniMaxH3VLMResponseSchemaPresets"
    assert schema.category == "advanced/text"
    assert [inp.id for inp in schema.inputs] == [
        "preset",
        "jailbreak",
        "system_query",
        "user_query",
        "downstream_pictures",
        "downstream_videos",
        "downstream_audios",
        "audio_mode",
        "min_sentences_per_segment",
        "max_sentences_per_segment",
        "detected_scene_cuts",
        "scene_cut_tolerance",
        "min_segments",
        "max_segments",
        "local_llm",
    ]
    assert all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert all(getattr(out, "tooltip", None) for out in schema.outputs)

    options = schema.inputs[0].options
    regular_h3 = sorted(k for k in vlm_presets.system_instructions_vlm if k.startswith("video_timeline_minimax_h3_"))
    motion_h3 = sorted(k for k in vlm_motion_presets.motion_system_instructions_vlm if k.startswith("video_timeline_minimax_h3_"))
    assert len(regular_h3) == 19 and len(motion_h3) == 19
    assert options == regular_h3 + [f"{k} [motion]" for k in motion_h3]
    assert set(regular_h3) == set(h3_helpers.MINIMAX_H3_PRESET_SPECS)

    # Existing VLM preset nodes and existing MiniMax H3 nodes stay untouched with zero dropdown bloat,
    # and evaluating parent RETURN_TYPES first must never poison UC_MiniMaxH3VLMResponseSchemaPresets.RETURN_TYPES.
    assert vlm_nodes.UC_VLMSysInstrAdvPresets.RETURN_TYPES == ["STRING", "GEMINI_RESPONSE_SCHEMA"]
    assert node.RETURN_TYPES == ["STRING", "GEMINI_RESPONSE_SCHEMA", "MINIMAX_H3_COORDINATOR_CONFIG"]
    assert vlm_nodes.UC_VLMSysInstrAdvPresets.define_schema().inputs[0].options == sorted(vlm_presets.system_instructions_vlm)
    assert vlm_nodes.UC_VLMSysInstrAdvMotionPresets.define_schema().inputs[0].options == sorted(vlm_motion_presets.motion_system_instructions_vlm)
    assert minimax_h3_vlm_nodes.UC_MiniMaxH3VLMSysInstrPresets.define_schema().node_id == "UC_MiniMaxH3VLMSysInstrPresets"

    # Sweep all 38 presets at natural defaults (-1 / preset_default): valid Draft-7 schema, exact envelope & zero invented acoustic sub-objects.
    regular_schemas = {}
    for opt in options:
        instr, pruned, cfg = node.execute(opt, False, "", "", -1, -1, -1, "preset_default").args
        jsonschema.Draft7Validator.check_schema(pruned)
        assert "## Structured JSON Output Contract" in instr and "Return ONLY valid JSON matching:" in instr
        assert "speaker_alias" in instr and "spoken_content" in instr and "delivery_before" in instr and "post_dialogue_note" in instr
        assert "acoustic_environment" not in pruned["properties"]["audio_channels"]["properties"]

        if not cfg["is_motion"]:
            regular_schemas[cfg["base_preset"]] = pruned
        else:
            assert pruned == regular_schemas[cfg["base_preset"]]

        if cfg["envelope"] == "standalone_4":
            assert set(pruned["properties"]) == {"timeline", "audio_channels"}
            assert cfg["compiler"] == "base"
        elif cfg["envelope"] == "standalone_5":
            assert set(pruned["properties"]) == {"subjects", "summary", "timeline", "audio_channels"}
            assert "task_types" not in pruned["properties"]["summary"]["properties"]
        elif cfg["envelope"] == "any2va_5_or_6":
            assert "retention_analysis" in pruned["properties"] and "retention_analysis" not in pruned["required"]
            assert "standalone_media" in pruned["properties"] and "standalone_media" not in pruned["required"]
            assert "provenance_mode" in pruned["properties"]["subjects"]["items"]["properties"]
            assert cfg["retention_schema_mode"] == "optional"
        else:
            assert "subjects" in pruned["required"] and "summary" in pruned["required"] and "retention_analysis" in pruned["required"]
            assert "task_types" in pruned["properties"]["summary"]["required"]

    # ANY2VA explicit zero lock vs explicit positive media lock.
    _, any_zero_schema, any_zero_cfg = node.execute("video_timeline_minimax_h3_scene_image_any2va_system_instruction", False, "", "", 0, 0, 0, "none").args
    assert any_zero_cfg["retention_schema_mode"] == "omit"
    assert "retention_analysis" not in any_zero_schema["properties"] and "standalone_media" not in any_zero_schema["properties"]
    assert any_zero_schema["properties"]["summary"]["properties"]["task_types"]["items"]["enum"] == ["reference generation"]

    _, any_pos_schema, any_pos_cfg = node.execute("video_timeline_minimax_h3_scene_image_any2va_system_instruction", False, "", "", 2, 0, 1, "audio_reuse").args
    assert any_pos_cfg["retention_schema_mode"] == "require" and "retention_analysis" in any_pos_schema["required"]
    assert any_pos_cfg["required_task_types"] == ["audio reuse"]

    # FL2VA 1-image vs default 2-image.
    fl1_instr, fl1_schema, fl1_cfg = node.execute("video_timeline_minimax_h3_fl2va_system_instruction", False, "", "", 1, -1, -1, "preset_default").args
    assert fl1_cfg["declared_downstream_pictures"] == 1 and fl1_cfg["declared_downstream_videos"] == 0
    assert fl1_schema["properties"]["summary"]["properties"]["task_types"]["items"]["enum"] == ["keyframe completion"]
    assert "FL2VA 1-image mode" in fl1_instr

    # Specialized attribute-transfer audio rules override conflicting user audio_mode cleanly.
    _, na_schema, na_cfg = node.execute("video_timeline_minimax_h3_ref2va_attr_transfer_no_audio", False, "", "", -1, -1, 2, "audio_reuse").args
    assert na_cfg["declared_downstream_audios"] == 0 and na_cfg["audio_mode"] == "none"
    assert "enum" not in na_schema["properties"]["audio_channels"]["properties"]["non_diegetic_music"]

    _, ac_schema, ac_cfg = node.execute("video_timeline_minimax_h3_ref2va_attr_transfer_audio_copy", False, "", "", -1, -1, -1, "preset_default").args
    assert ac_cfg["audio_mode"] == "audio_reuse" and ac_cfg["required_task_types"] == ["video editing", "reference generation", "audio reuse"]
    assert "fully_copy" in ac_schema["properties"]["retention_analysis"]["items"]["properties"]["marker"]["enum"]

    _, at_schema, at_cfg = node.execute("video_timeline_minimax_h3_ref2va_attr_transfer_audio_timbre", False, "", "", -1, -1, -1, "preset_default").args
    assert at_cfg["audio_mode"] == "audio_reference" and at_cfg["required_task_types"] == ["video editing", "reference generation", "audio reference"]
    assert "fully_copy" not in at_schema["properties"]["retention_analysis"]["items"]["properties"]["marker"]["enum"]

    # Unique tag scopes: reference_alt, mixed, mixed_new, plus multi-audio & paired h3_* query preset framing.
    _, alt_schema, alt_cfg = node.execute("video_timeline_minimax_h3_reference_alt_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    assert alt_schema["properties"]["standalone_media"]["items"]["properties"]["media_type"]["enum"] == ["Audio"]
    assert alt_schema["properties"]["retention_analysis"]["items"]["properties"]["target_type"]["enum"] == ["Subject", "Video", "Audio"]
    assert alt_cfg["video_scope"] == "retention_only"

    _, mix_new_schema, mix_new_cfg = node.execute("video_timeline_minimax_h3_mixed_system_instruction_new", False, "", "", -1, -1, -1, "preset_default").args
    assert mix_new_schema["properties"]["standalone_media"]["items"]["properties"]["media_type"]["enum"] == ["Picture", "Audio"]
    assert mix_new_cfg["video_scope"] == "retention_only" and mix_new_cfg["separate_audio1_override"] is True

    paired_query = "Output strictly:\n1. subject_definitions:\n2. summary:\n3. retention_analysis:"
    multi_instr, _, multi_cfg = node.execute("video_timeline_minimax_h3_ref2va_general [motion]", False, paired_query, "6 seconds total.", -1, -1, 3, "preset_default").args
    assert multi_cfg["declared_downstream_audios"] == 3 and "at most 3 audios (IDs 1..3)" in multi_instr
    assert multi_instr.index("## Structured JSON Output Contract") < multi_instr.index(paired_query) < multi_instr.index("## Final JSON Field Mapping")
    assert vlm_motion_presets.motion_system_instructions_vlm["video_timeline_minimax_h3_ref2va_general"] in multi_instr

    # Optional nested visual sentence-array bounds (default flat string, partial min/max, paired, inverted clamp) & detected scene-cut schema modes.
    flat_instr, flat_schema, flat_cfg = node.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 0, 0, "", 0.5).args
    assert flat_schema["properties"]["timeline"]["items"]["properties"]["visual"]["type"] == "string"
    assert flat_cfg["visual_sentence_array_mode"] is False and flat_cfg["detected_scene_cuts"] is None
    assert '"visual":"..."' in flat_instr and "segment count is unrelated to shot count" in flat_instr.lower()

    min_only_instr, min_only_schema, _ = node.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 3, 0, "", 0.5).args
    jsonschema.Draft7Validator.check_schema(min_only_schema)
    min_vis = min_only_schema["properties"]["timeline"]["items"]["properties"]["visual"]
    assert min_vis["type"] == "array" and min_vis["minItems"] == 3 and "maxItems" not in min_vis and min_vis["items"]["type"] == "string"
    assert '"visual":["..."]' in min_only_instr and "at least 3" in min_only_instr
    assert "across each segment `timeline[*].visual` list" in min_only_instr
    assert "inside every `timeline[*].visual` entry" not in min_only_instr
    assert "overriding any default preset sentence-count rule" in min_only_instr

    max_only_instr, max_only_schema, _ = node.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 0, 5, "", 0.5).args
    jsonschema.Draft7Validator.check_schema(max_only_schema)
    max_vis = max_only_schema["properties"]["timeline"]["items"]["properties"]["visual"]
    assert max_vis["type"] == "array" and "minItems" not in max_vis and max_vis["maxItems"] == 5
    assert "Do not pack multi-sentence paragraphs into one element" in max_only_instr

    clamped_instr, clamped_schema, clamped_cfg = node.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 6, 4, "[]", 0.5).args
    jsonschema.Draft7Validator.check_schema(clamped_schema)
    clamped_seg_props = clamped_schema["properties"]["timeline"]["items"]["properties"]
    assert clamped_seg_props["visual"]["minItems"] == 6 and clamped_seg_props["visual"]["maxItems"] == 6
    assert "is_hard_cut" not in clamped_seg_props and "shot_number" not in clamped_seg_props
    assert clamped_cfg["detected_scene_cuts"] == [] and '"shot_number"' not in clamped_instr and "zero scene cuts" in clamped_instr.lower()

    cuts_instr, cuts_schema, cuts_cfg = node.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 2, 4, "[2.375, 4.5]", 0.5).args
    jsonschema.Draft7Validator.check_schema(cuts_schema)
    assert "is_hard_cut" in cuts_schema["properties"]["timeline"]["items"]["properties"]
    assert cuts_cfg["detected_scene_cuts"] == [2.375, 4.5] and "2.38s, 4.50s" in cuts_instr

    with pytest.raises(ValueError, match="detected_scene_cuts"):
        node.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 0, 0, "not-a-timestamp", 0.5)

    # Optional timeline segment-count bounds (guided via instruction + validated post-VLM; omitted from schema minItems/maxItems to avoid Gemini CFG 400 INVALID_ARGUMENT).
    assert "minItems" not in flat_schema["properties"]["timeline"] and "maxItems" not in flat_schema["properties"]["timeline"]
    assert flat_cfg["min_segments"] == 0 and flat_cfg["max_segments"] == 0

    seg_min_instr, seg_min_schema, seg_min_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default", 0, 0, "", 0.5, 12, 0).args
    jsonschema.Draft7Validator.check_schema(seg_min_schema)
    assert "minItems" not in seg_min_schema["properties"]["timeline"] and "maxItems" not in seg_min_schema["properties"]["timeline"]
    assert seg_min_cfg["min_segments"] == 12 and seg_min_cfg["max_segments"] == 0 and "at least 12" in seg_min_instr

    _, seg_max_schema, seg_max_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default", 0, 0, "", 0.5, 0, 17).args
    jsonschema.Draft7Validator.check_schema(seg_max_schema)
    assert "minItems" not in seg_max_schema["properties"]["timeline"] and "maxItems" not in seg_max_schema["properties"]["timeline"]
    assert seg_max_cfg["max_segments"] == 17

    seg_clamp_instr, seg_clamp_schema, seg_clamp_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default", 0, 0, "", 0.5, 17, 10).args
    jsonschema.Draft7Validator.check_schema(seg_clamp_schema)
    assert "minItems" not in seg_clamp_schema["properties"]["timeline"] and "maxItems" not in seg_clamp_schema["properties"]["timeline"]
    assert seg_clamp_cfg["min_segments"] == 17 and seg_clamp_cfg["max_segments"] == 17 and "exactly 17" in seg_clamp_instr

    media_emph_instr, _, _ = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "Include <Audio 1> if needed.", "16.5 seconds", 1, 0, 0, "none").args
    assert "Downstream Video Model Media Availability" in media_emph_instr
    assert "DOES NOT RECEIVE: videos (NO <Video N> tags or definitions); audio tracks (NO <Audio N> tags or <Audio N> definitions anywhere)" in media_emph_instr
    assert media_emph_instr.index("Downstream Video Model Media Availability") < media_emph_instr.index("Include <Audio 1> if needed.") < media_emph_instr.rindex("Downstream Video Model Media Availability")
    # Preset Principle 1 stays at the top (no schema header above it), and jailbreak wraps outermost around everything.
    jb_instr, _, _ = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", True, "Include <Audio 1> if needed.", "16.5 seconds", 1, 0, 0, "none").args
    additional = node.get_additional_instructions()
    jb_prefix = additional["jailbreak_prefix"]
    jb_suffix = additional["jailbreak_suffix"]
    preset_body = vlm_presets.system_instructions_vlm["video_timeline_minimax_h3_storyboard_any2va_system_instruction"]
    assert jb_instr.startswith(jb_prefix) and jb_instr.endswith(jb_suffix)
    assert jb_instr[len(jb_prefix):].startswith(preset_body[:120])
    assert jb_instr.index(preset_body) < jb_instr.index("## Structured JSON Output Contract") < jb_instr.index("Include <Audio 1> if needed.") < jb_instr.index("## Final JSON Field Mapping")

    # Storyboard ANY2VA dynamic contracts: no dual_role_pic1/keyframe completion (reserved for scene_image_any2va), video_n opener, skeleton task_types defaults, State E audio-only, and State C enum lock.
    sb_dyn_instr, sb_dyn_schema, sb_dyn_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    assert sb_dyn_cfg["dual_role_pic1"] is False and sb_dyn_cfg["summary_edit_opener"] == "video_n"
    assert "keyframe completion" not in sb_dyn_schema["properties"]["summary"]["properties"]["task_types"]["items"]["enum"]
    assert "Dual-role `<Picture 1>`" not in sb_dyn_instr
    assert "Picture" not in sb_dyn_schema["properties"]["standalone_media"]["items"]["properties"]["media_type"]["enum"]
    assert "Picture" not in sb_dyn_schema["properties"]["retention_analysis"]["items"]["properties"]["target_type"]["enum"]
    _, sb_pic1_schema, _ = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", 1, 0, 0, "none").args
    assert "standalone_media" not in sb_pic1_schema["properties"]
    assert "Picture" not in sb_pic1_schema["properties"]["retention_analysis"]["items"]["properties"]["target_type"]["enum"]
    _, si_dyn_schema, si_dyn_cfg = node.execute("video_timeline_minimax_h3_scene_image_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    assert si_dyn_cfg["dual_role_pic1"] is True and "keyframe completion" in si_dyn_schema["properties"]["summary"]["properties"]["task_types"]["items"]["enum"]
    assert "Picture" in si_dyn_schema["properties"]["standalone_media"]["items"]["properties"]["media_type"]["enum"]
    assert "Picture" in si_dyn_schema["properties"]["retention_analysis"]["items"]["properties"]["target_type"]["enum"]
    sb_task_desc = sb_dyn_schema["properties"]["summary"]["properties"]["task_types"]["description"]
    sb_standalone_desc = sb_dyn_schema["properties"]["standalone_media"]["description"]
    si_task_desc = si_dyn_schema["properties"]["summary"]["properties"]["task_types"]["description"]
    si_standalone_desc = si_dyn_schema["properties"]["standalone_media"]["description"]
    assert "keyframe completion" not in sb_task_desc and "first or final frame" not in sb_task_desc and "strictly as a subject or scene reference" in sb_task_desc
    assert "keyframe" not in sb_standalone_desc and "first/final/keyframe frame anchor" not in sb_standalone_desc and "strictly as a subject or scene reference" in sb_standalone_desc
    assert "keyframe completion" in si_task_desc and "first or final frame" in si_task_desc
    assert "first/final/keyframe frame anchor" in si_standalone_desc
    assert '"task_types":["reference generation"]' in sb_dyn_instr
    assert "without importing" not in sb_dyn_schema["properties"]["retention_analysis"]["items"]["properties"]["descriptor"]["description"]

    sb_edit_instr, sb_edit_schema, _ = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", 1, 1, 0, "none").args
    sb_marker_desc = sb_edit_schema["properties"]["retention_analysis"]["items"]["properties"]["marker"]["description"]
    assert "when replacing an existing subject in <Video N> ('video editing'), mark the replacement <Subject N> as 'attribute_transfer'" in sb_marker_desc
    assert "when adding a new <Picture N> subject into <Video N>, mark it 'partially_preserved'" in sb_marker_desc
    assert '"task_types":["video editing","reference generation"]' in sb_edit_instr
    assert "honor preset, `system_query`, `user_query`, and user prompt cues for `timeline[*].music` and `timeline[*].sounds` on active segments" in sb_edit_instr
    assert "populate `timeline[*].speech_lines` ONLY when spoken dialogue or character singing actually exists in the source media or is explicitly requested in `user_query` / the user prompt (never emit unrequested dialogue merely because the preset or `system_query` defines `[SPEECH]` formatting rules, and omit `speech_lines` completely when silent)" in sb_edit_instr
    assert "Isolate non-replaced `<Video 1>` subjects as their own `<Subject N>` (`provenance_videos: [1]`) (if any actually speak or sing in `<Video 1>` or by explicit user request, attribute their `speech_lines` strictly to their own `<Subject N> (Sx)`; otherwise omit `speech_lines`)" in sb_edit_instr
    assert "<Subject M>" not in sb_edit_instr and "(Sm)" not in sb_edit_instr
    assert "syllables per second" not in sb_edit_instr and "Only emit speech in segments where that speaker actually speaks." in sb_edit_instr and "4.0-4.5" not in sb_edit_instr and "<Subject 2> (S1)" in sb_edit_instr
    sb_speech_schema = sb_dyn_schema["properties"]["timeline"]["items"]["properties"]["speech_lines"]
    assert "syllables per second" not in sb_speech_schema["description"] and "Only emit speech in segments where that speaker actually speaks." in sb_speech_schema["description"] and "4.0-4.5" not in sb_speech_schema["description"]
    assert "syllables per second" not in sb_speech_schema["items"]["properties"]["spoken_content"]["description"] and "Only emit speech in segments where that speaker actually speaks." in sb_speech_schema["items"]["properties"]["spoken_content"]["description"] and "4.0-4.5" not in sb_speech_schema["items"]["properties"]["spoken_content"]["description"]
    assert "<Subject 2> (S1)" in sb_speech_schema["items"]["properties"]["speaker_alias"]["description"]
    assert "<Subject 2> (S1)" in sb_dyn_schema["properties"]["standalone_media"]["items"]["properties"]["declaration"]["description"]

    _, _, sb_state_e_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", 0, 0, 1, "preset_default").args
    assert sb_state_e_cfg["required_standalone_audios"] == 1

    _, sb_state_c_schema, sb_state_c_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", 0, 0, 0, "none").args
    assert sb_state_c_cfg["retention_schema_mode"] == "omit"
    assert sb_state_c_schema["properties"]["summary"]["properties"]["task_types"]["items"]["enum"] == ["reference generation"]

    local_presets = node.get_local_presets()
    assert list(local_presets.keys()) == options
    for preset_name in options:
        assert local_presets[preset_name] and len(local_presets[preset_name]) <= len(node.get_presets()[preset_name])
        assert "\u2014" not in local_presets[preset_name] and "\u2013" not in local_presets[preset_name]
    assert sum(len(local_presets[p]) for p in options) < sum(len(node.get_presets()[p]) for p in options)
    gem_instr, gem_schema, gem_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default", local_llm=False).args
    def_instr, def_schema, def_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    assert gem_instr == def_instr and gem_schema == def_schema and gem_cfg == def_cfg and gem_cfg["local_llm"] is False
    loc_instr, loc_schema, loc_cfg = node.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default", local_llm=True).args
    assert loc_cfg["local_llm"] is True and loc_schema == gem_schema
    assert vlm_local_presets.local_system_instructions_vlm["video_timeline_minimax_h3_storyboard_any2va_system_instruction"] in loc_instr
    assert vlm_motion_local_presets.motion_local_system_instructions_vlm["video_timeline_minimax_h3_storyboard_any2va_system_instruction"]
    assert len(loc_instr) < len(gem_instr)


def test_minimax_h3_json_to_prompt_contract():
    compiler = utils_nodes.UC_MiniMaxH3JSONToPrompt
    schema = compiler.define_schema()

    assert schema.node_id == "UC_MiniMaxH3JSONToPrompt"
    assert schema.category == "advanced/text"
    assert all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert all(getattr(out, "tooltip", None) for out in schema.outputs)

    coord = minimax_h3_vlm_nodes.UC_MiniMaxH3VLMResponseSchemaPresets

    # A. standalone_4: base (relaxed pronouns + em-dash normalized to comma, bare media prose kept unwrapped) & storyboard_t2va (optional Audio + storyboard leak check).
    _, s4_schema, s4_cfg = coord.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    s4_doc = {
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 5.0,
            "visual": "Wide tracking shot \u2014 he carries a lantern past Picture 1 across dark reeds under moonlight."
        }],
        "audio_channels": {
            "overall_soundscape": "Night crickets and water ripples.",
            "non_diegetic_music": "N/A"
        },
    }
    conformed_s4, ok_s4 = textgen_helpers.conform_and_validate_response_schema(json.dumps(s4_doc), s4_schema)
    assert ok_s4 is True
    s4_prompt, s4_state, s4_rep_str = compiler.execute(conformed_s4, s4_cfg, "raise_error", 2, 2.5).args
    s4_rep = json.loads(s4_rep_str)
    assert s4_prompt == text_helpers.compile_h3_base_prompt(s4_state)
    assert s4_prompt.startswith("integrated_multimodal_description:\nTimeline:\n")
    assert "subject_definitions:" not in s4_prompt and "summary:" not in s4_prompt and "retention_analysis:" not in s4_prompt
    assert "\u2014" not in s4_prompt and "Wide tracking shot, he carries a lantern past Picture 1" in s4_prompt and "<Picture 1>" not in s4_prompt and s4_rep["valid"] is True

    _, sb_schema, sb_cfg = coord.execute("video_timeline_minimax_h3_storyboard_t2va_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    sb_doc = {
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "visual": "A climber crosses a ridge inside comic strip panel borders."
        }],
        "audio_channels": {
            "overall_soundscape": "<Audio 1> howling alpine wind.",
            "non_diegetic_music": "N/A"
        },
    }
    _, _, sb_rep_str = compiler.execute(json.dumps(sb_doc), sb_cfg, "raise_error", 2, 2.5).args
    assert any("Storyboard" in e for e in json.loads(sb_rep_str)["errors"])

    # Chronological (Sx) speaker-order renumbering (including compound (S2,S1) -> (S1,S2) and <Audio 1> sync) + uncompiled validator gate.
    _, _, sx_aud_cfg = coord.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", 0, 0, 1, "preset_default").args
    sx_doc = {
        "subjects": [
            {
                "id": 1,
                "description": "a tall man in a charcoal trench coat"
            },
            {
                "id": 2,
                "description": "a short woman in an olive wool jacket"
            },
        ],
        "standalone_media": [
            {
                "media_type": "Audio",
                "id": 1,
                "declaration": "the vocal-timbre reference providing voice characteristics and delivery style for <Subject 2> (S2)."
            },
        ],
        "summary": {
            "task_types": ["reference generation"],
            "caption": "<Subject 2> and <Subject 1> exchange brief cues inside a quiet concrete corridor using the vocal timbre from <Audio 1>.",
        },
        "retention_analysis": [
            {
                "target_type": "Audio",
                "target_id": 1,
                "marker": "reference",
                "descriptor": "vocal-timbre reference providing voice characteristics for <Subject 2>"
            },
        ],
        "timeline": [
            {
                "start_seconds": 0.0,
                "end_seconds": 2.0,
                "visual": "Medium view of <Subject 2> in an olive wool jacket stepping forward inside a concrete corridor under cool overhead lights while <Subject 1> in a charcoal trench coat stands beside the doorway.",
                "speech_lines": [{
                    "speaker_alias": "<Subject 2> (S2)",
                    "language": "English",
                    "spoken_content": "Hold the line right here."
                }],
            },
            {
                "start_seconds": 2.0,
                "end_seconds": 3.5,
                "visual": "<Subject 1> in a charcoal trench coat turns toward <Subject 2> in an olive wool jacket inside the concrete corridor as steady fluorescent light reflects across the floor.",
                "speech_lines": [{
                    "speaker_alias": "<Subject 1> (S1)",
                    "language": "English",
                    "spoken_content": "Ready on your mark."
                }],
            },
            {
                "start_seconds": 3.5,
                "end_seconds": 5.0,
                "visual": "<Subject 2> in an olive wool jacket and <Subject 1> in a charcoal trench coat advance down the concrete corridor under cool overhead lights.",
                "speech_lines": [{
                    "speaker_alias": "(S2,S1)",
                    "language": "English",
                    "spoken_content": "Move forward now."
                }],
            },
        ],
        "audio_channels": {
            "overall_soundscape": "Soft boot steps and quiet corridor room tone.",
            "non_diegetic_music": "N/A",
        },
    }
    sx_prompt, _, sx_rep_str = compiler.execute(json.dumps(sx_doc), sx_aud_cfg, "raise_error", 2, 2.5).args
    sx_rep = json.loads(sx_rep_str)
    assert sx_rep["valid"] is True, sx_rep["errors"]
    assert "for <Subject 2> (S1)." in sx_prompt and "for <Subject 2> (S2)" not in sx_prompt
    assert "[SPEECH]: <Subject 2> (S1) <d>[English] Hold the line right here.</d>" in sx_prompt
    assert "[SPEECH]: <Subject 1> (S2) <d>[English] Ready on your mark.</d>" in sx_prompt
    assert "[SPEECH]: (S1,S2) <d>[English] Move forward now.</d>" in sx_prompt
    uncompiled_bad_sx = sx_prompt.replace("[SPEECH]: <Subject 2> (S1)", "[SPEECH]: <Subject 2> (S2)", 1).replace("[SPEECH]: <Subject 1> (S2)", "[SPEECH]: <Subject 1> (S1)", 1)
    bad_sx_rep = h3_helpers.validate_compiled_h3_prompt(uncompiled_bad_sx, sx_aud_cfg)
    assert bad_sx_rep["valid"] is False and any("found '(S2)' before '(S1)'" in e for e in bad_sx_rep["errors"])

    # Segment count & empty visual guard against underspecified or conform-padded stub items.
    _, _, min_seg_cfg = coord.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 0, 0, "", 0.5, 2, 2).args
    _, _, min_seg_rep_str = compiler.execute(json.dumps(s4_doc), min_seg_cfg, "raise_error", 2, 2.5).args
    assert any("below min_segments=2" in e for e in json.loads(min_seg_rep_str)["errors"])
    stub_doc = {
        "timeline": [
            {
                "start_seconds": 0.0,
                "end_seconds": 2.5,
                "visual": "Wide shot of a runner on a misty track."
            },
            {
                "start_seconds": 0.0,
                "end_seconds": 0.0,
                "visual": ""
            },
        ],
        "audio_channels": {
            "overall_soundscape": "Soft footsteps.",
            "non_diegetic_music": "N/A"
        },
    }
    _, stub_state_str, stub_rep_str = compiler.execute(json.dumps(stub_doc), min_seg_cfg, "raise_error", 2, 2.5).args
    assert json.loads(stub_state_str)["duration"] == 2.5
    stub_errors = json.loads(stub_rep_str)["errors"]
    assert any("empty '[VISUAL]:'" in e for e in stub_errors) and any("below min_segments=2" in e for e in stub_errors)

    # Misfiled <Audio 1> inside subjects must be caught by raise_error and dropped cleanly (never turned into "<Subject 3> is is ...") by sanitize_and_warn.
    _, _, no_aud_cfg = coord.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", 1, 0, 0, "none").args
    misfiled_audio_doc = {
        "subjects": [
            {
                "id": 1,
                "description": "a woman in a red coat"
            },
            {
                "id": 3,
                "description": "<Audio 1> is the full soundtrack from the video to be reused."
            },
        ],
        "summary": {
            "task_types": ["reference generation"],
            "caption": "<Subject 1> walks down a sunlit street."
        },
        "retention_analysis": [
            {
                "target_type": "Subject",
                "target_id": 1,
                "marker": "fully_preserved",
                "descriptor": "subject"
            },
            {
                "target_type": "Audio",
                "target_id": 1,
                "marker": "fully_copy",
                "descriptor": "soundtrack"
            },
        ],
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 5.0,
            "visual": "<Subject 1> walks down a sunlit street."
        }],
        "audio_channels": {
            "overall_soundscape": "City street ambience.",
            "non_diegetic_music": "N/A"
        },
    }
    san_misfiled_prompt, _, _ = compiler.execute(json.dumps(misfiled_audio_doc), no_aud_cfg, "sanitize_and_warn", 2, 2.5).args
    assert "<Audio 1>" not in san_misfiled_prompt and "<Subject 3>" not in san_misfiled_prompt and "is is" not in san_misfiled_prompt

    # B. standalone_5 (t2va): colon defs, no task tags, no retention, catches multi-subject [SPEECH] and undeclared <Picture 1>.
    _, t2va_schema, t2va_cfg = coord.execute("video_timeline_minimax_h3_t2va_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    t2va_doc = {
        "subjects": [{
            "id": 1,
            "description": "a potter in a linen apron shaping wet clay"
        }],
        "summary": {
            "caption": "<Subject 1> shapes wet clay on a spinning wheel in warm morning light."
        },
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 5.0,
            "visual": "<Subject 1> centers the wet clay smoothly on the spinning wheel.",
            "speech_lines": [{
                "speaker_alias": "<Subject 1> (S1)",
                "language": "English",
                "spoken_content": "Steady now."
            }],
        }],
        "audio_channels": {
            "overall_soundscape": "Soft hum of the ceramic wheel.",
            "non_diegetic_music": "N/A"
        },
    }
    conformed_t2va, ok_t2va = textgen_helpers.conform_and_validate_response_schema(json.dumps(t2va_doc), t2va_schema)
    assert ok_t2va is True
    t2va_prompt, t2va_state, t2va_rep_str = compiler.execute(conformed_t2va, t2va_cfg, "raise_error", 2, 2.5).args
    assert t2va_prompt == text_helpers.compile_h3_prompt(t2va_state)
    assert "<Subject 1>: a potter in a linen apron shaping wet clay" in t2va_prompt
    assert "summary:\n<Subject 1> shapes wet clay" in t2va_prompt and "[" not in t2va_prompt.split("summary:\n", 1)[1].splitlines()[0]
    assert "retention_analysis:" not in t2va_prompt and json.loads(t2va_rep_str)["valid"] is True

    # C. ANY2VA Default 5-field mode: omitting retention_analysis & standalone_media yields clean 5-field prompt (zero retention_analysis:).
    _, any_schema, any_cfg = coord.execute("video_timeline_minimax_h3_scene_image_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    any_default_doc = {
        "subjects": [{
            "id": 1,
            "description": "a watchmaker in a tweed vest adjusting brass gears"
        }],
        "summary": {
            "task_types": ["reference generation"],
            "caption": "<Subject 1> inspects tiny brass gears beneath a magnifying lamp."
        },
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 5.0,
            "visual": "Close-up of <Subject 1> turning a precision screwdriver over open clockwork."
        }],
        "audio_channels": {
            "overall_soundscape": "Crisp mechanical ticking in a quiet workshop.",
            "non_diegetic_music": "N/A"
        },
    }
    conformed_any_def, ok_any_def = textgen_helpers.conform_and_validate_response_schema(json.dumps(any_default_doc), any_schema)
    assert ok_any_def is True
    any_def_prompt, _, any_def_rep = compiler.execute(conformed_any_def, any_cfg, "raise_error", 2, 2.5).args
    assert "[reference generation]" in any_def_prompt and "retention_analysis:" not in any_def_prompt
    assert json.loads(any_def_rep)["valid"] is True

    # D. ANY2VA Variant D + A combined: dual-role <Picture 1>, multi-pic turnaround [1, 2], pre-<d> delivery, post-</d> voiceover, echoed prefix stripping, overlap clamping, hard cut [Shot 2].
    any_var_d_doc = {
        "subjects": [{
            "id": 1,
            "description": "a violinist in a dark wool coat holding a weathered cedar violin",
            "provenance_mode": "referenced",
            "provenance_pictures": [1, 2],
        }],
        "standalone_media": [
            {
                "media_type": "Picture",
                "id": 1,
                "declaration": "the fixed first frame anchor at 00.00s."
            },
            {
                "media_type": "Audio",
                "id": 1,
                "declaration": "reused as the complete synchronized soundtrack."
            },
        ],
        "summary": {
            "task_types": ["keyframe completion", "reference generation", "audio reuse"],
            "caption": "<Subject 1> opens from <Picture 1> and performs across a stone hall."
        },
        "retention_analysis": [
            {
                "target_type": "Picture",
                "target_id": 1,
                "marker": "fully_preserved",
                "descriptor": "exact opening framing and lighting at 00.00s"
            },
            {
                "target_type": "Subject",
                "target_id": 1,
                "marker": "attribute_transfer",
                "descriptor": "face, coat, and violin from <Picture 1> and <Picture 2>"
            },
            {
                "target_type": "Audio",
                "target_id": 1,
                "marker": "fully_copy",
                "descriptor": "full synchronized hall audio and violin score"
            },
        ],
        "timeline": [
            {
                "start_seconds": 2.0,
                "end_seconds": 5.0,
                "is_hard_cut": True,
                "shot_number": 2,
                "visual": "[VISUAL]: [Shot 2] Close-up as <Subject 1> draws a slow bow stroke across the cedar violin.",
                "speech_lines": [
                    {
                        "speaker_alias": "<Subject 1> (S1)",
                        "language": "English",
                        "spoken_content": "(No dialogue)"
                    },
                    {
                        "speaker_alias": "<Subject 1> (S1)",
                        "language": "English",
                        "spoken_content": "(sighs)"
                    },
                    {
                        "speaker_alias": "<Subject 1> (S1)",
                        "language": "English",
                        "spoken_content": "chirp, chirp!"
                    },
                    {
                        "speaker_alias": "S2",
                        "language": "English",
                        "spoken_content": "Meow"
                    },
                    {
                        "speaker_alias": "<Subject 9> (S3)",
                        "language": "English",
                        "spoken_content": "squeak"
                    },
                ],
                "sounds": "[SOUNDS]: Crisp bow rosin friction.",
            },
            {
                "start_seconds": 0.0,
                "end_seconds": 2.5,
                "visual": "[Shot 1] Starting directly from <Picture 1>, <Subject 1> lifts the violin beneath tall windows.",
                "speech_lines": [
                    {
                        "speaker_alias": "<Subject 1> (S1)",
                        "delivery_before": "whispers softly",
                        "language": "Japanese",
                        "spoken_content": "<d>[Japanese] Hajimemashou.</d>",
                        "post_dialogue_note": "while <Subject 1> keeps lips closed."
                    },
                    {
                        "speaker_alias": "<Subject 1> (S1,S2)",
                        "delivery_before": "sings operatically",
                        "language": "Italian",
                        "spoken_content": "Avanti!"
                    },
                    {
                        "speaker_alias": "<Subject 1> (S1)",
                        "language": "English",
                        "spoken_content": "Meow, where did you hide the key?"
                    },
                ],
            },
        ],
        "audio_channels": {
            "overall_soundscape": "<Audio 1> stone hall ambience and footsteps.",
            "non_diegetic_music": "<Audio 1> sustained cello and violin score."
        },
    }
    conformed_vd, ok_vd = textgen_helpers.conform_and_validate_response_schema(json.dumps(any_var_d_doc), any_schema)
    assert ok_vd is True
    fenced_vd = f"<think>reasoning</think>\n```json\n{conformed_vd}\n```"
    vd_prompt, vd_state, vd_rep_str = compiler.execute(fenced_vd, any_cfg, "raise_error", 2, 2.5).args
    vd_rep = json.loads(vd_rep_str)
    assert vd_prompt == text_helpers.compile_h3_prompt(vd_state)
    assert vd_rep["valid"] is True
    assert "<Subject 1> is a violinist in a dark wool coat holding a weathered cedar violin, referenced from <Picture 1> and <Picture 2>." in vd_prompt
    assert "<Picture 1> is the fixed first frame anchor at 00.00s." in vd_prompt
    assert "[00.00s-02.50s]:\n[VISUAL]: [Shot 1] Starting directly from <Picture 1>" in vd_prompt
    assert "[02.50s-05.00s]:\n[VISUAL]: [Shot 2] Close-up as <Subject 1>" in vd_prompt
    assert "[Shot 2] [Shot 2]" not in vd_prompt and "[VISUAL]: [VISUAL]:" not in vd_prompt
    assert "[SPEECH]: <Subject 1> (S1) whispers softly <d>[Japanese] Hajimemashou.</d> while <Subject 1> keeps lips closed." in vd_prompt
    assert "[SPEECH]: <Subject 1> (S1,S2) sings operatically <d>[Italian] Avanti!</d>" in vd_prompt
    assert "[SPEECH]: <Subject 1> (S1) <d>[English] Meow, where did you hide the key?</d>" in vd_prompt
    assert "(No dialogue)" not in vd_prompt and "(sighs)" not in vd_prompt
    assert "chirp, chirp!" not in vd_prompt and "<d>[English] Meow</d>" not in vd_prompt and "<d>[English] squeak</d>" not in vd_prompt
    assert "[SOUNDS]: Crisp bow rosin friction. <Subject 1> produces a chirp sound. Distinct meow animal vocalization. Distinct squeak animal vocalization." in vd_prompt

    for filler in ("says with casual amusement", "asks in an upset voice", "asks in confusion"):
        norm_filler = h3_helpers._normalize_h3_speech_entry({"speaker_alias": "<Subject 1> (S1)", "delivery_before": filler, "language": "English", "spoken_content": "Hold on."}, "English")
        assert norm_filler is not None and norm_filler["delivery"] == ""
    for cue in ("whispers softly", "off-screen voiceover"):
        norm_cue = h3_helpers._normalize_h3_speech_entry({"speaker_alias": "<Subject 1> (S1)", "delivery_before": cue, "language": "English", "spoken_content": "Hold on."}, "English")
        assert norm_cue is not None and norm_cue["delivery"] == cue

    # E. ANY2VA Variant B (<Audio 1>: reference with (S1)) + Variant E (weakly_referenced) + missing retention check.
    any_var_be = {
        "subjects": [{
            "id": 1,
            "description": "A pilot in a canvas flight jacket, weakly referenced from <Picture 1>.",
            "provenance_mode": "weakly_referenced",
            "provenance_pictures": [1]
        }],
        "standalone_media": [{
            "media_type": "Audio",
            "id": 1,
            "declaration": "The vocal-timbre reference for <Subject 1> (S1)."
        }],
        "summary": {
            "task_types": ["reference generation", "audio reference"],
            "caption": "<Subject 1> checks cockpit switches before takeoff."
        },
        "retention_analysis": [
            {
                "target_type": "Subject",
                "target_id": 1,
                "marker": "weak_reference",
                "descriptor": "loose jacket silhouette adapted from <Picture 1>"
            },
            {
                "target_type": "Audio",
                "target_id": 1,
                "marker": "reference",
                "descriptor": "warm gravelly voice timbre for <Subject 1> (S1)"
            },
        ],
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "visual": "<Subject 1> flips brass toggle switches in golden sunset light."
        }],
        "audio_channels": {
            "overall_soundscape": "Soft toggle clicks and cabin air hum.",
            "non_diegetic_music": "N/A"
        },
    }
    be_prompt, _, be_rep_str = compiler.execute(json.dumps(any_var_be), any_cfg, "raise_error", 2, 2.5).args
    assert "<Subject 1> is a pilot in a canvas flight jacket, weakly referenced from <Picture 1>." in be_prompt
    assert be_prompt.count("weakly referenced from <Picture 1>") == 1
    assert "<Audio 1> is the vocal-timbre reference for <Subject 1> (S1)." in be_prompt
    assert json.loads(be_rep_str)["valid"] is True

    broken_any = json.loads(json.dumps(any_var_be))
    broken_any["retention_analysis"] = []
    _, _, broken_any_rep = compiler.execute(json.dumps(broken_any), any_cfg, "raise_error", 2, 2.5).args
    assert any("without a 'retention_analysis:' section" in e for e in json.loads(broken_any_rep)["errors"])

    # F. FL2VA 1-image mode rejects hallucinated <Picture 2>.
    _, _, fl1_cfg = coord.execute("video_timeline_minimax_h3_fl2va_system_instruction", False, "", "", 1, -1, -1, "preset_default").args
    fl_leak = json.loads(json.dumps(any_var_d_doc))
    fl_leak["standalone_media"] = [{"media_type": "Picture", "id": 1, "declaration": "the fixed first frame anchor."}]
    with pytest.raises(ValueError, match=r"<Picture 2>"):
        compiler.execute(json.dumps(fl_leak), fl1_cfg, "raise_error", 2, 2.5)

    # G. ref2va_attribute_transfer (sparse_allowed): pronouns MUST NOT trigger false validation errors.
    _, _, sparse_cfg = coord.execute("video_timeline_minimax_h3_ref2va_attribute_transfer", False, "", "", -1, -1, -1, "preset_default").args
    sparse_doc = {
        "subjects": [
            {
                "id": 1,
                "description": "An East Asian warrior in chrome armor",
                "provenance_mode": "referenced",
                "provenance_videos": [1]
            },
            {
                "id": 2,
                "description": "A Caucasian courier in a red raincoat, maintaining his visual style from <Picture 1>.",
                "provenance_mode": "referenced",
                "provenance_pictures": [1]
            },
        ],
        "summary": {
            "task_types": ["video editing", "reference generation"],
            "caption": "The target video is an edited version of <Video 1>. <Subject 1> pursues <Subject 2> down the alley as he checks his watch."
        },
        "retention_analysis": [
            {
                "target_type": "Subject",
                "target_id": 1,
                "marker": "fully_preserved",
                "descriptor": "chrome endoskeleton kept from <Video 1>"
            },
            {
                "target_type": "Subject",
                "target_id": 2,
                "marker": "attribute_transfer",
                "descriptor": "red raincoat identity from <Picture 1>"
            },
            {
                "target_type": "Video",
                "target_id": 1,
                "marker": "partially_preserved",
                "descriptor": "camera tracking and wet street motion"
            },
        ],
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "visual": "In grainy 35mm style, [Shot 1] follows <Subject 2> sprinting across wet cobblestones while he shields his face from the rain as <Subject 1> follows."
        }],
        "audio_channels": {
            "overall_soundscape": "Steady rain on cobblestones and quick footsteps.",
            "non_diegetic_music": "N/A"
        },
    }
    sparse_prompt, _, sparse_rep_str = compiler.execute(json.dumps(sparse_doc), sparse_cfg, "raise_error", 2, 2.5).args
    assert "<Subject 1> is an East Asian warrior in chrome armor, referenced from <Video 1>." in sparse_prompt
    assert "<Subject 2> is a Caucasian courier in a red raincoat, maintaining his visual style from <Picture 1>." in sparse_prompt
    assert sparse_prompt.count("<Picture 1>") == 2  # once in subject_definitions, once in retention_analysis
    assert sparse_prompt.count("[Shot 1]") == 1
    assert json.loads(sparse_rep_str)["valid"] is True

    # H. reference_alt (<Video N> retention_only, no <Picture N>: in defs) + mixed (<Audio 1> supplied-separately override & no_timeline <Video N>).
    _, _, alt_cfg = coord.execute("video_timeline_minimax_h3_reference_alt_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    alt_doc = {
        "subjects": [{
            "id": 1,
            "description": "a dancer in cobalt silk"
        }],
        "summary": {
            "task_types": ["reference generation"],
            "caption": "<Subject 1> spins across a sunlit studio floor."
        },
        "retention_analysis": [
            {
                "target_type": "Subject",
                "target_id": 1,
                "marker": "attribute_transfer",
                "descriptor": "cobalt silk costume"
            },
            {
                "target_type": "Video",
                "target_id": 1,
                "marker": "partially_preserved",
                "descriptor": "choreography pacing"
            },
        ],
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "visual": "<Subject 1> completes a crisp turn across warm oak floorboards."
        }],
        "audio_channels": {
            "overall_soundscape": "Soft shoe glides on polished oak.",
            "non_diegetic_music": "N/A"
        },
    }
    _, _, alt_ok_rep = compiler.execute(json.dumps(alt_doc), alt_cfg, "raise_error", 2, 2.5).args
    assert json.loads(alt_ok_rep)["valid"] is True

    alt_bad = json.loads(json.dumps(alt_doc))
    alt_bad["timeline"][0]["visual"] += " Following <Video 1>."
    _, _, alt_bad_rep = compiler.execute(json.dumps(alt_bad), alt_cfg, "raise_error", 2, 2.5).args
    assert any("ONLY in retention_analysis" in e for e in json.loads(alt_bad_rep)["errors"])

    # Echoed retention_analysis prefixes are stripped deterministically across dict and string entries (and backfilled <Video 1>/<Audio 1> defs).
    dedup_doc = json.loads(json.dumps(alt_doc))
    dedup_doc["retention_analysis"] = [
        {
            "target_type": "Subject",
            "target_id": 1,
            "marker": "attribute_transfer",
            "descriptor": "<Subject 1>: attribute_transfer - referenced visual identity of <Subject 1> replaces the dancing man in <Video 1>"
        },
        {
            "target_type": "Video",
            "target_id": 1,
            "marker": "partially_preserved",
            "descriptor": "Video 1: partially_preserved - retains full camera movement and choreography"
        },
        {
            "target_type": "Audio",
            "target_id": 1,
            "marker": "fully_copy",
            "descriptor": "<Audio 1>: fully_copy - <Audio 1>: fully_copy - source audio track is copied entirely"
        },
        {
            "target_type": "Audio",
            "target_id": 2,
            "marker": "reference",
            "descriptor": "reference - vocal timbre guide"
        },
        {
            "target_type": "Subject",
            "target_id": 2,
            "marker": "attribute_transfer",
            "descriptor": "<Subject 1>'s referenced identity"
        },
        {
            "target_type": "Picture",
            "target_id": 1,
            "marker": "reference",
            "descriptor": "reference visual style from <Picture 1>"
        },
        "<Subject 3>: attribute_transfer - <Subject 3>: attribute_transfer - duplicated raw string line",
    ]
    dedup_cfg = {"envelope": "reference_6", "retention_schema_mode": "require", "required_standalone_videos": 1, "required_standalone_audios": 1}
    dedup_prompt, dedup_state_json, _ = h3_helpers.compile_h3_json_to_prompt_state(json.dumps(dedup_doc), coordinator_config=dedup_cfg, tag_validation_policy="ignore")
    dedup_state = json.loads(dedup_state_json)
    assert "<Subject 1>: attribute_transfer - referenced visual identity of <Subject 1> replaces the dancing man in <Video 1>" in dedup_prompt
    assert "<Subject 1>: attribute_transfer - <Subject 1>:" not in dedup_prompt
    assert "<Video 1>: partially_preserved - retains full camera movement and choreography" in dedup_prompt
    assert "partially_preserved - Video 1:" not in dedup_prompt and "partially_preserved - <Video 1>:" not in dedup_prompt
    assert "<Audio 1>: fully_copy - source audio track is copied entirely" in dedup_prompt
    assert "fully_copy - <Audio 1>:" not in dedup_prompt
    assert "<Audio 2>: reference - vocal timbre guide" in dedup_prompt
    assert "<Subject 2>: attribute_transfer - <Subject 1>'s referenced identity" in dedup_prompt
    assert "<Picture 1>: reference - reference visual style from <Picture 1>" in dedup_prompt
    assert "<Subject 3>: attribute_transfer - duplicated raw string line" in dedup_prompt
    assert "<Subject 3>: attribute_transfer - <Subject 3>:" not in dedup_prompt
    dedup_defs = "\n".join(str(d.get("raw") or "") for d in dedup_state["definitions"])
    assert "<Video 1>:" not in dedup_defs or "partially_preserved -" not in dedup_defs
    assert "<Audio 1>:" not in dedup_defs or "fully_copy -" not in dedup_defs

    _, _, mix_cfg = coord.execute("video_timeline_minimax_h3_mixed_system_instruction", False, "", "", -1, -1, 1, "audio_reuse").args
    mix_doc = {
        "subjects": [{
            "id": 1,
            "description": "<Subject 1>: a cyclist in yellow jersey",
            "provenance_mode": "referenced",
            "provenance_pictures": [1]
        }],
        "standalone_media": [{
            "media_type": "Audio",
            "id": 1,
            "declaration": "<Audio 1>: supplied separately as complete soundtrack."
        }],
        "summary": {
            "task_types": ["video editing", "reference generation", "audio reuse"],
            "caption": "The target video is an edited version of <Video 1>."
        },
        "retention_analysis": [
            {
                "target_type": "Subject",
                "target_id": 1,
                "marker": "attribute_transfer",
                "descriptor": "yellow jersey from <Picture 1>"
            },
            {
                "target_type": "Video",
                "target_id": 1,
                "marker": "partially_preserved",
                "descriptor": "road motion and framing"
            },
            {
                "target_type": "Audio",
                "target_id": 1,
                "marker": "fully_copy",
                "descriptor": "supplied soundtrack"
            },
        ],
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "visual": "<Subject 1> pedals steadily uphill through pine trees."
        }],
        "audio_channels": {
            "overall_soundscape": "Supplied by <Audio 1>.",
            "non_diegetic_music": "No additional music requested."
        },
    }
    mix_ok_prompt, _, mix_ok_rep = compiler.execute(json.dumps(mix_doc), mix_cfg, "raise_error", 2, 2.5).args
    mix_parsed_rep = json.loads(mix_ok_rep)
    assert mix_parsed_rep["valid"] is True and mix_parsed_rep["warnings"] == []
    assert "<Subject 1>: <Subject 1>:" not in mix_ok_prompt and "<Audio 1>: <Audio 1>:" not in mix_ok_prompt

    # I. Multi-audio (<Audio 1> + <Audio 2> valid when downstream_audios=2; escape_parentheses JSON recovered; <Audio 3> & <Picture 0> caught by raise_error / sanitize_and_warn / ignore).
    _, _, ma_cfg = coord.execute("video_timeline_minimax_h3_ref2va_general", False, "", "", 1, 1, 2, "preset_default").args
    ma_doc = json.loads(json.dumps(mix_doc))
    ma_doc["standalone_media"].append({"media_type": "Audio", "id": 2, "declaration": "voice timbre for <Subject 1> (S1)."})
    ma_doc["retention_analysis"].append({"target_type": "Audio", "target_id": 2, "marker": "reference", "descriptor": "timbre guide"})
    escaped_parens_json = json.dumps(ma_doc).replace("(", r"\(").replace(")", r"\)")
    ma_ok_prompt, _, ma_ok_rep = compiler.execute(escaped_parens_json, ma_cfg, "raise_error", 2, 2.5).args
    assert "<Audio 1>:" in ma_ok_prompt and "<Audio 2>:" in ma_ok_prompt and json.loads(ma_ok_rep)["valid"] is True

    ma_leak = json.loads(json.dumps(ma_doc))
    ma_leak["timeline"][0]["visual"] += " Echoing <Audio 3> and <Picture 0>."
    with pytest.raises(ValueError, match=r"<Audio 3>"):
        compiler.execute(json.dumps(ma_leak), ma_cfg, "raise_error", 2, 2.5)

    san_prompt, _, _ = compiler.execute(json.dumps(ma_leak), ma_cfg, "sanitize_and_warn", 2, 2.5).args
    assert "<Audio 3>" not in san_prompt and "<Picture 0>" not in san_prompt and "<Audio 2>" in san_prompt

    ign_prompt, _, ign_rep_str = compiler.execute(json.dumps(ma_leak), ma_cfg, "ignore", 2, 2.5).args
    assert "<Audio 3>" in ign_prompt and any("undeclared downstream media tag" in e for e in json.loads(ign_rep_str)["errors"])

    # J. Nested visual sentence-array compilation + deterministic scene-cut snapping, single-shot suppression, and missed-cut warnings.
    _, _, single_cut_cfg = coord.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 2, 4, "[]", 0.5).args
    nested_doc = {
        "timeline": [
            {
                "start_seconds": 0.0,
                "end_seconds": 2.5,
                "shot_number": 1,
                "visual": ["[VISUAL]: [Shot 1] Wide shot of the rainy plaza.", "A courier steps onto the wet granite tiles."],
            },
            {
                "start_seconds": 2.5,
                "end_seconds": 5.0,
                "is_hard_cut": True,
                "shot_number": 2,
                "visual": ["[Shot 2] The courier pivots smoothly toward the archway.", "Lantern light glints across the cobblestones."],
            },
        ],
        "audio_channels": {
            "overall_soundscape": "Steady rain on granite tiles.",
            "non_diegetic_music": "N/A",
        },
    }
    single_prompt, _, single_rep = compiler.execute(json.dumps(nested_doc), single_cut_cfg, "raise_error", 2, 2.5).args
    assert "[VISUAL]: [Shot 1] Wide shot of the rainy plaza. A courier steps onto the wet granite tiles." in single_prompt
    assert "[VISUAL]: The courier pivots smoothly toward the archway. Lantern light glints across the cobblestones." in single_prompt
    assert "[Shot 2]" not in single_prompt and json.loads(single_rep)["warnings"] == []

    # Real cut at 2.38s snaps Gemini's 2.50s boundary to 2.38s and forces [Shot 2] even when VLM omits is_hard_cut;
    # hallucinated cut at 4.00s is suppressed; unmatched real cut at 6.50s emits a warning without corrupting segments.
    _, _, snap_cfg = coord.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default", 2, 4, "[2.375, 6.5]", 0.5).args
    snap_doc = {
        "timeline": [
            {
                "start_seconds": 0.0,
                "end_seconds": 2.5,
                "visual": ["Opening beat one.", "Opening beat two."]
            },
            {
                "start_seconds": 2.5,
                "end_seconds": 4.0,
                "is_hard_cut": False,
                "visual": ["Post-cut angle one.", "Post-cut angle two."]
            },
            {
                "start_seconds": 4.0,
                "end_seconds": 5.5,
                "is_hard_cut": True,
                "shot_number": 2,
                "visual": ["Continuous beat one.", "Continuous beat two."]
            },
        ],
        "audio_channels": {
            "overall_soundscape": "Quiet room tone.",
            "non_diegetic_music": "N/A"
        },
    }
    snap_prompt, _, snap_rep = compiler.execute(json.dumps(snap_doc), snap_cfg, "raise_error", 2, 2.5).args
    snap_parsed_rep = json.loads(snap_rep)
    assert "[00.00s-02.38s]:" in snap_prompt and "[02.38s-04.00s]:" in snap_prompt and "[04.00s-05.50s]:" in snap_prompt
    assert "[VISUAL]: [Shot 2] Post-cut angle one. Post-cut angle two." in snap_prompt
    assert "[VISUAL]: Continuous beat one. Continuous beat two." in snap_prompt
    assert "[Shot 3]" not in snap_prompt
    assert any("6.50s" in w for w in snap_parsed_rep["warnings"])

    # K. Storyboard ANY2VA State C provenance strip, UC-9 attribute-transfer dual-provenance auto-repair & Video backfill, and video editing fully_preserved rejection.
    _, _, sb_state_c_cfg = coord.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", 0, 0, 0, "none").args
    sb_state_c_doc = {
        "subjects": [{
            "id": 1,
            "description": "a potter in a linen apron",
            "provenance_mode": "referenced",
            "provenance_pictures": [1]
        }],
        "summary": {
            "task_types": ["reference generation"],
            "caption": "<Subject 1> shapes wet clay on a wheel."
        },
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "visual": "<Subject 1> centers the wet clay smoothly."
        }],
        "audio_channels": {
            "overall_soundscape": "Soft wheel hum.",
            "non_diegetic_music": "N/A"
        },
    }
    sb_c_prompt, _, sb_c_rep = compiler.execute(json.dumps(sb_state_c_doc), sb_state_c_cfg, "raise_error", 2, 2.5).args
    assert "referenced from <Picture 1>" not in sb_c_prompt and json.loads(sb_c_rep)["valid"] is True

    _, sb_dyn_schema, sb_dyn_cfg = coord.execute("video_timeline_minimax_h3_storyboard_any2va_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    uc9_doc = {
        "subjects": [{
            "id": 1,
            "description": "a silver-haired swordsman in a cobalt cloak",
            "provenance_mode": "referenced",
            "provenance_pictures": [1],
            "provenance_videos": [1]
        }],
        "summary": {
            "task_types": ["video editing", "reference generation"],
            "caption": "The target video is an edited version of <Video 1> where <Subject 1> crosses the stone courtyard."
        },
        "retention_analysis": [
            {
                "target_type": "Subject",
                "target_id": 1,
                "marker": "attribute_transfer",
                "descriptor": "face, hair, and cobalt cloak from <Picture 1> performing the target role"
            },
            {
                "target_type": "Video",
                "target_id": 1,
                "marker": "partially_preserved",
                "descriptor": "courtyard environment, lighting, camera movement, and choreography across the full target duration"
            },
        ],
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "visual": "<Subject 1> strides across sunlit flagstones with the cobalt cloak sweeping behind."
        }],
        "audio_channels": {
            "overall_soundscape": "Bootsteps on flagstones.",
            "non_diegetic_music": "N/A"
        },
    }
    conformed_uc9, ok_uc9 = textgen_helpers.conform_and_validate_response_schema(json.dumps(uc9_doc), sb_dyn_schema)
    assert ok_uc9 is True
    uc9_prompt, _, uc9_rep_str = compiler.execute(conformed_uc9, sb_dyn_cfg, "raise_error", 2, 2.5).args
    assert "<Subject 1> is a silver-haired swordsman in a cobalt cloak, referenced from <Picture 1>." in uc9_prompt
    assert "and <Video 1>." not in uc9_prompt
    assert "<Video 1> is " in uc9_prompt
    assert json.loads(uc9_rep_str)["valid"] is True

    uc9_bad = json.loads(json.dumps(uc9_doc))
    uc9_bad["retention_analysis"][1]["marker"] = "fully_preserved"
    _, _, uc9_bad_rep_str = compiler.execute(json.dumps(uc9_bad), sb_dyn_cfg, "raise_error", 2, 2.5).args
    uc9_bad_rep = json.loads(uc9_bad_rep_str)
    assert uc9_bad_rep["valid"] is False and any("fully_preserved" in e for e in uc9_bad_rep["errors"])

    # Verify _format_subject_line normalizes leading Is/Are and strips redundant subject labels without stripping descriptive clauses.
    assert h3_helpers._format_subject_line(1, "Is a tall man.", "is_clause") == "<Subject 1> is a tall man."
    assert h3_helpers._format_subject_line(1, "Are two guards.", "is_clause") == "<Subject 1> are two guards."
    assert h3_helpers._format_subject_line(1, "Coach is a highly athletic woman.", "is_clause") == "<Subject 1> is a highly athletic woman."
    assert h3_helpers._format_subject_line(1, "Transformed Spooderman is a voluptuous hero.", "is_clause") == "<Subject 1> is a voluptuous hero."
    assert h3_helpers._format_subject_line(1, "the living room area is a warm space.", "is_clause") == "<Subject 1> is a warm space."
    assert h3_helpers._format_subject_line(1, "The Ancient Dragon of the Peak is a massive beast.", "is_clause", name="The Ancient Dragon of the Peak") == "<Subject 1> is a massive beast."
    assert h3_helpers._format_subject_line(1, "a woman wearing a red coat is standing.", "is_clause") == "<Subject 1> is a woman wearing a red coat is standing."
    assert h3_helpers._format_subject_line(1, "a person who is smiling.", "is_clause") == "<Subject 1> is a person who is smiling."
    assert h3_helpers._format_subject_line(1, "a man with a hat is walking.", "is_clause") == "<Subject 1> is a man with a hat is walking."

    # L. Tier 1 deterministic autocorrect, atomic masking/rollback, validator fixes, and policy matrix.
    assert [inp.id for inp in schema.inputs][-1] == "auto_correct_aliases" and schema.inputs[-1].default is True
    tier1_cases = [
        # (input_text, defined_ids, policy, expected_text, expected_flag_reasons)
        ("<Subject 1>'s been waiting outside.", {1}, "strict_ext", "<Subject 1> has been waiting outside.", set()),
        ("<Subject 1>'s going to leave.", {1}, "strict_ext", "<Subject 1> is going to leave.", set()),
        ("<Subject 1>'s smiling softly across the table.", {1}, "strict_ext", "<Subject 1> is smiling softly across the table.", set()),
        ("<Subject 1>'s smiling warmly across the table.", {1}, "strict_ext", "<Subject 1> is smiling warmly across the table.", set()),
        ("<Subject 1>'s friendly dog sits nearby.", {1}, "strict_ext", "The friendly dog of <Subject 1> sits nearby.", set()),
        ("<Subject 1>'s smiling face glows.", {1}, "strict_ext", "The smiling face of <Subject 1> glows.", set()),
        ("<Subject 1>'s seated near the window.", {1}, "strict_ext", "<Subject 1> is seated near the window.", set()),
        ("<Subject 1>\u2019S leather coat.", {1}, "strict_ext", "The leather coat of <Subject 1>.", set()),
        ("<Subject 1> 's hat, <Subject 1> ' coat, and <Subject 1>' scarf, look at <Subject 1>'.", {1}, "strict_ext", "The hat of <Subject 1>, the coat of <Subject 1>, and the scarf of <Subject 1>, look at <Subject 1>.", set()),
        ("<Subject 1>'s and <Subject 2>'s coats.", {1, 2}, "strict_ext", "The coats of <Subject 1> and <Subject 2>.", set()),
        ("<Subject 1>, <Subject 2>, and <Subject 3>'s shared table.", {1, 2, 3}, "strict_ext", "The shared table of <Subject 1>, <Subject 2>, and <Subject 3>.", set()),
        ("At dusk <Subject 1>'s, <Subject 2>'s, and <Subject 3>'s bags rest.", {1, 2, 3}, "strict_ext", "At dusk the bags of <Subject 1>, <Subject 2>, and <Subject 3> rest.", set()),
        ("<Subject 1>'s friend's hat falls.", {1}, "strict_ext", "The friend's hat of <Subject 1> falls.", set()),
        ("Subject 1 and Subject 1> greet the subject.", {1}, "strict_ext", "<Subject 1> and <Subject 1> greet <Subject 1>.", set()),
        ("The subjects walk forward.", {1, 2}, "strict_ext", "<Subject 1> and <Subject 2> walk forward.", set()),
        ("He greets him while she faces her and touches her shoulder.", {1}, "strict_ext", "<Subject 1> greets <Subject 1> while <Subject 1> faces <Subject 1> and touches the shoulder of <Subject 1>.", set()),
        ("His jacket moves; that cup is his.", {1}, "strict_ext", "The jacket of <Subject 1> moves; that cup is his.", {"predicative_his_ambiguous"}),
        ("Their coats stay dry as they wave to them.", {1}, "strict_ext", "Their coats stay dry as they wave to them.", {"plural_pronoun_ambiguous"}),
        ("<Subject 1> and <Subject 2> raise their hands; both hands steady both <Subject 1> and <Subject 2>.", {1, 2}, "strict_ext", "<Subject 1> and <Subject 2> raise their hands; both hands steady both <Subject 1> and <Subject 2>.", {"multi_subject_pronoun_ambiguous"}),
        ("Both walk toward <Subject 1>.", {1, 2}, "strict_ext", "<Subject 1> and <Subject 2> walk toward <Subject 1>.", set()),
        ("The camera frames both as <Subject 1> turns.", {1, 2}, "strict_ext", "The camera frames <Subject 1> and <Subject 2> as <Subject 1> turns.", set()),
        ("<Subject 1> says <d>[Warm] He left his coat with <Subject 1>'s friend.</d> outside.", {1}, "strict_ext", "<Subject 1> says <d>[Warm] He left his coat with <Subject 1>'s friend.</d> outside.", set()),
    ]
    for src_txt, sids, pol, exp_txt, exp_reasons in tier1_cases:
        res1 = h3_autocorrect.autocorrect_h3_text(src_txt, defined_subject_ids=sids, alias_policy=pol)
        assert res1["text"] == exp_txt
        assert {fl["reason"] for fl in res1["flags"]} == exp_reasons
        res2 = h3_autocorrect.autocorrect_h3_text(res1["text"], defined_subject_ids=sids, alias_policy=pol)
        assert res2["text"] == res1["text"] and res2["changed"] is False

    assert h3_autocorrect.find_h3_pronoun_matches("both hands steady both <Subject 1> and <Subject 2> while their eyes blink", "strict_ext") == ["their"]
    assert h3_autocorrect._split_structured_speech_body("<Subject 1> whispers softly <d>[Soft] Hi.</d> while <Subject 2> nods.", {"speaker": "", "subject": "she", "delivery": "whispers softly", "post_note": ""}) == ("<Subject 1>", "whispers softly", "while <Subject 2> nods.")

    # Atomic masking & multiset round-trip verification (PUA/ASCII collisions, unclosed <d>, '< 5', promoted tags, rollback).
    pua_masked, pua_meta = h3_autocorrect.mask_h3_tags("\uE000 <Subject 1> <d>[Neutral] hi</d> \uE001")
    assert "\uE000" not in pua_meta["open_ch"] and "\uE001" not in pua_meta["close_ch"]
    assert h3_autocorrect.verify_and_unmask(pua_masked, pua_meta) == ("\uE000 <Subject 1> <d>[Neutral] hi</d> \uE001", True, None)

    asc_src = "__H3T0__ <Subject 1> <d>[Calm] wait < 5s</d> < 5"
    asc_masked, asc_meta = h3_autocorrect.mask_h3_tags(asc_src, use_ascii_markers=True)
    assert asc_meta["prefix"].startswith("UC") and "< 5" in asc_masked and "__UC1_H3T0__" in asc_masked
    assert h3_autocorrect.verify_and_unmask(asc_masked, asc_meta) == (asc_src, True, None)
    # Unclosed <d> must not swallow subsequent lines.
    unclosed_masked, unclosed_meta = h3_autocorrect.mask_h3_tags("Line 1 <d>unclosed\nLine 2 <Subject 1>", use_ascii_markers=True)
    assert "__H3T0__" in unclosed_masked and "__H3D0__" not in unclosed_masked and h3_autocorrect.verify_and_unmask(unclosed_masked, unclosed_meta)[1] is True
    # Promoted subject token allowed when declared, rolled back on corrupt/dropped/undeclared tokens.
    ins_tok = h3_autocorrect._alloc_inserted_subject_token(asc_meta, 1)
    assert h3_autocorrect.verify_and_unmask(f"{asc_masked} {ins_tok}", asc_meta, defined_subject_ids={1}, allow_new_subject_tags=True)[1] is True
    assert h3_autocorrect.verify_and_unmask(f"{asc_masked} __UC1_H3T99__", asc_meta) == (asc_src, False, "unknown_sentinel_token:__UC1_H3T99__")
    assert h3_autocorrect.verify_and_unmask(asc_masked.replace("__UC1_H3D0__", ""), asc_meta) == (asc_src, False, "protected_dialogue_multiset_mismatch")
    assert h3_autocorrect.verify_and_unmask(f"{asc_masked} <Subject 9>", asc_meta, defined_subject_ids={1}, require_existing_subjects_preserved=True) == (asc_src, False, "undeclared_subject_in_output:<Subject 9>")

    # Validator fixes: suffix/curly/spaced apostrophe, missing subject_definitions bypass fix, summary & [SPEECH] bare checks.
    no_def_prompt = ("summary:\n[reference generation] Subject 1 walks while he smiles.\n\n"
                     "detailed_description:\nTimeline:\n[00.00s-02.50s]:\n"
                     "[VISUAL]: <Subject 1>\u2019S bag and <Subject 1> 's hat sit near <Subject 1>-arm while both hands wave.\n"
                     "[SPEECH]: Subject 1 (S1) he whispers <d>[Soft] <Subject 1>'s fine</d>\n\n"
                     "overall_soundscape:\nRoom tone.\n\nnon_diegetic_music:\nN/A")
    val_no_def = h3_helpers.validate_compiled_h3_prompt(no_def_prompt, {"envelope": "reference_6", "alias_policy": "strict_ext"})
    assert val_no_def["valid"] is False
    assert any("Forbidden possessive" in e for e in val_no_def["errors"])
    assert any("'summary:' uses banned pronoun" in e for e in val_no_def["errors"])
    assert any("'summary:' uses bare subject" in e for e in val_no_def["errors"])
    assert any("[SPEECH] uses bare subject" in e for e in val_no_def["errors"])
    assert any("[SPEECH] uses banned pronoun" in e for e in val_no_def["errors"])
    assert not any("both" in e for e in val_no_def["errors"])

    # Policy matrix on UC_MiniMaxH3JSONToPrompt (auto_correct_aliases x raise_error / sanitize_and_warn / ignore).
    _, _, ref_cfg = coord.execute("video_timeline_minimax_h3_ref2va_general", False, "", "", 1, 0, 0, "preset_default").args
    policy_doc = {
        "subjects": [
            {
                "id": 1,
                "description": "a woman in red",
                "provenance_pictures": [1]
            },
            {
                "id": 2,
                "description": "a man in blue",
                "provenance_pictures": [1]
            },
        ],
        "retention_analysis": [{
            "target_type": "Picture",
            "target_id": 1,
            "marker": "attribute_transfer",
            "descriptor": "Reference look from <Picture 1>."
        }],
        "summary": {
            "task_types": ["reference generation"],
            "caption": "<Subject 1>'s coat shines \u2014 they walk past <Picture 1>."
        },
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 2.5,
            "visual": "<Subject 1> and <Subject 2> face <Picture 1> as <Subject 2>'s scarf drifts.",
            "speech_lines": [],
            "sounds": "Soft footsteps.",
            "music": "N/A",
        }],
        "audio_channels": {
            "overall_soundscape": "Quiet hall.",
            "non_diegetic_music": "N/A"
        },
    }
    policy_matrix = [
        ("raise_error", True, False, True, True, True),
        ("sanitize_and_warn", True, True, True, True, True),
        ("raise_error", False, False, False, True, True),
        ("ignore", True, False, False, False, False),
    ]
    both_doc = json.loads(json.dumps(policy_doc))
    both_doc["summary"]["caption"] = "<Subject 1> and <Subject 2> raise both hands past <Picture 1>."
    both_doc["timeline"][0]["visual"] = "The camera frames both as <Subject 1> turns toward <Picture 1>."
    both_fixed_p, _, both_fixed_rep = compiler.execute(json.dumps(both_doc), ref_cfg, "raise_error", 2, 2.5, True).args
    assert "The camera frames <Subject 1> and <Subject 2> as <Subject 1> turns" in both_fixed_p and "both hands" in both_fixed_p
    assert json.loads(both_fixed_rep)["valid"] is True
    _, _, both_raw_rep = compiler.execute(json.dumps(both_doc), ref_cfg, "raise_error", 2, 2.5, False).args
    assert any("both" in e for e in json.loads(both_raw_rep)["errors"]) and not any("summary" in e for e in json.loads(both_raw_rep)["errors"])
    for pol_name, auto_flag, exp_valid, exp_fixed, exp_flagged, exp_norm_dash in policy_matrix:
        p_out, _, rep_out_str = compiler.execute(json.dumps(policy_doc), ref_cfg, pol_name, 2, 2.5, auto_flag).args
        rep_out = json.loads(rep_out_str)
        assert rep_out["valid"] is exp_valid
        assert ("The coat of <Subject 1>" in p_out) is exp_fixed
        assert bool(rep_out["autocorrections"]) is exp_fixed
        if exp_fixed:
            auto_blob = json.dumps(rep_out["autocorrections"])
            assert "<Subject 1>" in auto_blob and not any(0xE000 <= ord(ch) <= 0xF8FF for ch in auto_blob)
        assert bool(rep_out["flagged_lines"]) is exp_flagged
        assert ("\u2014" not in p_out) is exp_norm_dash
        if pol_name == "sanitize_and_warn":
            assert any("banned pronoun" in w for w in rep_out["warnings"])


def test_minimax_h3_timeline_window_splitter_and_encoder_context_config():
    splitter = minimax_h3_vlm_nodes.UC_MiniMaxH3TimelineWindowSplitter
    schema = splitter.define_schema()
    assert schema.node_id == "UC_MiniMaxH3TimelineWindowSplitter"
    assert schema.display_name == "H3 Timeline Window Splitter"
    assert all(inp.tooltip for inp in schema.inputs)
    assert all(out.tooltip for out in schema.outputs)

    detailed_prompt = ("subject_definitions:\n"
                       "<Subject 1>: Marco, an animated Mediterranean man in a white apron.\n"
                       "<Subject 2>: Biscotto, a tuxedo cat with green eyes.\n\n"
                       "summary:\nA comedic kitchen argument.\n\n"
                       "detailed_description:\nTimeline:\n"
                       "[00.00s-02.50s]:\n[VISUAL]: [Shot 1] Marco leans over the butcher block facing Biscotto.\n\n"
                       "[02.50s-05.00s]:\n[VISUAL]: Marco gestures toward the flour bowl.\n"
                       "[SPEECH]: <Subject 1> (S1) <d>[Italian] Ma che fai?!</d>\n\n"
                       "[05.00s-07.50s]:\n[VISUAL]: [Shot 2] Biscotto flicks its tail calmly.\n"
                       "[SOUNDS]: A defiant feline meow.\n\n"
                       "[07.50s-10.00s]:\n[VISUAL]: Marco throws his hands up in surrender.\n\n"
                       "overall_soundscape:\nWarm tiled kitchen acoustics.\n\n"
                       "non_diegetic_music:\nPlayful acoustic guitar.")
    ctx_cfg = {"enabled": True, "context_length": 124, "context_overlap": 39}
    win_prompts, win_lengths, win_count, total_frames, preview, out_ctx_cfg = splitter.execute(
        prompt=detailed_prompt,
        total_length=0,
        context_length=73,
        context_overlap=22,
        mode="context_windows",
        rezero_timestamps=True,
        preserve_subject_anchors=True,
        context_config=ctx_cfg,
        straddling_speech_mode="split_by_words",
    ).args
    assert total_frames == 243  # 10.00s -> 240 -> snapped to 17*14 + 5 = 243
    assert win_count == 3 and len(win_prompts) == 3 and win_lengths == [124, 124, 124]
    assert out_ctx_cfg["enabled"] is True and out_ctx_cfg["context_length"] == 124 and out_ctx_cfg["context_overlap"] == 39
    assert out_ctx_cfg["rezero_timestamps"] is True and out_ctx_cfg["preserve_subject_anchors"] is True
    assert out_ctx_cfg["min_segment_overlap_seconds"] == 0.25 and out_ctx_cfg["prune_summary_prose"] is False
    assert out_ctx_cfg["straddling_speech_mode"] == "split_by_words"
    assert "subject_definitions:" in win_prompts[-1] and "overall_soundscape:" in win_prompts[-1]
    assert "[00.00s-" in win_prompts[-1] and "[Shot 1]" in win_prompts[-1]
    assert "Marco leans over the butcher block" not in win_prompts[-1]
    assert "## MiniMax H3 Timeline Split (context_windows)" in preview

    # Integrated multimodal format (no subject_definitions header) preserves opening setting + inline <Subject N> anchors
    integrated_prompt = ("integrated_multimodal_description:\nTimeline:\n"
                         "[00.00s-02.50s]:\n[VISUAL]: [Shot 1] A sunlit Scandinavian kitchen with timber windows. "
                         "<Subject 1>, a bearded Nordic man in a grey wool sweater, stands beside the island facing <Subject 2>, a fluffy ginger tabby cat, on the marble board.\n\n"
                         "[02.50s-05.00s]:\n[VISUAL]: <Subject 1> points toward the floor.\n\n"
                         "[05.00s-07.50s]:\n[VISUAL]: [Shot 2] <Subject 2> narrows green eyes next to <Subject 1>.\n\n"
                         "[07.50s-10.00s]:\n[VISUAL]: <Subject 1> sighs while <Subject 2> curls up.\n\n"
                         "overall_soundscape:\nScandinavian kitchen ambience.\n\n"
                         "non_diegetic_music:\nLight pizzicato melody.")
    int_prompts, int_lengths, int_count, _, _, _ = splitter.execute(
        prompt=integrated_prompt,
        total_length=243,
        context_length=124,
        context_overlap=39,
        mode="clip_continuation",
        rezero_timestamps=True,
        preserve_subject_anchors=True,
    ).args
    assert int_count >= 2 and len(int_prompts) == len(int_lengths)
    assert "subject_definitions:" not in int_prompts[-1]
    assert "A sunlit Scandinavian kitchen with timber windows." in int_prompts[-1]
    assert "a bearded Nordic man in a grey wool sweater" in int_prompts[-1]
    assert "a fluffy ginger tabby cat" in int_prompts[-1]
    assert ",." not in int_prompts[-1]

    # Disabled context_config returns single unsplit window
    dis_prompts, dis_lengths, dis_count, _, _, dis_ctx_cfg = splitter.execute(
        prompt=detailed_prompt,
        total_length=243,
        context_length=73,
        context_overlap=22,
        mode="context_windows",
        context_config={
            "enabled": False,
            "context_length": 124,
            "context_overlap": 39
        },
    ).args
    assert dis_count == 1 and dis_prompts == [detailed_prompt] and dis_lengths == [243] and dis_ctx_cfg["enabled"] is False

    # Straddling speech modes: split_by_words (default), majority_window, duplicate
    straddle_prompt = ("Timeline:\n"
                       "[00.00s-04.00s]:\n[VISUAL]: Opening beat.\n\n"
                       "[04.00s-08.00s]:\n[VISUAL]: Dialogue beat.\n"
                       "[SPEECH]: <Subject 1> (S1) <d>One two three four five six</d>\n\n"
                       "[08.00s-10.00s]:\n[VISUAL]: Closing beat.")
    split_def_prompts, _, _, _, _, split_def_cfg = splitter.execute(
        prompt=straddle_prompt,
        total_length=243,
        context_length=124,
        context_overlap=5,
        mode="context_windows",
    ).args
    assert split_def_cfg["straddling_speech_mode"] == "split_by_words"
    assert "[SPEECH]: <Subject 1> (S1) <d>" in split_def_prompts[0] and "[SPEECH]: <Subject 1> (S1) <d>" in split_def_prompts[1]
    assert "One two three four five six" not in split_def_prompts[0] and "One two three four five six" not in split_def_prompts[1]

    maj_prompts, _, _, _, _, maj_cfg = splitter.execute(
        prompt=straddle_prompt,
        total_length=243,
        context_length=124,
        context_overlap=5,
        mode="context_windows",
        straddling_speech_mode="majority_window",
    ).args
    assert maj_cfg["straddling_speech_mode"] == "majority_window"
    assert "[SPEECH]:" not in maj_prompts[0]
    assert "<d>One two three four five six</d>" in maj_prompts[1]

    dup_prompts, _, _, _, _, dup_cfg = splitter.execute(
        prompt=straddle_prompt,
        total_length=243,
        context_length=124,
        context_overlap=5,
        mode="context_windows",
        straddling_speech_mode="duplicate",
    ).args
    assert dup_cfg["straddling_speech_mode"] == "duplicate"
    assert "<d>One two three four five six</d>" in dup_prompts[0] and "<d>One two three four five six</d>" in dup_prompts[1]

    # Prose numeric ranges are not misparsed as timeline headers; dense short segments stay strictly increasing on rezero
    from utils_collection_h3_schema_test.helpers import minimax_h3_timeline_helpers as timeline_helpers

    assert timeline_helpers.parse_h3_timeline_prompt("Timeline:\n1-2 minutes later Marco arrives at the door.") is None
    dense_prompt = ("Timeline:\n"
                    "[00.00s-01.00s]:\n[VISUAL]: Beat 1.\n\n"
                    "[04.95s-05.00s]:\n[VISUAL]: Beat 2.\n\n"
                    "[04.98s-05.02s]:\n[VISUAL]: Beat 3.\n\n"
                    "[05.00s-05.05s]:\n[VISUAL]: Beat 4.")
    dense_prompts, _ = timeline_helpers.slice_h3_timeline_prompt_for_windows(dense_prompt, total_frames=243, context_length=124, context_overlap=39)
    dense_w0_segs = timeline_helpers.parse_h3_timeline_prompt(dense_prompts[0])["segments"]
    assert len(dense_w0_segs) >= 3 and all(seg["end_s"] > seg["start_s"] for seg in dense_w0_segs)

    # Cross-window [SPEECH] straddling: even boundary split (0.84s vs 0.67s) partitions words without duplication or ellipses;
    # tiny sliver (< 0.35s) omits [SPEECH] while keeping [VISUAL] and leaves full dialogue in the bulk window.
    even_speech_prompt = ("Timeline:\n"
                          "[00.00s-04.33s]:\n[VISUAL]: Marco sets the pan on the stove.\n\n"
                          "[04.33s-05.84s]:\n[VISUAL]: Marco leans toward Biscotto.\n"
                          "[SPEECH]: <Subject 1> (S1) <d>[English] Listen carefully, you cannot steal the fish right now!</d>\n\n"
                          "[05.84s-08.70s]:\n[VISUAL]: Biscotto sits by the counter.")
    even_prompts, _, even_count, _, _, _ = splitter.execute(
        prompt=even_speech_prompt,
        total_length=209,
        context_length=124,
        context_overlap=39,
        mode="clip_continuation",
        rezero_timestamps=True,
    ).args
    assert even_count == 2 and len(even_prompts) == 2
    w0_speech = [ln for ln in even_prompts[0].splitlines() if ln.startswith("[SPEECH]:")]
    w1_speech = [ln for ln in even_prompts[1].splitlines() if ln.startswith("[SPEECH]:")]
    assert len(w0_speech) == 1 and len(w1_speech) == 1
    assert "..." not in w0_speech[0] and "..." not in w1_speech[0]
    w0_words = timeline_helpers._SPEECH_D_TAG_RE.match(w0_speech[0]).group(2).split()
    w1_words = timeline_helpers._SPEECH_D_TAG_RE.match(w1_speech[0]).group(2).split()
    assert w0_words and w1_words
    assert w0_words + w1_words == ["Listen", "carefully,", "you", "cannot", "steal", "the", "fish", "right", "now!"]

    sliver_speech_prompt = ("Timeline:\n"
                            "[00.00s-04.90s]:\n[VISUAL]: Marco chops herbs.\n\n"
                            "[04.90s-07.00s]:\n[VISUAL]: Biscotto leaps onto the counter.\n"
                            "[SPEECH]: <Subject 1> (S1) <d>[English] Hey, get down from there!</d>\n\n"
                            "[07.00s-08.70s]:\n[VISUAL]: Marco laughs.")
    sliver_prompts, _, sliver_count, _, _, _ = splitter.execute(
        prompt=sliver_speech_prompt,
        total_length=209,
        context_length=124,
        context_overlap=39,
        mode="clip_continuation",
        rezero_timestamps=True,
    ).args
    assert sliver_count == 2 and len(sliver_prompts) == 2
    assert "Biscotto leaps onto the counter." in sliver_prompts[0]
    assert "[SPEECH]:" not in sliver_prompts[0]
    assert "[SPEECH]: <Subject 1> (S1) <d>[English] Hey, get down from there!</d>" in sliver_prompts[1]

    # Per-window (Sx) speaker renumbering: Window 2 renumbers (S2)->(S1) when (S1) is omitted,
    # updates subject_definitions/retention_analysis, strips unreferenced (S1), and sorts compound (S2,S1)->(S1,S2)
    multi_speaker_prompt = ("subject_definitions:\n"
                            "<Subject 1> (S1): Marco, a chef.\n"
                            "<Subject 2> (S2): Elena, a sous-chef.\n\n"
                            "retention_analysis:\n"
                            "Keep <Audio 1> for <Subject 2> (S2) and <Subject 1> (S1).\n\n"
                            "Timeline:\n"
                            "[00.00s-03.50s]:\n[VISUAL]: Marco preps herbs.\n"
                            "[SPEECH]: <Subject 1> (S1) <d>[English] Pass the salt.</d>\n\n"
                            "[05.50s-08.70s]:\n[VISUAL]: Elena plates the dish.\n"
                            "[SPEECH]: <Subject 2> (S2) <d>[English] Order up!</d>")
    ms_prompts, _, ms_count, _, _, _ = splitter.execute(
        prompt=multi_speaker_prompt,
        total_length=209,
        context_length=124,
        context_overlap=39,
        mode="clip_continuation",
        rezero_timestamps=True,
    ).args
    assert ms_count == 2 and len(ms_prompts) == 2
    assert "[SPEECH]: <Subject 2> (S1) <d>[English] Order up!</d>" in ms_prompts[1]
    assert "<Subject 2> (S1): Elena, a sous-chef." in ms_prompts[1]
    assert "<Subject 1>: Marco, a chef." in ms_prompts[1]
    assert "Keep <Audio 1> for <Subject 2> (S1) and <Subject 1>." in ms_prompts[1]
    assert "(S2)" not in ms_prompts[1]

    compound_speaker_prompt = ("Timeline:\n"
                               "[00.00s-03.50s]:\n[VISUAL]: Marco waves.\n"
                               "[SPEECH]: <Subject 1> (S1) <d>[English] Ready?</d>\n\n"
                               "[05.50s-07.00s]:\n[VISUAL]: Elena nods.\n"
                               "[SPEECH]: <Subject 2> (S2) <d>[English] Ready!</d>\n\n"
                               "[07.00s-08.70s]:\n[VISUAL]: Both cheer.\n"
                               "[SPEECH]: <Subject 1> (S1) <d>[English] Let us go!</d>\n"
                               "[SPEECH]: <Subject 2>, <Subject 1> (S2,S1) <d>[English] Cheers!</d>")
    cmp_prompts, _, cmp_count, _, _, _ = splitter.execute(
        prompt=compound_speaker_prompt,
        total_length=209,
        context_length=124,
        context_overlap=39,
        mode="clip_continuation",
        rezero_timestamps=True,
    ).args
    assert cmp_count == 2 and len(cmp_prompts) == 2
    assert "[SPEECH]: <Subject 2> (S1) <d>[English] Ready!</d>" in cmp_prompts[1]
    assert "[SPEECH]: <Subject 1> (S2) <d>[English] Let us go!</d>" in cmp_prompts[1]
    assert "[SPEECH]: <Subject 2>, <Subject 1> (S1,S2) <d>[English] Cheers!</d>" in cmp_prompts[1]

    # Explicit tail_frames and trim_trailing_frames reconstruct exact segment windows even from plain ints
    plain_prompts, plain_lengths, plain_count, plain_total, plain_preview, _ = splitter.execute(
        prompt=detailed_prompt,
        total_length=0,
        context_length=124,
        context_overlap=5,
        mode="clip_continuation",
        segment_lengths=[141, 141, 124],
        tail_frames="22",
        trim_trailing_frames=[0, 0, 1],
    ).args
    assert plain_count == 3 and plain_lengths == [141, 141, 124] and plain_total == 362 and len(plain_prompts) == 3
    assert "overlap 22f [tail_frames]" in plain_preview
    assert "padded 1f [trim_trailing_frames]" in plain_preview
    # Default (prune_summary_prose=False) preserves full summary prose
    assert "A comedic kitchen argument." in plain_prompts[0]

    # Summary with [task tags] retains only the bracketed tag when prune_summary_prose=True, and keeps full prose when False
    tagged_prompt = detailed_prompt.replace("summary:\nA comedic kitchen argument.", "summary:\n[reference generation + audio reuse] Marco argues, then Biscotto jumps on the counter in the finale.")
    pruned_prompts, _, _, _, _, pruned_cfg = splitter.execute(prompt=tagged_prompt, context_length=124, context_overlap=39, prune_summary_prose=True, min_segment_overlap_seconds=0.0).args
    kept_prompts, _, _, _, _, kept_cfg = splitter.execute(prompt=tagged_prompt, context_length=124, context_overlap=39, prune_summary_prose=False).args
    assert "[reference generation + audio reuse]" in pruned_prompts[0]
    assert "jumps on the counter in the finale" not in pruned_prompts[0]
    assert "jumps on the counter in the finale" in kept_prompts[0]
    assert pruned_cfg["prune_summary_prose"] is True and pruned_cfg["min_segment_overlap_seconds"] == 0.0
    assert kept_cfg["prune_summary_prose"] is False and kept_cfg["min_segment_overlap_seconds"] == 0.25

    # Single-wire context_config on encoder splits raw item["prompt"], isolates frame-0 continuation to window 0, and preserves V3 subclass outputs
    from utils_collection_h3_schema_test.helpers import encoder_helpers
    from utils_collection_h3_schema_test.nodes import encoder_nodes

    encoder_nodes.UC_AdvancedMiniMaxH3ImageToVideo.GET_SCHEMA()
    assert len(encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.RETURN_TYPES) == 3
    assert encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.RETURN_NAMES[2] == "trim_frames"
    enc_inputs = {inp.id: inp for inp in encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.define_schema().inputs}
    assert "context_config" in enc_inputs and enc_inputs["context_config"].tooltip

    encoded_items = []
    orig_single = encoder_helpers._minimax_h3_stage3_clip_single
    orig_entries = encoder_helpers._minimax_h3_text_entries
    orig_span = encoder_helpers._conditioning_token_span
    try:
        encoder_helpers._minimax_h3_text_entries = lambda _clip, txt: [txt]
        encoder_helpers._conditioning_token_span = lambda entry: len(str(entry))

        def _fake_single(w_item, s1, _cache):
            encoded_items.append((w_item["prompt"], s1["actual_prompt"], s1.get("continuation_frames"), s1.get("continuation_picture"), w_item.get("continuation_media")))
            return [[f"emb_{len(encoded_items) - 1}", {"prompt_preview": w_item["prompt"][:40]}]]

        encoder_helpers._minimax_h3_stage3_clip_single = _fake_single
        stage1 = {"clip": object(), "actual_prompt": f"frame-0 anchor: {detailed_prompt}", "prompt_length": len(detailed_prompt) + 16, "frame_count": 243, "continuation_frames": "tail", "continuation_picture": "pic"}
        combined = encoder_helpers._minimax_h3_stage3_clip(
            {
                "prompt": tagged_prompt,
                "context_config": pruned_cfg,
                "continuation_media": "media"
            },
            stage1,
            cache=None,
        )
    finally:
        encoder_helpers._minimax_h3_stage3_clip_single = orig_single
        encoder_helpers._minimax_h3_text_entries = orig_entries
        encoder_helpers._conditioning_token_span = orig_span

    assert len(combined) == 3 and len(encoded_items) == 3
    assert encoded_items[0][0] != encoded_items[2][0] and "Marco leans over the butcher block" not in encoded_items[2][0]
    assert "[reference generation + audio reuse]" in encoded_items[0][0]
    assert "jumps on the counter in the finale" not in encoded_items[0][0]
    assert encoded_items[0][2] == "tail" and encoded_items[0][3] == "pic" and encoded_items[0][4] == "media"
    assert encoded_items[1][2] is None and encoded_items[1][3] is None and encoded_items[1][4] is None
    assert encoded_items[2][2] is None and encoded_items[2][3] is None and encoded_items[2][4] is None
    assert [entry[1]["minimax_context_window_bounds"] for entry in combined] == [(0, 36), (25, 61), (35, 71)]
    assert [entry[1]["minimax_context_window_index"] for entry in combined] == [0, 1, 2]

    class _SegLen(int):
        pass

    s0, s1 = _SegLen(141), _SegLen(107)
    s0._uc_overlap_frames, s0._uc_padded_frames = 0, 0
    s1._uc_overlap_frames, s1._uc_padded_frames = 22, 15
    seg_prompts, seg_lengths, seg_count, seg_total, _, _ = splitter.execute([detailed_prompt], segment_lengths=[[s0, s1]]).args
    assert seg_lengths == [141, 107] and seg_count == 2 and seg_total == 226 and len(seg_prompts) == 2
    strict_prompts, _, _, _, _, _ = splitter.execute([detailed_prompt], segment_lengths=[[s0, s1]], min_segment_overlap_seconds=0.0).args
    assert "Marco leans over the butcher block" not in strict_prompts[1]
    sliver_prompts, _, _, _, _, _ = splitter.execute(["Timeline:\n[00.00s-05.75s]:\n[VISUAL]: Part A.\n\n[05.75s-09.50s]:\n[VISUAL]: Part B."], segment_lengths=[[141, 107]], min_segment_overlap_seconds=0.0).args
    assert "Part B." in sliver_prompts[0]


def test_minimax_h3_prompt_repair_contract(monkeypatch):
    node = textgen_nodes.UC_MiniMaxH3PromptRepair
    schema = node.define_schema()
    assert schema.node_id == "UC_MiniMaxH3PromptRepair"
    assert schema.display_name == "H3 Prompt Repair"
    assert schema.category == "advanced/textgen"
    assert [inp.id for inp in schema.inputs] == ["clip", "prompt", "prompt_state", "validation_report"]
    assert [out.display_name for out in schema.outputs] == ["prompt", "prompt_state", "validation_report"]
    assert all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert all(getattr(out, "tooltip", None) for out in schema.outputs)

    load_calls: list[dict[str, object]] = []
    tokenize_calls: list[str] = []
    captured_prompts: list[str] = []

    class _FakeClip:

        def __init__(self, reply_text: str):
            self._reply_text = reply_text

        def tokenize(self, text, **kwargs):
            tokenize_calls.append(text)
            captured_prompts.append(text)
            return {"tokens": text}

        def generate(self, tokens, **kwargs):
            return [1, 2, 3]

        def decode(self, ids, **kwargs):
            return self._reply_text

    monkeypatch.setattr(textgen_nodes, "_load_qwen_textgen_model", lambda clip, **kwargs: (load_calls.append(kwargs) or (None, "cpu")))
    monkeypatch.setattr(textgen_nodes, "_qwen_execution_context", lambda clip, device: contextlib.nullcontext())

    # 1. No-op fast path: empty flagged_lines or empty/malformed prompt_state returns original prompt with zero model loads.
    clean_rep = json.dumps({"valid": True, "flagged_lines": []})
    noop_clip = _FakeClip("unused")
    out_p, out_s, out_r = node.execute(noop_clip, "clean prompt", '{"summary": "ok"}', clean_rep).args
    assert (out_p, out_s, out_r) == ("clean prompt", '{"summary": "ok"}', clean_rep)
    flagged_stub_rep = json.dumps({"valid": False, "flagged_lines": [{"section": "visual", "segment_index": 0, "text": "They run."}]})
    for bad_state in ("", "{not json"):
        bp, bs, br = node.execute(noop_clip, "orig prompt", bad_state, flagged_stub_rep).args
        assert bp == "orig prompt" and bs == bad_state and any("prompt_state is empty" in w for w in json.loads(br)["warnings"])
    assert not load_calls and not tokenize_calls

    # 2. Mocked Qwen3.5 repair on flagged summary (with [task_types]), [VISUAL], multi-line [SPEECH] (speech_index=1), and rollback on bad tag.
    coord = minimax_h3_vlm_nodes.UC_MiniMaxH3VLMResponseSchemaPresets
    compiler = utils_nodes.UC_MiniMaxH3JSONToPrompt
    _, _, ref_cfg = coord.execute("video_timeline_minimax_h3_ref2va_general", False, "", "", 1, 0, 0, "preset_default").args
    repair_doc = {
        "subjects": [
            {
                "id": 1,
                "description": "a woman in red",
                "provenance_pictures": [1]
            },
            {
                "id": 2,
                "description": "a man in blue",
                "provenance_pictures": [1]
            },
        ],
        "retention_analysis": [{
            "target_type": "Picture",
            "target_id": 1,
            "marker": "attribute_transfer",
            "descriptor": "Reference look from <Picture 1>."
        }],
        "summary": {
            "task_types": ["reference generation"],
            "caption": "They walk across <Subject 1>'s room."
        },
        "timeline": [
            {
                "start_seconds": 0.0,
                "end_seconds": 2.5,
                "visual": "<Subject 1> and <Subject 2> face <Picture 1> while they smile.",
                "speech_lines": [
                    {
                        "speaker_alias": "<Subject 1> (S1)",
                        "delivery_before": "calmly",
                        "language": "Warm",
                        "spoken_content": "Hello."
                    },
                    {
                        "speaker_alias": "<Subject 2> (S2)",
                        "delivery_before": "",
                        "language": "Calm",
                        "spoken_content": "Wait for them.",
                        "post_dialogue_note": "while she nods."
                    },
                ],
                "sounds": "Footsteps.",
                "music": "N/A",
            },
            {
                "start_seconds": 2.5,
                "end_seconds": 5.0,
                "visual": "They look at <Picture 1>.",
                "speech_lines": [],
                "sounds": "Room tone.",
                "music": "N/A",
            },
        ],
        "audio_channels": {
            "overall_soundscape": "Quiet hall.",
            "non_diegetic_music": "N/A"
        },
    }
    in_prompt, in_state_str, in_rep_str = compiler.execute(json.dumps(repair_doc), ref_cfg, "sanitize_and_warn", 2, 2.5, True).args
    in_rep = json.loads(in_rep_str)
    assert len(in_rep["flagged_lines"]) == 4

    mock_reply = ("<think>resolve aliases</think>\n"
                  "LINE 0: [reference generation] <Subject 1> and <Subject 2> walk across the room of __H3T0__.\n"
                  "LINE 1: __H3T0__ and __H3T1__ face __H3T2__ while <Subject 1> and <Subject 2> smile.\n"
                  "LINE 2: __H3T0__ __H3T1__ __H3D0__ while <Subject 2> nods.\n"
                  "LINE 3: <Subject 99> looks.")
    rep_prompt, rep_state_str, rep_report_str = node.execute(_FakeClip(mock_reply), in_prompt, in_state_str, in_rep_str).args
    assert len(load_calls) == 1 and len(captured_prompts) == 1
    assert "__H3T2__" in captured_prompts[0] and "__H3D0__" in captured_prompts[0]
    assert "<d>[Calm] Wait for them.</d>" not in captured_prompts[0].split("Lines to repair:", 1)[1]

    rep_state = json.loads(rep_state_str)
    rep_report = json.loads(rep_report_str)
    assert rep_prompt == text_helpers.compile_h3_prompt(rep_state_str)
    assert rep_state["summary"]["text"] == "<Subject 1> and <Subject 2> walk across the room of <Subject 1>."
    assert rep_prompt.count("[reference generation]") == 1
    assert "<Subject 1> and <Subject 2> face <Picture 1> while <Subject 1> and <Subject 2> smile." in rep_prompt
    assert rep_state["segments"][0]["speech"][0]["subject"] == "<Subject 1>"
    assert "while <Subject 2> nods." in rep_prompt and "<d>[Calm] Wait for them.</d>" in rep_prompt
    assert "They look at <Picture 1>." in rep_prompt and "<Subject 99>" not in rep_prompt
    assert [a["rule"] for a in rep_report["autocorrections"]].count("tier2_qwen_repair") == 3
    assert len(rep_report["flagged_lines"]) == 1 and rep_report["flagged_lines"][0]["segment_index"] == 1
    assert any("Tier 2 repair rejected for LINE 3" in w for w in rep_report["warnings"])

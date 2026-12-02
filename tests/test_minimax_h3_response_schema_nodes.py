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

from utils_collection_h3_schema_test import vlm_motion_presets, vlm_presets  # noqa: E402
from utils_collection_h3_schema_test.helpers import minimax_h3_response_schema_helpers as h3_helpers  # noqa: E402
from utils_collection_h3_schema_test.helpers import text_helpers, textgen_helpers  # noqa: E402
from utils_collection_h3_schema_test.nodes import minimax_h3_vlm_nodes, utils_nodes, vlm_nodes  # noqa: E402


def test_minimax_h3_vlm_response_schema_presets_contract():
    node = minimax_h3_vlm_nodes.UC_MiniMaxH3VLMResponseSchemaPresets
    schema = node.define_schema()

    assert schema.node_id == "UC_MiniMaxH3VLMResponseSchemaPresets"
    assert schema.category == "advanced/text"
    assert [inp.id for inp in schema.inputs] == ["preset", "jailbreak", "system_query", "user_query", "downstream_pictures", "downstream_videos", "downstream_audios", "audio_mode"]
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
    assert na_schema["properties"]["audio_channels"]["properties"]["non_diegetic_music"]["enum"] == ["N/A"]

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


def test_minimax_h3_json_to_prompt_contract():
    compiler = utils_nodes.UC_MiniMaxH3JSONToPrompt
    schema = compiler.define_schema()

    assert schema.node_id == "UC_MiniMaxH3JSONToPrompt"
    assert schema.category == "advanced/text"
    assert all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert all(getattr(out, "tooltip", None) for out in schema.outputs)

    coord = minimax_h3_vlm_nodes.UC_MiniMaxH3VLMResponseSchemaPresets

    # A. standalone_4: base (relaxed pronouns + em-dash preserved) & storyboard_t2va (optional Audio + storyboard leak check).
    _, s4_schema, s4_cfg = coord.execute("video_timeline_minimax_h3_base_system_instruction", False, "", "", -1, -1, -1, "preset_default").args
    s4_doc = {
        "timeline": [{
            "start_seconds": 0.0,
            "end_seconds": 5.0,
            "visual": "Wide tracking shot — he carries a lantern across dark reeds under moonlight."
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
    assert "\u2014" in s4_prompt and s4_rep["valid"] is True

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
    assert "(No dialogue)" not in vd_prompt and "(sighs)" not in vd_prompt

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

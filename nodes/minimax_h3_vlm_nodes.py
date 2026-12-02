from comfy_api.latest import io

from ..helpers.minimax_h3_response_schema_helpers import MINIMAX_H3_AUDIO_MODES, build_minimax_h3_response_schema, collect_minimax_h3_vlm_presets, project_h3_instruction_for_json_schema, resolve_minimax_h3_preset_settings
from ..minimax_h3_vlm_experimental_presets import minimax_h3_system_instructions_vlm_experimental
from ..minimax_h3_vlm_presets import minimax_h3_system_instructions_vlm, minimax_h3_vlm_jailbreak_prefix, minimax_h3_vlm_jailbreak_suffix
from ..vlm_motion_presets import motion_system_instructions_vlm
from ..vlm_presets import additional_instructions_vlm, system_instructions_vlm
from .vlm_nodes import ResponseSchema, UC_VLMSysInstrAdvPresets

MiniMaxH3CoordinatorConfig = io.Custom("MINIMAX_H3_COORDINATOR_CONFIG")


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
            inputs=[io.Combo.Input("preset", display_name="minimax_h3_vlm_system_instruction_preset", options=options, default=options[0] if options else "")],
            outputs=[io.String.Output(display_name="system_instruction")],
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
                io.Combo.Input("preset", display_name="minimax_h3_vlm_system_instruction_advanced_preset", options=options, default=options[0] if options else ""),
                io.String.Input("system_query", multiline=True, default=""),
                io.String.Input("user_query", multiline=True, default=""),
                io.Boolean.Input("jailbreak", default=False),
                io.String.Input("system_query_additional", multiline=True, default=""),
            ],
            outputs=[io.String.Output(display_name="system_instruction")],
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
            inputs=[io.Combo.Input("preset", display_name="minimax_h3_vlm_system_instruction_preset_experimental", options=options, default=options[0] if options else "")],
            outputs=[io.String.Output(display_name="system_instruction")],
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
                io.Combo.Input("preset", display_name=("minimax_h3_vlm_system_instruction_advanced_preset_experimental"), options=options, default=options[0] if options else ""),
                io.String.Input("system_query", multiline=True, default=""),
                io.String.Input("user_query", multiline=True, default=""),
                io.Boolean.Input("jailbreak", default=False),
                io.String.Input("system_query_additional", multiline=True, default=""),
            ],
            outputs=[io.String.Output(display_name="system_instruction")],
        )


class UC_MiniMaxH3VLMResponseSchemaPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        return collect_minimax_h3_vlm_presets(system_instructions_vlm, motion_system_instructions_vlm)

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
            description="Prepares a MiniMax H3 VLM system instruction and matching JSON response schema from standard or motion presets, enforcing each preset's exact prompt sections, definition style, audio rules, and downstream media limits.",
            inputs=[
                io.Combo.Input("preset", display_name="minimax_h3_response_schema_preset", options=options, default=default, tooltip="Choose a MiniMax H3 VLM preset. Entries ending with '[motion]' come from the motion-adapted preset collection; all other entries come from the standard VLM preset collection. Each preset automatically selects its exact output sections, subject definition format, and tagging rules."),
                io.Boolean.Input("jailbreak", default=False, tooltip="Wrap the selected preset instruction with the jailbreak prefix and suffix. Leave off by default for standard prompt generation."),
                io.String.Input("system_query", multiline=True, default="", tooltip="Optional high-priority system instructions or paired MiniMax H3 query preset appended to the selected preset. Plain-text section cues are mapped automatically into the active JSON fields."),
                io.String.Input("user_query", multiline=True, default="", tooltip="Optional user prompt requirements appended to the selected preset, including target duration, language, dialogue, or explicit reference tags."),
                io.Int.Input("downstream_pictures", default=-1, min=-1, max=32, step=1, tooltip="Maximum number of downstream reference pictures MiniMax H3 will receive. Leave at -1 to follow the selected preset's natural rule (for example, 0 on standalone presets, 1 or 2 on first/last frame, flexible on ANY2VA and general reference presets), or set 0 to 32 to enforce an exact limit."),
                io.Int.Input("downstream_videos", default=-1, min=-1, max=32, step=1, tooltip="Maximum number of downstream reference videos MiniMax H3 will receive. Leave at -1 to follow the selected preset's natural rule (0 on standalone and first/last frame presets, 1 on attribute-transfer presets, flexible on general reference and ANY2VA presets), or set 0 to 32 to enforce an exact limit."),
                io.Int.Input("downstream_audios", default=-1, min=-1, max=16, step=1, tooltip="Maximum number of downstream reference audio tracks MiniMax H3 will receive. Leave at -1 to follow the selected preset's natural rule (0 on no-audio presets, 1 on dedicated audio transfer presets, flexible multi-audio on general reference and ANY2VA presets), or set 0 to 16 to enforce an exact limit."),
                io.Combo.Input("audio_mode", options=list(MINIMAX_H3_AUDIO_MODES), default="preset_default", tooltip="How downstream audio tracks should be treated. 'preset_default' follows the selected preset's built-in rule; 'none' disables audio references; 'audio_reuse' copies the source soundtrack; 'audio_reference' uses the audio track for voice timbre or style without copying the track directly."),
            ],
            outputs=[
                io.String.Output("system_instruction", display_name="system_instruction", tooltip="Assembled VLM system instruction framed with the active JSON output contract and downstream media limits. Connect to your VLM or Gemini system prompt input."),
                ResponseSchema.Output("response_schema", display_name="response_schema", tooltip="JSON response schema tailored to the selected preset's exact sections and active downstream media limits. Connect to UC_TextGenerate or the Gemini node's Response format input."),
                MiniMaxH3CoordinatorConfig.Output("coordinator_config", display_name="coordinator_config", tooltip="Resolved preset rules, envelope format, alias policy, audio mode, and declared media limits. Connect to H3 JSON to Prompt to render the exact MiniMax H3 prompt and validate output."),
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
    ) -> io.NodeOutput:
        base_instruction = UC_VLMSysInstrAdvPresets._assemble_instruction.__func__(cls, preset, jailbreak, system_query, user_query)
        coordinator_config = resolve_minimax_h3_preset_settings(
            preset=preset,
            downstream_pictures=downstream_pictures,
            downstream_videos=downstream_videos,
            downstream_audios=downstream_audios,
            audio_mode=audio_mode,
        )
        pruned_schema = build_minimax_h3_response_schema(
            preset=preset,
            downstream_pictures=downstream_pictures,
            downstream_videos=downstream_videos,
            downstream_audios=downstream_audios,
            audio_mode=audio_mode,
        )
        final_system_instruction = project_h3_instruction_for_json_schema(base_instruction, pruned_schema, coordinator_config)
        return io.NodeOutput(final_system_instruction, pruned_schema, coordinator_config)

from comfy_api.latest import io

from ..helpers.text_helpers import get_vlm_preset_response_schema
from ..vlm_experimental_presets import system_instructions_vlm_experimental
from ..vlm_legacy_presets import legacy_system_instructions_vlm
from ..vlm_motion_presets import motion_system_instructions_vlm
from ..vlm_presets import additional_instructions_vlm, system_instructions_vlm, system_query_additional_vlm, system_query_raw_vlm

ResponseSchema = io.Custom("GEMINI_RESPONSE_SCHEMA")


class UC_VLMSysInstrPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        return system_instructions_vlm

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        options = sorted(list(presets.keys()))
        default = options[0] if options else ""
        return io.Schema(
            node_id="UC_VLMSysInstrPresets",
            display_name="VLM System Instruction Presets",
            category="advanced/text",
            inputs=[io.Combo.Input("preset", display_name="vlm_system_instruction_preset", options=options, default=default, tooltip="Pick a ready-made instruction for the text/vision model. JSON layout presets also output a matching format rule for structured replies.")],
            outputs=[
                io.String.Output(display_name="system_instruction", tooltip="Selected VLM system instruction text."),
                ResponseSchema.Output("response_schema", display_name="response_schema", tooltip="Matching format rule for JSON presets so the model replies in the exact required fields. Connect to the response_schema or Response format input."),
            ],
        )

    @classmethod
    def execute(cls, preset) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        system_instruction = presets_dict.get(preset, "")
        return io.NodeOutput(system_instruction, get_vlm_preset_response_schema(preset))


class UC_VLMSysInstrPresetsExperimental(UC_VLMSysInstrPresets):

    @classmethod
    def get_presets(cls):
        return system_instructions_vlm_experimental

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        options = sorted(presets)
        default = options[0] if options else ""
        return io.Schema(
            node_id="UC_VLMSysInstrPresetsExperimental",
            display_name="VLM System Instruction Presets Experimental",
            category="advanced/text",
            inputs=[io.Combo.Input("preset", display_name="vlm_system_instruction_preset_experimental", options=options, default=default, tooltip="Pick an experimental instruction preset for the vision/text model.")],
            outputs=[io.String.Output(display_name="system_instruction", tooltip="The selected instruction text to guide how the model writes its reply.")],
        )

    @classmethod
    def execute(cls, preset) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        return io.NodeOutput(presets_dict.get(preset, ""))


class UC_VLMSysInstrLegacyPresets(UC_VLMSysInstrPresets):

    @classmethod
    def get_presets(cls):
        return legacy_system_instructions_vlm

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        options = sorted(presets)
        default = options[0] if options else ""
        return io.Schema(node_id="UC_VLMSysInstrLegacyPresets", display_name="VLM System Instruction Legacy Presets", category="advanced/text", inputs=[io.Combo.Input("preset", display_name="vlm_system_instruction_legacy_preset", options=options, default=default, tooltip="Pick an older saved instruction preset for the vision/text model.")], outputs=[io.String.Output(display_name="system_instruction", tooltip="The selected instruction text to guide how the model writes its reply.")])

    @classmethod
    def execute(cls, preset) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        return io.NodeOutput(presets_dict.get(preset, ""))


class UC_VLMSysInstrMotionPresets(UC_VLMSysInstrPresets):

    @classmethod
    def get_presets(cls):
        return motion_system_instructions_vlm

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        options = sorted(presets)
        default = options[0] if options else ""
        return io.Schema(node_id="UC_VLMSysInstrMotionPresets", display_name="VLM System Instruction Motion Presets", category="advanced/text", inputs=[io.Combo.Input("preset", display_name="vlm_system_instruction_motion_preset", options=options, default=default, tooltip="Pick a motion-focused instruction preset for describing video movement.")], outputs=[io.String.Output(display_name="system_instruction", tooltip="The selected instruction text to guide how the model describes motion.")])

    @classmethod
    def execute(cls, preset) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        return io.NodeOutput(presets_dict.get(preset, ""))


class UC_VLMSysQueryAddPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        base_names = set()
        for key in system_query_additional_vlm:
            base_names.add(key.removesuffix("_prefix").removesuffix("_suffix"))
        return sorted(list(base_names))

    @classmethod
    def define_schema(cls):
        options = cls.get_presets()
        default = options[0] if options else ""
        return io.Schema(
            node_id="UC_VLMSysQueryAddPresets",
            display_name="VLM System Query Add Presets",
            category="advanced/text",
            inputs=[io.Combo.Input("preset", display_name="vlm_system_query_add_preset", options=options, default=default, tooltip="Pick extra instructions to add onto your existing text."), io.String.Input("text", multiline=True, default="", tooltip="Existing instruction text that the selected extra rules will be added to.")],
            outputs=[io.String.Output(display_name="system_instruction", tooltip="Combined instruction text with the chosen extra rules added.")],
        )

    @classmethod
    def execute(cls, preset, text) -> io.NodeOutput:
        prefix = system_query_additional_vlm.get(f"{preset}_prefix", "")
        suffix = system_query_additional_vlm.get(f"{preset}_suffix", "")
        return io.NodeOutput(f"{prefix}{text}{suffix}")


class UC_VLMSysQueryRawPresets(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        options = sorted(system_query_raw_vlm)
        default = options[0] if options else ""
        return io.Schema(node_id="UC_VLMSysQueryRawPresets", display_name="VLM System Query Raw Presets", category="advanced/text", inputs=[io.Combo.Input("preset", display_name="vlm_system_query_raw_preset", options=options, default=default, tooltip="Pick a ready-made extra rule text to output on its own.")], outputs=[io.String.Output(display_name="system_query", tooltip="The selected extra rule text.")])

    @classmethod
    def execute(cls, preset) -> io.NodeOutput:
        return io.NodeOutput(system_query_raw_vlm.get(preset, ""))


class UC_VLMSysInstrAdvPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        return system_instructions_vlm

    @classmethod
    def get_additional_instructions(cls):
        return additional_instructions_vlm

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        options = sorted(list(presets.keys()))
        default = options[0] if options else ""
        return io.Schema(
            node_id="UC_VLMSysInstrAdvPresets",
            display_name="VLM System Instruction Advanced Presets",
            category="advanced/text",
            inputs=[
                io.Combo.Input("preset", display_name="vlm_system_instruction_advanced_preset", options=options, default=default, tooltip="Pick a ready-made instruction for the text/vision model. JSON layout presets also output a matching format rule for structured replies."),
                io.Boolean.Input("jailbreak", default=False, tooltip="When on, adds extra wording before and after the instruction to reduce unnecessary refusals."),
                io.String.Input("system_query", multiline=True, default="", tooltip="Optional extra must-follow rules added after the preset instruction."),
                io.String.Input("user_query", multiline=True, default="", tooltip="Optional extra request details added after the preset instruction."),
            ],
            outputs=[
                io.String.Output(display_name="system_instruction", tooltip="Assembled VLM system instruction text."),
                ResponseSchema.Output("response_schema", display_name="response_schema", tooltip="Matching format rule for JSON presets so the model replies in the exact required fields. Connect to the response_schema or Response format input."),
            ],
        )

    @classmethod
    def _assemble_instruction(cls, preset, jailbreak, system_query, user_query) -> str:
        presets_dict = cls.get_presets()
        additional = cls.get_additional_instructions()

        system_instruction = presets_dict.get(preset, "")

        # Start building the final output
        # Formula: {jailbreak_prefix} + {chosen_preset_content} + {system_query_prefix} + {system_query_string} + {user_query_prefix} + {user_query_string} + {user_query_suffix} + {system_query_suffix} + {jailbreak_suffix}

        result = system_instruction

        # Apply system query wrapping
        if system_query:
            sq_prefix = additional.get("system_query_prefix", "")
            sq_suffix = additional.get("system_query_suffix", "")
            result = result + sq_prefix + system_query

            # Apply user query nesting
            if user_query:
                uq_prefix = additional.get("user_query_prefix", "")
                uq_suffix = additional.get("user_query_suffix", "")
                result = result + uq_prefix + user_query + uq_suffix

            result = result + sq_suffix
        elif user_query:
            # If system_query is empty but user_query is not, just add user query components
            uq_prefix = additional.get("user_query_prefix", "")
            uq_suffix = additional.get("user_query_suffix", "")
            result = result + uq_prefix + user_query + uq_suffix

        # Apply jailbreak wrapping
        if jailbreak:
            jb_prefix = additional.get("jailbreak_prefix", "")
            jb_suffix = additional.get("jailbreak_suffix", "")
            result = jb_prefix + result + jb_suffix

        return result

    @classmethod
    def execute(cls, preset, jailbreak, system_query, user_query) -> io.NodeOutput:
        result = cls._assemble_instruction(preset, jailbreak, system_query, user_query)
        return io.NodeOutput(result, get_vlm_preset_response_schema(preset))


class UC_VLMSysInstrAdvPresetsExperimental(UC_VLMSysInstrAdvPresets):

    @classmethod
    def get_presets(cls):
        return system_instructions_vlm_experimental

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        options = sorted(presets)
        default = options[0] if options else ""
        return io.Schema(
            node_id="UC_VLMSysInstrAdvPresetsExperimental",
            display_name="VLM System Instruction Advanced Presets Experimental",
            category="advanced/text",
            inputs=[io.Combo.Input("preset", display_name="vlm_system_instruction_advanced_preset_experimental", options=options, default=default, tooltip="Pick an experimental instruction preset for the vision/text model."), io.Boolean.Input("jailbreak", default=False, tooltip="When on, adds extra wording before and after the instruction to reduce unnecessary refusals."), io.String.Input("system_query", multiline=True, default="", tooltip="Optional extra must-follow rules added after the preset instruction."), io.String.Input("user_query", multiline=True, default="", tooltip="Optional extra request details added after the preset instruction.")],
            outputs=[io.String.Output(display_name="system_instruction", tooltip="Combined instruction text ready to send to your vision/text model.")],
        )

    @classmethod
    def execute(cls, preset, jailbreak, system_query, user_query) -> io.NodeOutput:
        return io.NodeOutput(cls._assemble_instruction(preset, jailbreak, system_query, user_query))


class UC_VLMSysInstrAdvMotionPresets(UC_VLMSysInstrAdvPresets):

    @classmethod
    def get_presets(cls):
        return motion_system_instructions_vlm

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        options = sorted(presets)
        default = options[0] if options else ""
        return io.Schema(
            node_id="UC_VLMSysInstrAdvMotionPresets",
            display_name="VLM System Instruction Advanced Motion Presets",
            category="advanced/text",
            inputs=[io.Combo.Input("preset", display_name="vlm_system_instruction_advanced_motion_preset", options=options, default=default, tooltip="Pick a motion-focused instruction preset for describing video movement."), io.Boolean.Input("jailbreak", default=False, tooltip="When on, adds extra wording before and after the instruction to reduce unnecessary refusals."), io.String.Input("system_query", multiline=True, default="", tooltip="Optional extra must-follow rules added after the preset instruction."), io.String.Input("user_query", multiline=True, default="", tooltip="Optional extra request details added after the preset instruction.")],
            outputs=[io.String.Output(display_name="system_instruction", tooltip="Combined motion instruction text ready to send to your vision/text model.")],
        )

    @classmethod
    def execute(cls, preset, jailbreak, system_query, user_query) -> io.NodeOutput:
        return io.NodeOutput(cls._assemble_instruction(preset, jailbreak, system_query, user_query))

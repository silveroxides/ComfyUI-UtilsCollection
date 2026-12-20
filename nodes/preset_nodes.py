import re

from comfy_api.latest import io

from .. import presets_collection, presets_video_collection


def escape_prompt_parentheses(text, enabled=False):
    """Backslash-escape unescaped parentheses for downstream prompt-weight parsers."""
    return re.sub(r"(?<!\\)([()])", r"\\\1", text) if enabled else text


class UC_SystemMessagePresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_collection):
            if name.startswith("SYSTEM_MESSAGE"):
                val = getattr(presets_collection, name)
                if isinstance(val, str):
                    if name == "SYSTEM_MESSAGE":
                        presets["F2_SYSTEM_MESSAGE"] = val
                    elif name == "SYSTEM_MESSAGE_UPSAMPLING_I2I":
                        presets["F2_SYSTEM_MESSAGE_UPSAMPLING_I2I"] = val
                    elif name == "SYSTEM_MESSAGE_UPSAMPLING_T2I":
                        presets["F2_SYSTEM_MESSAGE_UPSAMPLING_T2I"] = val
                    elif name.startswith("SYSTEM_MESSAGE_STYLE_"):
                        presets[name.replace("SYSTEM_MESSAGE_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_SystemMessagePresets",
            category="advanced/text",
            display_name="System Message Presets",
            description="Outputs a ready-made system message prompt for image prompt writing.",
            inputs=[
                io.Combo.Input("preset", display_name="system_styles_preset", options=sorted(list(presets.keys())), default="F2_SYSTEM_MESSAGE" if "F2_SYSTEM_MESSAGE" in presets else sorted(list(presets.keys()))[0], tooltip="Pick a saved system message preset to output."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="system_prompt", tooltip="The selected system message text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        system_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(system_prompt, escape_parentheses))


class UC_InstructPromptPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_collection):
            if name.startswith("INSTRUCT_PROMPT_STYLE_"):
                val = getattr(presets_collection, name)
                if isinstance(val, str):
                    presets[name.replace("INSTRUCT_PROMPT_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_InstructPromptPresets",
            category="advanced/text",
            display_name="Instruct Prompt Presets",
            description="Outputs a ready-made instruction prompt for image prompt writing.",
            inputs=[
                io.Combo.Input("preset", display_name="instruct_styles_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Pick a saved instruction prompt preset to output."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="instruct_prompt", tooltip="The selected instruction prompt text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        instruct_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(instruct_prompt, escape_parentheses))


class UC_BonusPromptPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_collection):
            if name.startswith("BONUS_PROMPT_STYLE_"):
                val = getattr(presets_collection, name)
                if isinstance(val, str):
                    presets[name.replace("BONUS_PROMPT_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_BonusPromptPresets",
            category="advanced/text",
            display_name="Bonus Prompt Presets",
            description="Outputs a ready-made bonus style prompt preset.",
            inputs=[
                io.Combo.Input("preset", display_name="bonus_styles_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Pick a saved bonus prompt preset to output."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="bonus_prompt", tooltip="The selected bonus prompt text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        bonus_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(bonus_prompt, escape_parentheses))


class UC_LegacyPromptPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_collection):
            if name.startswith("LEGACY_PROMPT_"):
                val = getattr(presets_collection, name)
                if isinstance(val, str):
                    presets[name.replace("LEGACY_PROMPT_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_LegacyPromptPresets",
            category="advanced/text",
            display_name="Legacy Prompt Presets",
            description="Outputs a saved image prompt from the older preset collection.",
            inputs=[
                io.Combo.Input("preset", display_name="legacy_prompt_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Pick a saved image prompt preset from the older collection."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="legacy_prompt", tooltip="The selected older image prompt text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        legacy_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(legacy_prompt, escape_parentheses))


class UC_LegacyPromptVideoPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_video_collection):
            if name.startswith("LEGACY_PROMPT_"):
                val = getattr(presets_video_collection, name)
                if isinstance(val, str):
                    presets[name.replace("LEGACY_PROMPT_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_LegacyPromptVideoPresets",
            category="advanced/text",
            display_name="Legacy Prompt Video Presets",
            description="Outputs a saved video prompt from the older preset collection.",
            inputs=[
                io.Combo.Input("preset", display_name="legacy_prompt_video_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Pick a saved video prompt preset from the older collection."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="legacy_prompt", tooltip="The selected legacy video prompt text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        legacy_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(legacy_prompt, escape_parentheses))


class UC_SystemMessageVideoPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_video_collection):
            if name.startswith("SYSTEM_MESSAGE"):
                val = getattr(presets_video_collection, name)
                if isinstance(val, str):
                    if name == "SYSTEM_MESSAGE":
                        presets["F2_SYSTEM_MESSAGE"] = val
                    elif name == "SYSTEM_MESSAGE_UPSAMPLING_I2I":
                        presets["F2_SYSTEM_MESSAGE_UPSAMPLING_I2I"] = val
                    elif name == "SYSTEM_MESSAGE_UPSAMPLING_T2I":
                        presets["F2_SYSTEM_MESSAGE_UPSAMPLING_T2I"] = val
                    elif name.startswith("SYSTEM_MESSAGE_STYLE_"):
                        presets[name.replace("SYSTEM_MESSAGE_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_SystemMessageVideoPresets",
            category="advanced/text",
            display_name="System Message Video Presets",
            description="Outputs a ready-made system message prompt for video prompt writing.",
            inputs=[
                io.Combo.Input("preset", display_name="system_video_styles_preset", options=sorted(list(presets.keys())), default="F2_SYSTEM_MESSAGE" if "F2_SYSTEM_MESSAGE" in presets else sorted(list(presets.keys()))[0], tooltip="Pick a saved video system message preset to output."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="system_prompt", tooltip="The selected video system message text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        system_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(system_prompt, escape_parentheses))


class UC_InstructPromptVideoPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_video_collection):
            if name.startswith("INSTRUCT_PROMPT_STYLE_"):
                val = getattr(presets_video_collection, name)
                if isinstance(val, str):
                    presets[name.replace("INSTRUCT_PROMPT_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_InstructPromptVideoPresets",
            category="advanced/text",
            display_name="Instruct Prompt Video Presets",
            description="Outputs a ready-made instruction prompt for video prompt writing.",
            inputs=[
                io.Combo.Input("preset", display_name="instruct_video_styles_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Choose a video instruction style preset."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="instruct_prompt", tooltip="Prompt text for the chosen video instruction style preset.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        instruct_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(instruct_prompt, escape_parentheses))


class UC_BonusPromptVideoPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_video_collection):
            if name.startswith("BONUS_PROMPT_STYLE_"):
                val = getattr(presets_video_collection, name)
                if isinstance(val, str):
                    presets[name.replace("BONUS_PROMPT_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_BonusPromptVideoPresets",
            category="advanced/text",
            display_name="Bonus Prompt Video Presets",
            description="Outputs a ready-made bonus prompt snippet for video workflows.",
            inputs=[
                io.Combo.Input("preset", display_name="bonus_video_styles_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Choose a video bonus prompt preset."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="bonus_prompt", tooltip="Prompt text for the chosen bonus preset.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        bonus_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(bonus_prompt, escape_parentheses))


class UC_EditTargetPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_collection):
            if name.startswith("BONUS_PROMPT_EDIT_TARGET_"):
                val = getattr(presets_collection, name)
                if isinstance(val, str):
                    presets[name.replace("BONUS_PROMPT_EDIT_TARGET_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_EditTargetPresets",
            category="advanced/text",
            display_name="Edit Target Presets",
            description="Outputs a ready-made edit target prompt snippet.",
            inputs=[
                io.Combo.Input("preset", display_name="edit_target_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Choose an edit target preset."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="edit_target_prompt", tooltip="Prompt text for the chosen edit target preset.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        edit_target_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(edit_target_prompt, escape_parentheses))


class UC_EditTargetVideoPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_video_collection):
            if name.startswith("BONUS_PROMPT_EDIT_TARGET_"):
                val = getattr(presets_video_collection, name)
                if isinstance(val, str):
                    presets[name.replace("BONUS_PROMPT_EDIT_TARGET_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_EditTargetVideoPresets",
            category="advanced/text",
            display_name="Edit Target Video Presets",
            description="Outputs a ready-made video edit target prompt snippet.",
            inputs=[
                io.Combo.Input("preset", display_name="edit_target_video_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Selects a video edit target preset."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="edit_target_prompt", tooltip="The selected video edit target prompt text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        edit_target_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(edit_target_prompt, escape_parentheses))


class UC_EditOpPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_collection):
            if name.startswith("INSTRUCT_PROMPT_EDIT_OP_"):
                val = getattr(presets_collection, name)
                if isinstance(val, str):
                    presets[name.replace("INSTRUCT_PROMPT_EDIT_OP_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_EditOpPresets",
            category="advanced/text",
            display_name="Edit Operation Presets",
            description="Outputs a ready-made edit operation prompt snippet.",
            inputs=[
                io.Combo.Input("preset", display_name="edit_op_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Choose an edit operation preset."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="edit_op_prompt", tooltip="Prompt text for the chosen edit operation preset.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        edit_op_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(edit_op_prompt, escape_parentheses))


class UC_EditOpVideoPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_video_collection):
            if name.startswith("INSTRUCT_PROMPT_EDIT_OP_"):
                val = getattr(presets_video_collection, name)
                if isinstance(val, str):
                    presets[name.replace("INSTRUCT_PROMPT_EDIT_OP_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_EditOpVideoPresets",
            category="advanced/text",
            display_name="Edit Operation Video Presets",
            description="Outputs a ready-made video edit operation prompt snippet.",
            inputs=[
                io.Combo.Input("preset", display_name="edit_op_video_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Selects a video edit operation preset."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="edit_op_prompt", tooltip="The selected video edit operation prompt text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        edit_op_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(edit_op_prompt, escape_parentheses))


class UC_CameraShotPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_collection):
            if name.startswith("INSTRUCT_PROMPT_CAMERA_SHOT_"):
                val = getattr(presets_collection, name)
                if isinstance(val, str):
                    presets[name.replace("INSTRUCT_PROMPT_CAMERA_SHOT_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_CameraShotPresets",
            category="advanced/text",
            display_name="Camera Shot Presets",
            description="Outputs a ready-made camera shot prompt snippet.",
            inputs=[
                io.Combo.Input("preset", display_name="camera_shot_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Choose a camera shot preset."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="camera_shot_prompt", tooltip="Prompt text for the chosen camera shot preset.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        camera_shot_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(camera_shot_prompt, escape_parentheses))


class UC_CameraShotVideoPresets(io.ComfyNode):

    @classmethod
    def get_presets(cls):
        presets = {}
        for name in dir(presets_video_collection):
            if name.startswith("INSTRUCT_PROMPT_CAMERA_SHOT_"):
                val = getattr(presets_video_collection, name)
                if isinstance(val, str):
                    presets[name.replace("INSTRUCT_PROMPT_CAMERA_SHOT_", "")] = val
        return presets

    @classmethod
    def define_schema(cls):
        presets = cls.get_presets()
        return io.Schema(
            node_id="UC_CameraShotVideoPresets",
            category="advanced/text",
            display_name="Camera Shot Video Presets",
            description="Outputs a ready-made video camera shot prompt snippet.",
            inputs=[
                io.Combo.Input("preset", display_name="camera_shot_video_preset", options=sorted(list(presets.keys())), default=sorted(list(presets.keys()))[0] if presets else "", tooltip="Selects a video camera shot preset."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[io.String.Output(display_name="camera_shot_prompt", tooltip="The selected video camera shot prompt text.")],
        )

    @classmethod
    def execute(cls, preset, escape_parentheses=False) -> io.NodeOutput:
        presets_dict = cls.get_presets()
        camera_shot_prompt = presets_dict.get(preset, "")
        return io.NodeOutput(escape_prompt_parentheses(camera_shot_prompt, escape_parentheses))


class UC_UnifiedPresets(io.ComfyNode):
    """
    Primitive node that unifies shared presets between SystemMessagePresets,
    InstructPromptPresets, and BonusPromptPresets.
    Outputs selected preset as 'any' type for flexible downstream usage.
    """

    @classmethod
    def get_shared_presets(cls):
        """Get presets that are shared between all three preset sources"""
        system_presets = set(UC_SystemMessagePresets.get_presets().keys())
        instruct_presets = set(UC_InstructPromptPresets.get_presets().keys())
        bonus_presets = set(UC_BonusPromptPresets.get_presets().keys())

        # Find intersection of all three
        shared = system_presets & instruct_presets & bonus_presets
        return sorted(list(shared))

    @classmethod
    def define_schema(cls) -> io.Schema:
        shared_presets = cls.get_shared_presets()
        default_preset = shared_presets[0] if shared_presets else ""

        return io.Schema(
            node_id="UC_UnifiedPresets",
            display_name="Unified Presets (Primitive)",
            category="advanced/primitives",
            description="Pick one shared preset and parenthesis setting to wire into multiple preset nodes at once.",
            inputs=[
                io.Combo.Input("preset", display_name="styles_preset", options=shared_presets, default=default_preset, tooltip="Choose a preset shared across preset nodes."),
                io.Boolean.Input("escape_parentheses", default=False, tooltip="Adds backslashes before parentheses so they are treated as plain text instead of prompt weighting syntax. Leave off unless your prompt breaks or changes weight unexpectedly."),
            ],
            outputs=[
                io.AnyType.Output(display_name="preset", tooltip="Selected preset name to connect to other preset nodes."),
                io.Boolean.Output(display_name="escape_parentheses", tooltip="Selected parenthesis-escaping setting to connect to other preset nodes."),
            ],
        )

    @classmethod
    def execute(cls, preset: str, escape_parentheses: bool = False) -> io.NodeOutput:
        """Forward the selected preset as 'any' type"""
        return io.NodeOutput(preset, escape_parentheses)

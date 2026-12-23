from comfy_api.latest import io

from ..helpers.image_layout_schema_helpers import (
    IMAGE_LAYOUT_COORD_FORMAT_OPTIONS,
    IMAGE_LAYOUT_GENERATION_STAGES,
    IMAGE_LAYOUT_INPUT_COORD_SPACES,
    IMAGE_LAYOUT_PALETTE_OPTIONS,
    IMAGE_LAYOUT_SCHEMA_TARGETS,
    IMAGE_LAYOUT_TARGET_FORMATS,
    IMAGE_LAYOUT_TEXT_FIELD_OPTIONS,
    IMAGE_LAYOUT_VALIDATION_POLICIES,
    MOSS_VLM_PRESET_SPECS,
    build_moss_layout_config,
    build_moss_vlm_response_schema,
    compile_image_layout_json_to_format,
    project_moss_instruction_for_json_schema,
)
from ..helpers.text_helpers import get_vlm_preset_response_schema
from ..moss_vlm_presets import moss_system_instructions_vlm, moss_vlm_jailbreak_prefix, moss_vlm_jailbreak_suffix
from ..vlm_experimental_presets import system_instructions_vlm_experimental
from ..vlm_legacy_presets import legacy_system_instructions_vlm
from ..vlm_motion_presets import motion_system_instructions_vlm
from ..vlm_presets import additional_instructions_vlm, system_instructions_vlm, system_query_additional_vlm, system_query_raw_vlm

ResponseSchema = io.Custom("GEMINI_RESPONSE_SCHEMA")
ImageLayoutConfig = io.Custom("IMAGE_LAYOUT_CONFIG")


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


class UC_MOSSVLMSchemaPresets(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        options = list(MOSS_VLM_PRESET_SPECS.keys())
        default = options[0] if options else ""
        return io.Schema(
            node_id="UC_MOSSVLMSchemaPresets",
            display_name="MOSS VLM Schema Presets",
            category="advanced/text",
            description="Builds a MOSS-Image layout instruction, matching JSON output format, and reusable layout settings from preset options.",
            inputs=[
                io.Combo.Input(
                    "preset",
                    options=options,
                    default=default,
                    tooltip="Pick a MOSS-Image preset. Qwen options expect left-top-right-bottom boxes; standard options expect top-left-bottom-right boxes.",
                ),
                io.Boolean.Input(
                    "jailbreak",
                    default=False,
                    tooltip="When on, wraps the instruction with extra wording before and after to reduce unnecessary refusals while keeping the JSON format intact.",
                ),
                io.String.Input(
                    "system_query",
                    multiline=True,
                    default="",
                    tooltip="Optional extra must-follow rules added after the preset instruction.",
                ),
                io.String.Input(
                    "user_query",
                    multiline=True,
                    default="",
                    tooltip="Optional scene request or extra details added to the instruction.",
                ),
                io.Int.Input(
                    "input_images",
                    default=-1,
                    min=-1,
                    max=16,
                    step=1,
                    tooltip="How many reference images you send to the vision-language model. Leave at -1 to use no fixed count, or set 0 to 16.",
                ),
                io.Int.Input(
                    "spatial_anchor_image",
                    default=1,
                    min=1,
                    max=16,
                    step=1,
                    optional=True,
                    tooltip="Which input image (1-based) provides the main layout and framing when multiple reference images are supplied.",
                ),
                io.String.Input(
                    "image_roles",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Optional line-by-line roles for each input image (for example, '1: spatial_anchor' or '2: subject_identity').",
                ),
                io.Combo.Input(
                    "coord_format",
                    options=list(IMAGE_LAYOUT_COORD_FORMAT_OPTIONS),
                    default="auto_from_preset",
                    tooltip="Box corner order requested from the model. Leave on auto_from_preset to match the selected preset.",
                ),
                io.Combo.Input(
                    "include_palette",
                    options=list(IMAGE_LAYOUT_PALETTE_OPTIONS),
                    default="preset_default",
                    tooltip="Controls whether color palettes are requested in the JSON reply. preset_default follows the preset, required enforces colors, and omit removes them.",
                ),
                io.Combo.Input(
                    "include_text_field",
                    options=list(IMAGE_LAYOUT_TEXT_FIELD_OPTIONS),
                    default="preset_default",
                    tooltip="Controls whether the rendered text field is included for text items. preset_default follows the preset.",
                ),
                io.Int.Input(
                    "min_items",
                    default=0,
                    min=0,
                    max=100,
                    step=1,
                    optional=True,
                    tooltip="Minimum number of layout items requested in the instruction. Leave at 0 for no minimum.",
                ),
                io.Int.Input(
                    "max_items",
                    default=0,
                    min=0,
                    max=100,
                    step=1,
                    optional=True,
                    tooltip="Maximum number of layout items requested in the instruction. Leave at 0 for no upper limit.",
                ),
                io.Combo.Input(
                    "schema_target",
                    options=list(IMAGE_LAYOUT_SCHEMA_TARGETS),
                    default="gemini_safe",
                    optional=True,
                    advanced=True,
                    tooltip="Controls how strict the output format rules are. Leave on gemini_safe for Gemini nodes; UC_TextGenerate users should select strict_local so retry checks catch empty captions, missing descriptions, or wrong item counts.",
                ),
                io.Combo.Input(
                    "generation_stage",
                    options=list(IMAGE_LAYOUT_GENERATION_STAGES),
                    default="single_pass",
                    optional=True,
                    advanced=True,
                    tooltip="Choose single_pass to detect boxes and describe the scene in one pass, stage1_boxes_only to locate item boxes first, or stage2_describe_boxes to write descriptions for fixed boxes from stage1_json.",
                ),
                io.String.Input(
                    "stage1_json",
                    multiline=True,
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional JSON output from a stage1_boxes_only run. Used when generation_stage is set to stage2_describe_boxes so the model keeps the exact item IDs, labels, and bounding boxes.",
                ),
            ],
            outputs=[
                io.String.Output(
                    "system_instruction",
                    display_name="system_instruction",
                    tooltip="Ready-to-use system instruction aligned with the selected JSON format rule. Connect to your vision-language model's system prompt input.",
                ),
                ResponseSchema.Output(
                    "response_schema",
                    display_name="response_schema",
                    tooltip="JSON format rule matching the selected preset and options. Connect to Text Generate or Gemini's response format input.",
                ),
                ImageLayoutConfig.Output(
                    "layout_config",
                    display_name="layout_config",
                    tooltip="Saved preset and coordinate settings for converting the JSON reply into prompts or bounding-box items. Connect to Image Layout JSON to Format.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        preset: str,
        jailbreak: bool = False,
        system_query: str = "",
        user_query: str = "",
        input_images: int = -1,
        spatial_anchor_image: int = 1,
        image_roles: str = "",
        coord_format: str = "auto_from_preset",
        include_palette: str = "preset_default",
        include_text_field: str = "preset_default",
        min_items: int = 0,
        max_items: int = 0,
        schema_target: str = "gemini_safe",
        generation_stage: str = "single_pass",
        stage1_json: str = "",
    ) -> io.NodeOutput:
        response_schema = build_moss_vlm_response_schema(
            preset,
            coord_format=coord_format,
            include_palette=include_palette,
            include_text_field=include_text_field,
            input_images=input_images,
            spatial_anchor_image=spatial_anchor_image,
            image_roles=image_roles,
            min_items=min_items,
            max_items=max_items,
            schema_target=schema_target,
            generation_stage=generation_stage,
            stage1_json=stage1_json,
        )
        base_instruction = moss_system_instructions_vlm.get(preset, "")
        system_instruction = project_moss_instruction_for_json_schema(
            base_instruction,
            response_schema,
            system_query=system_query,
            user_query=user_query,
            input_images=input_images,
            spatial_anchor_image=spatial_anchor_image,
            image_roles=image_roles,
            min_items=min_items,
            max_items=max_items,
            jailbreak=jailbreak,
            jailbreak_prefix=moss_vlm_jailbreak_prefix,
            jailbreak_suffix=moss_vlm_jailbreak_suffix,
            generation_stage=generation_stage,
            stage1_json=stage1_json,
        )
        layout_config = build_moss_layout_config(
            preset,
            coord_format=coord_format,
            include_palette=include_palette,
            include_text_field=include_text_field,
            input_images=input_images,
            spatial_anchor_image=spatial_anchor_image,
            image_roles=image_roles,
            min_items=min_items,
            max_items=max_items,
            jailbreak=jailbreak,
            schema_target=schema_target,
            generation_stage=generation_stage,
        )
        return io.NodeOutput(system_instruction, response_schema, layout_config)


class UC_ImageLayoutJSONToFormat(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ImageLayoutJSONToFormat",
            display_name="Image Layout JSON to Format",
            category="advanced/text",
            description="Checks and converts layout JSON from a vision-language model into a ready-to-use prompt, cleaned JSON, box items, and a validation report.",
            inputs=[
                io.String.Input(
                    "vlm_json",
                    multiline=True,
                    dynamic_prompts=False,
                    default="",
                    tooltip="Raw JSON text returned by your vision-language model.",
                ),
                io.Combo.Input(
                    "target_format",
                    options=list(IMAGE_LAYOUT_TARGET_FORMATS),
                    default="moss_image_layout_json",
                    tooltip="Output text format: MOSS-Image layout JSON, readable MOSS-Image prose, normalized JSON, or a plain caption.",
                ),
                ImageLayoutConfig.Input(
                    "layout_config",
                    optional=True,
                    tooltip="Optional settings from MOSS VLM Schema Presets so coordinate order and validation match the request.",
                ),
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip="Optional image used to fill in width and height automatically when they are left at 0.",
                ),
                io.Int.Input(
                    "width",
                    default=0,
                    min=0,
                    max=16384,
                    step=16,
                    optional=True,
                    tooltip="Target canvas width in pixels. Leave at 0 to match the connected image width.",
                ),
                io.Int.Input(
                    "height",
                    default=0,
                    min=0,
                    max=16384,
                    step=16,
                    optional=True,
                    tooltip="Target canvas height in pixels. Leave at 0 to match the connected image height.",
                ),
                io.Combo.Input(
                    "input_coord_space",
                    options=list(IMAGE_LAYOUT_INPUT_COORD_SPACES),
                    default="auto_from_config_or_json",
                    optional=True,
                    tooltip="Coordinate system used by the incoming boxes. Leave on auto_from_config_or_json to detect from layout_config or the JSON itself.",
                ),
                io.Combo.Input(
                    "validation_policy",
                    options=list(IMAGE_LAYOUT_VALIDATION_POLICIES),
                    default="sanitize_and_warn",
                    optional=True,
                    tooltip="How to handle invalid or out-of-bounds layout fields: fix and report warnings, stop with an error, or ignore.",
                ),
                io.String.Input(
                    "stage1_json",
                    multiline=True,
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional JSON output from a Stage 1 boxes-only run. Locks each item's ID, label, bounding box, source image, and role to Stage 1 and reports any missing or changed items.",
                ),
            ],
            outputs=[
                io.String.Output(
                    "formatted_prompt",
                    display_name="formatted_prompt",
                    tooltip="Final prompt text formatted for the chosen target_format.",
                ),
                io.String.Output(
                    "canonical_json",
                    display_name="canonical_json",
                    tooltip="Cleaned and standardized layout JSON string for reuse or inspection.",
                ),
                io.Array.Output(
                    "elements",
                    display_name="elements",
                    tooltip="Normalized bounding-box items compatible with FLUX.3 Layout Prompt, Ideogram JSON builders, and MOSS-Image tools.",
                ),
                io.String.Output(
                    "validation_report",
                    display_name="validation_report",
                    tooltip="Summary of any warnings, fixes, or errors found while checking the incoming layout JSON.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        vlm_json: str = "",
        target_format: str = "moss_image_layout_json",
        layout_config=None,
        image=None,
        width: int = 0,
        height: int = 0,
        input_coord_space: str = "auto_from_config_or_json",
        validation_policy: str = "sanitize_and_warn",
        stage1_json: str = "",
    ) -> io.NodeOutput:
        if image is not None:
            if width == 0:
                width = int(image.shape[2])
            if height == 0:
                height = int(image.shape[1])
        formatted_prompt, canonical_json, elements, validation_report = compile_image_layout_json_to_format(
            vlm_json,
            target_format=target_format,
            layout_config=layout_config,
            width=width,
            height=height,
            input_coord_space=input_coord_space,
            validation_policy=validation_policy,
            stage1_json=stage1_json,
        )
        return io.NodeOutput(formatted_prompt, canonical_json, elements, validation_report)

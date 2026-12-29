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
            description="Builds a MOSS-Image layout system prompt, matching JSON format rules, and layout settings for Image Layout JSON to Format, supporting both Gemini and local vision-language models as well as optional two-step box-first detection.",
            inputs=[
                io.Combo.Input(
                    "preset",
                    options=options,
                    default=default,
                    tooltip="Chooses the captioning style and expected box corner order for your vision-language model. Default is the standard detailed layout preset. Use Qwen presets for Qwen vision models (left-top-right-bottom boxes) and standard presets for Gemini or other models (top-left-bottom-right boxes); picking the wrong box order swaps horizontal and vertical coordinates.",
                ),
                io.Boolean.Input(
                    "jailbreak",
                    default=False,
                    tooltip="Adds extra framing before and after the system prompt to reduce unnecessary refusals while preserving the JSON format. Default is off for shorter, cleaner prompts; turn on only if your vision-language model refuses benign images.",
                ),
                io.String.Input(
                    "system_query",
                    multiline=True,
                    default="",
                    tooltip="Optional extra rules appended to the system prompt (for example, naming conventions or details the model must include or avoid). Leave empty (default) to use only the preset rules; use this for strict constraints and use the user request field for scene ideas.",
                ),
                io.String.Input(
                    "user_query",
                    multiline=True,
                    default="",
                    tooltip="Optional scene request or focus notes added to the instruction (for example, which character or edit goal to emphasize). Leave empty (default) to have the vision-language model describe the connected image directly.",
                ),
                io.Int.Input(
                    "input_images",
                    default=-1,
                    min=-1,
                    max=16,
                    step=1,
                    tooltip="How many images you are sending to the vision-language model. Leave at -1 (default) or set 1 for single-image analysis, set 0 for text-only planning, or set 2 to 16 to activate per-image keep and discard tracking for multi-image synthesis or editing.",
                ),
                io.Int.Input(
                    "spatial_anchor_image",
                    default=1,
                    min=1,
                    max=16,
                    step=1,
                    optional=True,
                    tooltip="Which connected image defines the main scene framing, background, and bounding-box coordinates when sending 2 or more images (counting from 1 for the first image). Default is 1; raise this when a later reference image should control the overall layout and box positions while other images supply replacement subjects or styling. Ignored for single-image runs.",
                ),
                io.String.Input(
                    "image_roles",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Optional line-by-line notes telling the vision-language model what to keep or omit from each connected image when sending multiple images (for example, '1: main layout and background' or '2: replacement character'). Leave empty (default) for single-image runs or to let the model infer each image's role from your prompt.",
                ),
                io.Combo.Input(
                    "coord_format",
                    options=list(IMAGE_LAYOUT_COORD_FORMAT_OPTIONS),
                    default="auto_from_preset",
                    tooltip="Overrides the bounding-box corner order requested from the vision-language model. Default follows the selected preset automatically; pick top-left-bottom-right or left-top-right-bottom manually only when pairing a preset with a model that uses the opposite order (a mismatch flips box X and Y axes).",
                ),
                io.Combo.Input(
                    "include_palette",
                    options=list(IMAGE_LAYOUT_PALETTE_OPTIONS),
                    default="preset_default",
                    tooltip="Controls whether the vision-language model lists dominant hex colors in the JSON reply. Default follows the preset; requiring colors adds stronger color matching at the cost of longer replies, optional allows them when helpful, and omitting them shortens replies and speeds up generation.",
                ),
                io.Combo.Input(
                    "include_text_field",
                    options=list(IMAGE_LAYOUT_TEXT_FIELD_OPTIONS),
                    default="preset_default",
                    tooltip="Controls whether visible text items include a separate exact-quote text field for signs, logos, or labels. Default follows the preset; enabling preserves exact wording on visible text, while omitting shortens replies when your scenes have no important text.",
                ),
                io.Int.Input(
                    "min_items",
                    default=0,
                    min=0,
                    max=100,
                    step=1,
                    optional=True,
                    tooltip="Minimum number of localized items to request from the vision-language model. Leave at 0 (default) to let the model list only the natural main subjects; raising forces more boxes, which can split minor background details into extra items.",
                ),
                io.Int.Input(
                    "max_items",
                    default=8,
                    min=0,
                    max=100,
                    step=1,
                    optional=True,
                    tooltip="Maximum number of localized items to request. Default 8 keeps replies fast and focused on main subjects; lowering limits the layout to a few key elements, raising captures busier scenes with longer replies, and 0 removes the upper cap.",
                ),
                io.Combo.Input(
                    "schema_target",
                    options=list(IMAGE_LAYOUT_SCHEMA_TARGETS),
                    default="gemini_safe",
                    optional=True,
                    advanced=True,
                    tooltip="Matches JSON format strictness to your vision-language node. Leave on the Gemini-safe default for Gemini API nodes (stricter limits can be rejected by Gemini); choose the strict local option for local Text Generate nodes so validation checks catch empty captions, malformed boxes, or oversized tag and color lists.",
                ),
                io.Combo.Input(
                    "generation_stage",
                    options=list(IMAGE_LAYOUT_GENERATION_STAGES),
                    default="single_pass",
                    optional=True,
                    advanced=True,
                    tooltip="Chooses single-step or two-step layout extraction. Default runs box detection and descriptions in one pass (fastest). Use the boxes-only first step to locate accurate bounding boxes first, then the describe-boxes second step (with the first-step JSON connected below) to write descriptions without shifting boxes.",
                ),
                io.String.Input(
                    "stage1_json",
                    multiline=True,
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional JSON output from a boxes-only first-step run. Leave empty (default) for normal single-pass generation; connect it only during the second step so the vision-language model keeps every item ID, label, and bounding box fixed while writing descriptions.",
                ),
            ],
            outputs=[
                io.String.Output(
                    "system_instruction",
                    display_name="system_instruction",
                    tooltip="System prompt tailored to the selected preset and active JSON format. Connect to the system prompt input of Text Generate or your Gemini vision-language node.",
                ),
                ResponseSchema.Output(
                    "response_schema",
                    display_name="response_schema",
                    tooltip="Structured JSON rules matching your selected preset, item caps, and stage. Connect to the response format input of Text Generate or your Gemini node.",
                ),
                ImageLayoutConfig.Output(
                    "layout_config",
                    display_name="layout_config",
                    tooltip="Saved coordinate order, item limits, and stage settings for this request. Connect to Image Layout JSON to Format so downstream conversion matches how the JSON was requested.",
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
        max_items: int = 8,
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
            description="Checks, cleans, and converts layout JSON from a vision-language model into a ready-to-use MOSS-Image prompt, standardized JSON, bounding-box items, and a validation report, with optional first-step box locking.",
            inputs=[
                io.String.Input(
                    "vlm_json",
                    multiline=True,
                    dynamic_prompts=False,
                    default="",
                    tooltip="JSON text returned by your vision-language model (connect from Text Generate or a Gemini node). Extra markdown fences or surrounding text are stripped automatically; leaving this empty outputs an empty layout.",
                ),
                io.Combo.Input(
                    "target_format",
                    options=list(IMAGE_LAYOUT_TARGET_FORMATS),
                    default="moss_image_layout_json",
                    tooltip="Chooses the style of the formatted prompt output. Default outputs MOSS-Image pixel-centered layout JSON for MOSS-Image encoders; choose MOSS-Image prose for a natural-language paragraph, normalized layout JSON to inspect cleaned 0-to-1000 coordinates, or plain caption and tags for general text-to-image models.",
                ),
                ImageLayoutConfig.Input(
                    "layout_config",
                    optional=True,
                    tooltip="Optional settings connected from MOSS VLM Schema Presets so box corner order and validation match what you requested. Leave disconnected to auto-detect settings from the JSON (connecting it prevents flipped boxes when using Qwen or custom coordinate overrides).",
                ),
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip="Optional reference image used to detect the target canvas width and height automatically when width or height is 0. Connect this whenever your boxes should match an input image's size and aspect ratio; if disconnected with width and height at 0, pixel conversion defaults to 1024x1024.",
                ),
                io.Int.Input(
                    "width",
                    default=0,
                    min=0,
                    max=16384,
                    step=16,
                    optional=True,
                    tooltip="Target output canvas width in pixels used when converting layout boxes into pixel coordinates. Leave at 0 (default) to match the connected image width (or 1024 if no image is connected); raise or lower to match your planned generation width.",
                ),
                io.Int.Input(
                    "height",
                    default=0,
                    min=0,
                    max=16384,
                    step=16,
                    optional=True,
                    tooltip="Target output canvas height in pixels used when converting layout boxes into pixel coordinates. Leave at 0 (default) to match the connected image height (or 1024 if no image is connected); raise or lower to match your planned generation height.",
                ),
                io.Combo.Input(
                    "input_coord_space",
                    options=list(IMAGE_LAYOUT_INPUT_COORD_SPACES),
                    default="auto_from_config_or_json",
                    optional=True,
                    tooltip="Coordinate scale and corner order of the incoming JSON boxes. Leave on automatic detection (default) to read it from the preset settings or JSON metadata; override manually only if boxes from an external model land in the wrong position or scale.",
                ),
                io.Combo.Input(
                    "validation_policy",
                    options=list(IMAGE_LAYOUT_VALIDATION_POLICIES),
                    default="sanitize_and_warn",
                    optional=True,
                    tooltip="How to handle malformed or out-of-range boxes and fields. Default fixes recoverable issues and logs warnings so workflows keep running; choose stop on error for strict debugging, or ignore to skip warning messages.",
                ),
                io.String.Input(
                    "stage1_json",
                    multiline=True,
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional JSON from a boxes-only first-step run. Leave empty (default) for single-pass layouts; connect it only when converting a second-step description reply so every item's ID, label, and bounding box stay locked to the first pass and any drift is reported.",
                ),
            ],
            outputs=[
                io.String.Output(
                    "formatted_prompt",
                    display_name="formatted_prompt",
                    tooltip="Final prompt text formatted in your chosen output style. Connect directly to your text encoder or MOSS-Image prompt input.",
                ),
                io.String.Output(
                    "canonical_json",
                    display_name="canonical_json",
                    tooltip="Cleaned layout JSON with repaired boxes, standardized 0-to-1000 coordinates, and validated fields. Useful for saving, debugging, or feeding into another layout tool.",
                ),
                io.Array.Output(
                    "elements",
                    display_name="elements",
                    tooltip="Standardized bounding-box list compatible with FLUX.3 Layout Prompt, Ideogram JSON builders, Create Bounding Boxes, and MOSS-Image layout tools.",
                ),
                io.String.Output(
                    "validation_report",
                    display_name="validation_report",
                    tooltip="Plain-text summary of warnings, automatic repairs, or errors found while checking the JSON (outputs 'OK' when everything is clean). Connect to a text preview node to inspect.",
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

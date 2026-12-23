from comfy.sd import load_lora_for_models
from comfy.utils import load_torch_file
from comfy_api.latest import io
from folder_paths import get_filename_list, get_folder_paths, get_full_path_or_raise

from ..helpers.loader_helpers import apply_lora_stack_to_model, build_lora_stack_dynamic_combo, extract_lora_stack_entries, load_filtered_lora_for_model, load_sam31_checkpoint, parse_lora_stack_config

_LORA_LOADER_CACHE = None
_LORA_STACK_CACHE = {}


class UC_LoraLoaderCLIPOnly(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_LoraLoaderCLIPOnly",
            display_name="Load LoRA for CLIP Only",
            category="advanced/model",
            description="Applies a LoRA to the text encoder only, changing how prompts are read without altering the image or video model.",
            inputs=[
                io.Clip.Input("clip", tooltip="Connect the text encoder (CLIP) you want to modify with this LoRA."),
                io.Combo.Input("lora_name", get_filename_list("loras"), tooltip="Choose a LoRA to apply to the text encoder. LoRAs without text-encoder data cannot be used here."),
                io.Float.Input("strength_clip", default=1.0, min=-10.0, max=10.0, step=0.05, tooltip="How strongly the LoRA changes how your prompt is read. 1.0 is normal strength, 0 turns it off, and negative values push in the opposite direction."),
            ],
            outputs=[io.Clip.Output(display_name="clip", tooltip="Text encoder with the LoRA applied. Connect to your prompt encoding node.")],
        )

    @classmethod
    def execute(cls, clip, lora_name: str, strength_clip: float) -> io.NodeOutput:
        global _LORA_LOADER_CACHE
        if strength_clip == 0:
            return (io.NodeOutput(clip), )
        # Placeholder for actual LoRA loading logic
        lora_path = get_full_path_or_raise("loras", lora_name)
        lora = None

        if _LORA_LOADER_CACHE is not None:
            if _LORA_LOADER_CACHE[0] == lora_path:
                lora = _LORA_LOADER_CACHE[1]
            else:
                _LORA_LOADER_CACHE = None

        if lora is None:
            lora = load_torch_file(lora_path, safe_load=True)
            _LORA_LOADER_CACHE = (lora_path, lora)

        clip_lora = load_lora_for_models(None, clip, lora, 0, strength_clip)[1]
        return io.NodeOutput(clip_lora)


class UC_LoraLoaderModelOnly(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_LoraLoaderModelOnly",
            display_name="Load LoRA for Model Only (Filtered)",
            category="advanced/model",
            description="Applies a LoRA to your model, with options to limit it to specific parts or layers by name or number.",
            inputs=[
                io.Model.Input("model", tooltip="The diffusion model the LoRA will be applied to."),
                io.Combo.Input("lora_name", options=get_filename_list("loras"), tooltip="Choose a LoRA to apply to the diffusion model."),
                io.Float.Input("strength_model", default=1.0, min=-100.0, max=100.0, step=0.01, tooltip="How strongly to modify the diffusion model. This value can be negative."),
                io.String.Input("layer_filter", multiline=True, default="", tooltip="Optional list of layer name patterns (one per line) to pick which parts of the model get the LoRA. Leave empty to apply to everything."),
                io.String.Input("block_filter", default="", tooltip="Optional list of layer group numbers or ranges (for example: 1, 2, 4-5, 7). Leave empty to apply to all groups."),
                io.Boolean.Input("whitelist", default=True, tooltip="On: apply the LoRA only to the matching parts above. Off: skip the matching parts and apply the LoRA to everything else."),
                io.Boolean.Input("bypass", default=False, optional=True, advanced=True, tooltip="When enabled, applies the LoRA dynamically during generation instead of merging it into the base model weights. Useful when keeping base weights untouched or offloaded."),
            ],
            outputs=[io.Model.Output("model", display_name="model", tooltip="Model with the filtered LoRA applied. Connect to your sampler or next model node.")],
        )

    @classmethod
    def execute(cls, model, lora_name: str, strength_model: float, layer_filter: str = "", block_filter: str = "", whitelist: bool = True, bypass: bool = False) -> io.NodeOutput:
        global _LORA_LOADER_CACHE
        new_model, _LORA_LOADER_CACHE = load_filtered_lora_for_model(model=model, lora_name=lora_name, strength_model=strength_model, layer_filter=layer_filter, block_filter=block_filter, whitelist=whitelist, cache=_LORA_LOADER_CACHE, bypass=bypass)
        return io.NodeOutput(new_model)


class UC_SAM31CheckpointLoader(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_SAM31CheckpointLoader",
            display_name="Load SAM 3.1 Checkpoint",
            category="advanced/model",
            description="Loads a SAM 3.1 model for finding and cutting out objects in images, with an option to keep full number accuracy.",
            inputs=[io.Combo.Input("ckpt_name", options=get_filename_list("checkpoints"), tooltip="SAM 3.1 checkpoint from the checkpoints folder."), io.Combo.Input("precision", options=["auto", "fp32"], default="fp32", tooltip="Use 'fp32' to keep full accuracy and avoid rounding errors on the model and text encoder, or 'auto' to let ComfyUI pick automatically.")],
            outputs=[
                io.Model.Output("model", tooltip="Loaded SAM 3.1 model. Connect to SAM3 Detect or SAM3 Segment Picker."),
                io.Clip.Output("clip", tooltip="Text encoder for SAM 3.1 prompts. Connect to your text prompt node or SAM3 Segment Picker."),
                io.Vae.Output("vae", tooltip="VAE output from the SAM 3.1 checkpoint file."),
            ],
        )

    @classmethod
    def execute(cls, ckpt_name: str, precision: str = "fp32") -> io.NodeOutput:
        checkpoint_path = get_full_path_or_raise("checkpoints", ckpt_name)
        model, clip, vae, _ = load_sam31_checkpoint(checkpoint_path, precision, embedding_directory=get_folder_paths("embeddings"))
        return io.NodeOutput(model, clip, vae)


class UC_LoraStackLoaderModelOnly(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_LoraStackLoaderModelOnly",
            display_name="Load LoRA Stack (Model Only)",
            category="advanced/model",
            description="Applies a stack of LoRAs to a diffusion model using a compact interactive table.",
            search_aliases=["lora", "lora stack", "load lora stack", "lora loader", "stack loader"],
            inputs=[
                io.Model.Input("model", tooltip="The diffusion model the LoRA stack will be applied to."),
                io.String.Input("lora_stack_state", default="[]", multiline=False, socketless=True, advanced=True, tooltip="Saved list of LoRAs and strengths from the table UI (entries also support optional \"bypass\": true). You normally do not need to edit this directly."),
                io.String.Input("stack_config", optional=True, force_input=True, advanced=True, tooltip="Optional text list of LoRAs and strengths (entries may include optional \"bypass\": true to apply that LoRA dynamically without merging into base weights). When connected, it replaces the table above. Connect this node's stack_config output to a text display to see the exact format."),
            ],
            outputs=[
                io.Model.Output("model", display_name="model", tooltip="The diffusion model with all enabled LoRAs applied."),
                io.String.Output("stack_config", display_name="stack_config", tooltip="Text version of the LoRA list currently used by this node (or a blank example if the table is empty)."),
            ],
        )

    @classmethod
    def execute(cls, model, lora_stack_state="[]", stack_config=None, **kwargs) -> io.NodeOutput:
        global _LORA_STACK_CACHE
        entries, serialized_config = parse_lora_stack_config(lora_stack_state=lora_stack_state, stack_config=stack_config)
        new_model, _LORA_STACK_CACHE = apply_lora_stack_to_model(model=model, lora_entries=entries, cache=_LORA_STACK_CACHE)
        return io.NodeOutput(new_model, serialized_config)


class UC_LoraStack(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_LoraStack",
            display_name="LoRA Stack",
            category="advanced/model",
            description="Builds a reusable list of LoRAs to send to a compatible LoRA loader node.",
            search_aliases=["lora", "lora stack", "stack", "dynamic group", "lora template"],
            inputs=[build_lora_stack_dynamic_combo(depth=1, max_depth=15, strength_key="strength")],
            outputs=[io.Custom("COMFY_DYNAMICGROUP_V3").Output("loras", display_name="loras", tooltip="The list of chosen LoRAs and their strengths. Connect to a compatible LoRA loader node.")],
        )

    @classmethod
    def execute(cls, add_lora=None, **kwargs) -> io.NodeOutput:
        entries = extract_lora_stack_entries(add_lora, **kwargs)
        return io.NodeOutput(entries)

import json

import torch
from comfy_api.latest import io

from nodes import MAX_RESOLUTION

from ..helpers.image_helpers import DEPTH_ANYTHING_MULTI_VIEW_MODES, DEPTH_ANYTHING_NORM_SCOPES, DEPTH_ANYTHING_OUTPUT_MODES, DEPTH_ANYTHING_REF_VIEW_STRATEGIES, DEPTH_ANYTHING_RESIZE_METHODS, VIDEO_FRAME_TIMESTAMP_FORMATS, build_yolo_detectors, run_depth_anything, run_yolo_detect
from ..helpers.model_helpers import (
    DEPTH_ANYTHING_MODELS,
    WHISPER_LANGUAGES,
    WHISPER_MODELS,
    YOLO_MODELS,
    apply_minimax_h3_refs_to_conditioning,
    create_minimax_h3_audio_ref,
    create_minimax_h3_image_refs,
    create_minimax_h3_video_ref,
    depth_anything_forward,
    detect_sam3,
    flatten_minimax_h3_ref_collections,
    format_minimax_h3_ref_info,
    format_reference_transcript_phrases,
    get_minimax_h3_latent_upscale_model_names,
    get_minimax_h3_ref_input_fingerprint,
    list_minimax_h3_refs,
    load_depth_anything_model,
    load_minimax_h3_latent_upscale_model,
    load_minimax_h3_ref_collection,
    load_whisper_model,
    load_yolo_model,
    minimax_h3_ref_resolution_grid,
    register_depth_anything_paths,
    register_whisper_paths,
    register_yolo_paths,
    run_whisper,
    save_minimax_h3_ref_collection,
    upscale_minimax_h3_latent,
    yolo_forward,
)
from ..helpers.segment_picker_helpers import DEFAULT_PICKER_CONCEPTS, picker_required_lazy_inputs, run_sam3_segment_picker

WhisperModel = io.Custom("WHISPER_MODEL")
BBoxDetectorType = io.Custom("BBOX_DETECTOR")
SegmDetectorType = io.Custom("SEGM_DETECTOR")
DepthAnythingModel = io.Custom("DEPTH_ANYTHING_MODEL")
register_whisper_paths()
register_yolo_paths()
register_depth_anything_paths()


class UC_WhisperLoader(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_WhisperLoader",
            display_name="Whisper Loader",
            category="utils/audio",
            description="Loads a Whisper speech-to-text model for transcribing or translating audio.",
            inputs=[io.Combo.Input("model_name", options=list(WHISPER_MODELS), default="base", tooltip="Choose a Whisper model from models/whisper. Running this node downloads only the chosen model if you do not have it yet.")],
            outputs=[WhisperModel.Output("whisper_model")],
        )

    @classmethod
    def execute(cls, model_name="base"):
        return io.NodeOutput(load_whisper_model(model_name))


class UC_WhisperTranscribe(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_WhisperTranscribe",
            display_name="Whisper Transcribe",
            category="utils/audio",
            description="Turns speech in audio clips into written text or English translation, outputting one result for each clip.",
            inputs=[
                WhisperModel.Input("whisper_model"),
                io.Audio.Input("audio", tooltip="Connect the audio clip or clips you want to turn into text."),
                io.Combo.Input("task", options=["transcribe", "translate"], default="transcribe", tooltip="Choose 'transcribe' to write out the spoken words in the same language, or 'translate' to turn them into English."),
                io.Combo.Input("language", options=["auto", *WHISPER_LANGUAGES], default="auto", tooltip="Spoken language code, or automatic detection. Translation outputs English."),
                io.Boolean.Input("word_timestamps", default=True, optional=True, tooltip="Find the exact start and end time of every word. Turn on if you want timed word lists or formatted phrase lines."),
                io.Combo.Input("timestamp_format", options=list(VIDEO_FRAME_TIMESTAMP_FORMATS), default="00.000s", optional=True, tooltip="Choose how time labels look in the formatted phrase output (for example: 00.000s)."),
                io.Boolean.Input("silence_filter", default=True, optional=True, advanced=True, tooltip="Trim leading and trailing silence and skip silent gaps before transcribing so Whisper does not invent filler text at the end of clips. Turn off to pass the raw unedited clip directly."),
                io.Float.Input("no_speech_threshold", default=0.6, min=0.0, max=1.0, step=0.05, optional=True, advanced=True, tooltip="How strongly Whisper treats a low-confidence window as silence and skips it. Lower values drop more borderline quiet sections; higher values keep more faint speech."),
                io.Float.Input("hallucination_silence_threshold", default=2.0, min=0.0, max=10.0, step=0.5, optional=True, advanced=True, tooltip="Minimum silence length in seconds around suspicious low-confidence words before dropping them as hallucinations (requires word_timestamps). Set to 0 to disable."),
                io.Boolean.Input("condition_on_previous_text", default=False, optional=True, advanced=True, tooltip="Reuse previous window text as context for the next 30-second window. Off by default to stop repetition loops and silent-tail hallucinations; turn on if long continuous speech needs stronger phrasing continuity."),
            ],
            outputs=[
                io.String.Output("text", is_output_list=True, tooltip="Full written text from each audio clip."),
                io.String.Output("segments", is_output_list=True, tooltip="Structured list of lines with start/end times and text. When word timestamps are on, each line also lists every word, its timing, and how sure the model is."),
                io.String.Output("language", is_output_list=True, tooltip="The spoken language detected or chosen for each audio clip."),
                io.String.Output("formatted_transcription", is_output_list=True, tooltip="Short 4–6 syllable phrase lines labeled with [start–end] times, broken up neatly at punctuation and capital letters."),
            ],
        )

    @classmethod
    def execute(cls, whisper_model, audio, task="transcribe", language="auto", word_timestamps=True, timestamp_format="00.000s", silence_filter=True, no_speech_threshold=0.6, hallucination_silence_threshold=2.0, condition_on_previous_text=False):
        extra_kwargs = {}
        if not silence_filter:
            extra_kwargs["silence_filter"] = silence_filter
        if no_speech_threshold != 0.6:
            extra_kwargs["no_speech_threshold"] = no_speech_threshold
        if hallucination_silence_threshold != 2.0:
            extra_kwargs["hallucination_silence_threshold"] = hallucination_silence_threshold
        if condition_on_previous_text:
            extra_kwargs["condition_on_previous_text"] = condition_on_previous_text
        transcripts, segments, languages = run_whisper(whisper_model, audio, task, language, word_timestamps=word_timestamps, **extra_kwargs)
        formatted = [format_reference_transcript_phrases(json.loads(seg), lang, timestamp_format=timestamp_format) for seg, lang in zip(segments, languages)]
        return io.NodeOutput(transcripts, segments, languages, formatted)


MiniMaxH3Ref = io.Custom("MINIMAX_H3_REF")


class UC_MiniMaxH3RefExtract(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        image_compression_options = [
            io.DynamicCombo.Option(
                key="pooled",
                inputs=[io.Int.Input(
                    "reference_resolution",
                    display_name="reference_resolution",
                    default=256,
                    min=32,
                    step=32,
                    tooltip="Compressed reference size in pixels along the longer edge. Start with 128–512 px; 256 px is the default. Higher values retain more detail but use more memory. The shorter edge follows the source shape. This does not change generation resolution or enlarge the source.",
                )],
            ),
            io.DynamicCombo.Option(key="encode", inputs=[]),
            io.DynamicCombo.Option(
                key="refined",
                inputs=[
                    io.Int.Input(
                        "reference_resolution",
                        display_name="reference_resolution",
                        default=256,
                        min=32,
                        step=32,
                        tooltip="Compressed reference size in pixels along the longer edge. Start with 128–512 px; 256 px is the default. Higher values retain more detail but use more memory. The shorter edge follows the source shape. This does not change generation resolution or enlarge the source.",
                    ),
                    io.Int.Input("refine_steps", default=100, min=1, step=1, tooltip="Suggested starting range: 50–200 steps. Start at 100; use 50 for a quicker attempt, or try 200 if the compressed reference loses detail. Higher values take longer without guaranteeing an improvement."),
                ],
            ),
        ]
        video_compression_options = [
            io.DynamicCombo.Option(key="encode", inputs=[]),
            io.DynamicCombo.Option(
                key="pooled",
                inputs=[
                    io.Int.Input(
                        "reference_resolution",
                        display_name="reference_resolution",
                        default=256,
                        min=32,
                        step=32,
                        tooltip="Compressed reference size in pixels along the longer edge. Start with 128–512 px; 256 px is the default. Higher values retain more detail but use more memory. The shorter edge follows the source shape. This does not change generation resolution or enlarge the source.",
                    ),
                    io.Int.Input("temporal_density", default=16, min=1, step=1, tooltip="How densely the reference represents time across the video. Higher values keep finer motion detail; lower values blend more moments together. The full clip remains covered. Start with 4–16; try 32 or more for longer or complex clips."),
                ],
            ),
            io.DynamicCombo.Option(
                key="refined",
                inputs=[
                    io.Int.Input(
                        "reference_resolution",
                        display_name="reference_resolution",
                        default=256,
                        min=32,
                        step=32,
                        tooltip="Compressed reference size in pixels along the longer edge. Start with 128–512 px; 256 px is the default. Higher values retain more detail but use more memory. The shorter edge follows the source shape. This does not change generation resolution or enlarge the source.",
                    ),
                    io.Int.Input("temporal_density", default=16, min=1, step=1, tooltip="How densely the reference represents time across the video. Higher values keep finer motion detail; lower values blend more moments together. The full clip remains covered. Start with 4–16; try 32 or more for longer or complex clips."),
                    io.Int.Input("refine_steps", default=100, min=1, step=1, tooltip="Suggested starting range: 50–200 steps. Start at 100; use 50 for a quicker attempt, or try 200 if the compressed reference loses detail. Higher values take longer without guaranteeing an improvement."),
                ],
            ),
        ]
        media_type_options = [
            io.DynamicCombo.Option(key="image", inputs=[io.DynamicCombo.Input("compression", options=image_compression_options, tooltip="encode keeps the most detail. pooled makes a smaller reference but loses detail. refined spends extra time improving the compressed reference.")]),
            io.DynamicCombo.Option(key="video", inputs=[io.DynamicCombo.Input("compression", options=video_compression_options, tooltip="encode keeps the most detail. pooled makes a smaller reference but loses detail. refined spends extra time improving the compressed reference.")]),
        ]
        return io.Schema(
            node_id="UC_MiniMaxH3RefExtract",
            display_name="MiniMax H3 Ref Extract",
            category="model/minimax_h3",
            description="Fuses an image batch into one reusable MiniMax H3 reference, or encodes one video clip.",
            search_aliases=["minimax", "h3", "reference", "ref", "image", "video"],
            is_input_list=True,
            inputs=[
                io.Image.Input("images", tooltip="Image mode fuses the batch into one reference. Video mode treats the batch as one 24 fps clip; provide at least five frames."),
                io.Vae.Input("vae", display_name="visual_vae", tooltip="Connect the MiniMax H3 video VAE for both images and video."),
                io.DynamicCombo.Input("media_type", options=media_type_options, tooltip="Choose 'image' to combine still pictures into one reference, or 'video' to turn a sequence of frames into one video clip reference."),
                io.String.Input("description", default="", multiline=True, dynamic_prompts=False, tooltip="Optional notes to save with the reference. These notes do not change your prompt."),
                io.Clip.Input("clip", optional=True, tooltip="Optional MiniMax H3 text/vision encoder. Connect this to save extra prompt-side understanding inside each reference."),
                io.Int.Input("vlm_resolution", default=384, min=0, max=4096, step=32, optional=True, tooltip="Size in pixels to resize images before the optional encoder reads them (256–4096). Values outside that range keep the original size. Only used when clip is connected."),
                io.Int.Input("vlm_reference_start", default=17, min=17, step=1, optional=True, tooltip="Starting label number for this saved reference. Pick different numbers if you combine references created in separate runs so they do not clash."),
                io.Boolean.Input("fuse_images", default=True, optional=True, tooltip="When multiple images are provided: True fuses them into a single blended reference; False creates separate references for each image."),
            ],
            outputs=[MiniMaxH3Ref.Output("ref", display_name="ref", tooltip="Connect to Ref Save to keep these references, or Ref Apply to use them."), io.String.Output("info", display_name="info", tooltip="Summary of the created references, including any video frames left out.")],
        )

    @classmethod
    def execute(cls, images, vae, media_type, description="", clip=None, vlm_resolution=384, vlm_reference_start=17, fuse_images=True) -> io.NodeOutput:
        while isinstance(vae, (list, tuple)):
            vae = vae[0] if len(vae) > 0 else None
        while isinstance(media_type, (list, tuple)):
            media_type = media_type[0] if len(media_type) > 0 else {}
        while isinstance(description, (list, tuple)):
            description = description[0] if len(description) > 0 else ""
        while isinstance(clip, (list, tuple)):
            clip = clip[0] if len(clip) > 0 else None
        while isinstance(vlm_resolution, (list, tuple)):
            vlm_resolution = vlm_resolution[0] if len(vlm_resolution) > 0 else 384
        while isinstance(vlm_reference_start, (list, tuple)):
            vlm_reference_start = vlm_reference_start[0] if len(vlm_reference_start) > 0 else 17
        while isinstance(fuse_images, (list, tuple)):
            fuse_images = fuse_images[0] if len(fuse_images) > 0 else True

        # Unpack nested dynamic combo dictionaries when wrapped in lists by is_input_list
        def _unwrap_scalar_dict(d):
            if isinstance(d, dict):
                return {k: _unwrap_scalar_dict(v) for k, v in d.items()}
            while isinstance(d, (list, tuple)):
                d = d[0] if len(d) > 0 else None
            return d

        media_type = _unwrap_scalar_dict(media_type) or {}
        kind = media_type.get("media_type")
        compression = media_type.get("compression", {})
        mode = compression.get("compression")
        ref_res = compression.get("reference_resolution")
        grid_long_edge = minimax_h3_ref_resolution_grid(ref_res) if mode != "encode" and ref_res is not None else 16
        if kind == "image":
            refs = create_minimax_h3_image_refs(images, vae, mode, grid_long_edge, compression.get("refine_steps", 100), description, clip, vlm_resolution, vlm_reference_start, fuse_images=fuse_images, target_resolution=ref_res)
        else:
            video_frames = torch.cat(images, dim=0) if isinstance(images, (list, tuple)) and all(torch.is_tensor(t) for t in images) else images
            refs = [create_minimax_h3_video_ref(video_frames, vae, mode, grid_long_edge, compression.get("temporal_density", 16), compression.get("refine_steps", 100), description, clip, vlm_resolution, vlm_reference_start)]
        return io.NodeOutput(refs, format_minimax_h3_ref_info(refs))


class UC_MiniMaxH3AudioRefExtract(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3AudioRefExtract",
            display_name="MiniMax H3 Audio Ref Extract",
            category="model/minimax_h3",
            description="Creates a reusable MiniMax H3 reference from an audio clip.",
            search_aliases=["minimax", "h3", "reference", "ref", "audio"],
            inputs=[
                io.Audio.Input("audio", tooltip="Connect one mono or stereo audio clip. Audio references do not guarantee the same voice in generated output."),
                io.Vae.Input("audio_vae", display_name="audio_vae", tooltip="Connect the MiniMax H3 audio VAE, not the video VAE."),
                io.String.Input("description", default="", multiline=True, dynamic_prompts=False, tooltip="Optional notes to save with the audio reference. These notes do not change your prompt."),
            ],
            outputs=[MiniMaxH3Ref.Output("ref", display_name="ref", tooltip="Connect to Ref Save to keep this audio reference, or Ref Apply to use it."), io.String.Output("info", display_name="info", tooltip="Summary of the created audio reference.")],
        )

    @classmethod
    def execute(cls, audio, audio_vae, description="") -> io.NodeOutput:
        refs = [create_minimax_h3_audio_ref(audio, audio_vae, description)]
        return io.NodeOutput(refs, format_minimax_h3_ref_info(refs))


class UC_MiniMaxH3RefLoad(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3RefLoad",
            display_name="MiniMax H3 Ref Load",
            category="model/minimax_h3",
            description="Loads one reference or every member of a saved MiniMax H3 Ref bundle.",
            search_aliases=["minimax", "h3", "reference", "ref", "load"],
            inputs=[io.Combo.Input("filename", options=list_minimax_h3_refs(), tooltip="Choose a saved reference or bundle from ComfyUI/models/minimax_h3_refs or your configured reference folders.")],
            outputs=[MiniMaxH3Ref.Output("ref", display_name="ref", tooltip="Connect to Ref Apply to use this reference, or Ref Save to save another copy."), io.String.Output("info", display_name="info", tooltip="Summary of the loaded reference.")],
        )

    @classmethod
    def fingerprint_inputs(cls, filename):
        return get_minimax_h3_ref_input_fingerprint(filename)

    @classmethod
    def execute(cls, filename) -> io.NodeOutput:
        refs = load_minimax_h3_ref_collection(filename)
        return io.NodeOutput(refs, format_minimax_h3_ref_info(refs))


class UC_MiniMaxH3RefSave(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3RefSave",
            display_name="MiniMax H3 Ref Save",
            category="model/minimax_h3",
            description="Saves connected references separately or together in one bundle file. No sampler is needed.",
            search_aliases=["minimax", "h3", "reference", "ref", "save"],
            inputs=[
                io.String.Input("filename_prefix", default="ref/MiniMax_H3", tooltip="Name for the saved files. Use a slash to add a subfolder. Files are numbered automatically and existing files are not overwritten."),
                io.Autogrow.Input("refs", template=io.Autogrow.TemplatePrefix(MiniMaxH3Ref.Input("ref", optional=True), prefix="ref_", min=1, max=100), tooltip="Connect one or more references to save. Their input order is preserved in either save layout."),
                io.Combo.Input("save_layout", options=["separate", "bundle"], default="separate", optional=True, tooltip="Separate writes one file per ref. Bundle stores all connected refs in one file, preserving their order and kinds."),
            ],
            outputs=[io.String.Output("saved_paths", display_name="saved_paths", is_output_list=True, tooltip="Names of the saved files, including any subfolders.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, filename_prefix, refs: io.Autogrow.Type | None = None, save_layout="separate") -> io.NodeOutput:
        connected_refs = flatten_minimax_h3_ref_collections(refs)
        if not connected_refs:
            raise ValueError("Connect at least one ref to MiniMax H3 Ref Save.")
        if save_layout not in {"separate", "bundle"}:
            raise ValueError("MiniMax H3 Ref save layout must be separate or bundle.")
        return io.NodeOutput(save_minimax_h3_ref_collection(connected_refs, filename_prefix, bundle=save_layout == "bundle"))


class UC_MiniMaxH3RefApply(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3RefApply",
            display_name="MiniMax H3 Ref Apply",
            category="advanced/conditioning",
            description="Adds saved or newly created references to your MiniMax H3 conditioning.",
            search_aliases=["minimax", "h3", "reference", "ref", "conditioning"],
            inputs=[
                io.Conditioning.Input("conditioning", tooltip="Connect conditioning from your MiniMax H3 workflow. Existing settings and references are kept."),
                io.Float.Input("retention", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="Detail to keep in the references connected here. 1 keeps all stored detail; lower values soften detail; 0 leaves these references out. Existing references are unchanged."),
                io.Int.Input("max_ref_tokens", default=0, min=0, step=1, tooltip="Optional maximum combined size allowed for all references. Set to 0 for no limit. If exceeded, the run stops with an error instead of dropping detail."),
                io.Autogrow.Input("refs", template=io.Autogrow.TemplatePrefix(MiniMaxH3Ref.Input("ref", optional=True), prefix="ref_", min=1, max=100), tooltip="Connect one or more references to add. Input order is preserved; references remain separate."),
            ],
            outputs=[io.Conditioning.Output("conditioning", tooltip="Connect to your sampler in place of the original conditioning.")],
        )

    @classmethod
    def execute(cls, conditioning, retention=1.0, max_ref_tokens=0, refs: io.Autogrow.Type | None = None) -> io.NodeOutput:
        connected_refs = flatten_minimax_h3_ref_collections(refs)
        if not connected_refs:
            raise ValueError("Connect at least one ref to MiniMax H3 Ref Apply.")
        return io.NodeOutput(apply_minimax_h3_refs_to_conditioning(conditioning, connected_refs, retention, max_ref_tokens))


class UC_SAM3Detect(io.ComfyNode):
    """SAM3 detection with multi-stage global and overlapping 2D tiled detection."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_SAM3Detect",
            display_name="SAM3 Detect (Tiled)",
            category="image/detection",
            description="Finds and cuts out objects in images using text, boxes, or points with SAM3/SAM3.1. Combines full-image and tiled scanning for clean masks the same size as your image.",
            search_aliases=["sam3", "segment anything", "open vocabulary", "text detection", "segment"],
            inputs=[
                io.Model.Input("model", display_name="model", tooltip="SAM3 or SAM3.1 model loaded from SAM3.1 Checkpoint Loader."),
                io.Image.Input("image", display_name="image", tooltip="Image or batch of images to run detection and segmentation on."),
                io.Conditioning.Input("conditioning", display_name="conditioning", optional=True, tooltip="Connect a text prompt from CLIPTextEncode describing which objects to find and mask."),
                io.BoundingBox.Input("bboxes", display_name="bboxes", force_input=True, optional=True, tooltip="Optional boxes marking the areas where the node should look for and cut out objects."),
                io.String.Input("positive_coords", display_name="positive_coords", force_input=True, optional=True, tooltip='Optional points inside the object you want to include, formatted like [{"x": 100, "y": 200}].'),
                io.String.Input("negative_coords", display_name="negative_coords", force_input=True, optional=True, tooltip='Optional points on areas you want to leave out, formatted like [{"x": 100, "y": 200}].'),
                io.Float.Input("threshold", display_name="threshold", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="Minimum confidence required to keep a detection. Raise to reject weak detections; lower to recover faint targets."),
                io.Int.Input("refine_iterations", display_name="refine_iterations", default=2, min=0, max=5, tooltip="How many extra cleanup passes to run on each object for sharper edges. Set to 0 to skip cleanup."),
                io.Boolean.Input("tiling", display_name="tiling", default=True, tooltip="Scan large images in overlapping tiles as well as all at once to catch small or distant objects, then merge duplicate finds."),
                io.Boolean.Input("edge_padding", display_name="edge_padding", default=True, tooltip="Add a temporary border copied from the image edges while scanning tiles, then trim it off, so objects touching the edges are not cut off."),
                io.Float.Input("border_gap_fill", display_name="border_gap_fill", default=0.02, min=0.0, max=0.1, step=0.005, tooltip="Close tiny gaps between a mask and the image edge (default 0.02 = 2% of image size) to fix edge glitches. Set to 0 to turn off."),
                io.Boolean.Input("individual_masks", display_name="individual_masks", default=False, tooltip="On: output a separate mask for each found object. Off: combine them into one mask per image."),
            ],
            outputs=[io.Mask.Output("masks", tooltip="Found masks at the same size as your input image: one combined mask per image, or one mask per object when individual_masks is on."), io.BoundingBox.Output("bboxes", tooltip="List of detected pixel bounding boxes [x, y, width, height] for each frame.")],
        )

    @classmethod
    def execute(cls, model, image, conditioning=None, bboxes=None, positive_coords=None, negative_coords=None, threshold=0.5, refine_iterations=2, tiling=True, edge_padding=True, border_gap_fill=0.02, individual_masks=False):
        return io.NodeOutput(*detect_sam3(model, image, conditioning, bboxes, positive_coords, negative_coords, threshold, refine_iterations, individual_masks, edge_padding, tiling, border_gap_fill))


class UC_SAM3SegmentPicker(io.ComfyNode):
    """Interactive SAM3 and SAM3.1 segment picker with live canvas selection and mask refinement."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_SAM3SegmentPicker",
            display_name="SAM3 Segment Picker",
            category="image/detection",
            description="Interactive canvas node for SAM3 and SAM3.1 segmentation. Auto-detects concepts, lets you click objects to select or add text, point, and brush masks live, refines selected masks with pixel expand/contract and edge feathering, and outputs combined masks, per-object masks, bounding boxes, and preview images.",
            search_aliases=["sam3 picker", "segment picker", "interactive segment", "click mask", "sam3 canvas", "mask expand feather"],
            inputs=[
                io.Model.Input("model", display_name="model", lazy=True, tooltip="SAM3 or SAM3.1 model loaded from Load SAM 3.1 Checkpoint. Skipped automatically on subsequent runs when the current frame and detection settings are already cached."),
                io.Clip.Input("clip", display_name="clip", lazy=True, tooltip="CLIP text encoder from Load SAM 3.1 Checkpoint, used to encode concepts and interactive text prompts. Skipped automatically when no new text prompts need encoding."),
                io.Image.Input("image", display_name="image", tooltip="Source image to segment. When an image batch is connected, segments the selected frame index."),
                io.Int.Input("frame_index", display_name="frame_index", default=0, min=0, max=99999, step=1, optional=True, tooltip="Which frame to edit when a video or image batch is connected (0 is the first frame). Out-of-range numbers use the nearest valid frame."),
                io.String.Input("concepts", display_name="concepts", default=DEFAULT_PICKER_CONCEPTS, tooltip="Comma-separated labels to detect automatically on run (for example: person, animal, car). Leave blank to add objects interactively only."),
                io.Float.Input("threshold", display_name="threshold", default=0.4, min=0.05, max=0.95, step=0.05, tooltip="Minimum score required to keep a found object. Lower finds more objects (with more mistakes); raise for stricter matches."),
                io.Int.Input("max_per_concept", display_name="max_per_concept", default=8, min=1, max=32, step=1, tooltip="Maximum detections kept per concept or interactive text prompt."),
                io.Float.Input("min_area_ratio", display_name="min_area_ratio", default=0.002, min=0.0, max=0.5, step=0.001, tooltip="Minimum object area relative to the full image. Small fragments below this share are discarded."),
                io.Boolean.Input("tiling", display_name="tiling", default=False, tooltip="Use overlapping tiles on high-resolution images during concept and text prompts to catch small or distant objects."),
                io.Int.Input("refine_iterations", display_name="refine_iterations", default=2, min=0, max=5, step=1, tooltip="High-resolution crop refinement passes for sharper mask edges (0 disables refinement)."),
                io.String.Input("tint_color", display_name="tint_color", default="#FF00FF", advanced=True, tooltip="Highlight color code (like #FF00FF) used to shade selected areas in the tinted preview."),
                io.Float.Input("tint_opacity", display_name="tint_opacity", default=0.3, min=0.0, max=1.0, step=0.05, advanced=True, tooltip="Opacity of the highlight tint over selected regions in the tinted preview image (0 disables tinting)."),
                io.String.Input("picker_state", display_name="picker_state", default="{}", advanced=True, tooltip="Saved choices, prompts, and brush edits handled automatically by the editor canvas."),
                io.Int.Input("expand", display_name="expand", default=0, min=-512, max=512, step=1, optional=True, tooltip="Grow or contract selected output masks in pixels. Positive values expand masks outward to avoid clipped edges; negative values contract masks inward to trim background spillover (0 leaves edges unchanged)."),
                io.Int.Input("feather", display_name="feather", default=0, min=0, max=256, step=1, optional=True, tooltip="Soften the edges of selected masks by this many pixels after expanding or shrinking (0 keeps sharp, hard edges)."),
                io.Boolean.Input("fill_holes", display_name="fill_holes", default=True, optional=True, tooltip="Fill enclosed interior gaps inside detected object masks without overlapping other detected objects. User brush edits are preserved."),
                io.Int.Input("close_radius", display_name="close_radius", default=0, min=0, max=64, step=1, optional=True, tooltip="Optional pixel radius to bridge small edge notches on detected object masks before filling interior holes, without invading other detected objects (0 disables edge closing)."),
            ],
            outputs=[
                io.Mask.Output("mask", tooltip="Combined mask of all selected objects minus active erase or cutout entries, with expand/contract and feathering applied."),
                io.Mask.Output("masks", tooltip="Individual masks for each selected object in selection order, with cutout entries subtracted and expand/contract plus feathering applied."),
                io.BoundingBox.Output("bboxes", tooltip="Pixel bounding boxes enclosing each selected object after expand/contract and feathering, ready for Extract Bounding Box or Adjust Bounding Box."),
                io.Image.Output("tinted_image", tooltip="Input frame tinted over the final combined selection using tint_color and tint_opacity."),
                io.Image.Output("overlay_image", tooltip="Input frame showing all detected and added objects with numbered IDs and stronger highlight on selected items."),
                io.String.Output("selection_json", tooltip="Text summary listing the image size, selected object numbers, and details for every found object."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            is_output_node=True,
            has_intermediate_output=True,
        )

    @classmethod
    def check_lazy_status(cls, image, frame_index=0, concepts=DEFAULT_PICKER_CONCEPTS, threshold=0.4, max_per_concept=8, min_area_ratio=0.002, tiling=True, refine_iterations=2, tint_color="#FF00FF", tint_opacity=0.3, picker_state="{}", expand=0, feather=0, fill_holes=True, close_radius=0, model=None, clip=None, **kwargs) -> list[str]:
        hidden = getattr(cls, "hidden", None)
        return picker_required_lazy_inputs(
            image=image,
            frame_index=frame_index,
            concepts=concepts,
            threshold=threshold,
            max_per_concept=max_per_concept,
            min_area_ratio=min_area_ratio,
            tiling=tiling,
            refine_iterations=refine_iterations,
            picker_state=picker_state,
            model=model,
            clip=clip,
            dynprompt=getattr(hidden, "dynprompt", None),
            unique_id=getattr(hidden, "unique_id", None),
        )

    @classmethod
    def execute(cls, image, model=None, clip=None, frame_index=0, concepts=DEFAULT_PICKER_CONCEPTS, threshold=0.4, max_per_concept=8, min_area_ratio=0.002, tiling=True, refine_iterations=2, tint_color="#FF00FF", tint_opacity=0.3, picker_state="{}", expand=0, feather=0, fill_holes=True, close_radius=0) -> io.NodeOutput:
        hidden = getattr(cls, "hidden", None)
        mask, masks, bboxes, tinted_image, overlay_image, selection_json, payload = run_sam3_segment_picker(model=model, clip=clip, image=image, frame_index=frame_index, concepts=concepts, threshold=threshold, max_per_concept=max_per_concept, min_area_ratio=min_area_ratio, tiling=tiling, refine_iterations=refine_iterations, tint_color=tint_color, tint_opacity=tint_opacity, picker_state=picker_state, expand=expand, feather=feather, fill_holes=fill_holes, close_radius=close_radius, dynprompt=getattr(hidden, "dynprompt", None), unique_id=getattr(hidden, "unique_id", None))
        return io.NodeOutput(mask, masks, bboxes, tinted_image, overlay_image, selection_json, ui={"uc_segment_picker": [payload]})


class UC_YOLODetectorLoader(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_YOLODetectorLoader",
            display_name="YOLO Detector Loader",
            category="image/detection",
            description="Loads a YOLOv8 or YOLO11 detector to find objects, boxes, or cutout masks. Missing files download automatically when run.",
            search_aliases=["yolo", "yolov8", "yolo11", "bbox detector", "segm detector", "adetailer", "impact"],
            inputs=[io.Combo.Input(
                "model_name",
                options=list(YOLO_MODELS),
                default="segm/face_yolov8m-seg_60.safetensors",
                tooltip="Choose which YOLO detector model to load from models/yolo/segm or models/yolo/bbox. segm/ models produce both bounding boxes and contour masks; bbox/ models produce rectangular bounding boxes. Missing files download on execution.",
            )],
            outputs=[
                BBoxDetectorType.Output("bbox_detector", tooltip="Bounding-box detector for YOLO Detect, FaceDetailer, DetailerForEach, or BboxDetector nodes."),
                SegmDetectorType.Output("segm_detector", tooltip="Silhouette segmentation detector when a segm/ model is selected; empty placeholder when a bbox/ model is selected."),
            ],
        )

    @classmethod
    def execute(cls, model_name="segm/face_yolov8m-seg_60.safetensors"):
        return io.NodeOutput(*build_yolo_detectors(load_yolo_model(model_name), yolo_forward))


class UC_YOLODetect(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_YOLODetect",
            display_name="YOLO Detect",
            category="image/detection",
            description="Finds faces, people, hands, skin, hair, or watermarks in images or videos using YOLO models, outputting masks and boxes.",
            search_aliases=["yolo", "yolov8", "yolo11", "detect", "segment", "watermark", "face", "hand", "person", "hair", "skin"],
            inputs=[
                io.Image.Input("image", tooltip="Image or ordered video-frame batch to scan for target objects."),
                BBoxDetectorType.Input("bbox_detector", optional=True, tooltip="Connect bbox_detector from YOLO Detector Loader to detect rectangular boxes (used only if segm_detector is not connected)."),
                SegmDetectorType.Input("segm_detector", optional=True, tooltip="Connect segm_detector from YOLO Detector Loader to run contour segmentation mask detection. Takes priority when both detectors are connected."),
                io.Float.Input("threshold", default=0.3, min=0.0, max=1.0, step=0.01, tooltip="Minimum confidence required to keep a detection. Raise to reject weak detections; lower to recover faint or partly hidden targets."),
                io.Float.Input("nms_threshold", default=0.45, min=0.0, max=1.0, step=0.01, tooltip="Overlap limit for removing duplicate boxes on the same object. Lower removes overlapping duplicates more aggressively; higher keeps nearby targets separate."),
                io.Int.Input("dilation", default=0, min=-512, max=512, step=1, tooltip="Expands or shrinks found masks in pixels. Positive values grow the mask outward; negative values shrink it inward."),
                io.Int.Input("drop_size", default=10, min=1, max=MAX_RESOLUTION, step=1, tooltip="Ignore detections whose width or height is this many pixels or smaller. Raise to filter tiny specks; lower to keep small distant objects."),
                io.Int.Input("max_detections", default=300, min=1, max=1000, step=1, tooltip="Maximum detections kept per frame, highest confidence first."),
                io.Int.Input("batch_size", default=5, min=1, max=64, step=1, tooltip="How many images or video frames to scan at once. Lower this if you run out of GPU memory."),
                io.Boolean.Input("individual_masks", default=False, tooltip="When off, returns one combined mask per input frame. When on, returns a separate mask for each individual detection."),
                io.String.Input("labels", default="all", tooltip="Keep all categories with 'all', or enter comma-separated category names (face, person, hand, skin, hair, watermark) to filter detections."),
                io.Boolean.Input("temporal_filter", default=False, tooltip="Video frames only: fill missed detections on frames where neighboring frames across batch_size chunks confirm the same object. Leave off for unrelated still images."),
                io.Int.Input("temporal_radius", default=2, min=1, max=30, step=1, tooltip="Only when temporal_filter is on: how many frames before and after to check to fill in missed detections (2 checks up to 4 neighboring frames)."),
                io.Int.Input("temporal_min_support", default=2, min=1, max=60, step=1, tooltip="Only when temporal_filter is on: how many nearby frames must see the object before filling a gap. Lower fills longer gaps; higher requires stronger agreement."),
                io.Float.Input("temporal_match_iou", default=0.3, min=0.0, max=1.0, step=0.01, tooltip="Only when temporal_filter is on: how much two boxes must overlap across nearby frames to count as the same object. Lower for fast motion; raise for still subjects."),
            ],
            outputs=[
                io.Mask.Output("masks", tooltip="Detected masks at input image dimensions: one combined mask per frame when individual_masks is off, or one mask per detection when on."),
                io.BoundingBox.Output("bboxes", tooltip="Detected pixel bounding boxes (x, y, width, height) for SAM3 Detect, Extract Bounding Box, Adjust Bounding Box, or Ideogram crop workflows."),
            ],
        )

    @classmethod
    def execute(cls, image, bbox_detector=None, segm_detector=None, threshold=0.3, nms_threshold=0.45, dilation=0, drop_size=10, max_detections=300, batch_size=5, individual_masks=False, labels="all", temporal_filter=False, temporal_radius=2, temporal_min_support=2, temporal_match_iou=0.3):
        return io.NodeOutput(*run_yolo_detect(
            image,
            bbox_detector=bbox_detector,
            segm_detector=segm_detector,
            threshold=threshold,
            nms_threshold=nms_threshold,
            dilation=dilation,
            drop_size=drop_size,
            max_detections=max_detections,
            batch_size=batch_size,
            individual_masks=individual_masks,
            labels=labels,
            temporal_filter=temporal_filter,
            temporal_radius=temporal_radius,
            temporal_min_support=temporal_min_support,
            temporal_match_iou=temporal_match_iou,
        ))


class UC_DepthAnythingV3Loader(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_DepthAnythingV3Loader",
            display_name="Depth Anything V3 Loader",
            category="image/depth",
            description="Loads a Depth Anything V3 model to estimate distance and depth from images or videos. Missing files download automatically when run.",
            search_aliases=["depth anything", "depth anything v3", "da3", "depth loader", "monocular depth", "multiview depth"],
            inputs=[io.Combo.Input(
                "model_name",
                options=list(DEPTH_ANYTHING_MODELS),
                default="da3_large.safetensors",
                tooltip="Choose which Depth Anything V3 checkpoint to load from models/depthanything3. da3_small, da3_base, and da3_large support single-image and multi-view depth, confidence, and camera pose estimation; da3mono_large is specialized for single-image depth and sky detection. Missing files download on execution.",
            )],
            outputs=[DepthAnythingModel.Output("da3_model", tooltip="Loaded Depth Anything V3 model for the Depth Anything V3 estimation node.")],
        )

    @classmethod
    def execute(cls, model_name="da3_large.safetensors"):
        return io.NodeOutput(load_depth_anything_model(model_name))


class UC_DepthAnythingV3(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_DepthAnythingV3",
            display_name="Depth Anything V3",
            category="image/depth",
            description="Creates depth maps, sky masks, confidence masks, and camera estimates from images or videos using Depth Anything V3, with controls to trim extreme near or far values.",
            search_aliases=["depth anything", "depth anything v3", "da3", "depth map", "controlnet depth", "disparity", "camera pose", "sky mask"],
            inputs=[
                DepthAnythingModel.Input("da3_model", tooltip="Connect da3_model from Depth Anything V3 Loader."),
                io.Image.Input("image", tooltip="Single image, multi-view image batch, or ordered video-frame batch to estimate depth from."),
                io.Int.Input("process_res", default=504, min=14, max=4096, step=14, tooltip="Target processing size in pixels before rounding or cropping to a multiple of 14. 504 is the model default; raise for finer depth edges at higher memory cost, or lower for faster processing."),
                io.Combo.Input(
                    "resize_method",
                    options=list(DEPTH_ANYTHING_RESIZE_METHODS),
                    default="upper_bound_resize",
                    tooltip="How images are resized to process_res and rounded to multiples of 14 pixels. upper_bound fits the longer edge; lower_bound fits the shorter edge. resize stretches slightly; crop trims the edges.",
                ),
                io.Combo.Input(
                    "multi_view_mode",
                    options=list(DEPTH_ANYTHING_MULTI_VIEW_MODES),
                    default="independent",
                    tooltip="For image batches on any-view models (da3_small, da3_base, da3_large): independent estimates each frame on its own; multi_view links frames within each batch_size chunk for shared 3D scale and relative camera poses. da3mono_large always processes frames independently.",
                ),
                io.Combo.Input(
                    "ref_view_strategy",
                    options=list(DEPTH_ANYTHING_REF_VIEW_STRATEGIES),
                    default="saddle_balanced",
                    tooltip="Multi-view mode only (3+ frames): chooses which frame acts as the main reference. saddle_balanced picks an average view; saddle_sim_range picks a view spanning the widest scene change; first or middle always picks that frame.",
                ),
                io.Combo.Input(
                    "output_mode",
                    options=list(DEPTH_ANYTHING_OUTPUT_MODES),
                    default="disparity",
                    tooltip="disparity (best for ControlNet Depth) makes nearby objects bright white and far backgrounds dark black, giving stronger separation for close subjects. depth spreads distance evenly from near to far. raw_depth leaves raw unscaled values.",
                ),
                io.Combo.Input(
                    "normalization_scope",
                    options=list(DEPTH_ANYTHING_NORM_SCOPES),
                    default="per_frame",
                    tooltip="When scaling disparity or depth to 0–1: per_frame scales each frame independently for maximum single-image contrast; per_batch scales across the whole batch together to keep consistent brightness across video frames or multi-view sets.",
                ),
                io.Float.Input("percentile_clip", default=0.0, min=0.0, max=10.0, step=0.1, tooltip="Trim this percentage off both the nearest and farthest extremes before mapping depth to black-and-white. 0 keeps the full range; 2 trims 2% from each end."),
                io.Boolean.Input("invert_depth", default=False, tooltip="Flips 0–1 depth output so closer surfaces are black (0) and farther surfaces are white (1). Ignored in raw_depth mode."),
                io.Boolean.Input("sky_fill", default=True, tooltip="On da3mono_large, pulls sky areas closer to the farthest solid object so huge empty skies do not flatten the depth detail in the foreground."),
                io.Boolean.Input("keep_model_size", default=False, tooltip="When off, resizes the output depth map, confidence mask, and sky mask back to the input image dimensions. When on, keeps the 14-pixel-aligned processing dimensions."),
                io.Int.Input("batch_size", default=4, min=1, max=64, step=1, tooltip="How many images or video frames to process together at once. Lower if GPU memory runs out; raise in multi_view mode so more frames share the same depth scale."),
                io.Float.Input("lower_clip_percentile", default=0.0, min=0.0, max=99.0, step=0.1, tooltip="Extra percentage to trim off the lowest (darkest) depth values before mapping to black-and-white. Uses whichever is larger between this and percentile_clip."),
                io.Float.Input("upper_clip_percentile", default=0.0, min=0.0, max=99.0, step=0.1, tooltip="Extra percentage to trim off the highest (brightest) depth values before mapping to black-and-white. Uses whichever is larger between this and percentile_clip (combined trim must be under 100%)."),
            ],
            outputs=[
                io.Image.Output("depth_image", tooltip="Grayscale depth map image ready for ControlNet Depth, MOSS-Image depth control, or preview."),
                io.Mask.Output("depth_mask", tooltip="Single-channel depth mask with the same values as depth_image."),
                io.Mask.Output("confidence", tooltip="0–1 mask showing how sure the model is about the depth at each pixel (white = sure, black = unsure). Always white on da3mono_large."),
                io.Mask.Output("sky_mask", tooltip="Mask where white marks sky areas on da3mono_large. Always black on the other models."),
                io.String.Output("camera_poses", tooltip="Structured list of estimated camera position, angle, lens info, and field of view for each frame (empty on da3mono_large)."),
            ],
        )

    @classmethod
    def execute(
        cls,
        da3_model,
        image,
        process_res=504,
        resize_method="upper_bound_resize",
        multi_view_mode="independent",
        ref_view_strategy="saddle_balanced",
        output_mode="disparity",
        normalization_scope="per_frame",
        percentile_clip=0.0,
        invert_depth=False,
        sky_fill=True,
        keep_model_size=False,
        batch_size=4,
        lower_clip_percentile=0.0,
        upper_clip_percentile=0.0,
    ):
        return io.NodeOutput(*run_depth_anything(
            da3_model,
            image,
            process_res=process_res,
            resize_method=resize_method,
            multi_view_mode=multi_view_mode,
            ref_view_strategy=ref_view_strategy,
            output_mode=output_mode,
            normalization_scope=normalization_scope,
            percentile_clip=percentile_clip,
            invert_depth=invert_depth,
            sky_fill=sky_fill,
            keep_model_size=keep_model_size,
            batch_size=batch_size,
            lower_clip_percentile=lower_clip_percentile,
            upper_clip_percentile=upper_clip_percentile,
            forward=depth_anything_forward,
        ))


class UC_MiniMaxH3LatentUpscaleLoader(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3LatentUpscaleLoader",
            display_name="MiniMax H3 Latent Upscale Loader",
            category="model/loaders",
            description="Loads a MiniMax H3 latent upscaler model from models/latent_upscale_models so you can enlarge videos before decoding.",
            search_aliases=["minimax h3 latent upscaler", "h3 latent upscale loader", "minimax upscaler", "latent upscale model"],
            inputs=[io.Combo.Input(
                "model_name",
                options=get_minimax_h3_latent_upscale_model_names(),
                tooltip="Select a MiniMax H3 2D (2d_conv_v1) or 3D (3d_conv_v1) .safetensors checkpoint placed in ComfyUI/models/latent_upscale_models. 2D checkpoints cover 1.1x to 4.0x scales at half the size and support 6 sharpness levels; 3D checkpoints target 2x, 2.25x, 2.5x, and 4x.",
            )],
            outputs=[io.LatentUpscaleModel.Output("model", tooltip="Loaded MiniMax H3 latent upscale model compatible with MiniMax H3 Latent Upscale and Core MiniMax H3 Latent Upscale With Model.")],
        )

    @classmethod
    def execute(cls, model_name: str) -> io.NodeOutput:
        return io.NodeOutput(load_minimax_h3_latent_upscale_model(model_name))


class UC_MiniMaxH3LatentUpscale(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3LatentUpscale",
            display_name="MiniMax H3 Latent Upscale",
            category="model/latent/minimax",
            description="Enlarges a MiniMax H3 video latent directly without converting back to frames first, keeping any attached audio unchanged.",
            search_aliases=["minimax h3 latent upscale", "h3 latent upscaler", "minimax video upscale", "h3 hires latent"],
            inputs=[
                io.LatentUpscaleModel.Input("model", tooltip="Connect model from MiniMax H3 Latent Upscale Loader or Core Load Latent Upscale Model."),
                io.Latent.Input("samples", tooltip="MiniMax H3 joint audio-video latent or standalone video latent to upscale. When an audio stream is present, it passes through untouched."),
                io.DynamicCombo.Input(
                    "mode",
                    tooltip="Choose how to set the new size: multiply the current size, enter exact pixel width and height, or pick a total megapixel target that keeps the same shape.",
                    options=[
                        io.DynamicCombo.Option("scale_by", [io.Float.Input("scale", default=2.0, min=1.0, max=4.0, step=0.05, tooltip="Multiplier applied to both width and height (1.0 leaves size unchanged; 2.0 doubles width and height).")]),
                        io.DynamicCombo.Option(
                            "dimensions",
                            [
                                io.Int.Input("width", default=1280, min=64, max=MAX_RESOLUTION, step=32, tooltip="Target output width in pixels before rounding to the alignment grid."),
                                io.Int.Input("height", default=704, min=64, max=MAX_RESOLUTION, step=32, tooltip="Target output height in pixels before rounding to the alignment grid."),
                            ],
                        ),
                        io.DynamicCombo.Option("megapixels", [io.Float.Input("megapixels", default=1.0, min=0.1, max=16.0, step=0.05, tooltip="Target total pixel area in megapixels while preserving the input aspect ratio (1.0 is roughly 1344x768 at 16:9).")]),
                    ],
                ),
                io.Int.Input("sharpness", default=1, min=1, max=6, step=1, tooltip="Detail crispness for 2D checkpoints trained with sharpness levels: 1 stays closest to the source (recommended default), while 6 adds the strongest edge crispness. Ignored on 3D checkpoints."),
                io.Int.Input("align", default=32, min=16, max=512, step=16, tooltip="Rounds output width and height to a multiple of this number. Keep at 32 to avoid border glitches in MiniMax H3."),
                io.DynamicCombo.Input(
                    "temporal_chunking",
                    tooltip="How 2D models handle long clips: 'chunked' processes pieces at a time to save GPU memory without losing smooth motion; 'single_pass' processes the whole clip at once. (3D models always split automatically.)",
                    options=[
                        io.DynamicCombo.Option("chunked", [io.Int.Input("chunk_frames", default=32, min=4, max=256, step=4, tooltip="How many video frames each chunk finishes at a time on 2D models (neighboring frames are included automatically for smooth motion). Lower if GPU memory runs out.")]),
                        io.DynamicCombo.Option("single_pass", []),
                    ],
                ),
            ],
            outputs=[io.Latent.Output("latent", tooltip="Upscaled MiniMax H3 latent ready for second-pass refinement sampling or VAE decoding.")],
        )

    @classmethod
    def execute(cls, model, samples, mode, sharpness: int = 1, align: int = 32, temporal_chunking: dict | None = None) -> io.NodeOutput:
        return io.NodeOutput(upscale_minimax_h3_latent(model, samples, mode, align=align, sharpness=sharpness, temporal_chunking=temporal_chunking))

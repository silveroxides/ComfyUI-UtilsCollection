import logging
import math

import comfy.model_management as mm
import torch
from comfy_api.latest import io
from tqdm import tqdm

import nodes

from ..helpers.helper_functions import ASPECT_RATIOS, AspectRatio, resize_nchw, round_to_nearest
from ..helpers.parameter_helpers import h3_video_length_from_seconds, select_video_resolution
from ..helpers.video_helpers import prepare_video_audio_for_h3, resample_video_frames_to_24fps


class UC_AdjustedResolutionParameters(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_AdjustedResolutionParameters",
            display_name="Adjusted Resolution",
            category="utils",
            inputs=[
                io.Int.Input(id="width", default=1024, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input(id="height", default=1024, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input(id="batch_size", default=1, min=1, max=4096),
                io.Float.Input(id="scale_by", default=1.0, min=0.0, max=10.0, step=0.1, tooltip="Scale used for the larger output resolution."),
                io.Int.Input(id="multiple", default=16, min=4, max=128, step=4, tooltip="Round the larger resolution to this pixel multiple."),
            ],
            outputs=[io.Int.Output(display_name="Width"), io.Int.Output(display_name="Height"), io.Int.Output(display_name="Upscaled Width"), io.Int.Output(display_name="Upscaled Height"), io.Int.Output(display_name="Batch")],
        )

    @classmethod
    def execute(cls, width: int, height: int, batch_size: int, scale_by: float, multiple: int) -> io.NodeOutput:
        adjusted_width = round_to_nearest(width, multiple)
        adjusted_height = round_to_nearest(height, multiple)
        upscaled_width = round_to_nearest(width * scale_by, multiple)
        upscaled_height = round_to_nearest(height * scale_by, multiple)
        return io.NodeOutput(adjusted_width, adjusted_height, upscaled_width, upscaled_height, batch_size)


class UC_ResolutionSelectorExtended(io.ComfyNode):
    """Calculate width and height from aspect ratio and megapixel target."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_ResolutionSelectorExtended",
            display_name="Resolution Selector Extended",
            category="utilities",
            description="Calculate width and height from aspect ratio and megapixel target. Useful for setting up Empty Latent Image dimensions.",
            inputs=[
                io.Combo.Input("aspect_ratio", options=AspectRatio, default=AspectRatio.SQUARE, tooltip="The aspect ratio for the output dimensions."),
                io.Float.Input("megapixels", default=1.0, min=0.1, max=16.0, step=0.0125, tooltip="Target total megapixels. 1.0 MP ≈ 1024×1024 for square."),
                io.Int.Input(id="multiple", default=8, min=8, max=128, step=4, tooltip="Round the selected resolution to this pixel multiple."),
            ],
            outputs=[io.Int.Output("width", tooltip="Calculated width in pixels multiplied by the selected multiple."), io.Int.Output("height", tooltip="Calculated height in pixels multiplied by the selected multiple.")],
        )

    @classmethod
    def execute(cls, aspect_ratio: str, megapixels: float, multiple: int, minimum: int = 256) -> io.NodeOutput:
        w_ratio, h_ratio = ASPECT_RATIOS[aspect_ratio]
        total_pixels = megapixels * 1024 * 1024
        scale = math.sqrt(total_pixels / (w_ratio * h_ratio))
        width = round(w_ratio * scale / multiple) * multiple
        height = round(h_ratio * scale / multiple) * multiple
        if width < minimum or height < minimum:
            step_w = multiple // math.gcd(w_ratio, multiple)
            step_h = multiple // math.gcd(h_ratio, multiple)
            k_step = step_w * step_h // math.gcd(step_w, step_h)
            min_k = math.ceil(max(minimum / w_ratio, minimum / h_ratio))
            k = math.ceil(min_k / k_step) * k_step
            width = w_ratio * k
            height = h_ratio * k
        return io.NodeOutput(width, height, ui={"resolution": (f"{width}×{height}", )})


class UC_VideoResolutionSelector(io.ComfyNode):
    """Select a multiple-aligned video resolution that keeps the aspect ratio first."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_VideoResolutionSelector",
            display_name="Video Resolution Selector",
            category="utilities",
            description=("Select a video resolution near the target megapixels. The aspect ratio comes first: among the multiple-aligned sizes nearest the target, the one closest to the aspect ratio wins."),
            inputs=[
                io.Combo.Input("aspect_ratio", options=AspectRatio, default=AspectRatio.WIDESCREEN_H, tooltip="The preferred output aspect ratio."),
                io.Float.Input("megapixels", default=1.0, min=0.1, max=16.0, step=0.0125, tooltip="Target total megapixels, where 1.0 is 1024×1024 pixels. The aspect ratio takes priority, so the output can land slightly above or below this."),
                io.Int.Input("multiple", default=32, min=8, max=128, step=4, tooltip="Required pixel multiple for both output dimensions."),
                io.Float.Input("duration_seconds", default=5.16667, min=0.20833, step=0.70833, tooltip="Video duration in seconds at 24 fps. Steps by 17 frames (~0.708s) on the MiniMax H3 5+17k temporal grid. Default is 124 frames (~5.17s). Minimum is 5 frames (~0.21s)."),
            ],
            outputs=[io.Int.Output("width", tooltip="Selected video width in pixels."), io.Int.Output("height", tooltip="Selected video height in pixels."), io.Int.Output("length", tooltip="H3 generation length in frames at 24 fps, calculated from duration_seconds.")],
        )

    @classmethod
    def execute(cls, aspect_ratio: str, megapixels: float, multiple: int, minimum: int = 256, duration_seconds: float = 5.0) -> io.NodeOutput:
        ratio_width, ratio_height = ASPECT_RATIOS[aspect_ratio]
        width, height = select_video_resolution(ratio_width, ratio_height, megapixels, multiple, minimum, nodes.MAX_RESOLUTION)
        length = h3_video_length_from_seconds(duration_seconds)
        return io.NodeOutput(width, height, length, ui={"resolution": (f"{width}×{height} · {length} frames", )})


class UC_H3VideoDuration(io.ComfyNode):
    """Provides a MiniMax H3 duration in seconds snapped to the 24 fps 5+17k frame grid."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_H3VideoDuration",
            display_name="H3 Video Duration",
            category="utilities",
            description="Outputs a video duration in seconds and matching frame count snapped to MiniMax H3's 24 fps timing steps, ready to wire into H3 video and resolution nodes.",
            inputs=[
                io.Float.Input(
                    "duration_seconds",
                    default=5.16667,
                    min=0.20833,
                    step=0.70833,
                    tooltip="Video duration in seconds at 24 fps. Default is about 5.17 seconds (124 frames), minimum is about 0.21 seconds (5 frames), and each step changes by about 0.71 seconds (17 frames).",
                ),
            ],
            outputs=[
                io.Float.Output("duration_seconds", tooltip="Snapped duration in seconds at 24 fps, ready to connect to duration_seconds on H3 video and resolution nodes."),
                io.Int.Output("length", tooltip="Matching frame count at 24 fps."),
            ],
        )

    @classmethod
    def execute(cls, duration_seconds: float = 5.16667) -> io.NodeOutput:
        length = h3_video_length_from_seconds(duration_seconds)
        snapped_seconds = round(length / 24.0, 5)
        return io.NodeOutput(snapped_seconds, length, ui={"resolution": (f"{snapped_seconds:.2f} s · {length} frames", )})


class UC_H3Megapixels(io.ComfyNode):
    """Provides a megapixel value stepped by 0.0125 MP for MiniMax H3 resolution and reference nodes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_H3Megapixels",
            display_name="H3 Megapixels",
            category="utilities",
            description="Outputs a megapixel target stepped in 0.0125 MP increments to align cleanly with standard aspect ratios and 32-pixel multiples on H3 video and resolution nodes.",
            inputs=[
                io.Float.Input(
                    "megapixels",
                    default=0.5625,
                    min=0.0,
                    max=16.0,
                    step=0.0125,
                    tooltip="Target frame size in megapixels. Default is 0.5625 MP, minimum is 0.0 MP (preserves source aspect ratio on reference video nodes), and each step changes by 0.0125 MP.",
                ),
            ],
            outputs=[
                io.Float.Output("megapixels", tooltip="Snapped megapixel value in 0.0125 MP steps, ready to connect to megapixels on H3 video and resolution nodes."),
            ],
        )

    @classmethod
    def execute(cls, megapixels: float = 0.5625) -> io.NodeOutput:
        clamped = min(16.0, max(0.0, float(megapixels)))
        snapped = round(round(clamped / 0.0125) * 0.0125, 4)
        return io.NodeOutput(snapped, ui={"resolution": (f"{snapped:.4f} MP", )})


class UC_ImageScaleAndResolutionPicker(io.ComfyNode):
    upscale_methods = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]
    crop_methods = ["disabled", "center"]

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ImageScaleAndResolutionPicker",
            display_name="Image Scale & Resolution",
            category="utils",
            inputs=[
                io.Image.Input("image", optional=True),
                io.Combo.Input("upscale_method", options=cls.upscale_methods, default="lanczos"),
                io.Combo.Input("crop_method", options=cls.crop_methods, tooltip="If cropping is enabled, the image will be cropped to the target aspect ratio before resizing. Center cropping is used, so the center of the image will be preserved and equal amounts will be cropped from either side."),
                io.Combo.Input("aspect_ratio", options=AspectRatio, default=AspectRatio.SQUARE, tooltip="The aspect ratio for the output dimensions and cropping."),
                io.Float.Input("megapixels", default=1.0, min=0.01, max=16.0, step=0.0125),
                io.Int.Input("resolution_steps", default=1, min=1, max=256, advanced=True, tooltip="Does not affect output size. Use Multiple to align dimensions."),
                io.Float.Input(id="scale_by", default=1.0, min=0.01, max=10.0, step=0.01, tooltip="Scale used for the larger output resolution."),
                io.Int.Input(id="multiple", default=16, min=4, max=128, step=4, tooltip="Round the larger resolution to this pixel multiple."),
            ],
            outputs=[
                io.Image.Output("image", tooltip="The adjusted/cropped base image"),
                io.Image.Output("upscaled_image", display_name="Image", tooltip="The image after applying the scale_by factor"),
                io.Int.Output(display_name="Width"),
                io.Int.Output(display_name="Height"),
                io.Int.Output(display_name="Upscaled Width"),
                io.Int.Output(display_name="Upscaled Height"),
            ],
        )

    @classmethod
    def execute(cls, image, upscale_method: str, crop_method: str, aspect_ratio: AspectRatio, megapixels: float, resolution_steps: int, scale_by: float, multiple: int) -> io.NodeOutput:
        total = megapixels * 1024 * 1024

        # Retained in the schema so existing serialized workflows keep their
        # widget layout. The final resolution has one source of alignment:
        # ``multiple``.
        _ = resolution_steps

        if image is not None:
            # B, H, W, C
            samples = image.movedim(-1, 1)  # B, C, H, W
            img_h, img_w = samples.shape[2], samples.shape[3]

            if crop_method == "center":
                target_ratio_w, target_ratio_h = ASPECT_RATIOS[aspect_ratio]
                base_scale = math.sqrt(total / (target_ratio_w * target_ratio_h))
                width = target_ratio_w * base_scale
                height = target_ratio_h * base_scale
            else:
                megapixel_scale = math.sqrt(total / (img_w * img_h))
                width = img_w * megapixel_scale
                height = img_h * megapixel_scale
        else:
            target_ratio_w, target_ratio_h = ASPECT_RATIOS[aspect_ratio]
            base_scale = math.sqrt(total / (target_ratio_w * target_ratio_h))
            width = target_ratio_w * base_scale
            height = target_ratio_h * base_scale

            adjusted_width = max(multiple, round_to_nearest(width, multiple))
            adjusted_height = max(multiple, round_to_nearest(height, multiple))

            device = mm.intermediate_device()
            dtype = mm.intermediate_dtype()
            samples = torch.zeros([1, 3, adjusted_height, adjusted_width], dtype=dtype, device=device)  # B, C, H, W

        adjusted_width = max(multiple, round_to_nearest(width, multiple))
        adjusted_height = max(multiple, round_to_nearest(height, multiple))
        upscaled_width = max(multiple, round_to_nearest(adjusted_width * scale_by, multiple))
        upscaled_height = max(multiple, round_to_nearest(adjusted_height * scale_by, multiple))

        adjusted_samples = resize_nchw(samples, int(adjusted_width), int(adjusted_height), upscale_method, crop_method)
        upscaled_samples = resize_nchw(adjusted_samples, int(upscaled_width), int(upscaled_height), upscale_method)

        adjusted_image_out = adjusted_samples.movedim(1, -1)
        upscaled_image_out = upscaled_samples.movedim(1, -1)

        return io.NodeOutput(adjusted_image_out, upscaled_image_out, adjusted_width, adjusted_height, upscaled_width, upscaled_height)


class UC_VideoResolutionAndLengthPicker(io.ComfyNode):
    upscale_methods = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]
    crop_methods = ["disabled", "center"]

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_VideoResolutionAndLengthPicker",
            display_name="Video Resolution & Length",
            category="utils",
            description="Calculates multiple-aligned video dimensions and generation frame length from aspect ratio and duration, with optional image/video input resizing and cropping.",
            inputs=[
                io.Video.Input("video", optional=True, tooltip="Optional video. When connected and use_video_duration is enabled, its duration replaces duration_seconds. When image is disconnected, its frames are used as the source."),
                io.Boolean.Input("use_video_duration", default=True, tooltip="When enabled and video or multi-frame image batch is connected, uses its duration instead of duration_seconds."),
                io.Boolean.Input("match_video_length", default=True, tooltip="When enabled and multiple frames are connected, resamples or slices the output frame count to match Length at 24 fps."),
                io.Image.Input("image", optional=True, tooltip="Optional image or image batch to resize/crop to the target video resolution."),
                io.Float.Input("duration_seconds", default=5.16667, min=0.20833, step=0.70833, tooltip="Video duration in seconds at 24 fps. Steps by 17 frames (~0.708s) on the MiniMax H3 5+17k temporal grid. Default is 124 frames (~5.17s). Minimum is 5 frames (~0.21s)."),
                io.Combo.Input("scale_method", options=cls.upscale_methods, default="lanczos"),
                io.Combo.Input("crop_method", options=cls.crop_methods, default="disabled", tooltip="If cropping is enabled, the image will be cropped to the target aspect ratio before resizing. Center cropping is used, so the center of the image will be preserved and equal amounts will be cropped from either side."),
                io.Combo.Input("aspect_ratio", options=AspectRatio, default=AspectRatio.SQUARE, tooltip="The aspect ratio for the output dimensions and cropping."),
                io.Float.Input("megapixels", default=1.0, min=0.01, max=16.0, step=0.0125),
                io.Int.Input("resolution_steps", default=1, min=1, max=256, advanced=True, tooltip="Does not affect output size. Use Multiple to align dimensions."),
                io.Int.Input(id="multiple", default=32, min=4, max=128, step=4, tooltip="Round the resolution to this pixel multiple."),
            ],
            outputs=[
                io.Image.Output("images", tooltip="The adjusted/cropped base image or video frames."),
                io.Int.Output(display_name="Width"),
                io.Int.Output(display_name="Height"),
                io.Int.Output(display_name="Length"),
                io.Float.Output(display_name="Duration (s)", tooltip="The effective duration in seconds, either from the video, image batch, or duration_seconds."),
                io.Audio.Output("audio", display_name="Audio", tooltip="Optional audio extracted from the video input, prepared for MiniMax H3 (32kHz stereo)."),
            ],
        )

    @classmethod
    def execute(cls, video=None, use_video_duration: bool = True, match_video_length: bool = True, image=None, duration_seconds: float = 5.16667, scale_method: str = "lanczos", crop_method: str = "disabled", aspect_ratio: AspectRatio = AspectRatio.SQUARE, megapixels: float = 1.0, resolution_steps: int = 1, multiple: int = 32) -> io.NodeOutput:
        total = megapixels * 1024 * 1024
        _ = resolution_steps

        # 1. Resolve source frames, source fps, and raw audio from video or image
        source_frames = image
        source_fps = 24.0
        raw_audio = None
        has_video_input = video is not None

        if video is not None:
            if hasattr(video, "get_components"):
                components = video.get_components()
                if source_frames is None:
                    source_frames = getattr(components, "images", None)
                fps_val = getattr(components, "frame_rate", None)
                if fps_val is not None:
                    source_fps = float(fps_val)
                raw_audio = getattr(components, "audio", None)
            elif hasattr(video, "get_stream_source"):
                try:
                    from ..helpers.image_helpers import cached_video_components

                    components = cached_video_components(video)
                    if source_frames is None:
                        source_frames = getattr(components, "images", None)
                    fps_val = getattr(components, "frame_rate", None)
                    if fps_val is not None:
                        source_fps = float(fps_val)
                    raw_audio = getattr(components, "audio", None)
                except Exception:
                    pass
            elif torch.is_tensor(video) and source_frames is None:
                source_frames = video

            if raw_audio is None:
                if hasattr(video, "audio"):
                    raw_audio = getattr(video, "audio")
                elif hasattr(video, "get_audio"):
                    try:
                        raw_audio = video.get_audio()
                    except Exception:
                        pass

        # Resample video input to 24 fps if not already 24 fps (preserving duration/speed)
        orig_fps = source_fps
        orig_frame_count = int(source_frames.shape[0]) if source_frames is not None and torch.is_tensor(source_frames) and source_frames.ndim == 4 else 0
        if has_video_input and source_frames is not None and torch.is_tensor(source_frames) and source_frames.ndim == 4 and source_frames.shape[0] > 0:
            if abs(source_fps - 24.0) > 0.01 and source_fps > 0:
                source_frames, source_fps = resample_video_frames_to_24fps(source_frames, source_fps)

        # 2. Resolve duration
        effective_duration = duration_seconds
        if use_video_duration:
            if video is not None and hasattr(video, "get_duration"):
                try:
                    effective_duration = float(video.get_duration())
                except Exception:
                    effective_duration = duration_seconds
            elif source_frames is not None and torch.is_tensor(source_frames) and source_frames.ndim == 4 and source_frames.shape[0] > 0:
                effective_duration = source_frames.shape[0] / 24.0

        length = h3_video_length_from_seconds(effective_duration)

        # 3. Match video length if multiple frames are connected
        trimmed_frames = 0
        padded_frames = 0
        if match_video_length and source_frames is not None and torch.is_tensor(source_frames) and source_frames.shape[0] > 1:
            frame_count = source_frames.shape[0]
            if frame_count > length:
                trimmed_frames = frame_count - length
                source_frames = source_frames[:length]
            elif frame_count < length:
                padded_frames = length - frame_count
                source_frames = torch.cat([source_frames, source_frames[-1:].repeat(padded_frames, 1, 1, 1)], dim=0)

        # 4. Prepare audio for MiniMax H3 (32kHz stereo, hop aligned, untrimmed)
        prepared_audio = prepare_video_audio_for_h3(raw_audio)

        # 5. Calculate target dimensions and scale frames if present
        if source_frames is not None and torch.is_tensor(source_frames):
            samples = source_frames.movedim(-1, 1)  # B, C, H, W
            img_h, img_w = samples.shape[2], samples.shape[3]

            if crop_method == "center":
                target_ratio_w, target_ratio_h = ASPECT_RATIOS[aspect_ratio]
                base_scale = math.sqrt(total / (target_ratio_w * target_ratio_h))
                width = target_ratio_w * base_scale
                height = target_ratio_h * base_scale
            else:
                megapixel_scale = math.sqrt(total / (img_w * img_h))
                width = img_w * megapixel_scale
                height = img_h * megapixel_scale

            adjusted_width = max(multiple, round_to_nearest(width, multiple))
            adjusted_height = max(multiple, round_to_nearest(height, multiple))
            if samples.shape[0] > 1:
                chunks = []
                with tqdm(total=samples.shape[0], desc="Resizing Video Frames", unit="frame") as pbar:
                    for start in range(0, samples.shape[0], 16):
                        chunk = samples[start:start + 16]
                        chunks.append(resize_nchw(chunk, int(adjusted_width), int(adjusted_height), scale_method, crop_method))
                        pbar.update(chunk.shape[0])
                adjusted_samples = torch.cat(chunks, dim=0)
            else:
                adjusted_samples = resize_nchw(samples, int(adjusted_width), int(adjusted_height), scale_method, crop_method)
            adjusted_image_out = adjusted_samples.movedim(1, -1)
            if has_video_input or orig_frame_count > 1:
                audio_desc = f"32kHz ({prepared_audio['waveform'].shape[-1]} samples)" if isinstance(prepared_audio, dict) and prepared_audio.get("waveform") is not None else "none"
                logging.info(
                    "[UC_VideoResolutionAndLengthPicker] Source %d frame(s) at %dx%d (%.2f fps) -> %d frame(s) at %dx%d (H3 length=%d, %.2fs, scale=%s, crop=%s, trimmed=%d, padded=%d) | audio=%s",
                    orig_frame_count,
                    img_w,
                    img_h,
                    orig_fps,
                    int(adjusted_image_out.shape[0]),
                    adjusted_width,
                    adjusted_height,
                    length,
                    effective_duration,
                    scale_method,
                    crop_method,
                    trimmed_frames,
                    padded_frames,
                    audio_desc,
                )
        else:
            target_ratio_w, target_ratio_h = ASPECT_RATIOS[aspect_ratio]
            base_scale = math.sqrt(total / (target_ratio_w * target_ratio_h))
            width = target_ratio_w * base_scale
            height = target_ratio_h * base_scale

            adjusted_width = max(multiple, round_to_nearest(width, multiple))
            adjusted_height = max(multiple, round_to_nearest(height, multiple))

            device = mm.intermediate_device()
            dtype = mm.intermediate_dtype()
            adjusted_image_out = torch.zeros([1, adjusted_height, adjusted_width, 3], dtype=dtype, device=device)

        length = h3_video_length_from_seconds(effective_duration)

        return io.NodeOutput(adjusted_image_out, adjusted_width, adjusted_height, length, effective_duration, prepared_audio, ui={"resolution": (f"{adjusted_width}×{adjusted_height} · {length} frames · {effective_duration:.2f} s", )})

import hashlib
import logging
import os
from typing import Any

import folder_paths
import torch
from comfy_api.latest import InputImpl, Types, io, ui
from tqdm import tqdm

from ..helpers.helper_functions import get_allowed_io_roots, list_input_files_recursive, resolve_contained_path
from ..helpers.model_helpers import concatenate_audio_list
from ..helpers.sampling_helpers import H3_OVERLAP_SECONDS_OPTIONS, parse_h3_seconds_option
from ..helpers.video_helpers import H3_SCENE_CUT_SNAP_OPTIONS, generate_video_preview, is_video_file, list_video_files, normalize_video_path, save_keyframe_optimized_video, split_h3_video_components_into_segments


class UC_LoadVideo(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        files = list_input_files_recursive(content_types=("video", ))
        return io.Schema(
            node_id="UC_LoadVideo",
            display_name="Load Video (UC)",
            category="advanced/video",
            search_aliases=["import video", "open video", "video file", "upload video"],
            description="Load a video file with lighter preview modes to keep the screen smooth, and upload large videos directly from your browser without a size limit.",
            inputs=[
                io.Combo.Input("file", options=files, tooltip="Select an existing video from ComfyUI's input folder or its subfolders (newest first, up to the 5000 most recent files), or upload a new video file."),
                io.Combo.Input(
                    "preview_mode",
                    options=["none", "thumbnail", "reduced_proxy", "full"],
                    default="none",
                    tooltip="Controls how the video is previewed on the node. 'none' hides the preview to keep things fast. 'thumbnail' shows one still image. 'reduced_proxy' creates a small, fast-playing preview video. 'full' plays the full original video.",
                ),
            ],
            outputs=[io.Video.Output("video", display_name="VIDEO", tooltip="The loaded video, ready to connect to other video nodes.")],
        )

    @classmethod
    def execute(cls, file: str, preview_mode: str = "none") -> io.NodeOutput:
        if not folder_paths.exists_annotated_filepath(file):
            raise ValueError(f"Invalid video file: {file}")
        video_path = resolve_contained_path(folder_paths.get_annotated_filepath(file), get_allowed_io_roots(), label="file")
        if not video_path or not os.path.isfile(video_path):
            raise ValueError(f"Invalid video file: {file}")
        source = InputImpl.VideoFromFile(video_path)
        ui_preview = generate_video_preview(video_path, file, preview_mode)
        return io.NodeOutput(source, ui=ui_preview)

    @classmethod
    def fingerprint_inputs(cls, file: str, preview_mode: str = "none"):
        if not folder_paths.exists_annotated_filepath(file):
            return ""
        try:
            video_path = resolve_contained_path(folder_paths.get_annotated_filepath(file), get_allowed_io_roots(), label="file")
        except ValueError:
            return ""
        if not video_path or not os.path.isfile(video_path):
            return ""
        return f"{os.path.getmtime(video_path)}_{preview_mode}"

    @classmethod
    def validate_inputs(cls, file: str, preview_mode: str = "none"):
        if not folder_paths.exists_annotated_filepath(file):
            return f"Invalid video file: {file}"
        return True


class UC_LoadVideoPath(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_LoadVideoPath",
            display_name="Load Video (Path)",
            category="advanced/video",
            search_aliases=["import video path", "open video path", "video file path"],
            description="Load a video file by typing its file path.",
            inputs=[io.String.Input("video_path", multiline=False, placeholder="path/to/video.mp4 or X:/path/to/video.mp4", tooltip="Path to the video file. It must be inside ComfyUI's input, output, or temp folder. Works with full paths or short paths relative to ComfyUI, using either / or \\ slashes.")],
            outputs=[io.Video.Output(display_name="VIDEO", tooltip="The loaded video.")],
        )

    @classmethod
    def execute(cls, video_path: str) -> io.NodeOutput:
        normalized_path = normalize_video_path(video_path)
        if not normalized_path or not os.path.isfile(normalized_path):
            raise ValueError(f"Invalid video path: {video_path} (resolved to: {normalized_path})")
        if not is_video_file(normalized_path):
            raise ValueError(f"File does not contain readable video: {video_path}")
        return io.NodeOutput(InputImpl.VideoFromFile(normalized_path))

    @classmethod
    def fingerprint_inputs(cls, video_path: str):
        normalized_path = normalize_video_path(video_path)
        if not normalized_path or not os.path.isfile(normalized_path):
            return ""
        stat = os.stat(normalized_path)
        return f"{normalized_path}:{stat.st_mtime_ns}:{stat.st_size}"

    @classmethod
    def validate_inputs(cls, video_path: str):
        try:
            normalized_path = normalize_video_path(video_path)
        except ValueError as exc:
            return str(exc)
        if not normalized_path:
            return "Video path cannot be empty"
        if not os.path.isfile(normalized_path):
            return f"Invalid video file: {video_path} (resolved to: {normalized_path})"
        if not is_video_file(normalized_path):
            return f"File does not contain readable video: {video_path}"
        return True


class UC_LoadVideoDirectory(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_LoadVideoDirectory",
            display_name="Load Videos (Directory)",
            category="advanced/video",
            search_aliases=["import videos directory", "open videos folder", "video folder"],
            description="Load multiple video files in alphabetical order from a folder.",
            inputs=[
                io.String.Input("directory_path", multiline=False, placeholder="path/to/video-directory", tooltip="Directory containing video files. Must stay inside ComfyUI's input, output, or temp directory. Files are sorted alphabetically."),
                io.Int.Input("start_index", default=0, min=0, step=1, tooltip="Which video in the alphabetical list to start loading from (0 is the first video)."),
                io.Int.Input("load_count", default=1, min=1, max=1024, step=1, tooltip="Number of videos to load."),
            ],
            outputs=[io.Video.Output(display_name="VIDEO", is_output_list=True, tooltip="List of loaded videos in alphabetical order.")],
        )

    @classmethod
    def execute(cls, directory_path: str, start_index: int, load_count: int) -> io.NodeOutput:
        normalized_path = normalize_video_path(directory_path)
        if not normalized_path or not os.path.isdir(normalized_path):
            raise ValueError(f"Invalid video directory: {directory_path}")
        files = list_video_files(normalized_path)
        end_index = int(start_index) + int(load_count)
        selected = files[int(start_index):end_index]
        if not selected:
            raise ValueError(f"No videos found in range [{start_index}:{end_index}] in directory: {directory_path}")
        return io.NodeOutput([InputImpl.VideoFromFile(path) for path in selected])

    @classmethod
    def IS_CHANGED(cls, directory_path: str, start_index: int, load_count: int):
        normalized_path = normalize_video_path(directory_path)
        if not normalized_path or not os.path.isdir(normalized_path):
            return ""
        selected = list_video_files(normalized_path)[int(start_index):int(start_index) + int(load_count)]
        digest = hashlib.sha256()
        for path in selected:
            stat = os.stat(path)
            digest.update(path.encode("utf-8"))
            digest.update(str(stat.st_mtime_ns).encode("ascii"))
            digest.update(str(stat.st_size).encode("ascii"))
        return digest.hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, directory_path: str, start_index: int, load_count: int):
        try:
            normalized_path = normalize_video_path(directory_path)
        except ValueError as exc:
            return str(exc)
        if not normalized_path or not os.path.isdir(normalized_path):
            return f"Invalid video directory: {directory_path}"
        if int(start_index) < 0 or int(load_count) < 1:
            return "Video directory start_index must be >= 0 and load_count must be >= 1"
        if not list_video_files(normalized_path)[int(start_index):int(start_index) + int(load_count)]:
            return f"No videos found in requested range: {directory_path}"
        return True


class UC_SaveVideo(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_SaveVideo",
            display_name="Save Video (Keyframe Optimized)",
            category="advanced/video",
            search_aliases=["save video", "export video", "video combine", "nvenc video", "av1 video", "av1 nvenc"],
            description="Saves video with clean seekable keyframes at scene cuts so players and video editors scrub and edit smoothly without black frames or visual glitching.",
            inputs=[
                io.Video.Input("video", optional=True, tooltip="Connect a video to save. Either video or images must be connected."),
                io.Image.Input("images", optional=True, tooltip="Connect image frames to save. Either images or video must be connected."),
                io.Audio.Input("audio", optional=True, tooltip="Optional sound track to include. If empty and video is connected, keeps the video's existing sound."),
                io.Float.Input("fps", default=24.0, min=0.01, max=240.0, step=0.01, tooltip="Playback speed in frames per second for images. A connected video keeps its own frame rate; this is used only if the video has none."),
                io.Combo.Input("codec", options=["auto", "h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264", "libx265", "libsvtav1"], default="auto", tooltip="Video format used to save the file. 'auto' uses your NVIDIA graphics card for faster saving when available, or your computer's processor for high-quality saving otherwise."),
                io.Int.Input("gop_size", default=100, min=1, max=1000, step=1, tooltip="How many frames can pass before a full keyframe is saved. Lower numbers make skipping forward and backward smoother in players and editors, at a slightly larger file size."),
                io.Int.Input("b_frames", default=0, min=0, max=16, step=1, tooltip="Extra compression between frames. Keep at 0 for smooth scrubbing and frame-by-frame cutting in video editors; raise to 2-4 for smaller file sizes."),
                io.Float.Input("bitrate_mbps", default=10.0, min=0.1, max=200.0, step=0.5, tooltip="Target video quality and size for GPU export (in megabits per second). Higher values preserve finer visual detail."),
                io.Float.Input("crf", default=19.0, min=0.0, max=51.0, step=1.0, tooltip="Visual quality for processor-based export. Lower numbers give better quality and larger files (19 looks almost identical to the original)."),
                io.String.Input("filename_prefix", default="video/%date:yyyy-MM-dd%/vid_%date:yyyy-MM-dd%_default", tooltip="Output folder and filename. Supports date stamps like %date:yyyy-MM-dd% to organize files automatically by day."),
                io.Boolean.Input("save_workflow_image", default=True, optional=True, tooltip="Also saves the first frame as a PNG image with your ComfyUI workflow built inside it, so you can drag that image back into ComfyUI to reload the workflow."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[
                io.Image.Output("images", display_name="IMAGES", tooltip="The video frames passed through from the saved video."),
                io.String.Output("filepath", display_name="filepath", tooltip="Full file path to the saved video on your computer."),
                io.Video.Output("video", display_name="VIDEO", tooltip="The saved video, ready to connect to other video nodes."),
                io.Audio.Output("audio", display_name="AUDIO", tooltip="The sound track included in the video."),
            ],
        )

    @classmethod
    def execute(cls, images: torch.Tensor = None, video: Any = None, fps: float = 24.0, codec: str = "auto", gop_size: int = 100, b_frames: int = 0, bitrate_mbps: float = 10.0, crf: float = 19.0, audio: Any = None, filename_prefix: str = "video/%date:yyyy-MM-dd%/vid_%date:yyyy-MM-dd%_default", save_workflow_image: bool = True) -> io.NodeOutput:
        actual_images = images
        actual_audio = audio
        actual_fps = fps

        if actual_images is None:
            if video is None:
                raise ValueError("UC_SaveVideo requires either 'images' or 'video' to be connected.")
            comps = video.get_components()
            actual_images = comps.images
            if actual_audio is None:
                actual_audio = comps.audio
            if getattr(comps, "frame_rate", None):
                actual_fps = float(comps.frame_rate)

        prompt = cls.hidden.prompt if cls.hidden is not None else None
        extra_pnginfo = cls.hidden.extra_pnginfo if cls.hidden is not None else None
        output_path, file, subfolder = save_keyframe_optimized_video(images=actual_images, fps=actual_fps, codec=codec, gop_size=gop_size, b_frames=b_frames, bitrate_mbps=bitrate_mbps, crf=crf, audio=actual_audio, filename_prefix=filename_prefix, prompt=prompt, extra_pnginfo=extra_pnginfo, save_workflow_image=save_workflow_image)
        video_obj = InputImpl.VideoFromFile(output_path)
        return io.NodeOutput(actual_images, output_path, video_obj, actual_audio, ui=ui.PreviewVideo([ui.SavedResult(file, subfolder, io.FolderType.output)]))


class UC_ConcatenateVideoList(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ConcatenateVideoList",
            display_name="Concatenate Video (List)",
            category="video",
            is_input_list=True,
            description="Stitches multiple video clips together back-to-back into one continuous video. Connect a list of videos from a queue or multi-clip workflow.",
            inputs=[
                io.Video.Input("videos", tooltip="Connect video clips to stitch together in order. Accepts a list of videos output across a queue run or list generation."),
                io.Audio.Input("complete_audio", optional=True, tooltip="Optional replacement audio for the whole joined video. If disconnected, automatically stitches the audio from each video clip together so nothing is lost."),
            ],
            outputs=[io.Video.Output("video", display_name="VIDEO", tooltip="The combined continuous video, ready for playback or saving.")],
        )

    @classmethod
    def execute(cls, videos, complete_audio=None) -> io.NodeOutput:
        valid_videos = []
        if isinstance(videos, list):
            for v in videos:
                if v is not None:
                    if isinstance(v, list):
                        valid_videos.extend([item for item in v if item is not None])
                    else:
                        valid_videos.append(v)
        elif videos is not None:
            valid_videos.append(videos)

        if not valid_videos:
            return io.NodeOutput(None)
        if len(valid_videos) == 1 and complete_audio is None:
            return io.NodeOutput(valid_videos[0])

        audio_track = complete_audio[0] if (complete_audio and isinstance(complete_audio, list)) else complete_audio
        total_frames = 0
        total_duration = 0.0
        components_list = []
        for v in tqdm(valid_videos, desc="Inspecting Video Clips for Concatenation", unit="clip"):
            try:
                comp = v.get_components()
                components_list.append(comp)
                fps = float(getattr(comp, "frame_rate", 24.0) or 24.0)
                f_count = len(comp.images) if getattr(comp, "images", None) is not None else 0
                total_frames += f_count
                total_duration += (f_count / fps) if fps > 0 else 0.0
            except Exception:
                components_list.append(None)

        if audio_track is None:
            has_any_audio = any(comp is not None and comp.audio is not None for comp in components_list)
            if has_any_audio:
                collected_audios = []
                for comp in components_list:
                    if comp is None:
                        continue
                    if comp.audio is not None:
                        collected_audios.append(comp.audio)
                    else:
                        fps = float(getattr(comp, "frame_rate", 24.0) or 24.0)
                        duration = len(comp.images) / fps
                        silence = {"waveform": torch.zeros(1, 2, round(duration * 44100)), "sample_rate": 44100}
                        collected_audios.append(silence)
                audio_track = concatenate_audio_list(collected_audios)

        cat_video = InputImpl.VideoFromList(valid_videos, audio_track, Types.VideoCodec.AUTO)
        audio_mode = "override" if complete_audio is not None else ("stitched" if audio_track is not None else "none")
        logging.info("[UC_ConcatenateVideoList] Joined %d video clip(s) -> %d total frame(s) (%.2fs) | audio=%s", len(valid_videos), total_frames, total_duration, audio_mode)
        return io.NodeOutput(cat_video)


class UC_H3RefVideoSegments(io.ComfyNode):
    """Splits a reference video into a list of windowed H3 segments for batched conditioning."""

    @classmethod
    def define_schema(cls):
        from ..helpers.image_helpers import VIDEO_FRAME_TIMESTAMP_FORMATS

        return io.Schema(
            node_id="UC_H3RefVideoSegments",
            display_name="H3 Reference Video Segments (List)",
            category="advanced/video",
            description="Splits a reference video into a list of back-to-back clips sized for H3 video captioning and generation.",
            search_aliases=["minimax", "h3", "reference", "video", "segments", "list"],
            inputs=[
                io.Video.Input("video", tooltip="Full reference video clip to slice across all segments."),
                io.Float.Input("megapixels", default=0.5, min=0.0, max=4.0, step=0.0125, tooltip="Target frame size. Set to 0.0 to keep the original shape without cropping (up to 1.0 MP). Positive values resize and center-crop frames to the closest standard shape."),
                io.Float.Input("duration_seconds", default=0.0, min=0.0, step=0.70833, tooltip="Length of each clip in seconds when segment_count is 0. Set to 0.0 for the default 5.17-second H3 clip length (124 frames). Positive values snap to the closest length H3 supports (in steps of about 0.7 seconds)."),
                io.Float.Input("start_at_timestamp", default=0.0, min=0.0, step=0.1, tooltip="Seconds to skip at the start of the source video before slicing segments."),
                io.Int.Input("segment_count", display_name="segment_count", default=0, min=0, step=1, optional=True, tooltip="Number of equal back-to-back H3-sized clips to split the video into. Set to 0 to pick clip length and starting time manually using the controls above."),
                io.Combo.Input("overlap_duration", options=list(H3_OVERLAP_SECONDS_OPTIONS), default="0.92s (22 frames)", optional=True, tooltip="How much time two neighboring video segments overlap so the next segment continues smoothly from the previous one."),
                io.Custom("WHISPER_MODEL").Input("whisper_model", optional=True, tooltip="Optional Whisper speech model used to turn spoken audio into text with timestamps for every word."),
                io.Combo.Input("timestamp_format", options=list(VIDEO_FRAME_TIMESTAMP_FORMATS), default="00.000s", optional=True, tooltip="How timestamps are written in the transcript outputs (for example, 00.000s). Use the same format as your timeline nodes so the times line up."),
                io.Boolean.Input("enable_whisper", default=True, optional=True, tooltip="Turn off to skip speech-to-text and output blank transcripts."),
                io.Boolean.Input("cache_large_clips", default=False, optional=True, tooltip="Saves prepared 24 fps videos larger than 2 GB (about 55s at 0.5 MP or 28s at 1.0 MP) to your hard drive so they reload faster. Off by default; turn on if you re-run the same 1–2 minute video often."),
                io.Boolean.Input(
                    "trim_video_list_overlap",
                    default=False,
                    optional=True,
                    tooltip="Turn on to cut the repeated overlap from the start of every segment after the first in video_list and vlm_frames_list only (frames_list, audio_list, lengths, and transcripts stay unchanged). Helpful when sending short-overlap clips (like 5 frames) to a vision-language model so cut-off words do not repeat; leave off for longer overlaps (22+ frames) or when all outputs must match frame-for-frame.",
                ),
                io.Combo.Input(
                    "scene_cut_snap",
                    options=list(H3_SCENE_CUT_SNAP_OPTIONS),
                    default="disabled",
                    optional=True,
                    tooltip="Moves segment splits slightly to land on real camera cuts when one is nearby. Off splits the video evenly. When on, each split checks the nearest allowed H3 step (17 frames earlier or later) and snaps to the closest real scene cut within the chosen range without adding extra filler frames.",
                ),
                io.Float.Input(
                    "scene_cut_min_gap_seconds",
                    default=0.71,
                    min=0.0,
                    max=5.0,
                    step=0.01,
                    optional=True,
                    tooltip="Shortest shot length (in seconds) kept in scene_cuts_list and scene_cuts. Does not change how the video is split. The default 0.71s matches H3's 17-frame step, ignoring cuts too close to clip edges or keeping only the clearest cut when two are right next to each other. Set to 0.0 to keep every detected cut.",
                ),
            ],
            outputs=[
                io.Image.Output("frames_list", is_output_list=True, tooltip="List of prepared 24 fps video frames, one group of frames per segment."),
                io.Audio.Output("audio_list", is_output_list=True, tooltip="List of matching audio soundtracks with one entry per segment."),
                io.Int.Output("width", tooltip="Output video width in pixels, adjusted to fit MiniMax H3's required size steps."),
                io.Int.Output("height", tooltip="Output video height in pixels, adjusted to fit MiniMax H3's required size steps."),
                io.Int.Output("lengths", is_output_list=True, tooltip="List of segment frame lengths at 24 fps."),
                io.Video.Output("video_list", is_output_list=True, tooltip="List of unpadded video clips for each segment, ready for preview or vision-language models. Trailing hold-frame padding is removed, and the repeated start is cut from later segments when trim_video_list_overlap is on."),
                io.String.Output("transcribed_audio_list", is_output_list=True, tooltip="List of speech transcripts with word timestamps, one matched to each video segment."),
                io.Combo.Output("tail_frames", options=["22", "5", "39", "56", "73", "90", "0"], tooltip="The selected overlap frame count (e.g. '22' or '0'), ready to connect directly to tail_frames on MiniMax H3 Clip Continuation Sampler."),
                io.Int.Output("trim_trailing_frames", is_output_list=True, tooltip="How many extra frames were added to the end of each segment to fit H3's frame step (usually 0 except on the last segment). Connect to trim_trailing_frames on MiniMax H3 Clip Continuation Trim to remove those extra frames."),
                io.Float.Output("durations", is_output_list=True, tooltip="Length of each video segment in seconds (at 24 fps)."),
                io.String.Output("scene_cuts_list", is_output_list=True, tooltip="Detected camera-cut times in seconds for each segment (one list per segment, matching video_list). Connect to detected_scene_cuts on H3 VLM Schema Presets so shot changes line up with real cuts in the video."),
                io.String.Output("scene_cuts", display_name="scene_cuts", tooltip="All detected camera-cut times in seconds for the whole video in one list (same result as running without splitting). Connect to detected_scene_cuts on H3 VLM Schema Presets for full-video runs."),
                io.Image.Output("vlm_frames_list", is_output_list=True, tooltip="List of unpadded 24 fps video frames for each segment, matching video_list frame-for-frame. Trailing hold-frame padding is removed (and repeated start overlap is cut when trim_video_list_overlap is on), ready to connect directly to vision-language model image inputs."),
            ],
        )

    @classmethod
    def IS_CHANGED(cls, video, megapixels=0.5, duration_seconds=0.0, start_at_timestamp=0.0, segment_count=0, overlap_duration="0.92s (22 frames)", whisper_model=None, timestamp_format="00.000s", enable_whisper=True, cache_large_clips=False, trim_video_list_overlap=False, scene_cut_snap="disabled", scene_cut_min_gap_seconds=0.71):
        from ..helpers.image_helpers import video_source_hash

        video_hash = video_source_hash(video) or id(video)
        return f"{video_hash}:{megapixels}:{duration_seconds}:{start_at_timestamp}:{segment_count}:{overlap_duration}:{id(whisper_model)}:{timestamp_format}:{enable_whisper}:{cache_large_clips}:{trim_video_list_overlap}:{scene_cut_snap}:{scene_cut_min_gap_seconds}"

    @classmethod
    def execute(cls, video, megapixels=0.5, duration_seconds=0.0, start_at_timestamp=0.0, segment_count=0, overlap_duration="0.92s (22 frames)", whisper_model=None, timestamp_format="00.000s", enable_whisper=True, cache_large_clips=False, trim_video_list_overlap=False, scene_cut_snap="disabled", scene_cut_min_gap_seconds=0.71) -> io.NodeOutput:
        of = parse_h3_seconds_option(overlap_duration, 22)
        frames_list, audio_list, width, height, length_list, video_list, transcript_list, tail_frames_opt, trim_trailing_list, preview, scene_cuts_list, full_scene_cuts, vlm_frames_list = split_h3_video_components_into_segments(video, megapixels, duration_seconds, start_at_timestamp, segment_count, of, whisper_model, timestamp_format, enable_whisper, return_trim_metadata=True, return_preview=True, cache_large_clips=cache_large_clips, trim_video_list_overlap=trim_video_list_overlap, scene_cut_snap=scene_cut_snap, return_scene_cuts=True, scene_cut_min_gap_seconds=scene_cut_min_gap_seconds, return_vlm_frames=True)
        durations = [float(length) / 24.0 for length in length_list]
        return io.NodeOutput(frames_list, audio_list, width, height, length_list, video_list, transcript_list, tail_frames_opt, trim_trailing_list, durations, scene_cuts_list, full_scene_cuts, vlm_frames_list, ui={"h3_reference_range": [preview]})

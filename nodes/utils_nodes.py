import json
import logging
import random
import sys
from collections.abc import Mapping
from fractions import Fraction
from typing import Union

import folder_paths
import torch
from comfy_api.latest import InputImpl, Types, io
from comfy_execution.graph import ExecutionBlocker
from comfy_extras.nodes_audio import LoadAudio as CoreLoadAudio
from comfy_extras.nodes_logic import SoftSwitchNode, SwitchNode

from ..helpers.helper_functions import get_allowed_io_roots, list_input_files_recursive, resolve_contained_path, to_video_prompt
from ..helpers.image_helpers import VIDEO_FRAME_TIMESTAMP_FORMATS, cached_h3_reference_components, prepare_h3_reference_components, resolve_h3_reference_window, video_source_hash
from ..helpers.minimax_h3_response_schema_helpers import MINIMAX_H3_TAG_VALIDATION_POLICIES, compile_h3_json_to_prompt_state
from ..helpers.model_helpers import (
    accumulate_minimax_h3_clip_continuations,
    audio_batch_to_list,
    audio_list_to_batch,
    concatenate_audio_list,
    get_latest_minimax_h3_clip_continuation_index,
    get_minimax_h3_clip_continuation_fingerprint,
    load_minimax_h3_clip_continuation_media,
    save_minimax_h3_clip_continuation_media,
    snapshot_minimax_h3_clip_continuation_media,
    transcribe_reference_audio,
    trim_minimax_h3_clip_continuation,
    trim_minimax_h3_clip_continuation_batch,
)
from ..helpers.text_helpers import compile_h3_base_prompt, compile_h3_prompt, default_h3_base_prompt_state, default_h3_prompt_state

_MAX_SEED = 0xFFFFFFFFFFFFFFFF
MiniMaxH3ClipContinuationMedia = io.Custom("MINIMAX_H3_CLIP_CONTINUATION_MEDIA")
MiniMaxH3CoordinatorConfig = io.Custom("MINIMAX_H3_COORDINATOR_CONFIG")
MiniMaxH3PromptBuilderState = io.Custom("UC_MINIMAX_H3_PROMPT_BUILDER")
MiniMaxH3BasePromptBuilderState = io.Custom("UC_MINIMAX_H3_BASE_PROMPT_BUILDER")
_MINIMAX_H3_CLIP_ACCUMULATION = {}


class UC_MiniMaxH3RefVid(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3RefVid",
            display_name="H3 Reference Video Components",
            category="advanced/video",
            description="Turns a video clip into ready-to-use frames, audio, width, height, and frame count for MiniMax H3 reference video generation.",
            search_aliases=["minimax", "h3", "reference", "video", "components", "24 fps"],
            inputs=[
                io.Video.Input("video", tooltip="The video clip to use as a reference. Keeps its original playback speed when converted to 24 frames per second."),
                MiniMaxH3ClipContinuationMedia.Input("continuation_media", optional=True, tooltip="Optional previous-clip audio and video from MiniMax H3 Clip Continuation Load. When connected, it replaces or goes before the start of your clip before frames are prepared and speech is turned into text."),
                io.Float.Input(
                    "megapixels",
                    default=0.5625,
                    min=0.0,
                    max=4.0,
                    step=0.0125,
                    tooltip="Target size for the output frames in megapixels. Leave at 0.0 to keep the video's original shape without cropping (up to 1.0 megapixel). Higher values pick the closest standard video shape, resize to that target size, and crop evenly from the edges if needed.",
                ),
                io.Float.Input("duration_seconds", default=0.0, min=0.0, step=0.70833, tooltip="Longest clip length (in seconds) to keep after the start point. Leave at 0.0 to use the rest of the video. Any value above 0 rounds to a valid MiniMax H3 clip length (steps of about 0.7 seconds at 24 frames per second)."),
                io.Float.Input("start_at_timestamp", default=0.0, min=0.0, step=0.1, tooltip="How many seconds to skip from the beginning of both video and audio. Leave at 0 to start from the very beginning. Higher values snap to a valid MiniMax H3 frame step. Frame numbers in the preview start at 0 and include the last frame."),
                io.Custom("WHISPER_MODEL").Input("whisper_model", optional=True, tooltip="Optional speech-to-text model from Whisper Loader. When connected, writes out spoken words from the selected audio in their original language. Leave disconnected to skip speech-to-text."),
                io.Combo.Input("timestamp_format", options=list(VIDEO_FRAME_TIMESTAMP_FORMATS), default="00.000s", optional=True, tooltip="How timestamps are written next to each spoken line in the text output (for example, 00.000s)."),
                io.Boolean.Input("enable_whisper", default=True, optional=True, tooltip="Turn off to skip turning speech into text and output an empty text box. Your video and audio outputs stay the same."),
                io.Int.Input(
                    "segment_count",
                    display_name="segment_count",
                    default=0,
                    min=0,
                    step=1,
                    optional=True,
                    tooltip="0 uses the start time and length controls manually. Set to 1 or more to split the video into back-to-back MiniMax H3 chunks of valid length. Every chunk except the last uses real video and audio with no extra filler, starting right on the next frame. Only the last chunk may pad the end if the clip runs short.",
                ),
                io.Int.Input("segment_index", display_name="segment_index", default=0, min=0, step=1, optional=True, tooltip="Which chunk to pick when segment_count is 1 or more. 0 is the first chunk, 1 is the second, and so on up to segment_count minus 1."),
                io.Boolean.Input("cache_large_clips", default=False, optional=True, tooltip="Saves prepared clips larger than 2 GB (about 55 seconds at 0.5 MP or 28 seconds at 1.0 MP) to your hard drive so reruns are faster. Off by default to save disk space; turn on if you run 1–2 minute clips repeatedly."),
            ],
            outputs=[
                io.Image.Output("frames", tooltip="Prepared 24 fps frames. Connect to H3 Reference to Video's reference-video input."),
                io.Audio.Output("audio", tooltip="Audio matched to the prepared video length. If the clip runs out of audio early, the end is filled with silence. A tiny bit of silence may also be added at the end so ComfyUI does not accidentally clip the start of the audio. Leave disconnected if you do not want an audio reference."),
                io.Int.Output("width", tooltip="Matching generation width in pixels."),
                io.Int.Output("height", tooltip="Matching generation height in pixels."),
                io.Int.Output("length", tooltip="Video length in frames at 24 frames per second, rounded to a valid length for MiniMax H3."),
                io.Video.Output("video", tooltip="24 fps video built from the exact frames and audio returned by this node, including the selected resolution, crop, and duration."),
                io.String.Output(
                    "transcribed_audio",
                    tooltip="Spoken lines with timestamps starting at 0 for the selected clip. Lines split at commas, sentence endings, and capital letters (aiming for short 4–6 syllable phrases in English). Very slow or stuck phrases averaging over 1 second per word are left out to avoid bad guesses from Whisper. Empty when no speech model is connected, there is no speech, or every line was skipped.",
                ),
                io.Float.Output("duration", tooltip="Matching generation duration in seconds at 24 fps (length / 24.0)."),
            ],
        )

    @classmethod
    def IS_CHANGED(cls, video, megapixels=0.5625, duration_seconds=0.0, start_at_timestamp=0.0, whisper_model=None, timestamp_format="00.000s", enable_whisper=True, segment_count=0, segment_index=0, continuation_media=None, cache_large_clips=False):
        video_hash = video_source_hash(video) or id(video)
        continuation_id = ""
        if continuation_media is not None:
            frames = continuation_media.get("frames")
            f_hash = f"{frames.shape}:{float(frames.mean())}" if frames is not None and torch.is_tensor(frames) else ""
            audio_entry = continuation_media.get("audio")
            a_hash = ""
            if audio_entry is not None and isinstance(audio_entry, Mapping) and torch.is_tensor(audio_entry.get("waveform")):
                w = audio_entry["waveform"]
                a_hash = f"{w.shape}:{float(w.mean())}"
            continuation_id = f"{f_hash}:{a_hash}:{continuation_media.get('video_merge_mode', '')}:{continuation_media.get('media_type', '')}"
        return f"{video_hash}:{megapixels}:{duration_seconds}:{start_at_timestamp}:{timestamp_format}:{enable_whisper}:{segment_count}:{segment_index}:{id(whisper_model)}:{continuation_id}:{cache_large_clips}"

    @classmethod
    def execute(cls, video, megapixels=0.5625, duration_seconds=0.0, start_at_timestamp=0.0, whisper_model=None, timestamp_format="00.000s", enable_whisper=True, segment_count=0, segment_index=0, continuation_media=None, cache_large_clips=False):
        components = None
        if type(video) is InputImpl.VideoFromFile:
            try:
                source_seconds = float(video.get_duration())
                start_frame, frame_count, segment_end, prepended_t = resolve_h3_reference_window(source_seconds, duration_seconds, start_at_timestamp, segment_count, segment_index, continuation_media)
                total_frames = max(1, round(source_seconds * 24))
                end_frame = segment_end if segment_end is not None else min(total_frames, start_frame + frame_count)
                needs_prep_audio = prepended_t > 0 and (continuation_media is None or continuation_media.get("audio") is None)
                decode_start = max(0, start_frame - prepended_t) if needs_prep_audio else start_frame
                start_sec = decode_start / 24.0
                dur_sec = max(1, end_frame - decode_start) / 24.0
                windowed_video = InputImpl.VideoFromFile(video.get_stream_source(), start_time=start_sec, duration=dur_sec)
                components = cached_h3_reference_components(windowed_video, megapixels, cache_long_window=True, cache_large_clips=cache_large_clips)
                frames, audio, width, height, length, _, preview = prepare_h3_reference_components(components, megapixels, duration_seconds=duration_seconds, start_at_timestamp=start_at_timestamp, spatially_prepared=True, segment_count=segment_count, segment_index=segment_index, continuation_media=continuation_media, full_source_seconds=source_seconds, window_start_frame=decode_start)
            except Exception:
                components = None
        if components is None:
            components = cached_h3_reference_components(video, megapixels, **({"cache_large_clips": True} if cache_large_clips else {}))
            frames, audio, width, height, length, _, preview = prepare_h3_reference_components(components, megapixels, duration_seconds, start_at_timestamp, spatially_prepared=True, segment_count=segment_count, segment_index=segment_index, continuation_media=continuation_media)
        transcribed_audio = transcribe_reference_audio(whisper_model, components.audio, audio, timestamp_format, length) if enable_whisper else ""
        prepared_video = InputImpl.VideoFromComponents(Types.VideoComponents(images=frames, audio=audio, frame_rate=Fraction(24)))
        src_fps = float(getattr(components, "frame_rate", 24.0) or 24.0)
        src_sec = float(preview.get("source_seconds", 0.0))
        start_f = int(preview.get("start_frame", 0))
        pad_f = int(preview.get("padded_frames", 0))
        seg_info = f" | segment={segment_index + 1}/{segment_count}" if segment_count else ""
        pad_info = f" (padded={pad_f})" if pad_f else ""
        has_src_audio = components.audio is not None and components.audio.get("waveform") is not None and components.audio["waveform"].numel() > 0
        audio_info = f"32kHz ({audio['waveform'].shape[-1]} samples)" if has_src_audio else "silence-filled"
        whisper_info = f", transcript_chars={len(transcribed_audio)}" if enable_whisper and whisper_model is not None else ""
        logging.info("[UC_MiniMaxH3RefVid] Source %.2fs (%.2f fps)%s -> prepared %d frame(s)%s at %dx%d (24 fps, %.2fs, start_frame=%d) | audio=%s%s", src_sec, src_fps, seg_info, length, pad_info, width, height, length / 24.0, start_f, audio_info, whisper_info)
        duration = float(length) / 24.0
        return io.NodeOutput(frames, audio, width, height, length, prepared_video, transcribed_audio, duration, ui={"h3_reference_range": [preview]})


class UC_MiniMaxH3ClipContinuationSave(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3ClipContinuationSave",
            display_name="MiniMax H3 Clip Continuation Save",
            category="advanced/conditioning",
            description="Saves the end of a video clip (raw generator data, or images and sound) so your next clip can pick up right where this one ended.",
            inputs=[
                io.Image.Input("images", optional=True, tooltip="Optional video frames from the clip you just made. Leave this empty if you connect latent instead."),
                io.Audio.Input("audio", optional=True, tooltip="Optional sound track from the same clip. Can be left disconnected when latent is connected."),
                io.Latent.Input("latent", optional=True, tooltip="Optional raw video and sound data straight from the sampler (best quality). Saves both video and sound directly without converting to images and back."),
                io.Combo.Input("tail_frames", options=["5", "22", "39", "56", "73", "90"], default="22", tooltip="How many ending frames to keep for the next clip to follow (default 22 = ~0.9s)."),
                io.String.Input("filename_prefix", default="h3_clip_continuation/clip", tooltip="Name or folder for the saved clip endings. Use the exact same name on both the Save and Load nodes."),
                io.Int.Input("clip_index", default=1, min=0, max=99999, step=1, tooltip="Manual clip number. Start with 1, then increase by 1 for each new clip. Ignored when auto_index is enabled."),
                io.Boolean.Input("auto_index", default=False, label_on="Auto (next clip number)", label_off="Manual", tooltip="When turned on, automatically gives this clip the next number after the last saved clip. You do not need a counter or math node."),
                io.Int.Input("padded_frames", default=0, min=0, max=99999, step=1, optional=True, tooltip="Optional number of extra frames at the very end to skip before saving the clip ending. Leave at 0 if your clip has no extra padding."),
            ],
            outputs=[io.String.Output("path", tooltip="File path of the saved continuation data.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images=None, audio=None, tail_frames="22", filename_prefix="h3_clip_continuation/clip", clip_index=1, padded_frames=0, auto_index=False, latent=None):
        if auto_index or int(clip_index) <= 0:
            target_index = get_latest_minimax_h3_clip_continuation_index(filename_prefix) + 1
        else:
            target_index = int(clip_index)
        path = save_minimax_h3_clip_continuation_media(images, int(tail_frames), filename_prefix, target_index, audio=audio, padded_frames=int(padded_frames) if padded_frames is not None else 0, latent=latent)
        return io.NodeOutput(path)


class UC_MiniMaxH3ClipContinuationLoad(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3ClipContinuationLoad",
            display_name="MiniMax H3 Clip Continuation Load",
            category="advanced/conditioning",
            description="Loads a saved clip ending so your next clip continues characters, motion, and sound smoothly.",
            inputs=[
                io.String.Input("filename_prefix", default="h3_clip_continuation/clip", tooltip="Name or folder for the saved clip endings. Use the exact same name on both the Save and Load nodes."),
                io.Int.Input("clip_index", default=0, min=0, max=99999, step=1, tooltip="Which earlier clip to continue from. Use 0 for your first clip (nothing is loaded). Ignored when auto_index is enabled."),
                io.Boolean.Input("auto_index", default=False, label_on="Auto (latest saved clip)", label_off="Manual", tooltip="When turned on, automatically loads the latest saved clip ending. On your first run, nothing is loaded so the video starts fresh. You do not need a counter or math node."),
                io.Combo.Input("media_type", options=["video+audio", "video only", "audio only"], default="video+audio", tooltip="Choose what to load from the saved clip ending: both video and sound, video only, or sound only."),
                io.Combo.Input("video_merge_mode", options=["replace", "prepend", "temporal fusion"], default="replace", tooltip="How the previous clip ending connects to your new clip: 'replace' uses it directly as the start, 'prepend' places it before your reference video, and 'temporal fusion' smoothly blends overlapping frames together.", advanced=True),
            ],
            outputs=[MiniMaxH3ClipContinuationMedia.Output("continuation_media", tooltip="Continuation data ready to connect to your clip encoder.")],
        )

    @classmethod
    def IS_CHANGED(cls, filename_prefix="h3_clip_continuation/clip", clip_index=0, video_merge_mode="replace", media_type="video+audio", auto_index=False):
        if auto_index:
            latest = get_latest_minimax_h3_clip_continuation_index(filename_prefix)
            if latest <= 0:
                return float("nan")
            try:
                fingerprint = get_minimax_h3_clip_continuation_fingerprint(filename_prefix, latest)
                return f"{fingerprint}:{video_merge_mode}:{media_type}:auto"
            except FileNotFoundError:
                return float("nan")
        if int(clip_index) <= 0:
            return "disabled"
        if video_merge_mode not in ("replace", "prepend", "temporal fusion"):
            raise ValueError("Unsupported MiniMax H3 continuation video merge mode.")
        if media_type not in ("video+audio", "video only", "audio only"):
            raise ValueError("Unsupported MiniMax H3 continuation media type.")
        try:
            fingerprint = get_minimax_h3_clip_continuation_fingerprint(filename_prefix, int(clip_index))
            return f"{fingerprint}:{video_merge_mode}:{media_type}"
        except FileNotFoundError:
            return float("nan")

    @classmethod
    def execute(cls, filename_prefix="h3_clip_continuation/clip", clip_index=0, video_merge_mode="replace", media_type="video+audio", auto_index=False):
        target_index = get_latest_minimax_h3_clip_continuation_index(filename_prefix) if auto_index else int(clip_index)
        if target_index <= 0:
            return io.NodeOutput(None)
        if video_merge_mode not in ("replace", "prepend", "temporal fusion"):
            raise ValueError("Unsupported MiniMax H3 continuation video merge mode.")
        if media_type not in ("video+audio", "video only", "audio only"):
            raise ValueError("Unsupported MiniMax H3 continuation media type.")
        media = load_minimax_h3_clip_continuation_media(filename_prefix, target_index)
        media["video_merge_mode"] = video_merge_mode
        media["media_type"] = media_type
        if media_type == "video only":
            media["audio"] = None
        elif media_type == "audio only":
            media["frames"] = None
        return io.NodeOutput(media)


class UC_MiniMaxH3ClipContinuationUnpack(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3ClipContinuationUnpack",
            display_name="MiniMax H3 Clip Continuation Unpack",
            category="advanced/conditioning",
            description="Pulls the video frames and sound track out of saved clip-ending data, either from the Load node or straight from a saved file.",
            inputs=[
                MiniMaxH3ClipContinuationMedia.Input("continuation_media", optional=True, tooltip="Saved clip-ending data from the Load node. Leave empty to load directly from filename_prefix and clip_index below."),
                io.String.Input("filename_prefix", default="h3_clip_continuation/clip", optional=True, tooltip="Folder and name used when saving clip endings. Only used when continuation_media is not connected."),
                io.Int.Input("clip_index", default=0, min=0, max=99999, step=1, optional=True, tooltip="Which clip to load directly when continuation_media is disconnected. 0 returns nothing."),
                io.Combo.Input("media_type", options=["video+audio", "video only", "audio only"], default="video+audio", optional=True, tooltip="Choose what to output from the saved clip ending: both video and sound, video only, or sound only."),
            ],
            outputs=[io.Image.Output("images", tooltip="Continuation video frames."), io.Audio.Output("audio", tooltip="Continuation audio track.")],
        )

    @classmethod
    def IS_CHANGED(cls, continuation_media=None, filename_prefix="h3_clip_continuation/clip", clip_index=0, media_type="video+audio"):
        if continuation_media is not None:
            frames = continuation_media.get("frames")
            f_hash = f"{frames.shape}:{float(frames.mean())}" if frames is not None and torch.is_tensor(frames) else ""
            audio_entry = continuation_media.get("audio")
            a_hash = ""
            if audio_entry is not None and isinstance(audio_entry, Mapping) and torch.is_tensor(audio_entry.get("waveform")):
                w = audio_entry["waveform"]
                a_hash = f"{w.shape}:{float(w.mean())}"
            return f"media:{f_hash}:{a_hash}:{media_type}"
        if int(clip_index) <= 0:
            return "disabled"
        try:
            fingerprint = get_minimax_h3_clip_continuation_fingerprint(filename_prefix, int(clip_index))
            return f"{fingerprint}:{media_type}"
        except FileNotFoundError:
            return float("nan")

    @classmethod
    def execute(cls, continuation_media=None, filename_prefix="h3_clip_continuation/clip", clip_index=0, media_type="video+audio"):
        media = continuation_media
        if media is None:
            if int(clip_index) <= 0:
                return io.NodeOutput(None, None)
            try:
                media = load_minimax_h3_clip_continuation_media(filename_prefix, int(clip_index))
            except Exception:
                return io.NodeOutput(None, None)
        if not isinstance(media, dict):
            return io.NodeOutput(None, None)
        frames = media.get("frames") if media_type in ("video+audio", "video only") else None
        audio = media.get("audio") if media_type in ("video+audio", "audio only") else None
        return io.NodeOutput(frames, audio)


class UC_MiniMaxH3ClipContinuationTrim(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3ClipContinuationTrim",
            display_name="MiniMax H3 Clip Continuation Trim",
            category="advanced/conditioning",
            description="Removes repeated beginning or ending frames and aligns sound to exact frame duration before joining clips.",
            inputs=[
                io.Image.Input("images", tooltip="Frames from the clip to trim."),
                io.Audio.Input("audio", optional=True, tooltip="Optional audio from the same clip. Trimmed by the matching duration so sound stays locked to picture."),
                io.Int.Input("trim_leading_frames", default=0, min=0, max=99999, step=1, tooltip="How many beginning frames to remove. Connect trim_frames from the continuation encoder, motion context node, or continuation sampler."),
                io.Int.Input("trim_trailing_frames", default=0, min=0, max=99999, step=1, tooltip="How many ending frames to remove."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001, optional=True, tooltip="Frame rate used to convert trimmed frames into exact audio duration (default 24 fps)."),
                io.Boolean.Input("match_tail", default=True, optional=True, tooltip="Adjusts the sound length to match the video length exactly by cutting tiny extra sound or adding silence at the end, keeping picture and sound in sync across joined clips."),
            ],
            outputs=[io.Image.Output("images", tooltip="Trimmed video frames."), io.Audio.Output("audio", tooltip="Trimmed and duration-matched audio track.")],
        )

    @classmethod
    def execute(cls, images, audio=None, trim_leading_frames=0, trim_trailing_frames=0, fps=24.0, match_tail=True):
        trimmed_images, trimmed_audio = trim_minimax_h3_clip_continuation(images, audio, int(trim_leading_frames), int(trim_trailing_frames), fps=float(fps) if fps is not None else 24.0, match_tail=bool(match_tail) if match_tail is not None else True)
        return io.NodeOutput(trimmed_images, trimmed_audio)


class UC_MiniMaxH3ClipContinuationAccumulate(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3ClipContinuationAccumulate",
            display_name="MiniMax H3 Clip Continuation Accumulate",
            category="advanced/conditioning",
            description="Collects generated clips, removes repeated overlap, then outputs one combined clip.",
            inputs=[
                io.Image.Input("images", tooltip="Frames from the clip you just made."),
                io.Audio.Input("audio", optional=True, tooltip="Optional audio from the same clip."),
                MiniMaxH3ClipContinuationMedia.Input("continuation_media", optional=True, tooltip="Optional saved clip ending from the Load node used for this clip. Helps line up the cut between clips even when frames changed slightly. If the hint is weak or unclear, the node warns you instead of stopping."),
                io.Int.Input("target_batches", default=2, min=1, max=99999, step=1, tooltip="How many clips to collect before making one combined clip."),
                io.Float.Input(
                    "overlap_threshold",
                    display_name="duplicate_boundary_threshold",
                    default=88.0,
                    min=0.0,
                    max=100.0,
                    step=0.1,
                    tooltip="Advanced: how similar overlapping frames must look on average (%) to count as a repeat (needs at least 2 matching frames). Single frames can score lower, and missing or quiet sound will not block a match.",
                    advanced=True,
                ),
                io.Int.Input(
                    "maximum_overlap_frames",
                    display_name="maximum_duplicate_frames",
                    default=56,
                    min=1,
                    max=99999,
                    step=1,
                    tooltip="How many frames at the end of the last clip and start of the new clip to check for repeats. Larger numbers check further back but take longer to run.",
                ),
                io.Float.Input("continuation_prune_range", display_name="continuation_prune_range", default=0.0, min=0.0, max=100.0, step=1.0, tooltip="Percentage of the saved clip ending to trim off the meeting edges before looking for matching frames (half from the end of the last clip, half from the start of the new clip). Matching may trim more frames afterward."),
                io.Float.Input(
                    "near_identical_tolerance",
                    display_name="near_identical_tolerance",
                    default=1.0,
                    min=0.0,
                    max=5.0,
                    step=0.1,
                    tooltip="Advanced: how close two possible overlap positions (%) can be before they count as a tie. Longer matching stretches win; if two positions still tie, both clips stay uncut with a warning. The cut is placed at the smoothest matching frame.",
                    advanced=True,
                ),
                io.Boolean.Input("first_batch_reset", default=False, label_on="Start new batch", label_off="Continue batch", tooltip="Enable for the first clip of a new combined batch, then disable for each clip that follows."),
                io.Boolean.Input("auto_accumulate", default=True, label_on="Add next clip automatically", label_off="Choose clip number", tooltip="On: add each clip as the next one in the batch. Off: choose the clip number below so you can retry it."),
                io.Int.Input("current_entry", display_name="clip_number", default=1, min=1, max=99999, step=1, tooltip="Manual mode only. Number of the clip being added. Use the same number again to replace that clip when retrying it."),
            ],
            outputs=[io.Image.Output("images"), io.Audio.Output("audio")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, images, audio=None, target_batches=2, overlap_threshold=88.0, maximum_overlap_frames=56, continuation_prune_range=0.0, near_identical_tolerance=1.0, first_batch_reset=False, auto_accumulate=True, current_entry=1, unique_id=None, continuation_media=None):
        stored_media = snapshot_minimax_h3_clip_continuation_media(continuation_media)
        state_key = str(unique_id)
        state = _MINIMAX_H3_CLIP_ACCUMULATION.get(state_key)
        if first_batch_reset or state is None:
            state = {"image_batches": [], "audio_batches": [], "continuation_batches": []}
            _MINIMAX_H3_CLIP_ACCUMULATION[state_key] = state
        entry_index = 0 if first_batch_reset else (len(state["image_batches"]) if auto_accumulate else int(current_entry) - 1)
        if entry_index < 0 or entry_index > len(state["image_batches"]):
            raise ValueError("MiniMax H3 Clip Continuation manual entries must be sequential or replace an existing entry.")
        images = images.detach().cpu().clone()
        if audio is not None and (not isinstance(audio, Mapping) or not torch.is_tensor(audio.get("waveform")) or not isinstance(audio.get("sample_rate"), int)):
            raise ValueError("MiniMax H3 Clip Continuation accumulated audio must contain a waveform and sample rate.")
        stored_audio = None if audio is None else {"waveform": audio["waveform"].detach().cpu().clone(), "sample_rate": audio.get("sample_rate")}
        if entry_index == len(state["image_batches"]):
            state["image_batches"].append(images)
            state["audio_batches"].append(stored_audio)
            state["continuation_batches"].append(stored_media)
        else:
            state["image_batches"][entry_index] = images
            state["audio_batches"][entry_index] = stored_audio
            state["continuation_batches"][entry_index] = stored_media
        if len(state["image_batches"]) < target_batches:
            return io.NodeOutput(ExecutionBlocker(None), ExecutionBlocker(None))
        image_batches, audio_batches = trim_minimax_h3_clip_continuation_batch(state["image_batches"], state["audio_batches"], overlap_threshold, maximum_overlap_frames, near_identical_tolerance, continuation_batches=state["continuation_batches"], continuation_prune_range=float(continuation_prune_range))
        output = accumulate_minimax_h3_clip_continuations(image_batches, audio_batches)
        del _MINIMAX_H3_CLIP_ACCUMULATION[state_key]
        return io.NodeOutput(*output)


class UC_MiniMaxH3ClipContinuationAccumulateList(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MiniMaxH3ClipContinuationAccumulateList",
            display_name="MiniMax H3 Clip Continuation Accumulate (List)",
            category="advanced/conditioning",
            is_input_list=True,
            description="Automatically cuts out repeated overlapping frames between continued clips and smoothly joins them into one video and soundtrack.",
            inputs=[
                io.Image.Input("images", tooltip="Connect the list of video clips generated from your continuation run."),
                io.Audio.Input("audio", optional=True, tooltip="Optional list of audio tracks from the same clips."),
                MiniMaxH3ClipContinuationMedia.Input("continuation_media", optional=True, tooltip="Optional saved clip ending from your Load node to help line up the cut between clips."),
                io.Float.Input("overlap_threshold", display_name="duplicate_boundary_threshold", default=88.0, min=0.0, max=100.0, step=0.1, tooltip="How closely frames must look alike (%) to count as repeated. 88% works for most scenes.", advanced=True),
                io.Int.Input("maximum_overlap_frames", display_name="maximum_duplicate_frames", default=56, min=1, max=99999, step=1, tooltip="Maximum number of frames to search for repeated motion between clips."),
                io.Float.Input("continuation_prune_range", display_name="continuation_prune_range", default=0.0, min=0.0, max=100.0, step=1.0, tooltip="Percentage of the saved clip ending to trim off the meeting edges before looking for repeated frames."),
                io.Float.Input("near_identical_tolerance", display_name="near_identical_tolerance", default=1.0, min=0.0, max=5.0, step=0.1, tooltip="How close two possible overlap positions (%) can be when choosing the smoothest cut point.", advanced=True),
            ],
            outputs=[io.Image.Output("images", tooltip="The final stitched video frames without duplicate or jumpy transitions."), io.Audio.Output("audio", tooltip="The matching continuous soundtrack.")],
        )

    @classmethod
    def execute(cls, images, audio=None, continuation_media=None, overlap_threshold=88.0, maximum_overlap_frames=56, continuation_prune_range=0.0, near_identical_tolerance=1.0) -> io.NodeOutput:
        thresh = float(overlap_threshold[0] if isinstance(overlap_threshold, list) else overlap_threshold)
        max_f = int(maximum_overlap_frames[0] if isinstance(maximum_overlap_frames, list) else maximum_overlap_frames)
        prune_r = float(continuation_prune_range[0] if isinstance(continuation_prune_range, list) else continuation_prune_range)
        near_tol = float(near_identical_tolerance[0] if isinstance(near_identical_tolerance, list) else near_identical_tolerance)

        image_batches = [img for img in images if img is not None and torch.is_tensor(img)]
        if not image_batches:
            return io.NodeOutput(None, None)
        if len(image_batches) == 1:
            first_audio = audio[0] if audio and len(audio) > 0 else None
            return io.NodeOutput(image_batches[0], first_audio)

        audio_batches = audio if audio is not None else [None] * len(image_batches)
        if len(audio_batches) < len(image_batches):
            audio_batches = list(audio_batches) + [None] * (len(image_batches) - len(audio_batches))

        cont_batches = continuation_media if continuation_media is not None else None

        trimmed_images, trimmed_audio = trim_minimax_h3_clip_continuation_batch(image_batches, audio_batches, thresh, max_f, near_tol, continuation_batches=cont_batches, continuation_prune_range=prune_r)
        output = accumulate_minimax_h3_clip_continuations(trimmed_images, trimmed_audio)
        return io.NodeOutput(*output)


class UC_ConcatenateAudioList(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ConcatenateAudioList",
            display_name="Concatenate Audio (List)",
            category="audio",
            is_input_list=True,
            description="Stitches a list of audio clips together end-to-end into one continuous soundtrack.",
            inputs=[io.Audio.Input("audio", tooltip="Connect audio clips to join in sequence. Accepts a list of audio clips from a queue or loop.")],
            outputs=[io.Audio.Output(display_name="audio", tooltip="The single combined audio track.")],
        )

    @classmethod
    def execute(cls, audio) -> io.NodeOutput:
        result = concatenate_audio_list(audio)
        return io.NodeOutput(result)


class UC_ListToAudioBatch(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ListToAudioBatch",
            display_name="List to Audio Batch",
            category="audio",
            is_input_list=True,
            description="Combines a list of audio clips into a single batch for nodes that process audio in batches.",
            inputs=[io.Audio.Input("audio", tooltip="List of audio clips to stack into a batch.")],
            outputs=[io.Audio.Output(display_name="audio", tooltip="Batched audio clips made the same length by adding silence where needed, while remembering each clip's real length for MiniMax H3 multi-audio encoding.")],
        )

    @classmethod
    def execute(cls, audio) -> io.NodeOutput:
        result = audio_list_to_batch(audio)
        return io.NodeOutput(result)


class UC_AudioBatchToList(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_AudioBatchToList",
            display_name="Audio Batch to List",
            category="audio",
            description="Unpacks a batched audio track into a list of individual clips.",
            inputs=[io.Audio.Input("audio", tooltip="Batched audio to split.")],
            outputs=[io.Audio.Output(display_name="audio", is_output_list=True, tooltip="List of individual audio clips.")],
        )

    @classmethod
    def execute(cls, audio) -> io.NodeOutput:
        result = audio_batch_to_list(audio)
        return io.NodeOutput(result)


class UC_SeedCluster(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_SeedCluster",
            display_name="SeedCluster",
            category="utils/primitive",
            description="Creates a list of seeds that count up from your starting seed.",
            search_aliases=["seed list", "seed cluster", "generate seeds", "incremented seeds", "random seeds"],
            inputs=[
                io.Int.Input("seed", default=0, min=0, max=_MAX_SEED, control_after_generate=True, tooltip="Starting seed number. You can randomize, step, or lock it like any normal ComfyUI seed."),
                io.Int.Input("increment", default=1, min=1, max=_MAX_SEED, step=1, tooltip="How much to add for each next seed in the list. Numbers wrap back around if they pass the maximum seed value."),
                io.Int.Input("count", default=8, min=1, max=999999, step=1, tooltip="Number of seeds to generate in the cluster list."),
            ],
            outputs=[io.Int.Output("seeds", display_name="seeds", is_output_list=True, tooltip="List of seed numbers counting up from your starting seed.")],
        )

    @classmethod
    def execute(cls, seed: int, increment: int, count: int = 8) -> io.NodeOutput:
        seed = int(seed) % (_MAX_SEED + 1)
        total = max(1, int(count))
        step = int(increment)
        cluster = [(seed + index * step) % (_MAX_SEED + 1) for index in range(total)]
        return io.NodeOutput(cluster)


class UC_FromSeedCluster(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_FromSeedCluster",
            display_name="FromSeedCluster",
            category="utils/primitive",
            is_deprecated=True,
            description="Old node - use From List (UC_FromList) instead to pick items from a seed list.",
            inputs=[io.AnyType.Input("seed_cluster", display_name="cluster", tooltip="The list of seed numbers to pick from.")],
            outputs=[io.Int.Output(f"seed_{index}", display_name=f"seed_{index}") for index in range(1, 9)],
        )

    @classmethod
    def execute(cls, seed_cluster) -> io.NodeOutput:
        if isinstance(seed_cluster, (list, tuple)):
            flat = []
            for item in seed_cluster:
                if isinstance(item, (list, tuple)):
                    flat.extend(item)
                else:
                    flat.append(item)
        else:
            flat = [seed_cluster]
        cluster = [int(seed) % (_MAX_SEED + 1) for seed in flat[:8]]
        if not cluster:
            raise ValueError("FromSeedCluster requires at least one seed.")
        cluster.extend([cluster[-1]] * (8 - len(cluster)))
        return io.NodeOutput(*cluster)


class UC_FromList(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        item_type = io.MatchType.Template("item_type")
        return io.Schema(
            node_id="UC_FromList",
            display_name="From List",
            category="utils/list",
            description="Picks one item or a run of items in a row from any list.",
            is_input_list=True,
            search_aliases=["List Slice", "Get List Items", "Select From List"],
            inputs=[
                io.MatchType.Input("items", template=item_type, tooltip="The list to pick items from. Items stay in their original order."),
                io.Int.Input("start_index", default=0, min=0, step=1, tooltip="Position of the first item to pick. Counting starts at 0 (0 is the first item, 1 is the second)."),
                io.Int.Input("number_of_entries", default=1, min=1, step=1, tooltip="How many items in a row to pick starting from start_index. Stops automatically at the end of the list."),
            ],
            outputs=[io.MatchType.Output(item_type, id="items", display_name="items", is_output_list=True)],
        )

    @classmethod
    def execute(cls, items: list, start_index: list[int], number_of_entries: list[int]) -> io.NodeOutput:
        start = int(start_index[0])
        count = int(number_of_entries[0])
        return io.NodeOutput(items[start:start + count])


class UC_CreateListOfSame(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_CreateListOfSame",
            display_name="Create List of Same",
            category="utils/list",
            description="Repeats any single input to make a list of copies.",
            search_aliases=["Create List of Same", "Repeat Item", "List of Same", "Duplicate Item", "List Duplicator"],
            inputs=[io.AnyType.Input("item", tooltip="Input item of any type to repeat in the list."), io.Int.Input("count", default=2, min=1, max=999999, step=1, tooltip="Number of times to repeat the item in the output list.")],
            outputs=[io.AnyType.Output(id="list", display_name="list", is_output_list=True, tooltip="List containing the repeated item.")],
        )

    @classmethod
    def execute(cls, item, count: int) -> io.NodeOutput:
        return io.NodeOutput([item] * max(0, int(count)))


class UC_SwitchInverseNode(SwitchNode):

    @classmethod
    def define_schema(cls):
        template = io.MatchType.Template("switch")
        return io.Schema(
            node_id="UC_SwitchInverseNode",
            display_name="Switch (Inverse)",
            category="logic",
            inputs=[io.Boolean.Input("switch"), io.MatchType.Input("on_true", template=template, lazy=True), io.MatchType.Input("on_false", template=template, lazy=True)],
            outputs=[io.MatchType.Output(template=template, display_name="output")],
        )


class UC_SoftSwitchInverseNode(SoftSwitchNode):

    @classmethod
    def define_schema(cls):
        template = io.MatchType.Template("switch")
        return io.Schema(
            node_id="UC_SoftSwitchInverseNode",
            display_name="Soft Switch (Inverse)",
            category="logic",
            inputs=[io.Boolean.Input("switch"), io.MatchType.Input("on_true", template=template, lazy=True, optional=True), io.MatchType.Input("on_false", template=template, lazy=True, optional=True)],
            outputs=[io.MatchType.Output(template=template, display_name="output")],
        )


class UC_IntegerRangeRandom(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_IntegerRangeRandom",
            display_name="Random Integer in Range",
            category="utils/primitive",
            inputs=[io.Int.Input("minimum", min=-sys.maxsize, max=sys.maxsize), io.Int.Input("maximum", min=-sys.maxsize, max=sys.maxsize), io.Int.Input("seed", min=-sys.maxsize, max=sys.maxsize, control_after_generate=True)],
            outputs=[io.Int.Output(display_name="random_integer")],
        )

    @classmethod
    def execute(cls, minimum: int, maximum: int, seed: int = 0) -> io.NodeOutput:
        min_val = min(minimum, maximum)
        max_val = max(minimum, maximum)
        rng = random.Random(seed)
        return io.NodeOutput(rng.randint(min_val, max_val))


class UC_GetJsonValue(io.ComfyNode):
    """Selects a value from a top-level JSON object without changing its type."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_GetJsonValue",
            display_name="Get JSON Value",
            category="utils/primitive",
            inputs=[
                io.String.Input("json_path", default="./input/values.json", multiline=False, tooltip="Path to a JSON file inside ComfyUI's input, output, or temp folder that holds key-and-value pairs."),
                io.Combo.Input("selection_mode", options=["key", "random", "index"], default="key", tooltip="How to pick a value: by name ('key'), by repeatable random pick using the seed ('random'), or by position in the file ('index')."),
                io.String.Input("key", default="", multiline=False, tooltip="Name of the entry to read from the JSON file when selection_mode is set to 'key'."),
                io.Int.Input("index", default=0, min=0, max=sys.maxsize, tooltip="Position of the entry to read when selection_mode is set to 'index'. Counting starts at 0 (0 is the first entry)."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True, tooltip="Seed number for repeatable random picks when selection_mode is set to 'random'."),
            ],
            outputs=[io.AnyType.Output(display_name="value", tooltip="The chosen value, kept in its original format (text, number, true/false, list, or object).")],
        )

    @classmethod
    def execute(cls, json_path: str, selection_mode: str, key: str, index: int, seed: int) -> io.NodeOutput:
        absolute_path = resolve_contained_path(json_path, label="json_path")
        try:
            with open(absolute_path, "r", encoding="utf-8") as file:
                values = json.load(file)
        except FileNotFoundError as exc:
            raise ValueError(f"JSON value file was not found: {absolute_path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Could not decode JSON value file {absolute_path}: {exc.msg}.") from exc
        except OSError as exc:
            raise RuntimeError(f"Could not read JSON value file {absolute_path}: {exc}") from exc

        if not isinstance(values, dict):
            raise ValueError(f"JSON value file must contain a top-level object: {absolute_path}")
        if not values:
            raise ValueError(f"JSON value file is empty: {absolute_path}")

        if selection_mode == "key":
            if key not in values:
                raise ValueError(f"JSON key {key!r} was not found in {absolute_path}.")
            value = values[key]
        elif selection_mode == "random":
            value = random.Random(seed).choice(list(values.values()))
        elif selection_mode == "index":
            value_list = list(values.values())
            if index >= len(value_list):
                raise ValueError(f"JSON value index {index} is out of range for {len(value_list)} value(s).")
            value = value_list[index]
        else:
            raise ValueError(f"Unsupported JSON value selection mode: {selection_mode!r}")

        return io.NodeOutput(value)


class UC_MiniMaxH3DynamicPromptBuilder(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3DynamicPromptBuilder",
            display_name="MiniMax H3 Dynamic Prompt Builder",
            category="advanced/text",
            description="Build structured MiniMax H3 video prompts using guided buttons and sections.",
            inputs=[MiniMaxH3PromptBuilderState.Input("prompt_state", extra_dict={
                "socketless": True,
                "default": json.dumps(default_h3_prompt_state()),
                "state_version": 2
            })],
            outputs=[io.String.Output("prompt")],
        )

    @classmethod
    def execute(cls, prompt_state: str) -> io.NodeOutput:
        return io.NodeOutput(compile_h3_prompt(prompt_state))


class UC_MiniMaxH3BasePromptBuilder(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3BasePromptBuilder",
            display_name="MiniMax H3 Base Prompt Builder",
            category="advanced/text",
            description="Build starting MiniMax H3 video prompts using guided buttons for text-to-video, image-to-video, first/last-frame, and last-frame workflows.",
            inputs=[MiniMaxH3BasePromptBuilderState.Input("prompt_state", extra_dict={
                "socketless": True,
                "default": json.dumps(default_h3_base_prompt_state()),
                "state_version": 1
            })],
            outputs=[io.String.Output("prompt")],
        )

    @classmethod
    def execute(cls, prompt_state: str) -> io.NodeOutput:
        return io.NodeOutput(compile_h3_base_prompt(prompt_state))


class UC_MiniMaxH3JSONToPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3JSONToPrompt",
            display_name="H3 JSON to Prompt",
            category="advanced/text",
            description="Turns structured JSON from an image/video AI helper (VLM) into a ready-to-use MiniMax H3 prompt, fixing common subject-tag wording mistakes, checking media tags, and cleaning up scene timestamps.",
            inputs=[
                io.String.Input("vlm_json", multiline=True, dynamic_prompts=False, default="", tooltip="JSON text from a Gemini or vision-language node using H3 VLM Schema Presets. Extra code-block marks or surrounding text are removed automatically."),
                MiniMaxH3CoordinatorConfig.Input("coordinator_config", tooltip="Settings connected from H3 VLM Schema Presets. Tells this node which prompt layout to expect, how many images/videos/audio clips are allowed, and which checks to run."),
                io.Combo.Input("tag_validation_policy", options=list(MINIMAX_H3_TAG_VALIDATION_POLICIES), default="raise_error", tooltip="What to do if the JSON mentions more images, videos, or audio clips than coordinator_config allows: 'raise_error' stops and explains why, 'sanitize_and_warn' removes the extra tags and shows a warning, and 'ignore' leaves all tags as they are."),
                io.Int.Input("time_precision", default=2, min=2, max=3, step=1, tooltip="Number of decimal places for timeline timestamps: 2 formats times as 00.00s and 3 formats times as 00.000s."),
                io.Float.Input("fallback_segment_duration", default=2.5, min=0.5, max=10.0, step=0.1, tooltip="Default segment length in seconds used only when a timeline entry is missing valid start or end timestamps. Defaults to 2.5 seconds."),
                io.Boolean.Input("auto_correct_aliases", default=True, tooltip="Automatically fixes common subject tag mistakes, such as turning possessives like <Subject 1>'s coat into 'the coat of <Subject 1>' and replacing single-subject pronouns with <Subject 1>, before validating the prompt. Turn off to keep the original wording unchanged."),
            ],
            outputs=[
                io.String.Output("prompt", display_name="prompt", tooltip="Finished MiniMax H3 prompt formatted to match the active preset. Connect this straight to your MiniMax H3 video encoder node."),
                io.String.Output("prompt_state", display_name="prompt_state", tooltip="Cleaned-up prompt builder JSON you can inspect, save, or load back into the MiniMax H3 Base or Dynamic Prompt Builder nodes."),
                io.String.Output("validation_report", display_name="validation_report", tooltip="JSON report showing whether the finished prompt passed all checks for the active preset, plus any errors or warnings."),
            ],
        )

    @classmethod
    def execute(cls, vlm_json: str, coordinator_config=None, tag_validation_policy: str = "raise_error", time_precision: int = 2, fallback_segment_duration: float = 2.5, auto_correct_aliases: bool = True) -> io.NodeOutput:
        compiled_prompt, prompt_state, validation_report = compile_h3_json_to_prompt_state(
            vlm_json=vlm_json,
            coordinator_config=coordinator_config,
            tag_validation_policy=tag_validation_policy,
            time_precision=time_precision,
            fallback_segment_duration=fallback_segment_duration,
            auto_correct_aliases=auto_correct_aliases,
        )
        return io.NodeOutput(compiled_prompt, prompt_state, validation_report)


class UC_ImageToVideoPrompt(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ImageToVideoPrompt",
            display_name="Image Prompt to Video Prompt",
            category="advanced/text",
            description=("Rewrites an image-editing prompt into a video prompt while keeping the style, subject, and details the same."),
            inputs=[
                io.String.Input("text", multiline=True, dynamic_prompts=True, default="", tooltip="The image prompt text you want to rewrite for video."),
                io.Combo.Input("prompt_role", options=["general", "system", "instruction", "bonus"], default="general", tooltip=("Chooses what kind of prompt you are rewriting: 'general' for normal prompts, 'system' for assistant rules, 'instruction' for step-by-step directions, or 'bonus' for extra detail notes.")),
            ],
            outputs=[io.String.Output("text", display_name="text")],
        )

    @classmethod
    def execute(cls, text: str, prompt_role="general") -> io.NodeOutput:
        return io.NodeOutput(to_video_prompt(text, role=prompt_role))


class UC_TagNormalizeCombine(io.ComfyNode):
    """
    Node that normalizes scores in two sets of tags and combines them,
    deduplicating and sorting by the normalized scores.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_TagNormalizeCombine",
            display_name="Tag Normalize and Combine",
            category="advanced/text",
            inputs=[io.String.Input("tags_1", multiline=True, default="", tooltip="First set of tags to clean up and combine."), io.String.Input("tags_2", multiline=True, default="", tooltip="Second set of tags to clean up and combine."), io.AnyType.Input("scores_1", tooltip="Optional score values for tags_1 so stronger tags can be ranked or combined properly.", optional=True), io.AnyType.Input("scores_2", tooltip="Optional score values for tags_2 so stronger tags can be ranked or combined properly.", optional=True)],
            outputs=[io.String.Output(display_name="deduped_tags"), io.AnyType.Output(display_name="normalized_scores")],
        )

    @staticmethod
    def normalize_scores(scores: dict, min_val=0.000001, max_val=0.999999) -> dict:
        if not scores:
            return {}

        current_scores = [float(v) for v in scores.values()]
        current_min = min(current_scores)
        current_max = max(current_scores)

        if current_max == current_min:
            return {k: max_val for k in scores.keys()}

        normalized = {}
        for k, v in scores.items():
            norm = min_val + (float(v) - current_min) / (current_max - current_min) * (max_val - min_val)
            normalized[k] = norm
        return normalized

    @classmethod
    def execute(cls, tags_1: Union[str, list], tags_2: Union[str, list], scores_1: Union[str, dict] = None, scores_2: Union[str, dict] = None) -> io.NodeOutput:
        # Parse tags
        def parse_tags(t_input):
            if isinstance(t_input, list):
                return [str(t).strip() for t in t_input if t]
            if not t_input or not isinstance(t_input, str):
                return []
            # Split by comma and handle potential spaces
            return [t.strip() for t in t_input.split(",") if t.strip()]

        t1_list = parse_tags(tags_1)
        t2_list = parse_tags(tags_2)

        # Handle scores
        def process_scores(s_input, t_list):
            if s_input is None:
                # Generate even distribution
                if not t_list:
                    return {}
                num_tags = len(t_list)
                if num_tags == 1:
                    return {t_list[0]: 0.999999}

                max_v = 0.999999
                min_v = 0.000001
                scores = {}
                for i, tag in enumerate(t_list):
                    # Linearly interpolate from max_v down to min_v
                    score = max_v - i * (max_v - min_v) / (num_tags - 1)
                    scores[tag] = score
                return scores

            # Parse existing scores
            def parse_s(s_in):
                if isinstance(s_in, dict):
                    return s_in
                if not s_in or not isinstance(s_in, str):
                    return {}
                try:
                    return json.loads(s_in)
                except json.JSONDecodeError:
                    return {}

            return cls.normalize_scores(parse_s(s_input))

        norm_s1 = process_scores(scores_1, t1_list)
        norm_s2 = process_scores(scores_2, t2_list)

        # Combine and deduplicate
        combined_scores = {}

        # Process first set
        for t in t1_list:
            score = norm_s1.get(t, 0.000001)
            combined_scores[t] = score

        # Process second set with deduplication logic
        for t in t2_list:
            score = norm_s2.get(t, 0.000001)
            if t in combined_scores:
                # Keep the one with the highest normalized score
                if score > combined_scores[t]:
                    combined_scores[t] = score
            else:
                combined_scores[t] = score

        # Sort tags by normalized scores (descending)
        sorted_tags = sorted(combined_scores.keys(), key=lambda x: combined_scores[x], reverse=True)

        # Prepare outputs
        deduped_tags_str = ", ".join(sorted_tags)
        normalized_scores_dict = {tag: combined_scores[tag] for tag in sorted_tags}

        return io.NodeOutput(deduped_tags_str, normalized_scores_dict)


class UC_RandInt(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_RandInt", display_name="RandomInt", category="utils/primitive", inputs=[io.Int.Input("value", min=-sys.maxsize, max=sys.maxsize, control_after_generate=True)], outputs=[io.Int.Output()])

    @classmethod
    def execute(cls, value: int) -> io.NodeOutput:
        return io.NodeOutput(value)


class UC_StaticInt(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_StaticInt", display_name="StaticInt", category="utils/primitive", inputs=[io.Int.Input("value", min=-sys.maxsize, max=sys.maxsize)], outputs=[io.Int.Output()])

    @classmethod
    def execute(cls, value: int) -> io.NodeOutput:
        return io.NodeOutput(value)


class UC_StaticFloat(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_StaticFloat", display_name="StaticFloat", category="utils/primitive", inputs=[io.Float.Input("value", default=1.0, min=-sys.float_info.max, max=sys.float_info.max, step=0.01)], outputs=[io.Float.Output()])

    @classmethod
    def execute(cls, value: float) -> io.NodeOutput:
        return io.NodeOutput(value)


class UC_RandIntRange(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_RandIntRange",
            display_name="RandomIntRange",
            category="utils/primitive",
            inputs=[io.Int.Input("min", default=0, min=-sys.maxsize, max=sys.maxsize), io.Int.Input("max", default=100, min=-sys.maxsize, max=sys.maxsize), io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True)],
            outputs=[io.Int.Output()],
        )

    @classmethod
    def execute(cls, min: int, max: int, seed: int) -> io.NodeOutput:
        rng = random.Random(seed)
        return io.NodeOutput(rng.randint(min, max))


class UC_ColorConvertNode(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ColorConvertNode",
            display_name="Color Convert",
            category="advanced/color",
            inputs=[
                io.Combo.Input(
                    "from_mode",
                    options=["auto", "Manual Hex #FFFFFF", "Int 0-16777215", "Comma separated 255,255,255"],
                    default="auto",
                    tooltip="Choose where the color comes from. 'Auto' uses the color picker unless you fill in one of the text or number boxes below. Any other mode uses its matching box first when filled in.",
                ),
                io.Color.Input(
                    "color_hex",
                    default="#FFFFFF",
                    display_name="color_hex",
                    tooltip="Pick a color with the swatch. Used when from_mode is 'auto' and the manual boxes are empty. Outputs this color as hex, whole number, and RGB text.",
                ),
                io.String.Input("manual_hex", multiline=False, optional=True, display_name="manual_hex_input", tooltip="Type a hex color code such as #FF00FF. Used instead of the color picker when from_mode is set to 'Manual Hex #FFFFFF'."),
                io.Int.Input("color_int", min=-1, max=16777215, default=-1, optional=True, display_name="color_int_input", tooltip="Type a color as a single whole number from 0 to 16777215. Used instead of the color picker when from_mode is set to 'Int 0-16777215'."),
                io.String.Input("comma_separated", multiline=False, optional=True, display_name="comma_separated_input", tooltip="Type red, green, and blue values from 0 to 255 separated by commas (for example, 255,0,255). Used instead of the color picker when from_mode is set to 'Comma separated 255,255,255'."),
            ],
            outputs=[io.String.Output(display_name="hex"), io.Int.Output(display_name="int"), io.String.Output(display_name="RGB")],
        )

    @classmethod
    def _validate_hex(cls, s):
        """Return (r, g, b) if s is a valid 6-digit hex string (case-insensitive, # prefix optional), else None."""
        if s is None:
            return None
        s = s.strip()
        if s.startswith("#"):
            s = s[1:]
        if len(s) != 6:
            return None
        if not all(c in "0123456789abcdefABCDEF" for c in s):
            return None
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (r, g, b)

    @classmethod
    def _validate_int(cls, n):
        """Return (r, g, b) if n is an int in 0–16777215, else None."""
        if n is None or not isinstance(n, int):
            return None
        if not (0 <= n <= 16777215):
            return None
        return ((n >> 16) & 0xFF, (n >> 8) & 0xFF, n & 0xFF)

    @classmethod
    def _validate_csv(cls, s):
        """Return (r, g, b) if s is 3 ints 0–255 separated by ',' or ', ', else None."""
        if s is None:
            return None
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 3:
            return None
        try:
            vals = [int(p) for p in parts]
        except ValueError:
            return None
        if not all(0 <= v <= 255 for v in vals):
            return None
        return tuple(vals)

    @classmethod
    def _rgb_to_outputs(cls, r, g, b):
        return (f"#{r:02X}{g:02X}{b:02X}", (r << 16) | (g << 8) | b, f"{r}, {g}, {b}")

    @classmethod
    def execute(cls, from_mode, color_hex, manual_hex=None, color_int=None, comma_separated=None) -> io.NodeOutput:
        # Sanitize sentinels to None
        if color_int is None or not (0 <= color_int <= 16777215):
            color_int = None
        if not manual_hex or manual_hex.strip() == "":
            manual_hex = None
        if not comma_separated or comma_separated.strip() == "":
            comma_separated = None

        if from_mode == "auto":
            valid_hex = cls._validate_hex(manual_hex)
            valid_int = cls._validate_int(color_int)
            valid_csv = cls._validate_csv(comma_separated)
            valid_inputs = [x for x in [valid_hex, valid_int, valid_csv] if x is not None]

            if len(valid_inputs) == 1:
                r, g, b = valid_inputs[0]
            else:
                if len(valid_inputs) > 1:
                    print("[ColorConvertNode] Warning: multiple optional inputs are valid in auto mode, falling back to color picker.")
                # Use picker (len==0 or len>1)
                picker = cls._validate_hex(color_hex)
                if picker is None:
                    raise ValueError(f"Color picker value '{color_hex}' must be in format #RRGGBB with valid hex digits")
                r, g, b = picker

            color_hex_output, color_int_output, color_string_output = cls._rgb_to_outputs(r, g, b)

        elif from_mode == "Manual Hex #FFFFFF":
            result = cls._validate_hex(manual_hex)
            if result is None:
                raise ValueError(f"Manual hex input '{manual_hex}' must be 6 valid hex digits (0-9, a-f, A-F), with optional # prefix")
            r, g, b = result
            color_hex_output, color_int_output, color_string_output = cls._rgb_to_outputs(r, g, b)

        elif from_mode == "Int 0-16777215":
            result = cls._validate_int(color_int)
            if result is None:
                raise ValueError(f"Color integer input '{color_int}' must be in range 0–16777215")
            r, g, b = result
            color_hex_output, color_int_output, color_string_output = cls._rgb_to_outputs(r, g, b)

        elif from_mode == "Comma separated 255,255,255":
            result = cls._validate_csv(comma_separated)
            if result is None:
                raise ValueError(f"Comma-separated input '{comma_separated}' must be 3 integers 0–255 separated by ',' or ', '")
            r, g, b = result
            color_hex_output, color_int_output, color_string_output = cls._rgb_to_outputs(r, g, b)

        else:
            raise ValueError(f"Unknown from_mode '{from_mode}'")

        return io.NodeOutput(color_hex_output, color_int_output, color_string_output)


class UC_ExtractBoundingBox(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ExtractBoundingBox",
            display_name="Extract Bounding Box",
            category="utils/primitive",
            inputs=[io.AnyType.Input("input_data", tooltip="Data holding box coordinates (such as JSON text, a list, or grouped data from a detection node)."), io.Int.Input("index", default=0, min=0, max=sys.maxsize, tooltip="Which box to pick from the list. Counting starts at 0 (0 is the first box).")],
            outputs=[io.Int.Output(display_name="x"), io.Int.Output(display_name="y"), io.Int.Output(display_name="width"), io.Int.Output(display_name="height"), io.BoundingBox.Output("bounding_box")],
        )

    @classmethod
    def find_boxes(cls, data) -> list:
        boxes = []
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                pass

        if isinstance(data, dict):
            if all(k in data for k in ("x", "y", "width", "height")):
                boxes.append(data)
            else:
                for v in data.values():
                    boxes.extend(cls.find_boxes(v))
        elif isinstance(data, (list, tuple)):
            for item in data:
                boxes.extend(cls.find_boxes(item))

        return boxes

    @classmethod
    def select_box(cls, input_data, index: int) -> tuple[int, int, int, int]:
        boxes = cls.find_boxes(input_data)
        if not boxes:
            raise ValueError("No bounding boxes containing 'x', 'y', 'width', and 'height' were found in the input data.")

        if index < 0 or index >= len(boxes):
            raise ValueError(f"Index {index} is out of range. Found {len(boxes)} bounding box(es).")

        box = boxes[index]
        try:
            x = int(float(box["x"]))
            y = int(float(box["y"]))
            width = int(float(box["width"]))
            height = int(float(box["height"]))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Failed to convert bounding box values at index {index} to integers: {exc}") from exc

        return x, y, width, height

    @classmethod
    def execute(cls, input_data: any, index: int) -> io.NodeOutput:
        x, y, width, height = cls.select_box(input_data, index)
        return io.NodeOutput(x, y, width, height, {"x": x, "y": y, "width": width, "height": height})


class UC_ExtractMask(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ExtractMask",
            display_name="Extract Mask",
            category="utils/primitive",
            inputs=[io.Mask.Input("masks", tooltip="Set of masks to pick from, in the order they were created (for example, layer order)."), io.Int.Input("index", default=0, min=0, max=sys.maxsize, tooltip="Which mask to pick from the set. Counting starts at 0 (0 is the first mask).")],
            outputs=[io.Mask.Output("mask")],
        )

    @classmethod
    def execute(cls, masks, index):
        if not torch.is_tensor(masks) or masks.ndim != 3:
            raise ValueError("Extract Mask requires a [count, height, width] mask batch.")
        if index < 0 or index >= masks.shape[0]:
            raise ValueError(f"Index {index} is out of range. Found {masks.shape[0]} mask(s).")
        return io.NodeOutput(masks[index:index + 1])


class UC_ExtractImage(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_ExtractImage",
            display_name="Extract Image",
            category="utils/image",
            inputs=[io.Image.Input("images", tooltip="List of images arranged in layer order, from bottom to top."), io.Int.Input("index", default=0, min=0, max=sys.maxsize, tooltip="Which image to pick from the list (0 is the first image, 1 is the second, and so on).")],
            outputs=[io.Image.Output("image", tooltip="The chosen image.")],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, images, index):
        collection = images
        if not isinstance(collection, list):
            raise ValueError("Extract Image requires an image list.")
        index = index[0] if isinstance(index, list) and index else index
        if index < 0 or index >= len(collection):
            raise ValueError(f"Index {index} is out of range. Found {len(collection)} image(s).")
        image = collection[index]
        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("Image list contains an invalid image; expected [1, height, width, channels].")
        return io.NodeOutput(image)


class UC_Ideogram4BoundingBoxCrop(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_Ideogram4BoundingBoxCrop",
            display_name="Ideogram 4 Bounding Box Crop",
            category="utils/image",
            inputs=[io.Image.Input("image", tooltip="The image to crop."), io.BoundingBox.Input("bboxes", force_input=True, tooltip="List of boxes around objects in the image."), io.Int.Input("index", default=0, min=0, max=sys.maxsize, tooltip="Which box to use for cropping (0 is the first box).")],
            outputs=[io.Image.Output("image", tooltip="The cropped area of the image."), io.String.Output("ig4_bbox", display_name="ig4_box", tooltip="The box coordinates written as text in Ideogram 4 format."), io.BoundingBox.Output("bounding_box", display_name="box", tooltip="The chosen box ready to connect to other box nodes.")],
        )

    @staticmethod
    def _ideogram_bbox(box, width, height):
        left = min(max(int(box["x"]), 0), width)
        top = min(max(int(box["y"]), 0), height)
        right = min(max(int(box["x"] + box["width"]), 0), width)
        bottom = min(max(int(box["y"] + box["height"]), 0), height)
        if right <= left or bottom <= top:
            raise ValueError("The selected bounding box has no area inside the image.")
        normalized = (round(top / height * 1000), round(left / width * 1000), round(bottom / height * 1000), round(right / width * 1000))
        return ({"x": left, "y": top, "width": right - left, "height": bottom - top}, f"[{','.join(str(value) for value in normalized)}]")

    @classmethod
    def execute(cls, image, bboxes, index):
        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("Ideogram 4 Bounding Box Crop requires exactly one image.")
        x, y, width, height = UC_ExtractBoundingBox.select_box(bboxes, index)
        if width <= 0 or height <= 0:
            raise ValueError(f"Bounding box at index {index} must have positive width and height.")
        box, ig4_bbox = cls._ideogram_bbox({"x": x, "y": y, "width": width, "height": height}, image.shape[2], image.shape[1])

        cropped = image[:, box["y"]:box["y"] + box["height"], box["x"]:box["x"] + box["width"], :]
        return io.NodeOutput(cropped, ig4_bbox, box)


class UC_AdjustBoundingBox(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_AdjustBoundingBox",
            display_name="Adjust Bounding Box",
            category="utils/primitive",
            inputs=[
                io.AnyType.Input("input_data", tooltip="The box data to adjust. Works with a standard box, a text box value, or a list of boxes."),
                io.Int.Input("index", default=0, min=0, max=sys.maxsize, tooltip="Which box to adjust (0 is the first box, 1 is the second, and so on)."),
                io.Int.Input("pixel_expansion", default=0, min=0, max=sys.maxsize, tooltip="Pixels added to each selected edge. Both adds this value on all four sides."),
                io.Combo.Input("expansion_axis", options=["both", "horizontal", "vertical"], default="both", tooltip="Which sides of the box to grow: left and right (horizontal), top and bottom (vertical), or all four sides (both)."),
                io.Combo.Input("size_multiple", options=["0", "8", "16", "32"], default="0", tooltip="Rounds the box width and height up to evenly divide by this number while keeping the box centered. Leave at 0 to keep the exact size."),
            ],
            outputs=[io.BoundingBox.Output("bounding_box", tooltip="The resized box.")],
        )

    @staticmethod
    def _expand_centered(origin: int, size: int, amount: int) -> tuple[int, int]:
        return origin - amount, size + 2 * amount

    @staticmethod
    def _align_centered(origin: int, size: int, multiple: int) -> tuple[int, int]:
        if multiple == 0:
            return origin, size
        aligned_size = ((size + multiple - 1) // multiple) * multiple
        added = aligned_size - size
        return origin - added // 2, aligned_size

    @classmethod
    def execute(cls, input_data, index, pixel_expansion, expansion_axis, size_multiple) -> io.NodeOutput:
        x, y, width, height = UC_ExtractBoundingBox.select_box(input_data, index)
        if width <= 0 or height <= 0:
            raise ValueError(f"Bounding box at index {index} must have positive width and height; got {width}x{height}.")

        if expansion_axis in ("both", "horizontal"):
            x, width = cls._expand_centered(x, width, pixel_expansion)
        if expansion_axis in ("both", "vertical"):
            y, height = cls._expand_centered(y, height, pixel_expansion)

        multiple = int(size_multiple)
        x, width = cls._align_centered(x, width, multiple)
        y, height = cls._align_centered(y, height, multiple)

        bounding_box = {"x": x, "y": y, "width": width, "height": height}
        return io.NodeOutput(bounding_box)


class UC_EncoderNodesGuide(io.ComfyNode):
    """
    Detailed Markdown formatted documentation and guide for advanced, plus, and scaled-bias encoder nodes.
    Choose topics to view in any Markdown rendering node.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_EncoderNodesGuide",
            display_name="Encoder Nodes Guide",
            category="utils/documentation",
            inputs=[io.Combo.Input(
                "topic",
                options=["node_catalog", "prompt_templates_and_weighting", "image_inputs_and_placeholders", "resolution_and_reference_latents", "visual_fusion", "consensus_settings", "formulas_and_alignment", "embedding_export", "compatibility_nodes"],
                default="node_catalog",
                tooltip="Select the topic you would like to view documentation for.",
            )],
            outputs=[io.String.Output(display_name="markdown", tooltip="Guide text formatted in Markdown, ready to connect to Preview as Markdown.")],
        )

    @classmethod
    def execute(cls, topic: str) -> io.NodeOutput:
        topics = {
            "node_catalog": ("## Encoder node catalog\n\n"
                             "### Primary encoder: use this by default\n\n"
                             "- `UC_AdvancedVisualConditioningEncode`: the recommended encoder for nearly all conditioning workflows. With no image connected it encodes `prompt` and `system_prompt` as text-only conditioning. With images connected it supports one or more visual sources, inline image placement, formula fallback, visual blending, reference-image emphasis (`image_strength`), MOSS-Image edit LoRA formats (`moss_edit_format`), VLM resolution control, multiplier scaling, and optional VAE reference latents.\n"
                             "- `UC_VisualFusionConfig`: optional spatial-fusion configuration for `UC_AdvancedVisualConditioningEncode`. Leave it disconnected when spatial fusion is not required.\n\n"
                             "### Visual consensus pipeline\n\n"
                             "- `UC_AdvancedVisConEncoder`: specialized encoder for sequential per-resolution spatial fusion followed by complete-conditioning consensus. It is not a replacement for `UC_AdvancedVisualConditioningEncode`; use it when the additional consensus stage is required.\n"
                             "- `UC_AdvancedVisConEncoderTokenFusion`: additive token-first equivalent. It fuses visual and DeepStack tokens before one encode at each lane and resolution, then applies the same complete-conditioning consensus across encoded resolution samples.\n"
                             "- `UC_VisualConsensusConfiguration`: required two-input joint configuration combining one complete visual-fusion config with one complete consensus config.\n"
                             "- `UC_AdvancedConsensusConfiguration`: extends Text Consensus Blend Configurator with `resolution_samples` and 32-aligned `sample_offset`.\n\n"
                             "### Standalone conditioning consensus\n\n"
                             "- `UC_ConditioningConsensusBlend`: consensus-blends CONDITIONING outputs already produced by separate encoder nodes.\n"
                             "- `UC_TextConsensusBlendConfig`: configures `UC_ConditioningConsensusBlend` through `TEXT_BLEND_CONFIG`.\n\n"
                             "### Specialized encoders\n\n"
                             "- `UC_MiniMaxH3MediaConfig`: configures reference video sampling, motion-guidance memory modes, optional reference-video skipping (`ref_token_pruning`, `prune_drop_rate`, `prune_vlm_tokens`), and optional video temporal fusion (`temporal_fusion_mode`, `temporal_density`, `temporal_fusion_method`, `text_blend_config`, `visual_fusion_config`).\n"
                             "- `UC_MiniMaxH3RefTokenPruner`: makes MiniMax H3 skip still, unchanged, or plain areas of a reference video during generation for faster speed and lower GPU memory.\n"
                             "- `UC_MiniMaxH3KeyframeUntil`: turns off MiniMax H3 keyframe guidance (`first_frame` and `last_frame`) below the chosen `until` noise level (`1.0` turns keyframes off immediately from step 0 / `sigma=1.0`) so later denoising steps follow your prompt and reference media more freely; place after `UC_MiniMaxH3RadialAttentionConfig` and `UC_MiniMaxH3DiffusionCache` in the model chain.\n"
                             "- `UC_AdvancedMiniMaxH3ImageToVideo`: role-separated MiniMax H3 conditioning for optional first/last frames, native-reference mode, Qwen visual fusion, and single or batched (`UC_ListToAudioBatch`) multi-audio references (`<Audio 1>..<Audio N>`). Frame and native-reference modes remain mutually exclusive; the node returns CONDITIONING and the matching H3 latent.\n"
                             "- `UC_MiniMaxH3ClipContinuationEncoder`: extends `UC_AdvancedMiniMaxH3ImageToVideo` with `continuation_media`, `audio_merge_mode` (`replace` or `keep_reference`), and a `trim_frames` output so a saved clip ending (latent or decoded frames/audio) pins seamless motion and sound at the start of the new clip.\n"
                             "- `UC_MiniMaxH3ClipContinuationApply`: attaches a previous clip's ending frames and sound (`continuation_latent` or `continuation_media`) directly onto any MiniMax H3 conditioning and outputs `trim_frames` without re-running the text encoder.\n"
                             "- `UC_MiniMaxH3ClipContinuationSampler`: samples a list of MiniMax H3 segments in a single run, automatically chaining each finished segment's latent tail into the next segment without re-encoding media, and outputs both per-segment latents/trim counts for A/B testing and the combined full-length latent. With `reuse_clips` on, reruns keep finished segments up to the first one you changed.\n"
                             "- `UC_MiniMaxH3VLMGuide`: experimental CONDITIONING-only guide. Independently encodes a timestamp and image together, then splices them before the existing H3 prompt.\n"
                             "- `UC_MiniMaxH3VLMFrameGuide`: experimental CONDITIONING-only guide. Frame-indexed child of `UC_MiniMaxH3VLMGuide` with zero-based frame indexing (0 is first frame, 1 is second frame, -1 is last frame).\n"
                             "- `UC_TextEncodeSystemPrompt`: selectable Flux2 Dev, Klein, Krea2, Z-Image, or Z-Image Thinking text template.\n"
                             "- `UC_WeightedTextEncodeSystemPrompt`: the same selectable text templates with classical `(text:weight)` parsing and final multiplier scaling.\n"
                             "- `UC_TextEncodeLtxv2SystemPrompt`: LTXV2-specific system-prompt encoding with optional image and reference latent.\n"
                             "- `UC_TextEncodeSystemEditAdvanced`: explicit system-edit image placement and image expressions.\n"
                             "- `UC_TextEncodeGemmaSystemEditAdvanced`: Gemma-specific system-edit image placement.\n"
                             "- `UC_AttentionBiasTextEncode`: experimental `<text=strength>` attention-bias encoding.\n"
                             "- `UC_Krea2TokenAttentionWeight`: experimental Krea2 phrase-level attention weighting that returns MODEL and CONDITIONING.\n\n"
                             "### Embedding export\n\n"
                             "- `UC_VLMInputEmbeds`: canonical raw VLM input-embedding export utility. It does not produce generation conditioning."),
            "prompt_templates_and_weighting": ("## Prompt templates and weighting\n\n"
                                               "### Primary encoder\n\n"
                                               "`UC_AdvancedVisualConditioningEncode` is still the recommended default when a workflow only needs prompt and system-prompt conditioning. With no image connected it follows its text-only path. Its classical `(text:weight)` handling and final `multiplier` remain available without adding a separate text encoder.\n\n"
                                               "### Specialized selectable templates\n\n"
                                               "`UC_TextEncodeSystemPrompt` accepts `model_type`, `prompt`, `system_prompt`, and `thinking_content`. Use it when the workflow specifically requires its selectable non-visual template profiles.\n\n"
                                               "- `flux2dev`, `klein`, `krea2`, `z-image`, and `z-image-thinking` select different serialized templates.\n"
                                               "- `thinking_content` is inserted only by the Klein or `z-image-thinking` template branches.\n"
                                               "- An empty `system_prompt` follows the empty-system branch implemented for the selected type.\n\n"
                                               "### Weighted System Prompt Text Encode\n\n"
                                               "`UC_WeightedTextEncodeSystemPrompt` accepts the same model types. `(text:weight)` markers are parsed by the classical scaled-bias path. Its final `multiplier` scales sequence conditioning and pooled output when present.\n\n"
                                               "### Attention Bias Encode\n\n"
                                               "`UC_AttentionBiasTextEncode` uses `<text=strength>` markers. It removes the markers before encoding and adds the logarithm of each finite non-negative strength to the corresponding key columns of `attention_mask`. Text without `<`, `>`, or `=` uses the ordinary tokenize-and-encode branch.\n\n"
                                               "### Krea2 Token Attention Weight\n\n"
                                               "`attention_weights` uses space-separated `(phrase:weight)` entries. Weights must be finite and non-negative. The node converts each weight to a logarithmic attention bias multiplied by `strength`. Phrases not found in the tokenized prompt are skipped with a warning. The node returns both MODEL and CONDITIONING."),
            "image_inputs_and_placeholders": ("## Image inputs and placeholders\n\n"
                                              "### Advanced Visual Conditioning Encode\n\n"
                                              "`UC_AdvancedVisualConditioningEncode` flattens active autogrow sockets and image batches into one ordered visual-source sequence. Per-image formula variables are assigned contiguously as `a`, `b`, `c`, and onward.\n\n"
                                              "- With fusion enabled, use `image_input_fusion`; `image_input_1` is accepted as its alias.\n"
                                              "- With fusion disabled, numbered `image_input_N` placeholders select active images for one native inline encoding pass.\n"
                                              "- If fusion is disabled and no numbered inline placeholders are present, each image is encoded separately for the formula path.\n"
                                              "- If no image is connected, the node encodes text only.\n\n"
                                              "### Advanced Visual Consensus Encoder\n\n"
                                              "`UC_AdvancedVisConEncoder` does not use global image flattening as its execution architecture; neither does its additive `UC_AdvancedVisConEncoderTokenFusion` alternative. Visual sources, batch lanes, and resolution variants remain separate dimensions.\n\n"
                                              "- One batched autogrow socket behaves like connecting its images as separate visual sources.\n"
                                              "- Multiple non-singleton batched sockets pair equal-index images into independent lanes and must have equal batch lengths.\n"
                                              "- Singleton image sockets broadcast into every batch lane.\n"
                                              "- Original node spatially fuses completed per-source conditioning inside every lane and resolution. TokenFusion alternative instead fuses visual and DeepStack tokens first and runs one conditioning encode there. Both then apply complete-conditioning consensus across encoded resolution samples.\n\n"
                                              "### MiniMax H3\n\n"
                                              "`UC_AdvancedMiniMaxH3ImageToVideo` keeps the existing H3 modes separate through explicit sockets. Connected `first_frame` or `last_frame` inputs select the keyframe path. The `reference_images` autogrow selects native-reference mode and cannot be combined with frame or fusion inputs. The `fusion_images` autogrow is Qwen-only: with Fusion Config disconnected or off its images remain separate numbered pictures, while an active method combines only that group into one picture after any connected frame pictures.\n\n"
                                              "`UC_MiniMaxH3MediaConfig` configures reference video sampling, motion-guidance memory modes, optional video temporal fusion (`temporal_fusion_mode` set to `conds_fusion` or `token_fusion` with `temporal_density` above 1, paired with optional `text_blend_config` for `consensus` or `visual_fusion_config` for `spatial`), and optional timestamped Picture presentations across `UC_AdvancedMiniMaxH3ImageToVideo`, `UC_MiniMaxH3ClipContinuationEncoder`, and `UC_AdvancedMiniMaxH3RefMediaImageToVideo`. Picture fusion remains available on the encoder, and active simultaneous Picture and Video fusion requires `grid-deepstack`. User timestamp precision is preserved in Qwen's Video labels; timestamps must remain chronological and within the output duration.\n\n"
                                              "On `UC_AdvancedMiniMaxH3RefMediaImageToVideo`, `target_audio` locks the provided audio frames into the generated output audio stream while leaving any unprovided tail unmasked for generation. For intermediate keyframes, use ComfyUI Core `MiniMaxH3AddGuide`; for clean clip continuation from a previous clip's ending, use `UC_MiniMaxH3ClipContinuationEncoder`. Connect `UC_MiniMaxH3KeyframeUntil` after `UC_MiniMaxH3RadialAttentionConfig` and `UC_MiniMaxH3DiffusionCache` in your model chain to turn off keyframe guidance (`first_frame` and `last_frame`) below the `until` noise level (default `0.9` keeps keyframes active for early high-noise steps, `0.0` holds them through the end, and `1.0` turns keyframes off immediately from step 0 / `sigma=1.0`).\n\n"
                                              "Optional config audio requires a MiniMax H3 audio VAE. Qwen receives `<Audio 1>:` before `<Video 1>:`, while the H3 model receives audio-VAE reference rows. For Full Video references, turning on `ref_token_pruning` (`adaptive`, `fixed_rate`, or `threshold`) on `UC_MiniMaxH3MediaConfig` skips still, unchanged, or plain areas of the reference video while keeping moving subjects and detail (and optionally skips the same areas inside the text encoder with `prune_vlm_tokens`). For reference images, use `ref_image_pruning` (`off`, `prune_latent`, `prune_vlm`, or `prune_both`) directly on the MiniMax H3 encoder node. Connect `UC_MiniMaxH3RefTokenPruner` to your model to use skipped latent areas for faster generation and lower GPU memory.\n\n"
                                              "The visible `vlm_resolution` independently prepares every Qwen copy. Frame VAE pixels continue to follow the generation canvas, and native references independently follow `ref_image_size`: `match` limits reference area to the generation canvas and `max` limits the short edge to 2048 pixels. The prompt is passed directly to the native H3 tokenizer without a system template.\n\n"
                                              "The generic advanced visual encoders also recognize `qwen3vl_32b` and use its raw `<Picture N>:` presentation, but provide Qwen-only visual conditioning. They do not create `minimax_keyframes` or an H3 latent. Their numbered placeholders and fused visual slot retain normal behavior. Keep `ref_latent_mode` off; H3 output must resolve to one conditioning batch.\n\n"
                                              "For segmented reference-video workflows paired with one full-video Gemini prompt, connect `UC_H3RefVideoSegments.scene_cuts` (full-video cuts, not `scene_cuts_list`) into `UC_MiniMaxH3VLMResponseSchemaPresets.detected_scene_cuts`, compile with `UC_MiniMaxH3JSONToPrompt`, slice that prompt with `UC_MiniMaxH3TimelineWindowSplitter` (`mode=clip_continuation`, `segment_lengths=lengths`, `tail_frames=tail_frames`, `trim_trailing_frames=trim_trailing_frames`), encode `window_prompts` + `lengths` (+ `frames_list`/`audio_list` when applicable) on `UC_MiniMaxH3ClipContinuationEncoder` with `context_config` unplugged, and sample `positive` + `latent` + `tail_frames` in `UC_MiniMaxH3ClipContinuationSampler`.\n\n"
                                              "On `UC_MiniMaxH3JSONToPrompt`, keep `auto_correct_aliases` enabled to fix common `<Subject N>` possessives, contractions, and single-subject pronouns before validation. When multi-subject pronoun warnings still appear in `validation_report`, optionally connect `UC_MiniMaxH3PromptRepair` downstream with your loaded Qwen model to rewrite only the flagged lines.\n\n"
                                              "### System Edit Text Encode (Advanced)\n\n"
                                              "- `image_input_N` inserts the matching connected image at that prompt position.\n"
                                              "- A pipe expression such as `|a + b|` evaluates an image-tensor expression and inserts its result at that position.\n"
                                              "- If neither numbered placeholders nor pipe expressions are present, all connected images are prepended in socket order.\n\n"
                                              "### Gemma System Edit Text Encode (Advanced)\n\n"
                                              "- `image_input_N` inserts the matching connected image at that prompt position.\n"
                                              "- If no numbered placeholder is present, all connected images are prepended in socket order.\n\n"
                                              "### Krea2 Token Attention Weight\n\n"
                                              "This node supports one visual slot in its prompt. With fusion enabled it accepts `image_input_fusion` or `image_input_1`. Numbered multi-image inline placement is not used by its attention-position mapping."),
            "resolution_and_reference_latents": ("## VLM resolution\n\n"
                                                 "`UC_AdvancedVisualConditioningEncode`, `UC_Krea2TokenAttentionWeight`, `UC_AdvancedVisConEncoder`, and `UC_VLMInputEmbeds` use an integer `vlm_resolution`:\n\n"
                                                 "- Default: `384`\n"
                                                 "- Widget range: `0` through `4096`\n"
                                                 "- Widget step: `32`\n"
                                                 "- Values from `256` through `4096` select an aspect-preserving equivalent-square target aligned to a 32-pixel grid.\n"
                                                 "- Values below `256` or above `4096` preserve the input resolution.\n\n"
                                                 "`UC_TextEncodeSystemEditAdvanced` and `UC_TextEncodeGemmaSystemEditAdvanced` retain the preset choices `Fast (384)`, `Balanced (512)`, `Detailed (768)`, `Large (1024)`, `X-Large (1280)`, `XX-Large (1536)`, and `Original`.\n\n"
                                                 "VAE reference resolution uses an integer `vae_resolution` (default `1024`, `0` preserves original resolution), aligned to `vae_dimension_multiple`.\n\n"
                                                 "`UC_AdvancedVisualConditioningEncode` and `UC_Krea2TokenAttentionWeight` encode only the selected base VLM resolution. `resolution_samples` belongs only to the `UC_AdvancedVisConEncoder` consensus stage and is not part of `UC_VisualFusionConfig`.\n\n"
                                                 "- `UC_AdvancedConsensusConfiguration` adds odd `resolution_samples` values from `1` through `15` with step `2`, plus `sample_offset` from `32` through `512` with step `32`, to the complete Text Consensus Blend Configurator contract.\n"
                                                 "- Samples alternate around the base resolution by `sample_offset`; candidates producing duplicate effective Qwen grids are skipped.\n"
                                                 "- The configured value is exact: `1` remains one resolution sample regardless of visual-source or batch-lane count.\n"
                                                 "- Every sampled resolution remains a complete conditioning until cross-resolution consensus. TokenFusion changes only per-source fusion inside each resolution: visual and DeepStack tokens fuse before that resolution's single conditioning encode.\n"
                                                 "- Original resolution supports one sample but cannot construct multiple adjacent resolution variants.\n\n"
                                                 "## Reference latents\n\n"
                                                 "Nodes exposing reference latents use `vae_resolution`, `ref_latent_mode`, optional `vae`, and a dimension multiple.\n\n"
                                                 "- `off`: adds no reference latent.\n"
                                                 "- `single` and `multi`: append encoded reference latents to conditioning metadata.\n"
                                                 "- `parallel-single` and `parallel-multi`: use a separate conditioning entry for supported non-Krea2 stages.\n"
                                                 "- Krea2 stages use the standard appended metadata path even when a parallel mode is selected.\n"
                                                 "- A reference latent is created only when the required VAE and image inputs are present."),
            "visual_fusion": ("## Spatial visual fusion\n\n"
                              "### Primary encoder configuration\n\n"
                              "`UC_VisualFusionConfig` is the optional spatial-only configuration consumed by `UC_AdvancedVisualConditioningEncode` and `UC_Krea2TokenAttentionWeight`.\n\n"
                              "### Fusion methods\n\n"
                              "- `off`: disables visual-token fusion and enables the formula fallback path.\n"
                              "- `linear`: averages aligned source tokens.\n"
                              "- `spatial-checkerboard`: assigns sources by alternating grid coordinates.\n"
                              "- `spatial-block-interleave`: assigns sources in blocks controlled by `visual_block_size` from `1` through `8`.\n"
                              "- `spatial-dither-random`: uses `seed` and `dither_ratio`; `dither_secondary_pattern` selects `checkerboard`, `block-interleave`, `dither-random-reverse`, or `dither-random-forward`. Reverse starts with the final pair and recursively works toward source 1. Forward starts with sources 1 and 2 and recursively accumulates each later source.\n\n"
                              "### Additional controls\n\n"
                              "- `dither_mask_cleanup` applies the implemented deterministic paired-cell cleanup pass.\n"
                              "- `spatial_perturbation` ranges from `0.0` through `1.0` and exchanges seeded source assignments while retaining source counts.\n"
                              "- `visual_encoder_path` selects `grid-deepstack` or `legacy-flat`.\n"
                              "- `save_blended_embeds` writes the final isolated visual-token embedding under the relative `save_path` in ComfyUI's embeddings directory, omitting pruned visual rows when MiniMax H3 VLM token pruning is active.\n\n"
                              "### Visual consensus configuration family\n\n"
                              "`UC_AdvancedVisConEncoder` instead receives `UC_VisualConsensusConfiguration`, which combines a complete `UC_VisualFusionConfig` and `UC_AdvancedConsensusConfiguration` without duplicating either configuration's controls. Fusion method `off` disables the spatial stage.\n\n"
                              "`UC_AdvancedVisConEncoderTokenFusion` receives the same configuration and preserves the same lanes, resolution sampling, and consensus stage. Its spatial stage fuses visual and DeepStack tokens before one conditioning encode per lane and resolution; the original node fuses completed per-source conditionings.\n\n"
                              "For both nodes, spatial fusion completes independently at every applicable lane and resolution. Complete resolution conditionings pass through consensus afterward. Spatial fusion and consensus are sequential stages and are never crossfaded or treated as alternatives."),
            "consensus_settings": ("## Complete-conditioning consensus\n\n"
                                   "### Standalone Conditioning Consensus Blend\n\n"
                                   "`UC_TextConsensusBlendConfig` is consumed directly by `UC_ConditioningConsensusBlend`, which blends CONDITIONING outputs already produced by separate encoder nodes.\n\n"
                                   "`blend_preset` accepts `off`, `custom`, `baseline`, `power_blend`, `high_clarity`, `smooth`, `varied_merge`, `diverse_concept`, `high_diversity_concept`, and the six `dsc_` presets shown by the widget.\n\n"
                                   "- `off` bypasses consensus.\n"
                                   "- A named preset supplies its stored blend method, consensus type, alignment method, similarity threshold, alpha, beta, norm-rescale, DSC, and soft-comfort values.\n"
                                   "- `power_blend` also supplies its stored alignment threshold. Other named presets retain the `alignment_threshold` widget value.\n"
                                   "- `custom` uses the manual values directly.\n"
                                   "- A non-default `global_scale` overrides a named preset's stored scale.\n"
                                   "- `blend_method`: `linear` or `consensus`.\n"
                                   "- `consensus_type`: `mean` or `median`.\n"
                                   "- `alignment_method`: `index` or `similarity` for text conditioning.\n"
                                   "- `alignment_threshold` controls similarity-based text matching.\n"
                                   "- `similarity_threshold`, `power_alpha`, and `diversity_beta` control consensus weights.\n"
                                   "- `rescale_norm`, `global_scale`, `dynamic_similarity_contrast`, and `soft_comfort_bandpass` modify the blended values.\n"
                                   "- `position_weight` biases text similarity matching toward nearby normalized token positions.\n"
                                   "- `preserve_common_prefix` copies the longest numerically identical text-conditioning prefix from the first input.\n\n"
                                   "### Advanced Visual Consensus Encoder\n\n"
                                   "`UC_AdvancedVisConEncoder` and `UC_AdvancedVisConEncoderTokenFusion` apply equivalent consensus mathematics to complete per-lane and per-resolution conditionings produced by their preceding spatial stage. TokenFusion affects only whether per-source fusion happens before or after that resolution's conditioning encode.\n\n"
                                   "- `UC_AdvancedConsensusConfiguration` inherits every Text Consensus Blend Configurator input and adds `resolution_samples` plus `sample_offset`.\n"
                                   "- Its `blend_preset` is authoritative; `off` disables cross-resolution consensus.\n"
                                   "- A named preset uses its stored mathematics while position weight, common-prefix preservation, global scale, and resolution samples remain available.\n"
                                   "- Consensus receives complete conditionings; it does not replace, disable, or crossfade against spatial fusion."),
            "formulas_and_alignment": ("## Formula fallback\n\n"
                                       "The `formula` and `padding_method` inputs on `UC_AdvancedVisualConditioningEncode` and `UC_Krea2TokenAttentionWeight` are used only when `UC_VisualFusionConfig` is disconnected or set to `off`. They are not part of `UC_AdvancedVisConEncoder`.\n\n"
                                       "- Active image passes map to `a`, `b`, `c`, and onward.\n"
                                       "- An empty formula selects `a`.\n"
                                       "- Operators: `+`, `-`, `*`, `/`, unary `+`, and unary `-`.\n"
                                       "- Functions: `abs`, `min`, `max`, and `clamp`.\n"
                                       "- `(a:1.2)` is normalized to scalar multiplication before restricted expression evaluation.\n"
                                       "- Attribute access, indexing, comprehensions, imports, and unapproved calls are rejected.\n"
                                       "- `zero-pad` pads shorter sequence tensors with zero tokens.\n"
                                       "- `interpolate` resizes shorter sequence tensors along their token dimension.\n\n"
                                       "## Conditioning Consensus\n\n"
                                       "`UC_ConditioningConsensusBlend` accepts autogrowing CONDITIONING inputs. One active input is returned unchanged. Multiple inputs must contain the same number of scheduled entries. A disconnected config uses the `baseline` preset; an `off` config returns the first active input."),
            "embedding_export": ("## VLM Input Embedding Export\n\n"
                                 "`UC_VLMInputEmbeds` accepts `clip`, `prompt`, line-separated `image_paths`, integer `vlm_resolution`, line-separated `file_names`, and `slice_visual_tokens`.\n\n"
                                 "- Every non-empty image path must map to one file name.\n"
                                 "- Tokenization uses `skip_template=True`.\n"
                                 "- With `slice_visual_tokens=False`, the full processed token embedding sequence is retained.\n"
                                 "- With `slice_visual_tokens=True`, only the interior visual-token span is retained (stripping `<|vision_start|>`, `<|vision_end|>`, and surrounding text tokens).\n"
                                 "- Each state dictionary is saved as `.safetensors` below ComfyUI's embeddings directory.\n"
                                 "- The node outputs the final state dictionary and final two-dimensional embedding tensor produced by the input list."),
            "compatibility_nodes": ("## Deprecated compatibility nodes\n\n"
                                    "### Registered interface-preserving replacements\n\n"
                                    "These migrations are explicitly registered in `node_replacements.py`:\n\n"
                                    "- `TextEncodeSystemEditPlusAdvanced` → `UC_TextEncodeSystemEditAdvanced`\n"
                                    "- `TextEncodeGemmaSystemEditPlusAdvanced` → `UC_TextEncodeGemmaSystemEditAdvanced`\n"
                                    "- `TextEncodeKrea2SystemEditScaledAdv` → `UC_AdvancedVisualConditioningEncode`\n"
                                    "- `UC_Krea2InputEmbeds` → `UC_VLMInputEmbeds`\n"
                                    "- `UC_Qwen3VLInputEmbeds` → `UC_VLMInputEmbeds`\n"
                                    "- `TextEncodeKrea2SysEditScaledAdvAttn` → `UC_Krea2TokenAttentionWeight`\n\n"
                                    "### Other retained compatibility schemas\n\n"
                                    "The model-specific system-prompt nodes, model-specific scaled-bias nodes, `UC_ScaledBiasTextEncodeSystemPrompt`, `TextEncodeSystemEditPlus`, `TextEncodeKrea2SystemEditPlusAdvanced`, and `TextEncodeEditPlusAdvanced` remain deprecated and loadable for existing workflows. They are not automatically rewritten because no interface-preserving migration is registered. Do not infer a widget mapping from a similar display name.\n\n"
                                    "`UC_TextEncodeLtxv2SystemPrompt` remains a current specialized node and is not part of the deprecated compatibility group."),
        }
        markdown = topics.get(topic, "Unknown topic selected.")

        return io.NodeOutput(markdown)


class UC_CompositeNodesGuide(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_CompositeNodesGuide",
            display_name="Composite Nodes Guide",
            category="utils/documentation",
            inputs=[io.Combo.Input(
                "topic",
                options=[
                    "node_catalog",
                    "model_inputs",
                    "mask_cleanup_and_resize",
                    "background_removal_alpha",
                    "unified_background_replace",
                    "layered_composite",
                    "staged_workflow",
                    "staged_individual_workflow",
                    "staged_face_workflow",
                    "placement_editor",
                    "paint_layer",
                    "mediapipe_face_composite",
                    "create_bounding_boxes",
                ],
                default="node_catalog",
                tooltip="Select the composite documentation topic.",
            )],
            outputs=[io.String.Output(display_name="markdown", tooltip="Guide text formatted in Markdown, ready to connect to Preview as Markdown.")],
        )

    @classmethod
    def execute(cls, topic: str) -> io.NodeOutput:
        topics = {
            "node_catalog": ("## Background and face composite nodes\n\n"
                             "- `UC_BackgroundRemovalPreserveAlpha`: returns source-resolution RGBA images and their exact alpha masks in one node.\n"
                             "- `UC_UnifiedBackgroundReplace`: produces one independently composited result per flattened foreground image over one background.\n"
                             "- `UC_LayeredBackgroundComposite`: removes and places multiple foreground layers in one scene during every execution.\n"
                             "- `UC_StagedLayeredBackgroundCompositeOptions`: supplies cleanup, resize, feather, and foreground-blend settings to staged compositors.\n"
                             "- `UC_StagedLayeredBackgroundComposite`: retains cutouts between staging and final compositing executions.\n"
                             "- `UC_StagedIndividualComposites`: provides its own staging editor and returns one background-plus-one-foreground result per included layer.\n"
                             "- `UC_StagedMediaPipeFaceOptions`: supplies detection, extraction, face feather, initial scale, and face-blend settings.\n"
                             "- `UC_StagedMediaPipeFaceBackgroundComposite`: stages ordinary foreground layers and independently placeable detected face layers.\n"
                             "- `UC_MediaPipeFaceCompositeOptions`: supplies options for direct source-to-target face compositing.\n"
                             "- `UC_MediaPipeFaceComposite`: composites the largest detected source face into the largest detected target face.\n"
                             "- `UC_CreateBoundingBoxes`: interactive Nodes 1.0 bounding-box canvas editor outputting `preview`, pixel `bboxes`, layout `elements`, and `moss_prompt` for `FLUX.3 Layout Prompt`, `Build JSON Prompt (Ideogram)`, and `MOSS-Image`.\n"
                             "- `UC_MOSSImageBBoxConvert`: passthrough converter that maps Gemini (`gemini_0_to_1000`) or Qwen3-VL / Qwen3.5 (`qwen_0_to_1000`) 0 to 1000 layout JSON (or `Create Bounding Boxes` elements) into a ready-to-encode `MOSS-Image` centered-pixel layout JSON prompt."),
            "model_inputs": ("## Model inputs and defaults\n\n"
                             "Optional model sockets keep their backend IDs and display `_opt` in the node UI.\n\n"
                             "- A disconnected `background_removal_model_opt` loads the internal `birefnet_v2_hrsod_bf16.safetensors` (1024) checkpoint by default and auto-downloads missing checkpoints from Hugging Face.\n"
                             "- A connected Core BACKGROUND_REMOVAL model overrides the internal default. This permits a connected Lucida or custom model.\n"
                             "- A disconnected `face_detection_model_opt` on `UC_MediaPipeFaceComposite` loads `mediapipe_face_fp32.safetensors` from the detection model directory (auto-downloaded on first use).\n"
                             "- A connected FACE_DETECTION_MODEL overrides that internal face model.\n"
                             "- The staged face compositor loads its MediaPipe face model internally.\n"
                             "- The built-in model selectors accept `birefnet_hr` (high-resolution main subjects), `birefnet` (general fine detail), `birefnet_fast` (faster), `birefnet_camo` (low-contrast or camouflaged subjects), and `lucida`, all at native `1024` resolution, auto-downloading from Hugging Face if missing."),
            "mask_cleanup_and_resize": ("## Background-removal mask controls\n\n"
                                        "- `mask_threshold`: minimum mask value retained before cleanup. Staged default is `0.5`.\n"
                                        "- `border_cleanup_width`: source-edge strip width where weak predictions are removed. Default `2`; `0` disables it.\n"
                                        "- `artifact_cleanup_radius`: morphological opening radius. Default `2`; `0` disables it.\n"
                                        "- `gap_fill_radius`: morphological closing radius. Default `2`; `0` disables it.\n"
                                        "- `mask_processing_resolution`: longest edge used for removal-mask refinement, face detection, and editor cutout previews. `0` uses the removal model's declared native size (`1024` for all built-in BiRefNet v2 and Lucida models). Original-resolution RGB is cropped only after mask bounds are mapped back.\n"
                                        "- `feather_radius`: inward mask-edge softness. Staged default `2`; `0` keeps the resized edge unchanged.\n\n"
                                        "Resize methods are `auto`, `nearest-exact`, `bilinear`, `area`, `bicubic`, and `lanczos`. For images, `auto` uses FP32 area reduction when shrinking and bicubic when enlarging. For masks, `auto` uses area when shrinking and bilinear when enlarging. `nearest-exact` produces a hard resized edge."),
            "background_removal_alpha": ("## Background Removal (Preserve Alpha)\n\n"
                                         "Accepts an IMAGE batch and returns source-resolution RGBA images plus the exact alpha MASK batch. RGB inputs use the connected Core background-removal model or selected internal BiRefNet/Lucida model. The soft model mask is preserved and resized when necessary. RGBA inputs bypass model execution and preserve their supplied alpha. Original RGB values remain stored beneath transparent pixels."),
            "unified_background_replace": ("## Unified Background Replace\n\n"
                                           "This node requires one background image and at least one foreground image. Batched and autogrowing foreground inputs are flattened into separate outputs.\n\n"
                                           "- `foreground_scale` sets the foreground's longest retained mask bound relative to the background's shortest side.\n"
                                           "- `long_axis_shift` and `short_axis_shift` position the foreground along the background axes from `-1` through `1`.\n"
                                           "- `workspace_padding` ranges from `0` through `1` and controls the permitted off-canvas margin.\n"
                                           "- Cleanup, feather, image-resize, and mask-resize controls are applied independently to every foreground.\n"
                                           "- Outputs are an IMAGE batch and the corresponding MASK batch."),
            "layered_composite": ("## Layered Background Composite\n\n"
                                  "This node removes backgrounds and builds one scene in a single execution.\n\n"
                                  "- Foregrounds are composited according to the layer order stored in `placement_data`.\n"
                                  "- Each layer stores scale, normalized center, horizontal and vertical flips, rotation, local quadrilateral corners, and included or excluded state in the current placement format.\n"
                                  "- Excluded layers do not contribute to the output.\n"
                                  "- The node outputs the composited IMAGE and combined MASK.\n"
                                  "- Unlike the staged nodes, foreground removal runs again whenever this node executes."),
            "staged_workflow": ("## Staged Background Composite workflow\n\n"
                                "Foreground pixels, the removal-model identity, and mask-generation settings form an automatic stage fingerprint. Matching fingerprints reuse retained cutout and mask tensors; changed or missing stages rebuild automatically. Background and placement-only changes recompose the retained objects without rerunning background removal.\n\n"
                                "The editor manages `execution_mode` internally. Ordinary queues validate and reuse the stage. Run Staging queues this output node and its upstream closure as an explicit forced preview refresh. A retained stage belongs to the node instance.\n\n"
                                "`Staged Composite Options` is optional. When disconnected, its defaults are used. `foreground_blend=1.0` keeps the layer fully foreground. `0.0` applies the implemented 50/50 normal blend only where an accumulated foreground or face mask already exists; background-only areas remain fully foreground."),
            "staged_individual_workflow": ("## Staged Individual Composites\n\n"
                                           "A complete staged editor with its own automatically validated cutouts and placement state. Each included foreground produces one full-background IMAGE, matching placement MASK, and bounding box; foregrounds are never stacked. Placement changes reuse retained image and mask tensors. `foreground_blend` is unused because every result contains one foreground."),
            "staged_face_workflow": ("## Staged Face Background Composite\n\n"
                                     "Foreground pixels and face-aware staging settings are fingerprinted automatically. A changed or missing stage runs background removal and MediaPipe detection; placement-only changes reuse retained ordinary and face crops without loading either model. Detected face layers are inserted immediately in front of their originating foreground.\n\n"
                                     "`Staged MediaPipe Face Options` defaults:\n\n"
                                     "- `detection_threshold=0.55`\n"
                                     "- `maximum_faces=16`\n"
                                     "- `bbox_expansion=64`\n"
                                     "- `mask_expansion=0`\n"
                                     "- `face_feather_radius=0`\n"
                                     "- `initial_face_scale=0.25`\n"
                                     "- `face_blend=1.0`\n\n"
                                     "Detections are ordered deterministically by vertical and then horizontal center. Overlapping detections are merged by the implemented overlap grouping. A per-image detection failure or empty result leaves the ordinary foreground available. The node outputs IMAGE, MASK, final transformed bounding boxes, and final transformed layer masks."),
            "placement_editor": ("## Placement editor\n\n"
                                 "- Drag a visible included layer to move it.\n"
                                 "- Corner handles resize by default. Rotate mode changes corner dragging to rotation while ordinary movement remains available.\n"
                                 "- Warp mode exposes four independently draggable local quadrilateral corners.\n"
                                 "- Flip H and Flip V are stored per layer.\n"
                                 "- Excl removes a layer from preview interaction and final compositing while retaining its row and placement data.\n"
                                 "- Reset restores that layer's placement defaults.\n"
                                 "- The grip and stacked triangle buttons reorder layers from back to front.\n"
                                 "- Right-clicking the preview opens the layer context menu.\n"
                                 "- Workspace Padding applies to each layer's expanded transformed raster, so the preview and final composite use the same off-canvas limits after rotation or warp.\n"
                                 "- Staged crop dimensions provide exact transform geometry. Before a fresh staging pass, an available source preview is used provisionally and is replaced automatically when crop metadata arrives.\n"
                                 "- The layer list displays three complete rows before scrolling."),
            "paint_layer": ("## Native RGBA paint layer\n\n"
                            "Both staged compositors provide one background-sized Paint layer. It starts at the front of the back-to-front layer list and can be reordered or excluded like other layers. Its position controls normal occlusion; painting still targets the Paint layer when a foreground is above it.\n\n"
                            "- Enable `Paint` to suspend foreground selection, movement, resizing, rotation, and warping. Disable it to return to placement editing.\n"
                            "- Choose a circle or square brush, color, native-pixel radius, opacity, and hardness. Brush opacity controls the alpha written into the RGBA raster; the color selector intentionally has no second alpha control.\n"
                            "- The custom HSL selector accepts complete six-digit hex or RGB values, keeps recent colors, and can sample the clean rendered composition with `Pick from composition`. It opens beside the node instead of covering the composition view.\n"
                            "- Eraser removes only Paint-layer alpha. Undo and redo retain twenty completed paint operations; Clear is also undoable.\n"
                            "- Completed operations autosave losslessly under `input/clipspace`. Leaving Paint mode or queueing waits for the current upload, and upload failure blocks stale execution while preserving the local canvas.\n"
                            "- Copying a node shares its current raster until the copy is first edited, when a new asset ID is assigned. Exported workflows must include the referenced input PNG.\n"
                            "- A background-size change resizes the complete RGBA raster with premultiplied-alpha bilinear scaling before saving.\n"
                            "- Final outputs include Paint alpha in the combined mask and at the Paint layer's exact position in ordered layer masks and bounding boxes. Fully transparent paint is a no-op."),
            "mediapipe_face_composite": ("## MediaPipe Face Composite\n\n"
                                         "The node accepts one source image and one target image. It requests full-range detection, selects the largest detected face from each image, and uses the detector's `face_oval` landmark ring.\n\n"
                                         "`MediaPipe Face Composite Options`:\n\n"
                                         "- `bbox_expansion`: expands source and target face boxes. Default `64`.\n"
                                         "- `mask_expansion`: expands or contracts the source face mask. Default `0`.\n"
                                         "- `feather_radius`: signed face-mask feather control. Default `8`.\n"
                                         "- `source_warp_strength`: donor face adaptation strength (signed, default `1.0`; negative values reverse adaptation).\n"
                                         "- `target_warp_strength`: recipient deformation strength (signed, default `0.0`; negative values reverse adaptation).\n"
                                         "- `warp_decay_radius`: warp falloff radius. Default `64`.\n"
                                         "- `score_thresh`: detector score threshold. Default `0.25`.\n\n"
                                         "The source face mask is intersected with the source background-removal mask. Outputs are the composited target IMAGE and the extracted Face Crop."),
            "create_bounding_boxes": ("## Create Bounding Boxes (Nodes 1.0)\n\n"
                                      "`UC_CreateBoundingBoxes` provides a Nodes 1.0 canvas editor that outputs `preview`, pixel-space `bboxes`, normalized `elements`, and `moss_prompt` (a ready-to-encode `MOSS-Image` centered-pixel layout JSON prompt). Leaving `width` and `height` at `0` automatically uses the connected `background` image dimensions (`1024x1024` fallback when disconnected).\n\n"
                                      "- Click and drag on empty canvas space (or Shift+drag over existing boxes) to draw a new bounding box, or use `+ Object Box` and `+ Text Box`.\n"
                                      "- Click a box to select it, drag inside to move it, or drag its eight handles to resize it.\n"
                                      "- Each row in the box list corresponds to `<obj_1>`, `<obj_2>`, and so on from background to foreground. Reorder boxes with the row arrow buttons, toggle between `Obj` and `Text`, edit the description or rendered text, open the docked `PaintColorPicker` swatch to assign an optional prompt color (boxes default to outline-only so no color is sent to the prompt unless set; right-click, Shift+click, or press `Clear color (outline only)` to clear), and lock or exclude individual boxes.\n"
                                      "- Connect `elements` directly to `FLUX.3 Layout Prompt` (citing `<obj_1>`, `<obj_2>`, etc. in the prompt) or `Build JSON Prompt (Ideogram)`, or connect `moss_prompt` (or `UC_MOSSImageBBoxConvert`) directly to a `MOSS-Image` text encoder."),
        }
        return io.NodeOutput(topics.get(topic, "Unknown topic selected."))


class UC_HighResolutionTilingGuide(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_HighResolutionTilingGuide",
            display_name="High Resolution Tiling Guide",
            category="utils/documentation",
            description="Shows step-by-step guides for splitting large images into tiles, generating details, putting them back together, and upscaling MiniMax H3 videos.",
            inputs=[io.Combo.Input("topic", options=["workflow", "split_settings", "overlap_masks", "depth_structure_mask", "visual_conditioning", "sampling", "accumulation", "minimax_h3_latent_upscale"], default="workflow", tooltip="Select the high-resolution tiled workflow topic.")],
            outputs=[io.String.Output(display_name="markdown", tooltip="Markdown workflow guide ready for Preview as Markdown.")],
        )

    @classmethod
    def execute(cls, topic: str) -> io.NodeOutput:
        topics = {
            "workflow": ("## High-resolution tiled workflow\n\n"
                         "1. Upscale or otherwise prepare one complete source image.\n"
                         "2. Connect it and the generation VAE to `UC_HighResolutionTileSplit`.\n"
                         "3. Send `tile images` through any list-mapped image processing and visual-conditioning branches.\n"
                         "4. Send `tile latents` to the latent input of a Core sampler. ComfyUI pairs image conditioning and latents by list index.\n"
                         "5. Decode the sampled latent list with the same VAE.\n"
                         "6. Connect the decoded image list and the original `tile layout` to `UC_HighResolutionTileAccumulator`.\n\n"
                         "The splitter accepts one source image. It VAE-encodes tiles sequentially and returns true ComfyUI lists so downstream nodes execute once per tile. Every `tile images` item is the exact padded tensor sent to VAE encoding, keeping visual-conditioning grids aligned with their matching latents.\n\n"
                         "For MiniMax H3 joint audio-video clips, skip pixel-space tiling: upscale in latent space with `UC_MiniMaxH3LatentUpscaleLoader` + `UC_MiniMaxH3LatentUpscale`, "
                         "and patch the refinement model with `UC_MiniMaxH3SpatialTilePatcher` (stackable with `UC_MiniMaxH3ContextPatcher`) before `SamplerCustomAdvanced` or `UC_MiniMaxH3ClipContinuationSampler`."),
            "split_settings": ("## Split settings\n\n"
                               "- `tile_mode=tile_size` uses `tile_width` and `tile_height`; `rows` and `columns` are ignored.\n"
                               "- `tile_mode=grid` uses `rows` and `columns`; `tile_width` and `tile_height` are ignored.\n"
                               "- `overlap` is the number of source-image pixels shared by adjacent tiles on both axes.\n"
                               "- Tile-size mode advances by tile dimension minus overlap.\n"
                               "- Grid mode divides the complete image into the requested cells and adds overlap around internal cell boundaries.\n"
                               "- In both modes, every real crop is replicate-padded on its bottom and right to the connected VAE's reported compression multiple. That complete padded tensor is both VAE-encoded and emitted through `tile images`; the layout retains the real dimensions for final cropping.\n\n"
                               "More overlap provides a wider transition area but processes more pixels. Overlap must remain smaller than the applicable tile or grid-cell dimension."),
            "overlap_masks": ("## Overlap masks\n\n"
                              "Every latent contains a Core-compatible `noise_mask`. The non-overlapping interior is solid `1.0`. Only edges shared with neighboring tiles are feathered; outer image boundaries remain solid.\n\n"
                              "- `mask_profile=cosine` uses an eased transition. `linear` uses a constant-rate transition.\n"
                              "- `feather_width` selects the fraction of the overlap occupied by the transition. `1.0` uses the full overlap.\n"
                              "- `mask_strength` controls the minimum at a protected shared edge. `1.0` reaches `0`; `0.5` reaches `0.5`; `0.0` leaves the mask solid.\n\n"
                              "These masks are also the normalized reconstruction weights used by the accumulator."),
            "depth_structure_mask": ("## Depth-guided structure mask\n\n"
                                     "Connect one grayscale depth-map IMAGE to modulate every real pixel of each tile's latent `noise_mask`, including feathered overlaps. The complete depth map is converted to luminance, clamped to `0–1`, and bilinearly resized to the complete source-image dimensions before tile crops are taken.\n\n"
                                     "`depth_influence` ranges from `-1` to `1`. Positive values use the supplied depth map, negative values use `1 - depth`, the magnitude controls the effect, and `0` disables depth modulation. The node calculates `depth_factor = 1 - abs(depth_influence) × selected_depth`, then multiplies the existing overlap mask by that factor. This preserves neighboring feather proportions without a boundary between depth and overlap behavior. Zero-valued VAE padding remains unchanged.\n\n"
                                     "Depth modulation affects denoising only. The accumulator continues using the original overlap feather for reconstruction. Core and Advanced Differential Diffusion consume the depth-modulated latent masks automatically."),
            "visual_conditioning": ("## Visual conditioning and image lists\n\n"
                                    "Connecting `tile images` to `UC_AdvancedVisualConditioningEncode` executes that encoder once per tile. Each image includes the same replicate padding used for its matching VAE latent, so Original-resolution grid/DeepStack encoding sees the complete sampled extent.\n\n"
                                    "Two image lists connected to two image sockets are paired by index. For example, an original tile list and its radius-2 blurred list become `(original 0, blurred 0)`, `(original 1, blurred 1)`, and so on. With a visual fusion configuration, each pair follows that fusion method.\n\n"
                                    "Lists are not combined across tile indices. If list lengths differ, standard ComfyUI mapping repeats the final item of the shorter list. A shared text prompt is broadcast to every tile, so a full-image caption can introduce globally described subjects into every tile."),
            "sampling": ("## Sampling the tile list\n\n"
                         "Connect the conditioning list and `tile latents` to the ordinary Core sampling path. Matching indices are sampled together.\n\n"
                         "The sigma schedule controls overall change, including the solid non-overlap interiors. Lowering its start sigma generally preserves more of each encoded tile.\n\n"
                         "The splitter can optionally apply Differential Diffusion to a connected model. Connect its `model` output to the sampler guider. `off` returns the connected model unchanged, `core` uses ComfyUI Core Differential Diffusion, and `advanced` uses the KJNodes-compatible threshold multiplier. The model input is required only when either active mode is selected.\n\n"
                         "`differential_diffusion_value` is mode-dependent:\n\n"
                         "- In `core` mode it is strength from `0` through `1`, blending Core's progressive binary mask with the original soft mask.\n"
                         "- In `advanced` mode it is the KJNodes-compatible threshold divisor from `-10` through `10`; it cannot be zero.\n"
                         "- Differential Diffusion does not replace sigma selection; start sigma still controls overall change in solid non-overlap interiors.\n\n"
                         "The splitter still does not implement a sampler or noise generator. A single noise-provider connection is broadcast to every mapped tile execution."),
            "accumulation": ("## Decoding and accumulation\n\n"
                             "Decode the sampled latent list with the same VAE used by the splitter. Connect that decoded image list to `images` and connect the splitter's matching `tile layout` directly to the accumulator.\n\n"
                             "`UC_HighResolutionTileAccumulator` consumes the complete image list in one execution. It removes VAE padding, places every tile at its recorded source coordinates, applies the stored feather weights, and normalizes overlapping contributions.\n\n"
                             "Do not reorder, omit, or insert list items before accumulation. The image list must contain exactly the tiles described by that layout."),
            "minimax_h3_latent_upscale": ("## MiniMax H3 latent upscale and tiled refinement\n\n"
                                          "Upscale MiniMax H3 video or joint audio-video latents directly in latent space, then refine details with overlapping 2D spatial tiles at every denoising step, without decoding and re-encoding through the video VAE.\n\n"
                                          "```text\n"
                                          "[Base H3 Latent] ──► UC_MiniMaxH3LatentUpscale ◄── UC_MiniMaxH3LatentUpscaleLoader (2d_conv_v1 / 3d_conv_v1)\n"
                                          "                               │ (upscaled video latent; attached audio unchanged)\n"
                                          "[MiniMax H3 Model] ─► UC_MiniMaxH3ContextPatcher ─► UC_MiniMaxH3SpatialTilePatcher ─► UC_UnifiedAttentionPatcher ─► UC_MiniMaxH3Cache\n"
                                          "                               │\n"
                                          "[BasicScheduler + SplitSigmasDenoise (denoise 0.35–0.50)] + [BasicGuider / CFGGuider] + [Upscaled Latent]\n"
                                          "                               ▼\n"
                                          "     SamplerCustomAdvanced (or UC_MiniMaxH3ClipContinuationSampler) ──► MiniMaxH3VAEDecode\n"
                                          "```\n\n"
                                          "### Practical settings\n\n"
                                          "- **Upscaler checkpoint (`UC_MiniMaxH3LatentUpscaleLoader`)**: `2d_conv_v1` is half the file size, covers `1.1x–4.0x` (`scale_by`, `dimensions`, or `megapixels`), and exposes `sharpness` `1` (most faithful) through `6` (crispest). `3d_conv_v1` targets `2x`, `2.25x`, `2.5x`, and `4x`.\n"
                                          "- **Refinement denoise (`SplitSigmasDenoise`)**: start around `0.35–0.50` so refinement adds high-frequency texture while preserving first-pass motion, composition, and lip sync.\n"
                                          "- **Spatial tiling (`UC_MiniMaxH3SpatialTilePatcher`)**: defaults (`tile_width=768`, `tile_height=768`, `overlap_ratio=0.25`, `min_tile_size=256`, `blend_profile=cosine`) fit typical 24 GB GPUs. Lower tile dimensions to `512` on tighter VRAM or raise to `960–1024` to run fewer tiles per step.\n"
                                          "- **Patcher stacking**: connect `UC_MiniMaxH3ContextPatcher` for long clips, `UC_MiniMaxH3SpatialTilePatcher` for high spatial resolution, then `UC_UnifiedAttentionPatcher` and `UC_MiniMaxH3Cache` in series before the guider."),
        }
        return io.NodeOutput(topics.get(topic, "Unknown topic selected."))


class UC_MiniMaxH3ANY2VAGuide(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MiniMaxH3ANY2VAGuide",
            display_name="MiniMax H3 ANY2VA Guide",
            category="utils/documentation",
            description="Explains all MiniMax H3 ANY2VA multipurpose preset variants, their paired prefix/suffix/raw templates, downstream media routing, and when to pick a dedicated H3 preset instead.",
            inputs=[io.Combo.Input("topic", options=["overview", "scene_image_any2va", "storyboard_any2va", "paired_presets_and_nodes", "media_roles_and_routing", "in_place_replacement_and_tags", "specialist_h3_presets", "motion_and_troubleshooting"], default="overview", tooltip="Choose which MiniMax H3 ANY2VA guide section to display.")],
            outputs=[io.String.Output(display_name="markdown", tooltip="Markdown preset guide ready to connect to Preview as Markdown.")],
        )

    @classmethod
    def execute(cls, topic: str) -> io.NodeOutput:
        topics = {
            "overview": """## MiniMax H3 ANY2VA Presets Overview

ANY2VA is this pack's multipurpose upstream vision-language preset structure for MiniMax H3. Instead of switching system instructions every time you change how many reference pictures, videos, or audio clips you connect downstream, one ANY2VA preset dynamically adapts its output sections and task tags to match your active inputs.

### The Two ANY2VA Variants
| Variant | Standard Preset Key | Motion Preset Key | Best For |
| --- | --- | --- | --- |
| **Scene Image ANY2VA** | `video_timeline_minimax_h3_scene_image_any2va_system_instruction` | `video_timeline_minimax_h3_scene_image_any2va_system_instruction [motion]` | Starting from a single scene photo/frame, or locking `<Picture 1>` as both first frame and subject reference alongside turnaround images (`<Picture 2..K>`), video, or audio. |
| **Storyboard ANY2VA** | `video_timeline_minimax_h3_storyboard_any2va_system_instruction` | `video_timeline_minimax_h3_storyboard_any2va_system_instruction [motion]` | Translating comic strips, multi-panel grids, sequential storyboards, or story/guide videos into continuous live-action shots while stripping comic/panel wording. |

### Quick Selection Rule
- Pick **Scene Image ANY2VA** when your visual seed is a single shot or when `<Picture 1>` must double as the locked opening frame plus a character/scene reference.
- Pick **Storyboard ANY2VA** when your input has panels, sequential frames, or multi-beat story pacing and you want comic/storyboard wording actively blocked.
- Add the `[motion]` variant whenever you want stronger camera and physical motion detail using the exact same media rules.
- Turn on the optional `local_llm` toggle on `UC_MiniMaxH3VLMResponseSchemaPresets` when running a local vision-language model (off by default for full Gemini presets; on uses compact local-LLM instruction text with the exact same preset names and JSON schema).
- Connect `markdown` to `UC_MarkdownPreview` (`Preview as Markdown`) to read every topic cleanly inside your workflow.
""",
            "scene_image_any2va": """## Scene Image ANY2VA (`scene_image_any2va`)

### What Belongs to This Variant
- **Schema node (`UC_MiniMaxH3VLMResponseSchemaPresets`)**:
  - `video_timeline_minimax_h3_scene_image_any2va_system_instruction`
  - `video_timeline_minimax_h3_scene_image_any2va_system_instruction [motion]`
- **Free-form system preset nodes**: `UC_VLMSysInstrPresets` / `UC_VLMSysInstrAdvPresets` (standard) and `UC_VLMSysInstrMotionPresets` / `UC_VLMSysInstrAdvMotionPresets` (motion).
- **Paired query prefix & suffix (`UC_VLMSysQueryAddPresets`)**:
  - `h3_scene_image_any2va_prefix`
  - `h3_scene_image_any2va_suffix`
- **Paired standalone query (`UC_VLMSysQueryRawPresets`)**:
  - `h3_scene_image_any2va`

### How It Routes Your Inputs
1. **Single unannotated scene image (default VLM-only seed)**:
   - Treats the image as an opening scene seed at `00.00s` for look, wardrobe, lighting, and framing without passing the image downstream to MiniMax H3.
   - Emits 5 sections (omits `retention_analysis:`) and emits zero `<Picture N>`, `<Video N>`, or `<Audio N>` tags.
   - In `UC_MiniMaxH3VLMResponseSchemaPresets`, set `downstream_pictures=0`, `downstream_videos=0`, and `downstream_audios=0` to enforce this cleanly.
2. **Dual-role `<Picture 1>` + turnaround images (`<Picture 2..K>`)**:
   - Unique to **Scene Image ANY2VA**: `<Picture 1>` can lock the opening frame AND define a subject at the same time while `<Picture 2..K>` supply extra character/prop angles.
   - Switches automatically to 6 sections with `retention_analysis:` (marking `<Picture 1>` as preserved) and combines `keyframe completion` with `reference generation`.
3. **Free references, video editing, and audio**:
   - Activates `<Picture N>`, `<Video N>`, or `<Audio N>` and `retention_analysis:` only when you explicitly name those downstream tags or set nonzero `downstream_*` counts.
   - Uses in-place character replacement whenever no `<Video N>` tag is active.
""",
            "storyboard_any2va": """## Storyboard ANY2VA (`storyboard_any2va`)

### What Belongs to This Variant
- **Schema node (`UC_MiniMaxH3VLMResponseSchemaPresets`)**:
  - `video_timeline_minimax_h3_storyboard_any2va_system_instruction`
  - `video_timeline_minimax_h3_storyboard_any2va_system_instruction [motion]`
- **Free-form system preset nodes**: `UC_VLMSysInstrPresets` / `UC_VLMSysInstrAdvPresets` (standard) and `UC_VLMSysInstrMotionPresets` / `UC_VLMSysInstrAdvMotionPresets` (motion).
- **Paired query prefix & suffix (`UC_VLMSysQueryAddPresets`)**:
  - `h3_storyboard_any2va_prefix`
  - `h3_storyboard_any2va_suffix`
- **Paired standalone query (`UC_VLMSysQueryRawPresets`)**:
  - `h3_storyboard_any2va`

### What Inputs Belong Here
- Comic strips, manga pages, stitched image rows, multi-panel storyboard grids, sequential concept art, or story/guide videos that define beat-by-beat pacing.
- Works both VLM-only (visual guide never passed downstream) and with downstream `<Picture N>`, `<Video N>`, or `<Audio N>` references.

### How It Differs From Scene Image ANY2VA
- **Panel-to-footage translation**: aligns timeline segments to panel transitions or movement/cut/speech beats rather than anchoring Shot 1 to one static opening photo.
- **Active storyboard/comic word blocking**: strips and validates against panel, comic, manga, border, gutter, and speech-bubble phrasing so MiniMax H3 generates continuous live footage.
- **No dual-role `<Picture 1>` lock**: does not automatically bind `<Picture 1>` as both frame 0 and subject turnaround. Switch to **Scene Image ANY2VA** if `<Picture 1>` must lock frame 0.
""",
            "paired_presets_and_nodes": """## Paired Presets and Node Map

Use this table to wire matching presets across nodes without mixing Scene Image and Storyboard templates.

| Role | Node | Scene Image ANY2VA | Storyboard ANY2VA |
| --- | --- | --- | --- |
| **Structured JSON System + Schema** | `UC_MiniMaxH3VLMResponseSchemaPresets` | `video_timeline_minimax_h3_scene_image_any2va_system_instruction` (+ `[motion]`) | `video_timeline_minimax_h3_storyboard_any2va_system_instruction` (+ `[motion]`) |
| **JSON to Final H3 Prompt** | `UC_MiniMaxH3JSONToPrompt` | Wire `coordinator_config` from `UC_MiniMaxH3VLMResponseSchemaPresets` | Wire `coordinator_config` from `UC_MiniMaxH3VLMResponseSchemaPresets` |
| **Optional Tag/Alias Repair** | `UC_MiniMaxH3PromptRepair` | Repairs flagged tag/pronoun ambiguities from `UC_MiniMaxH3JSONToPrompt` | Repairs flagged tag/pronoun ambiguities from `UC_MiniMaxH3JSONToPrompt` |
| **Free-Form System Preset** | `UC_VLMSysInstrPresets` / `UC_VLMSysInstrAdvPresets` | `video_timeline_minimax_h3_scene_image_any2va_system_instruction` | `video_timeline_minimax_h3_storyboard_any2va_system_instruction` |
| **Free-Form Motion Preset** | `UC_VLMSysInstrMotionPresets` / `UC_VLMSysInstrAdvMotionPresets` | `video_timeline_minimax_h3_scene_image_any2va_system_instruction` | `video_timeline_minimax_h3_storyboard_any2va_system_instruction` |
| **Query Prefix + Suffix** | `UC_VLMSysQueryAddPresets` | `h3_scene_image_any2va_prefix` / `h3_scene_image_any2va_suffix` | `h3_storyboard_any2va_prefix` / `h3_storyboard_any2va_suffix` |
| **Standalone Raw Query** | `UC_VLMSysQueryRawPresets` | `h3_scene_image_any2va` | `h3_storyboard_any2va` |

### Recommended Structured Pipeline
1. Pick your ANY2VA preset on `UC_MiniMaxH3VLMResponseSchemaPresets` and set exact `downstream_pictures`, `downstream_videos`, `downstream_audios`, and `audio_mode`.
2. Leave `local_llm` off for Gemini (full preset instructions) or turn `local_llm` on for local vision-language models (compact local preset instructions). Both modes use the exact same preset keys, `response_schema`, and `UC_MiniMaxH3JSONToPrompt` wiring.
3. Pass the system instruction and `response_schema` to your vision-language model.
4. Connect the assistant reply and `coordinator_config` to `UC_MiniMaxH3JSONToPrompt` (and optionally `UC_MiniMaxH3PromptRepair`).
""",
            "media_roles_and_routing": """## Downstream Media Roles and Routing

Both ANY2VA variants switch automatically between 5-section output (no `retention_analysis:`) and 6-section output (with `retention_analysis:`) based on the downstream media you declare.

| Downstream Job | `UC_MiniMaxH3VLMResponseSchemaPresets` Settings | Active Tags & Sections | Downstream Encoder Note |
| --- | --- | --- | --- |
| **VLM-only scene/storyboard seed** | `downstream_pictures=0`, `downstream_videos=0`, `downstream_audios=0` | 5 sections, no `retention_analysis:`, zero media tags | Images/videos stay in VLM only; nothing attached downstream. |
| **Free subject/prop/scene references** | `downstream_pictures=N`, `downstream_videos=0` | 6 sections, `<Picture 1..N>`, `reference generation` | Attach references via `UC_MiniMaxH3ReferenceMedia`. |
| **Locked first frame + turnarounds** | `scene_image_any2va`, `downstream_pictures=N` | 6 sections, `<Picture 1>` preserved + `<Picture 2..N>`, `keyframe completion` + `reference generation` | Name `<Picture 1>` as opening frame anchor in your request. |
| **Motion/camera guide video (no pixel edit)** | `downstream_videos=1` (mention `<Video 1>` as motion/camera ref only) | 6 sections, `reference generation` (not `video editing`) | Set `UC_MiniMaxH3MediaConfig` video latent mode to pooled/refined/off, never full video. |
| **Direct video edit or character swap on `<Video 1>`** | `downstream_videos=1` (+ optional `downstream_pictures=N`) | 6 sections, `video editing` first, opens summary as edited `<Video 1>` | Requires full video latent on downstream video reference. |
| **Soundtrack reuse vs. voice timbre** | `downstream_audios=N`, `audio_mode=audio_reuse` or `audio_reference` | 6 sections, declares `<Audio 1..N>` in definitions & retention | `audio_reuse` copies the clip; `audio_reference` transfers voice/style. |
| **Clip continuation / extension** | `downstream_videos=1` with `UC_MiniMaxH3ClipContinuationEncoder` + `UC_MiniMaxH3TimelineWindowSplitter` | Appends `video continuation` | Never manually reference the auto-injected continuation tail picture. |

Leaving any `downstream_*` input at `-1` keeps that media slot optional/open according to what your user prompt names.
""",
            "in_place_replacement_and_tags": """## In-Place Character Replacement and Tag Rules

Both ANY2VA variants share strict rules designed to stop MiniMax H3 from hallucinating source media or copying the wrong person.

### In-Place Character Replacement (When No `<Video N>` Is Passed Downstream)
- Applies whenever no `<Video N>` tag is active downstream: VLM-only scene images, comic strips, storyboards, unreferenced guide videos, or `<Picture N>` / `<Audio N>` references without `<Video N>`.
- Describe the new character directly as `<Subject N>` across `subject_definitions:`, `summary:`, optional `retention_analysis:`, and `Timeline:`.
- Do **not** write swap or replacement language ("replace the person", "swap character"). Keep only the pose, action, camera framing, and setting from the visual guide while taking identity and wardrobe from your request or `<Picture N>` reference.
- Do not copy a portrait reference photo's static studio pose or framing into the action timeline.

### Forbidden Source-Media Leaks
- Never write `source video`, `guide video`, `original video`, `reference video`, `input video`, `story guide`, `the guide`, `in the guide`, `shown in the guide`, or `mimicking` in the prompt.
- Only emit `<Picture N>`, `<Video N>`, or `<Audio N>` when that exact asset is actually connected downstream to MiniMax H3.

### Subject Tag Discipline
- Define every recurring character in `subject_definitions:` (`<Subject 1>`, `<Subject 2>`, ...) and cite unparenthesized `<Subject N>` directly in `summary:` and visual shots.
- Avoid pronouns (`he`, `she`, `him`, `her`, `his`, `they`, `them`, `their`, `both`) in `summary:` and `[VISUAL]` so MiniMax H3 never confuses who performs which action.
""",
            "specialist_h3_presets": """## When to Use ANY2VA vs. Dedicated H3 Presets

`UC_MiniMaxH3VLMResponseSchemaPresets` exposes **19 base presets** (each paired with a `[motion]` variant). Use **ANY2VA** when you want one flexible preset that adapts to your inputs, or pick a specialist preset below when you want a fixed contract.

### 1. Multipurpose ANY2VA (2 Base Presets)
- `video_timeline_minimax_h3_scene_image_any2va_system_instruction` — Flexible 5-or-6-section router for scene photos and dual-role `<Picture 1>` + turnarounds.
- `video_timeline_minimax_h3_storyboard_any2va_system_instruction` — Flexible 5-or-6-section router for storyboards, comic panels, and beat-driven visual guides.

### 2. Text-Only / VLM-Only Visual Seeds (4 Base Presets — Zero Downstream Media Tags)
- `video_timeline_minimax_h3_base_system_instruction` — Simple 4-section text-to-video-audio timeline without subject definitions.
- `video_timeline_minimax_h3_t2va_system_instruction` — Detailed 5-section text-to-video-audio timeline with `<Subject N>` definitions.
- `video_timeline_minimax_h3_scene_image_t2va_system_instruction` — Strictly VLM-only single scene seed (forbids `<Picture N>` and `<Video N>`, allows optional audio).
- `video_timeline_minimax_h3_storyboard_t2va_system_instruction` — Strictly VLM-only storyboard/comic translator (strips panel words, forbids downstream media tags, allows optional audio).

### 3. Dedicated First / Last Frame Lock (1 Base Preset)
- `video_timeline_minimax_h3_fl2va_system_instruction` — Fixed 6-section `keyframe completion` for 1 or 2 boundary images (`<Picture 1>`, optional `<Picture 2>`), optional audio.

### 4. Dedicated Reference & Video Attribute Transfer (5 Base Presets)
- `video_timeline_minimax_h3_ref2va_general` — General 6-section reference/editing preset with strict tags and colon subject syntax.
- `video_timeline_minimax_h3_ref2va_attribute_transfer` — Flexible 6-section attribute/subject transfer across pictures, videos, and audio.
- `video_timeline_minimax_h3_ref2va_attr_transfer_no_audio` — Locked `<Video 1>` + `<Picture N>` subject/attribute swap with audio disabled.
- `video_timeline_minimax_h3_ref2va_attr_transfer_audio_timbre` — Locked `<Video 1>` + `<Picture N>` swap with forced `<Audio 1>` voice timbre reference.
- `video_timeline_minimax_h3_ref2va_attr_transfer_audio_copy` — Locked `<Video 1>` + `<Picture N>` swap with forced `<Audio 1>` soundtrack reuse.

### 5. Legacy / Alternate Reference & Mixed Variants (7 Base Presets)
- `video_timeline_minimax_h3_reference_system_instruction_debug` & `video_timeline_minimax_h3_reference_system_instruction_newdebug` — Flat ComfyUI reference variants allowing sparse subject aliases (`_newdebug` anchors edit openers to `<Video 1>`).
- `video_timeline_minimax_h3_reference_system_instruction_new` — Positional continuous media numbering, actual videos only, compact aliases.
- `video_timeline_minimax_h3_reference_alt_system_instruction` & `video_timeline_minimax_h3_reference_alt_system_instruction_new` — Authoritative timestamp starts; base suppresses sample pictures and keeps videos in retention only, while `_new` restores positional pictures/videos with `<Video N>` edit openers.
- `video_timeline_minimax_h3_mixed_system_instruction` & `video_timeline_minimax_h3_mixed_system_instruction_new` — Mixed multi-modal references with separate `<Audio 1>` override; base renumbers `<Video 1>` without timeline video tags, while `_new` uses positional continuous numbering with retention-only videos and audio-reference speaker tags.

### Non-Schema Direct Prompt Nodes
- `UC_MiniMaxH3VLMSysInstrPresets`, `UC_MiniMaxH3VLMSysInstrAdvPresets`, `UC_MiniMaxH3VLMSysInstrPresetsExperimental`, and `UC_MiniMaxH3VLMSysInstrAdvPresetsExperimental` supply separate non-schema direct or experimental H3 instructions and do not use the ANY2VA JSON schema compiler.
""",
            "motion_and_troubleshooting": """## Motion Variants and Troubleshooting

### Standard vs. `[motion]` Variants
- Every ANY2VA and specialist timeline preset has a matching `[motion]` twin in `UC_MiniMaxH3VLMResponseSchemaPresets` (and in `UC_VLMSysInstrMotionPresets` / `UC_VLMSysInstrAdvMotionPresets`).
- Both variants share the exact same media-tag rules, 5-or-6-section switch, and JSON schema. Pick `[motion]` when you want denser camera movement and physical motion detail.

### Gemini vs. Local LLM (`local_llm` Toggle)
- `local_llm=False` (default): loads the full Gemini preset instructions across all 19 standard and 19 `[motion]` presets on `UC_MiniMaxH3VLMResponseSchemaPresets`.
- `local_llm=True`: loads the dedicated compact local-LLM preset instructions across all 19 standard and 19 `[motion]` presets (including both `scene_image_any2va` and `storyboard_any2va`) to cut prompt token overhead for local vision-language models.
- What stays identical: dropdown preset keys, JSON `response_schema`, media-tag rules, 5-or-6-section switching, `coordinator_config` wiring, and `UC_MiniMaxH3JSONToPrompt` output format.
- Note: the `local_llm` toggle lives on `UC_MiniMaxH3VLMResponseSchemaPresets`; the free-form `UC_VLMSysInstrPresets`, `UC_VLMSysInstrAdvPresets`, `UC_VLMSysInstrMotionPresets`, and `UC_VLMSysInstrAdvMotionPresets` nodes always use the full standard/motion presets.

### Common Issues and Fixes
- **Comic panels, borders, or split-screen wording leaks into the video**: switch from `scene_image_any2va` to `storyboard_any2va` (which actively bans storyboard/comic terms).
- **Need `<Picture 1>` to lock frame 0 while `<Picture 2..K>` provide character turnarounds**: switch from `storyboard_any2va` to `scene_image_any2va`, set `downstream_pictures` to your exact image count, and name `<Picture 1>` as the opening frame in `user_query`.
- **Stray `<Picture 1>` tag or unwanted `retention_analysis:` on a VLM-only image**: set `downstream_pictures=0`, `downstream_videos=0`, and `downstream_audios=0` instead of leaving them at `-1`.
- **Guide video pixels bleed through when you only wanted camera/motion**: use `UC_MiniMaxH3MediaConfig` with a non-full video latent mode (pooled/refined/off) and do not request `video editing`.
- **Subject swap on `<Video 1>` keeps old audio or wrong voice**: switch to one of the three locked attribute-transfer presets (`ref2va_attr_transfer_no_audio`, `ref2va_attr_transfer_audio_timbre`, or `ref2va_attr_transfer_audio_copy`) or set `audio_mode` explicitly on ANY2VA.
""",
        }
        return io.NodeOutput(topics.get(topic, "Unknown topic selected."))


class UC_MarkdownPreview(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MarkdownPreview",
            display_name="Preview as Markdown",
            category="utils/documentation",
            description="Shows connected text with headings, lists, and formatting right inside the node.",
            inputs=[io.AnyType.Input("source", tooltip="Text or any value you want to display with Markdown formatting.")],
            outputs=[io.String.Output("text", display_name="text", tooltip="The original text passed through unchanged.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, source=None) -> io.NodeOutput:
        if isinstance(source, str):
            value = source
        elif isinstance(source, (int, float, bool)) or source is None:
            value = str(source)
        else:
            try:
                value = json.dumps(source, indent=2)
            except (TypeError, ValueError):
                value = str(source)
        return io.NodeOutput(value, ui={"markdown": (value, )})


DEFAULT_MERMAID_NOTE_TEXT = "```mermaid\nflowchart TD\n    A[Start] --> B{Process}\n    B -->|Yes| C[Output]\n    B -->|No| D[Alternative]\n```"


class UC_MermaidNote(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MermaidNote",
            display_name="Mermaid Note",
            category="utils/documentation",
            description="A note box where you can write plain text, formatted Markdown, or Mermaid flowcharts.",
            inputs=[io.String.Input("text", multiline=True, default=DEFAULT_MERMAID_NOTE_TEXT, tooltip="Markdown text containing ```mermaid ... ``` code blocks or raw Mermaid code.")],
            outputs=[io.String.Output("text", display_name="text", tooltip="The note text, ready to connect to other nodes.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, text: str = "") -> io.NodeOutput:
        return io.NodeOutput(text, ui={"mermaid_text": (text, )})


class UC_MermaidPreview(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MermaidPreview",
            display_name="Preview as Mermaid",
            category="utils/documentation",
            description="Draws connected Mermaid diagrams or shows plain text in the node, and sends the same text out.",
            inputs=[io.AnyType.Input("source", tooltip="Text or any value containing a Mermaid diagram or formatted note.")],
            outputs=[io.String.Output("text", display_name="text", tooltip="The same text sent into this node, unchanged.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, source=None) -> io.NodeOutput:
        if isinstance(source, str):
            value = source
        elif isinstance(source, (int, float, bool)) or source is None:
            value = str(source)
        else:
            try:
                value = json.dumps(source, indent=2)
            except (TypeError, ValueError):
                value = str(source)
        return io.NodeOutput(value, ui={"mermaid_text": (value, )})


class UC_LoadAudio(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        files = list_input_files_recursive(content_types=("audio", "video"))
        return io.Schema(
            node_id="UC_LoadAudio",
            display_name="Load Audio (UC)",
            category="audio",
            search_aliases=["load audio uc", "uc load audio", "import audio", "open audio", "audio file", "subfolder audio"],
            description="Loads an audio file from ComfyUI's input folder (including subfolders), sorted newest first, with in-browser upload.",
            inputs=[io.Combo.Input(
                "audio",
                upload=io.UploadType.audio,
                options=files,
                tooltip="Select an audio or video file from ComfyUI's input folder or its subfolders, sorted newest first (up to 5000 entries), or upload a new audio file.",
            )],
            outputs=[io.Audio.Output(display_name="AUDIO", tooltip="Loaded audio waveform and sample rate.")],
        )

    @classmethod
    def execute(cls, audio: str) -> io.NodeOutput:
        if not folder_paths.exists_annotated_filepath(audio):
            raise ValueError(f"Invalid audio file: {audio}")
        resolve_contained_path(folder_paths.get_annotated_filepath(audio), get_allowed_io_roots(), label="audio")
        return CoreLoadAudio.execute(audio)

    @classmethod
    def fingerprint_inputs(cls, audio: str):
        if not folder_paths.exists_annotated_filepath(audio):
            return ""
        try:
            resolve_contained_path(folder_paths.get_annotated_filepath(audio), get_allowed_io_roots(), label="audio")
        except ValueError:
            return ""
        return CoreLoadAudio.fingerprint_inputs(audio)

    @classmethod
    def validate_inputs(cls, audio: str):
        if not folder_paths.exists_annotated_filepath(audio):
            return f"Invalid audio file: {audio}"
        try:
            resolve_contained_path(folder_paths.get_annotated_filepath(audio), get_allowed_io_roots(), label="audio")
        except ValueError as exc:
            return str(exc)
        return True


CompositeNodesGuide = UC_CompositeNodesGuide

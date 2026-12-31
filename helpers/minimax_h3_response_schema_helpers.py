import json
import logging
import math
import re
from typing import Any

from .json_helpers import parse_llm_json
from .minimax_h3_autocorrect_helpers import autocorrect_h3_compiled_fields, detect_h3_flagged_lines, find_h3_pronoun_matches, mask_h3_tags
from .text_helpers import compile_h3_base_prompt, compile_h3_prompt, default_h3_base_prompt_state, default_h3_prompt_state

MINIMAX_H3_VLM_PRESET_PREFIX = "video_timeline_minimax_h3_"
MINIMAX_H3_MOTION_PRESET_SUFFIX = " [motion]"
MINIMAX_H3_AUDIO_MODES = ("preset_default", "none", "audio_reuse", "audio_reference")
MINIMAX_H3_TAG_VALIDATION_POLICIES = ("raise_error", "sanitize_and_warn", "ignore")
MINIMAX_H3_VISUAL_RELATIONSHIP_MARKERS = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")
MINIMAX_H3_AUDIO_RELATIONSHIP_MARKERS = ("fully_copy", "partially_copy", "reference", "weak_reference")
MINIMAX_H3_RELATIONSHIP_MARKERS = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference", "fully_copy", "partially_copy", "reference")
MINIMAX_H3_TASK_TYPES = ("keyframe completion", "reference generation", "video editing", "video continuation", "audio reuse", "audio reference")

_H3_PLACEHOLDER_VALUES = {"", "none", "n/a", "na", "silent", "(silent)", "silence", "(silence)", "no dialogue", "(no dialogue)", "no speech", "(no speech)", "no sound", "(no sound)", "no sounds", "(no sounds)", "no music", "(no music)"}
_H3_NON_VERBAL_D_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)?[\(\[]?(?:sighing|sighs?|gasping|gasps?|panting|pants?|heavy\s+breathing|groaning|groans?|moaning|moans?|grunting|grunts?|laughing|laughter|chuckles?|giggling|giggles?|coughing|coughs?|sobbing|sobs?|crying|cries?|screaming|screams?|yawning|yawns?)(?:\s+[a-zA-Z]+)*[\)\]]?\.?$",
    re.IGNORECASE,
)
_H3_ANIMAL_SOUND_TOKEN = (r"(?:chirp(?:s|ing|ed)?|tweet(?:s|ing|ed)?|squawk(?:s|ing|ed)?|caw(?:s|ing|ed)?|hoot(?:s|ing|ed)?|coo(?:s|ing|ed)?|"
                          r"cluck(?:s|ing|ed)?|quack(?:s|ing|ed)?|honk(?:s|ing|ed)?|meow(?:s|ing|ed)?|mew(?:s|ing|ed)?|purr(?:s|ing|ed)?|"
                          r"hiss(?:es|ing|ed)?|bark(?:s|ing|ed)?|woof(?:s|ing|ed)?|arf(?:s)?|yap(?:s|ping|ped)?|yip(?:s|ping|ped)?|"
                          r"growl(?:s|ing|ed)?|snarl(?:s|ing|ed)?|howl(?:s|ing|ed)?|whin(?:e|es|ing|ed)|whimper(?:s|ing|ed)?|yelp(?:s|ing|ed)?|"
                          r"squeak(?:s|ing|ed)?|squeal(?:s|ing|ed)?|screech(?:es|ing|ed)?|chitter(?:s|ing|ed)?|roar(?:s|ing|ed)?|"
                          r"bellow(?:s|ing|ed)?|moo(?:s|ing|ed)?|baa(?:s|ing|ed)?|bleat(?:s|ing|ed)?|neigh(?:s|ing|ed)?|"
                          r"whinn(?:y|ies|ying|ied)|oink(?:s|ing|ed)?|ribbit(?:s|ing)?|croak(?:s|ing|ed)?|buzz(?:es|ing|ed)?)")
_H3_ANIMAL_SOUND_D_RE = re.compile(
    rf"^(?:\[[^\]]+\]\s*)?[\(\[]?(?:(?:bird|cat|kitten|dog|puppy|mouse|rat|rodent|animal|creature)\s+)?({_H3_ANIMAL_SOUND_TOKEN})(?:[\s,!\.\?\-~]+{_H3_ANIMAL_SOUND_TOKEN})*[\s!\.\?]*[\)\]]?[\s!\.\?]*$",
    re.IGNORECASE,
)
_H3_MEDIA_TAG_RE = re.compile(r"<(Picture|Video|Audio)\s+(\d+)>")
_H3_MEDIA_RANGE_RE = re.compile(r"<(Picture|Video|Audio)\s+\d+>\s*(?:-|to|through|\u2013|\u2014)\s*<\1\s+\d+>", re.IGNORECASE)
_H3_SPEAKER_GROUP_RE = re.compile(r"\(?(S[1-9][0-9]*(?:,\s*S[1-9][0-9]*)*)\)?")
_H3_SUBJECT_TAG_RE = re.compile(r"<Subject\s+([1-9][0-9]*)>")
_H3_AUDIO_TAG_RE = re.compile(r"<Audio\s+([1-9][0-9]*)>")
_H3_VIDEO_TAG_RE = re.compile(r"<Video\s+([1-9][0-9]*)>")
_H3_BAD_SUBJECT_SUFFIX_RE = re.compile(r"<Subject\s+\d+>(?:\s*['\u2019][sS]?|[a-zA-Z]|-)")
_H3_PRONOUN_EXT_RE = re.compile(r"\b(?:he|she|him|her|his|their|theirs|they|them|both|the\s+subjects|the\s+couple|the\s+pair)\b", re.IGNORECASE)
_H3_PRONOUN_COMPACT_RE = re.compile(r"\b(?:he|she|him|her|his|their|they|them|both|the\s+subjects|the\s+couple)\b", re.IGNORECASE)
_H3_BARE_SUBJECT_RE = re.compile(r"(?<!<)\bSubject\s+\d+\b|\bthe\s+subjects?\b", re.IGNORECASE)
_H3_BARE_SUBJECT_NUM_RE = re.compile(r"(?<!<)\bSubject\s+([1-9][0-9]*)\b(?!>)", re.IGNORECASE)
_H3_BARE_MEDIA_TAG_RE = re.compile(r"(?<!<)\b(Picture|Video|Audio)\s+([1-9][0-9]*)\b(?!>)")
_H3_STORYBOARD_LEAK_RE = re.compile(r"\b(?:storyboard(?:\s+sequence|\s+video)?|comic\s+strip|manga\s+page|stitched\s+images?|progression\s+images?|speech\s+bubbles?|speech\s+balloons?|panel\s+borders?|gutters?|halftone|panel\s+\d+)\b", re.IGNORECASE)
_H3_VAGUE_VIDEO_RE = re.compile(r"\b(?:source\s+video|guide\s+video|original\s+video|reference\s+video|pre-existing\s+video|story\s+guide|input\s+video|the\s+guide|in\s+the\s+guide|from\s+the\s+guide|shown\s+in\s+the\s+guide|mimicking\s+(?:the\s+)?(?:video|clip|footage))\b", re.IGNORECASE)
_H3_FIRST_INT_RE = re.compile(r"\d+")
_H3_LEADING_CHANNEL_RE = re.compile(r"^\[(?:VISUAL|SPEECH|SOUNDS|MUSIC)\]:\s*", re.IGNORECASE)
_H3_LEADING_SHOT_RE = re.compile(r"^\[Shot\s+(\d+)\]\s*", re.IGNORECASE)
_H3_INLINE_D_TAG_RE = re.compile(r"^`?<d>`?\s*(?:\[([^\]]+)\]\s*)?(.*?)\s*`?</d>`?$", re.IGNORECASE | re.DOTALL)


def _spec(
    *,
    envelope: str,
    compiler: str,
    def_syntax: str,
    def_tags: tuple[str, ...],
    ret_mode: str,
    ret_tags: tuple[str, ...],
    summary_task_mode: str,
    summary_edit_opener: str,
    alias_policy: str,
    partition_mode: str,
    video_scope: str,
    audio_policy: str,
    storyboard_ban: bool = False,
    fl2va: bool = False,
    in_place_replacement: bool = False,
    allow_audio_ref_sx: bool = False,
    dual_role_pic1: bool = False,
    separate_audio1_override: bool = False,
    single_subject_per_speech: bool = False,
    suppress_sample_pictures: bool = False,
    authoritative_starts: bool = False,
) -> dict[str, Any]:
    return {
        "envelope": envelope,
        "compiler": compiler,
        "def_syntax": def_syntax,
        "def_tags": def_tags,
        "ret_mode": ret_mode,
        "ret_tags": ret_tags,
        "summary_task_mode": summary_task_mode,
        "summary_edit_opener": summary_edit_opener,
        "alias_policy": alias_policy,
        "partition_mode": partition_mode,
        "video_scope": video_scope,
        "audio_policy": audio_policy,
        "storyboard_ban": storyboard_ban,
        "fl2va": fl2va,
        "in_place_replacement": in_place_replacement,
        "allow_audio_ref_sx": allow_audio_ref_sx,
        "dual_role_pic1": dual_role_pic1,
        "separate_audio1_override": separate_audio1_override,
        "single_subject_per_speech": single_subject_per_speech,
        "suppress_sample_pictures": suppress_sample_pictures,
        "authoritative_starts": authoritative_starts,
    }


MINIMAX_H3_PRESET_SPECS: dict[str, dict[str, Any]] = {
    "video_timeline_minimax_h3_base_system_instruction": _spec(
        envelope="standalone_4",
        compiler="base",
        def_syntax="none",
        def_tags=(),
        ret_mode="forbid",
        ret_tags=(),
        summary_task_mode="none",
        summary_edit_opener="none",
        alias_policy="relaxed",
        partition_mode="vlm_only",
        video_scope="forbid",
        audio_policy="forbid",
    ),
    "video_timeline_minimax_h3_scene_image_t2va_system_instruction": _spec(
        envelope="standalone_4",
        compiler="base",
        def_syntax="none",
        def_tags=(),
        ret_mode="forbid",
        ret_tags=(),
        summary_task_mode="none",
        summary_edit_opener="none",
        alias_policy="strict_ext",
        partition_mode="vlm_only_audio_ok",
        video_scope="forbid",
        audio_policy="optional",
        in_place_replacement=True,
    ),
    "video_timeline_minimax_h3_storyboard_t2va_system_instruction": _spec(
        envelope="standalone_4",
        compiler="base",
        def_syntax="none",
        def_tags=(),
        ret_mode="forbid",
        ret_tags=(),
        summary_task_mode="none",
        summary_edit_opener="none",
        alias_policy="strict_ext",
        partition_mode="vlm_only_audio_ok",
        video_scope="forbid",
        audio_policy="optional",
        storyboard_ban=True,
        in_place_replacement=True,
    ),
    "video_timeline_minimax_h3_t2va_system_instruction": _spec(
        envelope="standalone_5",
        compiler="detailed",
        def_syntax="colon",
        def_tags=("Subject", ),
        ret_mode="forbid",
        ret_tags=(),
        summary_task_mode="forbid",
        summary_edit_opener="none",
        alias_policy="strict_compact",
        partition_mode="vlm_only",
        video_scope="forbid",
        audio_policy="forbid",
        single_subject_per_speech=True,
    ),
    "video_timeline_minimax_h3_fl2va_system_instruction": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Picture", "Audio"),
        ret_mode="require",
        ret_tags=("Picture", "Subject", "Audio"),
        summary_task_mode="fixed_keyframe",
        summary_edit_opener="none",
        alias_policy="strict_ext",
        partition_mode="fl2va_1_or_2",
        video_scope="forbid",
        audio_policy="optional",
        fl2va=True,
    ),
    "video_timeline_minimax_h3_scene_image_any2va_system_instruction": _spec(
        envelope="any2va_5_or_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="runtime_conditional",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_default_ref",
        summary_edit_opener="video_n",
        alias_policy="strict_ext",
        partition_mode="any2va_dual_role",
        video_scope="user_named_only",
        audio_policy="runtime_optional",
        in_place_replacement=True,
        allow_audio_ref_sx=True,
        dual_role_pic1=True,
    ),
    "video_timeline_minimax_h3_storyboard_any2va_system_instruction": _spec(
        envelope="any2va_5_or_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="runtime_conditional",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_default_ref",
        summary_edit_opener="video_n",
        alias_policy="strict_ext",
        partition_mode="any2va_storyboard",
        video_scope="user_named_only",
        audio_policy="runtime_optional",
        storyboard_ban=True,
        in_place_replacement=True,
        allow_audio_ref_sx=True,
    ),
    "video_timeline_minimax_h3_ref2va_attr_transfer_no_audio": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Video"),
        ret_mode="require",
        ret_tags=("Subject", "Video"),
        summary_task_mode="fixed_edit_no_audio",
        summary_edit_opener="video_1",
        alias_policy="strict_ext",
        partition_mode="attr_transfer",
        video_scope="all",
        audio_policy="forbid",
    ),
    "video_timeline_minimax_h3_ref2va_attr_transfer_audio_timbre": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Video", "Audio"),
        summary_task_mode="fixed_edit_timbre",
        summary_edit_opener="video_1",
        alias_policy="strict_ext",
        partition_mode="attr_transfer",
        video_scope="all",
        audio_policy="force_timbre",
        allow_audio_ref_sx=True,
    ),
    "video_timeline_minimax_h3_ref2va_attr_transfer_audio_copy": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Video", "Audio"),
        summary_task_mode="fixed_edit_copy",
        summary_edit_opener="video_1",
        alias_policy="strict_ext",
        partition_mode="attr_transfer",
        video_scope="all",
        audio_policy="force_copy",
    ),
    "video_timeline_minimax_h3_ref2va_attribute_transfer": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="video_n",
        alias_policy="sparse_allowed",
        partition_mode="flat_comfyui",
        video_scope="all",
        audio_policy="flexible",
        allow_audio_ref_sx=True,
    ),
    "video_timeline_minimax_h3_ref2va_general": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="colon",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="video_n",
        alias_policy="strict_ext",
        partition_mode="flat_comfyui",
        video_scope="all",
        audio_policy="flexible",
        allow_audio_ref_sx=True,
    ),
    "video_timeline_minimax_h3_reference_system_instruction_debug": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="video_n",
        alias_policy="sparse_allowed",
        partition_mode="flat_comfyui",
        video_scope="all",
        audio_policy="flexible",
    ),
    "video_timeline_minimax_h3_reference_system_instruction_newdebug": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="natural_is",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="video_1",
        alias_policy="sparse_allowed",
        partition_mode="flat_comfyui",
        video_scope="all",
        audio_policy="flexible",
    ),
    "video_timeline_minimax_h3_reference_system_instruction_new": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="colon",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="none",
        alias_policy="strict_compact",
        partition_mode="positional_continuous",
        video_scope="actual_only",
        audio_policy="flexible",
    ),
    "video_timeline_minimax_h3_reference_alt_system_instruction": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="colon",
        def_tags=("Subject", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="none",
        alias_policy="strict_ext",
        partition_mode="nonpositional_timestamp",
        video_scope="retention_only",
        audio_policy="flexible",
        suppress_sample_pictures=True,
        authoritative_starts=True,
    ),
    "video_timeline_minimax_h3_reference_alt_system_instruction_new": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="colon",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="video_n",
        alias_policy="strict_compact",
        partition_mode="positional_continuous",
        video_scope="actual_only",
        audio_policy="flexible",
        authoritative_starts=True,
    ),
    "video_timeline_minimax_h3_mixed_system_instruction": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="colon",
        def_tags=("Subject", "Picture", "Video", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="video_1",
        alias_policy="strict_ext",
        partition_mode="mixed_video1_renumber",
        video_scope="no_timeline",
        audio_policy="flexible",
        separate_audio1_override=True,
    ),
    "video_timeline_minimax_h3_mixed_system_instruction_new": _spec(
        envelope="reference_6",
        compiler="detailed",
        def_syntax="colon",
        def_tags=("Subject", "Picture", "Audio"),
        ret_mode="require",
        ret_tags=("Subject", "Picture", "Video", "Audio"),
        summary_task_mode="dynamic_6",
        summary_edit_opener="none",
        alias_policy="strict_compact",
        partition_mode="positional_continuous",
        video_scope="retention_only",
        audio_policy="flexible",
        allow_audio_ref_sx=True,
        separate_audio1_override=True,
    ),
}


def collect_minimax_h3_vlm_presets(regular_presets: dict[str, str], motion_presets: dict[str, str]) -> dict[str, str]:
    """Combine regular and motion MiniMax H3 presets into one ordered dict with a clear '[motion]' source indicator."""
    combined: dict[str, str] = {}
    for key in sorted(regular_presets):
        if key.startswith(MINIMAX_H3_VLM_PRESET_PREFIX):
            combined[key] = regular_presets[key]
    for key in sorted(motion_presets):
        if key.startswith(MINIMAX_H3_VLM_PRESET_PREFIX):
            combined[f"{key}{MINIMAX_H3_MOTION_PRESET_SUFFIX}"] = motion_presets[key]
    return combined


def get_minimax_h3_preset_spec(preset: str | None) -> dict[str, Any]:
    """Return the verified 15-axis specification for any MiniMax H3 regular or '[motion]' preset."""
    raw = str(preset or "").strip()
    base_key = raw.removesuffix(MINIMAX_H3_MOTION_PRESET_SUFFIX).strip()
    if base_key not in MINIMAX_H3_PRESET_SPECS:
        base_key = "video_timeline_minimax_h3_ref2va_general"
    spec = dict(MINIMAX_H3_PRESET_SPECS[base_key])
    spec["preset"] = raw or base_key
    spec["base_preset"] = base_key
    spec["is_motion"] = raw.endswith(MINIMAX_H3_MOTION_PRESET_SUFFIX)
    return spec


def _parse_detected_scene_cuts(raw: Any) -> list[float] | None:
    """Parse optional detected scene-cut timestamps (None = inactive, [] = 0 real cuts, [t, ...] = sorted positive seconds)."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.lower() in ("[]", "none"):
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"detected_scene_cuts is not valid JSON: {exc.msg}.") from exc
            if not isinstance(parsed, list):
                raise ValueError("detected_scene_cuts JSON must be a list of timestamps in seconds (e.g. '[]' or '[2.38]').")
            items = parsed
        else:
            items = [tok for tok in re.split(r"[\s,;]+", text) if tok]
    else:
        raise ValueError("detected_scene_cuts must be a JSON list string, comma-separated timestamps, or list of numbers.")

    cuts: set[float] = set()
    for item in items:
        if isinstance(item, bool):
            raise ValueError(f"Invalid timestamp value in detected_scene_cuts: {item!r}.")
        try:
            val = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid timestamp value in detected_scene_cuts: {item!r}.") from exc
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"detected_scene_cuts timestamps must be finite non-negative numbers, got {item!r}.")
        if val > 0.0:
            cuts.add(val)
    return sorted(cuts)


def _normalize_h3_visual_field(raw_visual: Any) -> str:
    """Normalize either a plain string or nested sentence list into a single visual description string."""
    if isinstance(raw_visual, list):
        parts: list[str] = []
        for item in raw_visual:
            cleaned = _H3_LEADING_CHANNEL_RE.sub("", str(item or "").strip()).strip()
            if cleaned:
                parts.append(cleaned)
        return " ".join(parts)
    return _H3_LEADING_CHANNEL_RE.sub("", str(raw_visual or "").strip()).strip()


def _apply_detected_scene_cuts_to_segments(
    segments: list[dict[str, Any]],
    detected_cuts: list[float],
    tolerance: float,
    precision: int,
) -> tuple[list[str], str]:
    """Deterministically snap segment boundaries to detected scene cuts within tolerance and assign sequential [Shot N] tags."""
    if not segments:
        return [], ""
    tol = max(0.0, float(tolerance))
    strip_shot_re = re.compile(r"\s*\[Shot\s+\d+\]\s*", re.IGNORECASE)

    if not detected_cuts:
        suppressed = sum(1 for seg in segments[1:] if seg.get("has_shot"))
        segments[0]["has_shot"] = True
        segments[0]["shot"] = 1
        for seg in segments[1:]:
            seg["has_shot"] = False
            seg["shot"] = 1
            if "[Shot" in seg["visual"] or "[shot" in seg["visual"].lower():
                seg["visual"] = strip_shot_re.sub(" ", seg["visual"]).strip()
        return [], f"locked_single_shot (suppressed={suppressed})"

    rounded_cuts = sorted({round(float(c), precision) for c in detected_cuts if float(c) > 0.0})
    candidates: list[tuple[float, int, int, float]] = []
    for c_idx, c_val in enumerate(rounded_cuts):
        for seg_idx in range(1, len(segments)):
            dist = abs(float(segments[seg_idx]["start"]) - c_val)
            if dist <= tol + 1e-9:
                candidates.append((dist, c_idx, seg_idx, c_val))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    matched_cuts: dict[int, int] = {}
    matched_boundaries: set[int] = set()
    snaps: list[str] = []
    for _, c_idx, seg_idx, c_val in candidates:
        if c_idx in matched_cuts or seg_idx in matched_boundaries:
            continue
        if any((c_idx < mc and seg_idx >= mi) or (c_idx > mc and seg_idx <= mi) for mc, mi in matched_cuts.items()):
            continue
        prev_start = float(segments[seg_idx - 1]["start"])
        curr_end = float(segments[seg_idx]["end"])
        if not (prev_start < c_val < curr_end):
            continue
        orig_boundary = float(segments[seg_idx]["start"])
        segments[seg_idx - 1]["end"] = c_val
        segments[seg_idx]["start"] = c_val
        matched_cuts[c_idx] = seg_idx
        matched_boundaries.add(seg_idx)
        snaps.append(f"{orig_boundary:.{precision}f}s->{c_val:.{precision}f}s" if abs(orig_boundary - c_val) > 1e-9 else f"{c_val:.{precision}f}s")

    forced = 0
    suppressed = 0
    segments[0]["has_shot"] = True
    segments[0]["shot"] = 1
    shot_counter = 1
    for seg_idx in range(1, len(segments)):
        had_vlm_shot = bool(segments[seg_idx].get("has_shot"))
        if seg_idx in matched_boundaries:
            shot_counter += 1
            if not had_vlm_shot:
                forced += 1
            segments[seg_idx]["has_shot"] = True
            segments[seg_idx]["shot"] = shot_counter
        else:
            if had_vlm_shot:
                suppressed += 1
            segments[seg_idx]["has_shot"] = False
            segments[seg_idx]["shot"] = shot_counter
            if "[shot" in segments[seg_idx]["visual"].lower():
                segments[seg_idx]["visual"] = strip_shot_re.sub(" ", segments[seg_idx]["visual"]).strip()

    warnings: list[str] = []
    for c_idx, c_val in enumerate(rounded_cuts):
        if c_idx not in matched_cuts:
            warnings.append(f"Detected scene cut at {c_val:.{precision}f}s had no matching segment boundary within ±{tol:.2f}s tolerance.")
    summary = f"matched=[{', '.join(snaps)}] forced={forced} suppressed={suppressed} missed={len(warnings)}"
    return warnings, summary


def resolve_minimax_h3_preset_settings(
    preset: str | None = None,
    downstream_pictures: int = -1,
    downstream_videos: int = -1,
    downstream_audios: int = -1,
    audio_mode: str = "preset_default",
    min_sentences_per_segment: int = 0,
    max_sentences_per_segment: int = 0,
    detected_scene_cuts: Any = "",
    scene_cut_tolerance: float = 0.5,
    min_segments: int = 0,
    max_segments: int = 0,
    local_llm: bool = False,
) -> dict[str, Any]:
    """Resolve effective media bounds, envelope, retention mode, and audio rules strictly from preset authority + explicit overrides.

    Contract: required_standalone_videos / required_standalone_audios must stay wired into schema required+minItems, projected guidance, validator errors, and compiler backfill so <Video 1>/<Audio 1> are always declared in subject_definitions when required.
    """
    spec = get_minimax_h3_preset_spec(preset)
    raw_pics = int(downstream_pictures) if downstream_pictures is not None else -1
    raw_vids = int(downstream_videos) if downstream_videos is not None else -1
    raw_auds = int(downstream_audios) if downstream_audios is not None else -1
    raw_audio_mode = str(audio_mode or "preset_default").strip()

    partition = spec["partition_mode"]
    base_preset = str(spec.get("base_preset") or preset or "").strip()
    is_attr_transfer_preset = partition == "attr_transfer" or base_preset == "video_timeline_minimax_h3_ref2va_attribute_transfer"
    if partition in ("vlm_only", "vlm_only_audio_ok"):
        eff_pics: int | None = 0
    elif partition == "fl2va_1_or_2":
        eff_pics = 2 if raw_pics < 0 else max(1, raw_pics)
    elif is_attr_transfer_preset:
        eff_pics = max(1, raw_pics)
    else:
        eff_pics = None if raw_pics < 0 else max(0, raw_pics)

    video_scope = spec["video_scope"]
    requires_video_preset = is_attr_transfer_preset or partition == "mixed_video1_renumber"
    if video_scope == "forbid":
        eff_vids: int | None = 0
    elif requires_video_preset:
        eff_vids = max(1, raw_vids)
    else:
        eff_vids = None if raw_vids < 0 else max(0, raw_vids)

    audio_policy = spec["audio_policy"]
    if audio_policy == "forbid":
        eff_auds: int | None = 0
        eff_audio_mode = "none"
    elif audio_policy == "force_copy":
        eff_auds = 1 if raw_auds <= 0 else raw_auds
        eff_audio_mode = "audio_reuse"
    elif audio_policy == "force_timbre":
        eff_auds = 1 if raw_auds <= 0 else raw_auds
        eff_audio_mode = "audio_reference"
    else:
        if raw_audio_mode == "none":
            eff_auds = 0
            eff_audio_mode = "none"
        elif raw_audio_mode in ("audio_reuse", "audio_reference"):
            eff_audio_mode = raw_audio_mode
            if raw_auds < 0:
                eff_auds = None
            else:
                eff_auds = max(1, raw_auds)
        elif raw_auds == 0:
            eff_auds = 0
            eff_audio_mode = "none"
        else:
            eff_audio_mode = "flexible"
            eff_auds = raw_auds if raw_auds > 0 else None

    ret_mode = spec["ret_mode"]
    if ret_mode == "forbid":
        retention_schema_mode = "omit"
    elif ret_mode == "require":
        retention_schema_mode = "require"
    else:
        explicit_zero_all = eff_pics == 0 and eff_vids == 0 and eff_auds == 0
        explicit_positive = (eff_pics is not None and eff_pics > 0) or (eff_vids is not None and eff_vids > 0) or (eff_auds is not None and eff_auds > 0) or eff_audio_mode in ("audio_reuse", "audio_reference")
        if explicit_zero_all:
            retention_schema_mode = "omit"
        elif explicit_positive:
            retention_schema_mode = "require"
        else:
            retention_schema_mode = "optional"

    allowed_tasks = _resolve_allowed_task_types(spec, eff_pics, eff_vids, eff_auds, eff_audio_mode)
    required_tasks = _resolve_required_task_types(spec, eff_audio_mode)

    min_s = max(0, int(min_sentences_per_segment or 0))
    max_s = max(0, int(max_sentences_per_segment or 0))
    if min_s > 0 and max_s > 0 and max_s < min_s:
        max_s = min_s
    min_seg = max(0, int(min_segments or 0))
    max_seg = max(0, int(max_segments or 0))
    if min_seg > 0 and max_seg > 0 and max_seg < min_seg:
        max_seg = min_seg
    parsed_cuts = _parse_detected_scene_cuts(detected_scene_cuts)
    cut_tol = max(0.0, float(scene_cut_tolerance if scene_cut_tolerance is not None else 0.5))

    allowed_def_tags = set(spec["def_tags"])
    required_standalone_videos = 0
    if retention_schema_mode == "require" and "Video" in allowed_def_tags and video_scope != "retention_only" and (requires_video_preset or (isinstance(eff_vids, int) and eff_vids > 0)):
        required_standalone_videos = 1
    required_standalone_audios = 0
    if retention_schema_mode == "require" and "Audio" in allowed_def_tags and eff_audio_mode != "none":
        if eff_audio_mode in ("audio_reuse", "audio_reference") or (eff_pics == 0 and eff_vids == 0 and isinstance(eff_auds, int) and eff_auds > 0):
            required_standalone_audios = 1

    resolved = dict(spec)
    resolved.update({
        "declared_downstream_pictures": eff_pics,
        "declared_downstream_videos": eff_vids,
        "declared_downstream_audios": eff_auds,
        "audio_mode": eff_audio_mode,
        "retention_schema_mode": retention_schema_mode,
        "allowed_task_types": allowed_tasks,
        "required_task_types": required_tasks,
        "required_standalone_videos": required_standalone_videos,
        "required_standalone_audios": required_standalone_audios,
        "has_pics": eff_pics is None or eff_pics > 0,
        "has_vids": eff_vids is None or eff_vids > 0,
        "has_audios": eff_auds is None or eff_auds > 0,
        "min_sentences_per_segment": min_s,
        "max_sentences_per_segment": max_s,
        "visual_sentence_array_mode": bool(min_s > 0 or max_s > 0),
        "min_segments": min_seg,
        "max_segments": max_seg,
        "detected_scene_cuts": parsed_cuts,
        "scene_cut_tolerance": cut_tol,
        "local_llm": bool(local_llm),
    })
    return resolved


def _resolve_allowed_task_types(spec: dict[str, Any], eff_pics: int | None, eff_vids: int | None, eff_auds: int | None, eff_audio_mode: str) -> list[str]:
    mode = spec["summary_task_mode"]
    if mode in ("none", "forbid"):
        return []
    if mode == "fixed_keyframe":
        return ["keyframe completion"]
    if mode == "fixed_edit_no_audio":
        return ["video editing", "reference generation"]
    if mode == "fixed_edit_timbre":
        return ["video editing", "reference generation", "audio reference"]
    if mode == "fixed_edit_copy":
        return ["video editing", "reference generation", "audio reuse"]

    tasks = list(MINIMAX_H3_TASK_TYPES)
    if eff_pics == 0 or (mode == "dynamic_default_ref" and not spec.get("dual_role_pic1")):
        tasks = [t for t in tasks if t != "keyframe completion"]
    if eff_vids == 0:
        tasks = [t for t in tasks if t not in ("video editing", "video continuation")]
    if eff_auds == 0 or eff_audio_mode == "none":
        tasks = [t for t in tasks if t not in ("audio reuse", "audio reference")]
    elif eff_audio_mode == "audio_reuse":
        tasks = [t for t in tasks if t != "audio reference"]
    elif eff_audio_mode == "audio_reference":
        tasks = [t for t in tasks if t != "audio reuse"]
    if spec.get("summary_task_mode") == "dynamic_default_ref" and not spec.get("fl2va") and eff_vids == 0 and "reference generation" in tasks:
        tasks = ["reference generation"] + [t for t in tasks if t != "reference generation"]
    return tasks or ["reference generation"]


def _resolve_required_task_types(spec: dict[str, Any], eff_audio_mode: str) -> list[str]:
    mode = spec["summary_task_mode"]
    if mode == "fixed_keyframe":
        return ["keyframe completion"]
    if mode == "fixed_edit_no_audio":
        return ["video editing", "reference generation"]
    if mode == "fixed_edit_timbre":
        return ["video editing", "reference generation", "audio reference"]
    if mode == "fixed_edit_copy":
        return ["video editing", "reference generation", "audio reuse"]
    req: list[str] = []
    if eff_audio_mode == "audio_reuse":
        req.append("audio reuse")
    elif eff_audio_mode == "audio_reference":
        req.append("audio reference")
    return req


def build_minimax_h3_response_schema(
    preset: str | None = None,
    downstream_pictures: int = -1,
    downstream_videos: int = -1,
    downstream_audios: int = -1,
    audio_mode: str = "preset_default",
    min_sentences_per_segment: int = 0,
    max_sentences_per_segment: int = 0,
    detected_scene_cuts: Any = "",
    scene_cut_tolerance: float = 0.5,
    min_segments: int = 0,
    max_segments: int = 0,
) -> dict[str, Any]:
    """Build the exact Draft-7 JSON Schema (Gemini/Qwen proven keyword subset) matching the active MiniMax H3 preset."""
    resolved = resolve_minimax_h3_preset_settings(
        preset=preset,
        downstream_pictures=downstream_pictures,
        downstream_videos=downstream_videos,
        downstream_audios=downstream_audios,
        audio_mode=audio_mode,
        min_sentences_per_segment=min_sentences_per_segment,
        max_sentences_per_segment=max_sentences_per_segment,
        detected_scene_cuts=detected_scene_cuts,
        scene_cut_tolerance=scene_cut_tolerance,
        min_segments=min_segments,
        max_segments=max_segments,
    )

    root_props: dict[str, Any] = {}
    root_req: list[str] = []

    # 1. subjects + standalone_media (5-field and 6-field only; omitted completely on 3-field standalone_4 presets).
    if resolved["def_syntax"] != "none":
        subj_props: dict[str, Any] = {
            "id": {
                "type": "integer",
                "minimum": 1,
                "description": "Subject index N for '<Subject N>' (1, 2, ...)."
            },
            "description": {
                "type": "string",
                "description": "State an exhaustive static visual description of this final target subject using only its own visible traits. For any <Picture N> replacement subject, take all appearance and clothing state (or lack of clothing) strictly from <Picture N>. Forbidden: copying any appearance or clothing from the replaced <Video N> subject, or inventing garments absent from <Picture N>. Do not narrate timeline actions, motion, or replacement relationships. Do not define a replaced <Video N> subject. Do not write 'referenced from <Picture/Video N>' inside description."
            },
        }
        allow_pic_prov = resolved["retention_schema_mode"] != "omit" and resolved["has_pics"]
        allow_vid_prov = resolved["retention_schema_mode"] != "omit" and resolved["has_vids"] and resolved["video_scope"] != "retention_only"
        if allow_pic_prov or allow_vid_prov:
            subj_props["provenance_mode"] = {
                "type": "string",
                "enum": ["none", "referenced", "weakly_referenced"],
                "description": "Set 'none' when unreferenced, 'referenced' for ', referenced from <Picture/Video N>.' (including non-replaced subjects kept from <Video 1>), or 'weakly_referenced' for ', weakly referenced from <Picture/Video N>.'.",
            }
            if allow_pic_prov:
                subj_props["provenance_pictures"] = {
                    "type": "array",
                    "items": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "description": "Ordered <Picture N> IDs supplying full appearance and clothing state (or lack of clothing) for this subject, including replacements on <Video N> and turnarounds such as [1, 2]. Leave empty when not sourced from pictures.",
                }
            if allow_vid_prov:
                subj_props["provenance_videos"] = {
                    "type": "array",
                    "items": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "description": "Ordered <Video N> IDs supplying visual identity ONLY for non-replaced subjects kept from a source video, such as [1] for a kept <Video 1> bystander or partner. MUST be empty [] on any <Picture N>-sourced replacement subject.",
                }
        root_props["subjects"] = {
            "type": "array",
            "description": "Static reusable '<Subject N>' definitions (characters, creatures, objects, props, or environments/scenes, covering any entity assigned a <Subject N> label including user-requested scene/environment subjects).",
            "items": {
                "type": "object",
                "properties": subj_props,
                "required": ["id", "description"]
            },
        }
        root_req.append("subjects")

        keyframe_allowed = "keyframe completion" in resolved["allowed_task_types"]
        allowed_standalone = [tag for tag in resolved["def_tags"] if tag != "Subject"]
        if not resolved["has_pics"] or not keyframe_allowed:
            allowed_standalone = [t for t in allowed_standalone if t != "Picture"]
        if not resolved["has_vids"]:
            allowed_standalone = [t for t in allowed_standalone if t != "Video"]
        if not resolved["has_audios"]:
            allowed_standalone = [t for t in allowed_standalone if t != "Audio"]
        if resolved["retention_schema_mode"] != "omit" and allowed_standalone:
            req_video_count = int(resolved.get("required_standalone_videos") or 0)
            req_audio_count = int(resolved.get("required_standalone_audios") or 0)
            req_standalone_total = req_video_count + req_audio_count
            if keyframe_allowed:
                standalone_desc = "Standalone media role declarations in subject_definitions: include '<Video N>' whenever <Video N> is used downstream (declaring its editing source, motion/camera-only reference, or continuation source role), '<Audio N>' whenever <Audio N> is used downstream (copied soundtrack or vocal-timbre/style reference), and '<Picture N>' ONLY when acting as a concrete edit target or first/final/keyframe frame anchor. Never add a standalone Picture entry for pure subject-only pictures."
            else:
                standalone_desc = "Standalone media role declarations in subject_definitions: include '<Video N>' whenever <Video N> is used downstream (declaring its editing source, motion/camera-only reference, or continuation source role), '<Audio N>' whenever <Audio N> is used downstream (copied soundtrack or vocal-timbre/style reference). Never add a standalone Picture entry for pure subject-only pictures. Treat <Picture N> strictly as a subject or scene reference, never as a fixed first-frame or final-frame anchor."
            if req_standalone_total > 0:
                req_parts: list[str] = []
                if req_video_count > 0:
                    req_parts.append("a Video entry (media_type='Video', id=1) declaring '<Video 1>' as the source video")
                if req_audio_count > 0:
                    if resolved["audio_mode"] == "audio_reference":
                        req_parts.append("an Audio entry (media_type='Audio', id=1) declaring '<Audio 1>' as the vocal-timbre/audio-reference track reusing the target speaker's chronological timeline (Sx) ID (e.g. 'the vocal-timbre reference providing pitch, tone, and delivery style for <Subject 2> (S1).' when <Subject 2> speaks first)")
                    else:
                        req_parts.append("an Audio entry (media_type='Audio', id=1) declaring '<Audio 1>' as the reused soundtrack track")
                if keyframe_allowed:
                    standalone_desc = f"REQUIRED: Standalone media role declarations in subject_definitions. MUST include {' AND '.join(req_parts)}, plus any frame anchors. Never add a standalone Picture entry for pure subject-only pictures."
                else:
                    standalone_desc = f"REQUIRED: Standalone media role declarations in subject_definitions. MUST include {' AND '.join(req_parts)}. Never add a standalone Picture entry for pure subject-only pictures."
            standalone_schema: dict[str, Any] = {
                "type": "array",
                "description": standalone_desc,
                "items": {
                    "type": "object",
                    "properties": {
                        "media_type": {
                            "type": "string",
                            "enum": allowed_standalone,
                            "description": "Media namespace: Picture, Video, or Audio."
                        },
                        "id": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Existing 1-based media index N."
                        },
                        "declaration": {
                            "type": "string",
                            "description": "Role declaration text following the tag (e.g. 'the fixed first frame anchor at 00.00s.' or, for vocal-timbre audio references, reusing the target speaker's chronological timeline (Sx) ID such as 'the vocal-timbre reference providing pitch, tone, and delivery style for <Subject 2> (S1).' when <Subject 2> speaks first)."
                        },
                    },
                    "required": ["media_type", "id", "declaration"],
                },
            }
            if req_standalone_total > 0:
                standalone_schema["minItems"] = req_standalone_total
                root_req.append("standalone_media")
            root_props["standalone_media"] = standalone_schema

    # 2. summary (omitted on standalone_4).
    if resolved["summary_task_mode"] != "none":
        sum_props: dict[str, Any] = {}
        sum_req: list[str] = ["caption"]
        if resolved["summary_task_mode"] != "forbid":
            task_desc = "Ordered task tags from the closed MiniMax H3 allowlist (place 'video editing' first when combined)."
            if resolved["required_task_types"]:
                task_desc = f"Ordered task tags. Must include {resolved['required_task_types']} (place 'video editing' first when combined)."
            elif resolved["envelope"] == "any2va_5_or_6":
                if "keyframe completion" in resolved["allowed_task_types"]:
                    task_desc = "Ordered task tags. Default to ['reference generation'] for VLM-only visual seeds or storyboards, free <Picture N> subject/scene/style references, or motion/camera-only <Video N> references (UC-7). Use ['video editing', 'reference generation'] (placing 'video editing' FIRST, or ['video editing'] when no <Picture N> is used) whenever replacing a subject or editing content in a downstream <Video N>. Use ['keyframe completion'] or ['keyframe completion', 'reference generation'] only when <Picture N> locks a concrete first or final frame. Add 'video continuation' when extending past <Video N>. Add 'audio reuse' for a copied track or 'audio reference' for timbre/style guidance when <Audio N> is active."
                else:
                    task_desc = "Ordered task tags. Default to ['reference generation'] for VLM-only visual seeds or storyboards, free <Picture N> subject/scene/style references, or motion/camera-only <Video N> references (UC-7). Treat <Picture N> strictly as a subject or scene reference, never as a fixed first-frame or final-frame anchor. Use ['video editing', 'reference generation'] (placing 'video editing' FIRST, or ['video editing'] when no <Picture N> is used) whenever replacing a subject or editing content in a downstream <Video N>. Add 'video continuation' when extending past <Video N>. Add 'audio reuse' for a copied track or 'audio reference' for timbre/style guidance when <Audio N> is active."
            sum_props["task_types"] = {"type": "array", "description": task_desc, "items": {"type": "string", "enum": resolved["allowed_task_types"]}}
            sum_req.insert(0, "task_types")

        cap_desc = "Complete premise, main final subjects, and governing visual style without retelling timeline beats."
        if resolved["summary_edit_opener"] == "video_1":
            cap_desc = "Open with 'The target video is an edited version of <Video 1>...' followed by concrete target actions, setting, and visual style. Describe each <Picture N> replacement <Subject N> strictly by its <Picture N> appearance and clothing state (or lack of clothing). Forbidden: copying or inventing garments from a replaced <Video N> subject."
        elif resolved["summary_edit_opener"] == "video_n" and resolved["has_vids"]:
            cap_desc = "State the complete timeless premise, main final <Subject N> entities, setting, and governing visual style without timeline beats or pronouns. When 'video editing' is in task_types, open with 'The target video is an edited version of <Video 1> where...' (or <Video N>) stating the completed edit, using each <Picture N> replacement subject's exact appearance and clothing state (or lack of clothing). Forbidden: copying or inventing garments from a replaced <Video N> subject. Otherwise do not cite media tags in summary.caption."
        sum_props["caption"] = {"type": "string", "description": cap_desc}
        root_props["summary"] = {"type": "object", "description": "Global target-video summary.", "properties": sum_props, "required": sum_req}
        root_req.append("summary")

    # 3. retention_analysis (omitted on standalone_4/5; OPTIONAL on ANY2VA default; REQUIRED on FL2VA & REF2VA).
    if resolved["retention_schema_mode"] != "omit":
        keyframe_allowed = "keyframe completion" in resolved["allowed_task_types"]
        allowed_ret_targets = list(resolved["ret_tags"])
        if not resolved["has_pics"] or (not keyframe_allowed and resolved["envelope"] == "any2va_5_or_6"):
            allowed_ret_targets = [t for t in allowed_ret_targets if t != "Picture"]
        if not resolved["has_vids"]:
            allowed_ret_targets = [t for t in allowed_ret_targets if t != "Video"]
        if not resolved["has_audios"]:
            allowed_ret_targets = [t for t in allowed_ret_targets if t != "Audio"]
        if not allowed_ret_targets:
            allowed_ret_targets = ["Subject"]

        allowed_markers: list[str] = []
        if resolved["fl2va"] and not resolved["has_audios"]:
            allowed_markers = ["fully_preserved", "partially_preserved"]
        else:
            if any(t in allowed_ret_targets for t in ("Subject", "Picture", "Video")):
                allowed_markers.extend(MINIMAX_H3_VISUAL_RELATIONSHIP_MARKERS)
            if "Audio" in allowed_ret_targets:
                if resolved["audio_mode"] == "audio_reuse":
                    for m in ("fully_copy", "partially_copy"):
                        if m not in allowed_markers:
                            allowed_markers.append(m)
                elif resolved["audio_mode"] == "audio_reference":
                    for m in ("reference", "weak_reference"):
                        if m not in allowed_markers:
                            allowed_markers.append(m)
                else:
                    for m in MINIMAX_H3_AUDIO_RELATIONSHIP_MARKERS:
                        if m not in allowed_markers:
                            allowed_markers.append(m)
        if not allowed_markers:
            allowed_markers = list(MINIMAX_H3_RELATIONSHIP_MARKERS)

        ret_desc = "Media relationship tracking lines ('<Target N>: <marker> - <descriptor>')."
        if resolved["retention_schema_mode"] == "optional":
            ret_desc = "OPTIONAL: Omit or leave empty in default visual-seed mode when user request names no downstream media tags. Populate ONLY when user request explicitly activates downstream references or Variants."

        root_props["retention_analysis"] = {
            "type": "array",
            "description": ret_desc,
            "items": {
                "type": "object",
                "properties": {
                    "target_type": {
                        "type": "string",
                        "enum": allowed_ret_targets,
                        "description": "Entity namespace: Subject, Picture, Video, or Audio."
                    },
                    "target_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based entity index N."
                    },
                    "marker": {
                        "type": "string",
                        "enum": allowed_markers,
                        "description": "Visual targets use fully_preserved/partially_preserved/attribute_transfer/weak_reference, and Audio targets use fully_copy/partially_copy/reference/weak_reference. Mutual-exclusion rules: when replacing an existing subject in <Video N> ('video editing'), mark the replacement <Subject N> as 'attribute_transfer', when adding a new <Picture N> subject into <Video N>, mark it 'partially_preserved', and mark <Video N> as 'partially_preserved' (NEVER mark an edited <Video N> as 'fully_preserved'). When <Video N> supplies ONLY motion, camera, or choreography with zero retained source scene pixels, mark <Video N> as 'attribute_transfer' (naming the receiving <Subject N>) or 'weak_reference' (NEVER 'partially_preserved' or 'fully_preserved'). Mark <Video N> as 'fully_preserved' ONLY for unaltered video continuation."
                    },
                    "descriptor": {
                        "type": "string",
                        "description": "State a concise positive operational summary of retained, transferred, copied, or referenced traits. Wrap all media and subject tags in angle brackets (<Subject N>, <Picture N>, <Video N>, <Audio N>). Use strictly positive phrasing. Forbidden: 'without ...' negative caveats. For <Video N> edits, state that only the environment, lighting, camera, non-replaced subjects, and motion choreography persist across the full duration. For <Subject N> marked attribute_transfer, state that full appearance and clothing state (or lack of clothing) from <Picture N> replace the target subject in <Video N> identified by role and spatial position only. Forbidden: naming the replaced <Video N> subject's clothing."
                    },
                },
                "required": ["target_type", "target_id", "marker", "descriptor"],
            },
        }
        if resolved["retention_schema_mode"] == "require":
            root_req.append("retention_analysis")

    # 4. timeline (always required; supports optional hard cuts, multi-line speech, sounds, music).
    sx_order_clause = " Assign (S1), (S2), ... strictly in chronological order of first vocal event across timeline[*].speech_lines, independent of <Subject N> visual numbering (never match x to N arbitrarily. Write '<Subject 2> (S1)' if <Subject 2> vocalizes before <Subject 1>, keep each speaker's (Sx) stable across shots, and assign no (Sx) to silent subjects)."
    speaker_desc = "Speaker tag: '<Subject N> (Sx)', compound '<Subject N> (S1,S2)', descriptive 'voice_desc (Sx)', or '<Audio N>' only when a reused soundtrack has explicit spoken/sung vocals." + sx_order_clause
    if resolved["alias_policy"] == "relaxed":
        speaker_desc = "Speaker tag such as '(S1)' or '<Subject 2> (S1)'." + sx_order_clause
    elif resolved["single_subject_per_speech"]:
        speaker_desc = "Single speaking subject notation '<Subject N> (Sx)' (do not combine multiple <Subject N> per line)." + sx_order_clause

    speech_item_props: dict[str, Any] = {
        "speaker_alias": {
            "type": "string",
            "description": speaker_desc
        },
        "delivery_before": {
            "type": "string",
            "description": "Optional genuine vocal or acoustic delivery cue placed BEFORE '<d>' (only concrete cues like 'whispers softly', 'sings softly', 'off-screen voiceover', 'shouts'). Never emit generic emotion or speech-tag filler ('says with ...', 'asks in ...', 'in a ... voice') or put delivery notes inside spoken_content."
        },
        "language": {
            "type": "string",
            "description": "Spoken or sung language name inside '<d>[Language] ...</d>' (e.g. 'English', 'Japanese', 'Italian')."
        },
        "spoken_content": {
            "type": "string",
            "description": "Exact verbatim intelligible human-language spoken words or character-sung lyrics only (never put animal vocalizations or phonetic animal onomatopoeia like 'chirp', 'meow', 'squeak', 'bark', 'purr', or 'roar', music descriptions, non-verbal sounds, or silence placeholders here). Only emit speech in segments where that speaker actually speaks."
        },
        "post_dialogue_note": {
            "type": "string",
            "description": "Optional trailing note placed AFTER '</d>' (e.g. 'while <Subject 1> keeps lips closed.' for off-screen voiceover, '<scenetrans>', or '<cutoff>')."
        },
    }
    seg_props: dict[str, Any] = {
        "start_seconds": {
            "type": "number",
            "minimum": 0.0,
            "description": "Segment start timestamp in elapsed seconds (first segment starts at 0.0)."
        },
        "end_seconds": {
            "type": "number",
            "minimum": 0.0,
            "description": "Segment end timestamp in elapsed seconds (final segment matches requested duration)."
        },
    }
    if resolved["detected_scene_cuts"] != []:
        seg_props["is_hard_cut"] = {"type": "boolean", "description": "True ONLY when an instantaneous hard camera cut or discontinuous scene jump is completely certain after segment 1, or False/omitted on continuous camera motion. Segment count is unrelated to shot count. Never mark a cut merely because a new timeline segment starts."}
        seg_props["shot_number"] = {"type": "integer", "minimum": 1, "description": "Sequential shot index (1 on segment 1. Increment ONLY when is_hard_cut is True for a certain hard camera cut, and keep the same shot_number across contiguous segments in one continuous take)."}

    if resolved.get("envelope") == "standalone_4":
        visual_tail = ("especially across hard cuts. On the first segment where any <Subject N> appears, state the visible physical features, clothing or nudity, and accessories of <Subject N> directly, and keep them consistent across cuts. Do not introduce <Subject N> without visible appearance details or assume the video model sees any input media." + (" Forbidden: negative phrasing." if resolved["alias_policy"] == "relaxed" else " Forbidden: pronouns, 'both', possessive 's on <Subject N>, or negative phrasing."))
    else:
        visual_tail = ("especially across hard cuts and continuation segments after an input <Video N> ends. Anchor each <Subject N>'s exact <Picture N> appearance and clothing state (or lack of clothing) on first appearance and carry it through every <Video N> motion and [Shot N] cut. Take only pose, motion, timing, and spatial interaction from the replaced <Video N> subject. Forbidden: copying appearance or clothing from the replaced <Video N> subject, inventing garments absent from <Picture N>, pronouns, 'both', possessive 's on <Subject N>, or negative phrasing.")

    if resolved["visual_sentence_array_mode"]:
        visual_schema: dict[str, Any] = {
            "type": "array",
            "description": "Ordered list of chronological visual sentences for this segment (exactly one complete descriptive sentence per element, obeying this array's item count bounds and overriding any default preset sentence count) following the active preset's aliasing and framing-persistence rules. Explicitly cover subject actions, limb trajectories, active view movement (describe actual observed view movement whenever the view moves using only the matching allowed directional motion term without writing the words 'camera' or 'shot' in continuous non-cut segments. State only the active directional motion itself. Never state a destination angle, end framing, or reveal target, and never invent movement when the view is static), AND the surrounding environment, background terrain/architecture, atmosphere, and lighting across the segment, " + visual_tail,
            "items": {
                "type": "string",
                "description": "Exactly one complete chronological visual sentence for this segment ending with punctuation (never a multi-sentence paragraph, and no '[VISUAL]:' or '[Shot N]' wrappers)."
            },
        }
        if resolved["min_sentences_per_segment"] > 0:
            visual_schema["minItems"] = int(resolved["min_sentences_per_segment"])
        if resolved["max_sentences_per_segment"] > 0:
            visual_schema["maxItems"] = int(resolved["max_sentences_per_segment"])
    else:
        visual_schema = {"type": "string", "description": "Full multi-sentence chronological visual prose following the active preset's density, aliasing, and framing-persistence rules (never compress into a terse summary). Explicitly describe subject actions, limb trajectories, active view movement (describe actual observed view movement whenever the view moves using only the matching allowed directional motion term without writing the words 'camera' or 'shot' in continuous non-cut segments. State only the active directional motion itself. Never state a destination angle, end framing, or reveal target, and never invent movement when the view is static), AND the surrounding environment, background terrain/architecture, atmosphere, and lighting in EVERY segment, " + visual_tail}

    seg_music_desc = "Audible music cue in this interval (compiles to '[MUSIC]: ...' in the timeline). Populate on every segment where music, a song, or musical accompaniment is audible or requested. audio_channels.non_diegetic_music at the end of the prompt never replaces timeline[*].music, and speech_lines for singing never replaces it either. State the music directly without 'diegetic'/'non-diegetic' labels, and name '<Subject N>' only when physically playing. Omit when no music plays."
    seg_props.update({
        "visual": visual_schema,
        "speech_lines": {
            "type": "array",
            "description": "Optional intelligible human-language spoken dialogue or character-sung verbatim lyric lines in this interval (never put animal sounds or animal onomatopoeia like 'chirp', 'meow', 'squeak', or 'bark' here. Route all non-speaking animal vocalizations to sounds). Only emit speech in segments where that speaker actually speaks. Never repeat lines across segments or use artificial '...' ellipses. Omit or leave empty when silent.",
            "items": {
                "type": "object",
                "properties": speech_item_props,
                "required": ["speaker_alias", "language", "spoken_content"]
            },
        },
        "sounds": {
            "type": "string",
            "description": "Optional discrete noticeable in-frame physical impact, collision, animal/creature vocalization (chirps, meows, squeaks, barks, purrs, growls, roars), non-verbal burst, or acute action sound (no continuous room tone or music). Omit when none."
        },
        "music": {
            "type": "string",
            "description": seg_music_desc
        },
    })
    root_props["timeline"] = {
        "type": "array",
        "description": "Ordered contiguous chronological segments from 00.00s to exact requested duration with zero gaps or overlaps.",
        "items": {
            "type": "object",
            "properties": seg_props,
            "required": ["start_seconds", "end_seconds", "visual"]
        },
    }
    root_req.append("timeline")

    # 5. audio_channels (strictly overall_soundscape + non_diegetic_music; zero invented acoustic sub-objects).
    soundscape_desc = "Continuous English paragraph summarizing ambient room tone, environmental sound, physical action sounds, and nonverbal human or animal/creature sounds. Never include '<d>' tags. Use 'N/A' only on explicit silence."
    music_desc = "Closing summary of background score instrumentation, tempo, rhythm, and dynamics, or 'N/A' strictly when no background music exists. Does not replace per-segment timeline[*].music."
    if resolved["audio_mode"] == "audio_reuse":
        soundscape_desc = "Begin with '<Audio 1>' summarizing synchronized ambient room acoustics and physical action sounds across the duration."
        music_desc = "Begin with '<Audio 1>' summarizing the full copied music/soundtrack across the video (never 'N/A'). Also populate timeline[*].music on active segments."
    elif resolved["separate_audio1_override"]:
        soundscape_desc = "English summary of ambient/physical sound, OR exact literal 'Supplied by <Audio 1>.' when reference audio is supplied separately."
        music_desc = "English description of background score or 'N/A', OR exact literal 'No additional music requested.' when reference audio is supplied separately."
    music_schema: dict[str, Any] = {"type": "string", "description": music_desc}

    root_props["audio_channels"] = {
        "type": "object",
        "description": "Whole-video ambient soundscape and non-diegetic music fields.",
        "properties": {
            "overall_soundscape": {
                "type": "string",
                "description": soundscape_desc
            },
            "non_diegetic_music": music_schema
        },
        "required": ["overall_soundscape", "non_diegetic_music"],
    }
    root_req.append("audio_channels")

    return {"type": "object", "description": f"Structured MiniMax H3 response schema for preset '{resolved['base_preset']}' ({resolved['envelope']}).", "properties": root_props, "required": root_req}


def _build_minified_h3_skeleton(schema: dict[str, Any], resolved_config: dict[str, Any] | None = None) -> str:
    props = schema.get("properties", {})
    req = set(schema.get("required", []))
    skeleton: dict[str, Any] = {}
    if "subjects" in props:
        subj_ex: dict[str, Any] = {"id": 1, "description": "..."}
        subj_props = props["subjects"]["items"]["properties"]
        if "provenance_mode" in subj_props:
            subj_ex["provenance_mode"] = "none"
        if "provenance_pictures" in subj_props:
            subj_ex["provenance_pictures"] = []
        if "provenance_videos" in subj_props:
            subj_ex["provenance_videos"] = []
        skeleton["subjects"] = [subj_ex]
    if "standalone_media" in props:
        m_enum = props["standalone_media"]["items"]["properties"]["media_type"]["enum"]
        skeleton["standalone_media"] = [{"media_type": m_enum[0], "id": 1, "declaration": "..."}] if "standalone_media" in req else []
    if "summary" in props:
        sum_ex: dict[str, Any] = {}
        if "task_types" in props["summary"]["properties"]:
            t_enum = props["summary"]["properties"]["task_types"]["items"]["enum"]
            cfg = resolved_config or {}
            vids = cfg.get("declared_downstream_videos")
            pics = cfg.get("declared_downstream_pictures")
            if cfg.get("fl2va"):
                sum_ex["task_types"] = ["keyframe completion"]
            elif isinstance(vids, int) and vids > 0 and "video editing" in t_enum and "reference generation" in t_enum and pics != 0:
                sum_ex["task_types"] = ["video editing", "reference generation"]
            elif isinstance(vids, int) and vids > 0 and "video editing" in t_enum:
                sum_ex["task_types"] = ["video editing"]
            elif "reference generation" in t_enum:
                sum_ex["task_types"] = ["reference generation"]
            else:
                sum_ex["task_types"] = [t_enum[0]]
        sum_ex["caption"] = "..."
        skeleton["summary"] = sum_ex
    if "retention_analysis" in props:
        r_props = props["retention_analysis"]["items"]["properties"]
        ret_ex = {"target_type": r_props["target_type"]["enum"][0], "target_id": 1, "marker": r_props["marker"]["enum"][0], "descriptor": "..."}
        skeleton["retention_analysis"] = [ret_ex] if "retention_analysis" in req else []
    music_val = "N/A" if props["audio_channels"]["properties"]["non_diegetic_music"].get("enum") == ["N/A"] else "..."
    seg_schema_props = props["timeline"]["items"]["properties"]
    timeline_ex: dict[str, Any] = {"start_seconds": 0.0, "end_seconds": 2.5}
    if "shot_number" in seg_schema_props:
        timeline_ex["shot_number"] = 1
    timeline_ex["visual"] = ["..."] if seg_schema_props["visual"].get("type") == "array" else "..."
    if music_val != "N/A":
        timeline_ex["music"] = "..."
    skeleton["timeline"] = [timeline_ex]
    skeleton["audio_channels"] = {"overall_soundscape": "...", "non_diegetic_music": music_val}
    return json.dumps(skeleton, ensure_ascii=False, separators=(",", ":"))


def project_h3_instruction_for_json_schema(assembled_instruction: str, response_schema: dict[str, Any], resolved_config: dict[str, Any], query_block: str = "") -> str:
    """Place the JSON schema contract after the base preset (and before query_block) with footer guardrails after query_block, keeping Principle 1 at top and jailbreak outermost."""
    skeleton = _build_minified_h3_skeleton(response_schema, resolved_config)
    props = response_schema.get("properties", {})
    active_keys = list(props.keys())
    required_keys = list(response_schema.get("required", []))
    optional_keys = [k for k in active_keys if k not in required_keys]

    pics = resolved_config["declared_downstream_pictures"]
    vids = resolved_config["declared_downstream_videos"]
    auds = resolved_config["declared_downstream_audios"]
    audio_mode = resolved_config.get("audio_mode", "flexible")
    received_parts: list[str] = []
    excluded_parts: list[str] = []
    if pics == 0:
        excluded_parts.append("pictures (NO <Picture N> tags or definitions)")
    elif pics is not None:
        received_parts.append(f"up to {pics} picture(s) (<Picture 1>..<Picture {pics}>)" if pics > 1 else "up to 1 picture (<Picture 1>)")
    else:
        received_parts.append("pictures (<Picture N> when provided)")
    if vids == 0:
        excluded_parts.append("videos (NO <Video N> tags or definitions)")
    elif vids is not None:
        received_parts.append(f"up to {vids} video(s) (<Video 1>..<Video {vids}>)" if vids > 1 else "1 video (<Video 1>)")
    else:
        received_parts.append("videos (<Video N> when provided)")
    if auds == 0 or audio_mode == "none":
        excluded_parts.append("audio tracks (NO <Audio N> tags or <Audio N> definitions anywhere)")
    elif auds is not None:
        role_note = " as reused soundtrack" if audio_mode == "audio_reuse" else (" as voice-timbre reference" if audio_mode == "audio_reference" else "")
        received_parts.append(f"up to {auds} audio track(s) (<Audio 1>..<Audio {auds}>{role_note})" if auds > 1 else f"1 audio track (<Audio 1>{role_note})")
    else:
        received_parts.append("audio tracks (<Audio N> when provided)")

    media_availability_lines: list[str] = ["Downstream Video Model Media Availability (Overrides Conflicting Preset or system_query Tag Requests):"]
    if received_parts:
        media_availability_lines.append(f"- The downstream video model RECEIVES: {'; '.join(received_parts)}.")
    if excluded_parts:
        media_availability_lines.append(f"- The downstream video model DOES NOT RECEIVE: {'; '.join(excluded_parts)}. Never invent or emit tags for media the video model does not receive, even if `system_query` or the base preset mentions them.")
    if "subjects" in active_keys:
        media_availability_lines.append("- Never place `<Picture N>`, `<Video N>`, or `<Audio N>` declarations inside `subjects`; `subjects` is strictly for visual `<Subject N>` characters/objects, and any permitted media declarations belong in `standalone_media`. A subject-reference `<Picture N>` goes ONLY in `subjects[].provenance_pictures` and is tracked ONLY under `target_type='Subject'` in `retention_analysis` (never in `standalone_media` and never as a duplicate `target_type='Picture'` row).")

    min_seg = int(resolved_config.get("min_segments") or 0)
    max_seg = int(resolved_config.get("max_segments") or 0)
    seg_count_note = ""
    if min_seg > 0 or max_seg > 0:
        if min_seg > 0 and max_seg > 0:
            seg_bound_desc = f"{min_seg} to {max_seg}" if min_seg != max_seg else f"exactly {min_seg}"
        elif min_seg > 0:
            seg_bound_desc = f"at least {min_seg}"
        else:
            seg_bound_desc = f"at most {max_seg}"
        seg_count_note = (f"- Timeline segment count: the `timeline` array must contain {seg_bound_desc} contiguous chronological segment(s) covering 00.00s through the exact requested duration, overriding any open-ended grouping limit; give every segment a non-empty `visual` description and valid `start_seconds < end_seconds` rather than repeating or stubbing entries.")

    top_header_lines = [
        "## Structured JSON Output Contract (Highest Priority - Overrides Plain-Text Formatting Only)",
        "Follow EVERY visual, motion, identity, replacement, variant, dialogue, sound, and media-ownership rule in the preset and user request below, but serialize your final response ONLY as ONE valid JSON object matching the active response schema.",
        f"Active JSON shape (required keys {json.dumps(required_keys)}, optional keys {json.dumps(optional_keys)}):",
        skeleton,
        *media_availability_lines,
    ]
    if seg_count_note:
        top_header_lines.append(seg_count_note)
    animal_routing_note = " Natural animal vocalizations and phonetic animal onomatopoeia ('chirp', 'meow', 'squeak', 'bark', 'purr', 'roar') are never dialogue. Route them strictly to `timeline[*].sounds` or `audio_channels.overall_soundscape`, never `speech_lines` (unless an anthropomorphic character speaks actual human-language words)."
    speaker_order_note = " Only emit speech in segments where that speaker actually speaks. Number speaker IDs `(S1)`, `(S2)`, ... strictly in chronological order of first vocal event across `timeline[*].speech_lines`, completely independent of `<Subject N>` visual numbering (never copy `N` into `Sx` arbitrarily. If `<Subject 2>` speaks first, use `'<Subject 2> (S1)'` and later `'<Subject 1> (S2)'`; silent subjects receive no `(Sx)`)."
    top_header_lines.append("Do NOT output raw plain-text section headers (`subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `integrated_multimodal_description:`, `Timeline:`, `[VISUAL]:`, `[SPEECH]:`, `[SOUNDS]:`, `[MUSIC]:`) or markdown code fences outside JSON; the downstream compiler renders those exact MiniMax H3 tags deterministically from the JSON fields. Whenever the preset, `system_query`, `user_query`, or user prompt calls for `[SOUNDS]` or `[MUSIC]` in the timeline, populate `timeline[*].sounds` or `timeline[*].music` on the active segments so those tags render; populate `timeline[*].speech_lines` ONLY when spoken dialogue or character singing actually exists in the source media or is explicitly requested in `user_query` / the user prompt (never emit unrequested dialogue merely because the preset or `system_query` defines `[SPEECH]` formatting rules, and omit `speech_lines` completely when silent)." + animal_routing_note + speaker_order_note)
    top_header = "\n".join(top_header_lines)

    mapping_lines = [
        "## Final JSON Field Mapping & Active Preset Guardrails",
        "- Plain-text section instructions in the preset or query presets map strictly to these exact JSON keys and enums:",
        "- Always wrap subject and media identifiers in literal angle brackets (<Subject N>, <Picture N>, <Video N>, <Audio N>) everywhere they appear; never omit < and > or write bare Subject N, Picture N, Video N, or Audio N.",
    ]
    if "subjects" in active_keys:
        subj_props = props["subjects"]["items"]["properties"]
        if "provenance_mode" in subj_props:
            pm_enum = subj_props["provenance_mode"]["enum"]
            prov_fields = [f"\"provenance_mode\":{json.dumps(pm_enum)}"]
            if "provenance_pictures" in subj_props:
                prov_fields.append("\"provenance_pictures\":[int]")
            if "provenance_videos" in subj_props:
                prov_fields.append("\"provenance_videos\":[int]")
            mapping_lines.append(f"  - `subject_definitions:` `<Subject N>` entries -> `subjects` items: `{{\"id\":int,\"description\":str,{','.join(prov_fields)}}}` (set `provenance_videos` for non-replaced subjects kept from `<Video N>` and `provenance_pictures` for subjects sourced from `<Picture N>`). Always write bare `<Subject N>` tags in prose, never wrapped in parentheses.")
        else:
            mapping_lines.append("  - `subject_definitions:` `<Subject N>` entries -> `subjects` items: `{\"id\":int,\"description\":str}`. Always write bare `<Subject N>` tags in prose, never wrapped in parentheses.")
    if "standalone_media" in active_keys:
        sm_enum = props["standalone_media"]["items"]["properties"]["media_type"]["enum"]
        sm_line = f"  - `subject_definitions:` standalone media lines -> `standalone_media` items: `{{\"media_type\":{json.dumps(sm_enum)},\"id\":int,\"declaration\":str}}`."
        req_sm_notes: list[str] = []
        if int(resolved_config.get("required_standalone_videos") or 0) > 0:
            req_sm_notes.append("`{\"media_type\":\"Video\",\"id\":1,\"declaration\":\"...\"}` declaring `<Video 1>` source video")
        if int(resolved_config.get("required_standalone_audios") or 0) > 0:
            if resolved_config.get("audio_mode") == "audio_reference":
                req_sm_notes.append("`{\"media_type\":\"Audio\",\"id\":1,\"declaration\":\"...\"}` declaring `<Audio 1>` vocal-timbre/audio-reference role")
            else:
                req_sm_notes.append("`{\"media_type\":\"Audio\",\"id\":1,\"declaration\":\"...\"}` declaring `<Audio 1>` reused soundtrack role")
        if req_sm_notes:
            sm_line += f" REQUIRED: MUST include {' AND '.join(req_sm_notes)} in `subject_definitions:`."
        mapping_lines.append(sm_line)
    if "summary" in active_keys:
        if "task_types" in props["summary"]["properties"]:
            tt_enum = props["summary"]["properties"]["task_types"]["items"]["enum"]
            tt_note = " Use `['reference generation']` when all `<Picture N>` inputs are subject, scene, or style references. Use `'keyframe completion'` ONLY when a `<Picture N>` is explicitly locked as frame 0 or the final frame." if resolved_config.get("summary_task_mode") == "dynamic_default_ref" and "keyframe completion" in tt_enum and "reference generation" in tt_enum else ""
            mapping_lines.append(f"  - `summary:` -> `summary.task_types` (subset of {json.dumps(tt_enum)}, putting `'video editing'` first when present) + `summary.caption` (prose only, without repeating `[...]` brackets).{tt_note}")
        else:
            mapping_lines.append("  - `summary:` -> `summary.caption` (prose only, no task-type brackets).")
    if "retention_analysis" in active_keys:
        ret_props = props["retention_analysis"]["items"]["properties"]
        rt_enum = ret_props["target_type"]["enum"]
        rm_enum = ret_props["marker"]["enum"]
        if resolved_config["retention_schema_mode"] == "optional":
            mapping_lines.append(f"  - `retention_analysis:` (CONDITIONAL) -> leave `retention_analysis` and `standalone_media` empty (`[]`) unless the user request explicitly names downstream media tags or Variants. When active, each item uses `{{\"target_type\":{json.dumps(rt_enum)},\"target_id\":int,\"marker\":{json.dumps(rm_enum)},\"descriptor\":str}}`.")
        else:
            mapping_lines.append(f"  - `retention_analysis:` -> `retention_analysis` items: `{{\"target_type\":{json.dumps(rt_enum)},\"target_id\":int,\"marker\":{json.dumps(rm_enum)},\"descriptor\":str}}`.")
        if "Subject" in rt_enum and "subjects" in active_keys:
            mapping_lines.append("  - Subject-reference `<Picture N>` tracking: bind subject-reference `<Picture N>` ONLY in `subjects[].provenance_pictures` and track it ONLY under `target_type='Subject'` in `retention_analysis` (never in `standalone_media` and never as a duplicate `target_type='Picture'` row).")
        if "attribute_transfer" in rm_enum:
            mapping_lines.append("  - `attribute_transfer` target binding: for every `<Subject N>: attribute_transfer` entry (already defined from `<Picture N>` in `subjects`), `descriptor` MUST refer to `<Subject N>` and uniquely identify the target subject in `<Video N>` being replaced (stating its distinguishing visual traits, role, and spatial position from `<Video N>`), while keeping superseded target-subject traits out of `subjects`, `summary`, and `timeline`.")
    seg_schema_props = props["timeline"]["items"]["properties"]
    visual_is_array = seg_schema_props["visual"].get("type") == "array"
    has_shot_fields = "shot_number" in seg_schema_props
    shot_mapping = "\"is_hard_cut\":bool(opt),\"shot_number\":int(opt)," if has_shot_fields else ""
    visual_mapping = "\"visual\":[str]" if visual_is_array else "\"visual\":str"
    timeline_channels_note = "  - Timeline `[MUSIC]` / `[SOUNDS]` & conditional `[SPEECH]`: honor preset, `system_query`, `user_query`, and user prompt cues for `timeline[*].music` and `timeline[*].sounds` on active segments, and populate `timeline[*].speech_lines` ONLY when spoken dialogue or character singing actually exists in the source media or is explicitly requested in `user_query` / the user prompt (otherwise omit `speech_lines`). Neither `audio_channels.non_diegetic_music` nor `speech_lines` replaces `timeline[*].music` when music or song accompaniment is active." + animal_routing_note + speaker_order_note
    mapping_lines.extend([
        f"  - `Timeline:` -> `timeline` items: `{{\"start_seconds\":num,\"end_seconds\":num,{shot_mapping}{visual_mapping},\"speech_lines\":[{{\"speaker_alias\":str,\"delivery_before\":str(opt),\"language\":str,\"spoken_content\":str,\"post_dialogue_note\":str(opt)}}](opt),\"sounds\":str(opt),\"music\":str(opt)}}` (omit `[VISUAL]:`/`[Shot N]`/`[SPEECH]:`/`<d>...</d>`/`[SOUNDS]:`/`[MUSIC]:` wrappers inside string values).",
        timeline_channels_note,
        "  - `overall_soundscape:` & `non_diegetic_music:` -> `audio_channels`: `{\"overall_soundscape\":str,\"non_diegetic_music\":str}`.",
        (f"- Visual & subject continuity: keep full descriptive detail {'across each segment `timeline[*].visual` list' if visual_is_array else 'inside every `timeline[*].visual` entry (do not compress into terse summaries)'}. On the first segment where any `<Subject N>` appears, state the visible physical features, clothing or nudity, and accessories of `<Subject N>` directly, and describe the surrounding setting, background elements, atmosphere, and lighting in EVERY segment and across cuts." if str(resolved_config.get("envelope") or "") == "standalone_4" else f"- Visual & environment continuity: keep full descriptive detail {'across each segment `timeline[*].visual` list' if visual_is_array else 'inside every `timeline[*].visual` entry (do not compress into terse summaries)'}, explicitly describing the surrounding setting, background elements, atmosphere, and lighting in EVERY segment, especially after an input `<Video N>` ends or across cuts, so a subject `<Picture N>` background never takes over the scene."),
    ])
    if visual_is_array:
        min_s = int(resolved_config.get("min_sentences_per_segment") or 0)
        max_s = int(resolved_config.get("max_sentences_per_segment") or 0)
        if min_s > 0 and max_s > 0:
            bound_desc = f"{min_s} to {max_s}" if min_s != max_s else f"exactly {min_s}"
        elif min_s > 0:
            bound_desc = f"at least {min_s}"
        else:
            bound_desc = f"at most {max_s}"
        mapping_lines.append(f"- Visual sentence list: each `timeline[*].visual` array must contain {bound_desc} chronological visual sentence(s), overriding any default preset sentence-count rule. Put exactly one complete sentence in each array element. Do not pack multi-sentence paragraphs into one element, and omit `[VISUAL]:` or `[Shot N]` wrappers.")
    if seg_count_note:
        mapping_lines.append(seg_count_note)
    detected_cuts = resolved_config.get("detected_scene_cuts")
    if detected_cuts == []:
        mapping_lines.append("- Continuous single-shot clip: zero scene cuts were detected in this clip (`[Shot 1]` only across all segments. Do not invent hard cuts or `[Shot 2+]` tags). When the view moves, describe only the actual observed directional motion using the matching allowed motion term directly in `timeline[*].visual` without writing the words 'camera' or 'shot' and without stating a destination angle, end framing, or reveal target (do not invent movement when the view is static).")
    elif isinstance(detected_cuts, list) and detected_cuts:
        cut_labels = ", ".join(f"{float(c):.2f}s" for c in detected_cuts)
        mapping_lines.append(f"- Detected scene-cut timestamps: align segment boundaries and hard-cut transitions (`is_hard_cut: true` + incremented `shot_number`) near [{cut_labels}], and keep all other segment transitions continuous (`is_hard_cut: false`). In continuous non-cut segments, describe actual observed view movement using only the matching allowed directional motion term without writing the words 'camera' or 'shot' and without stating a destination angle, end framing, or reveal target (do not invent movement when the view is static).")
    else:
        mapping_lines.append("- Shot-cut discipline: segment count is unrelated to shot count. Leave `is_hard_cut` false/omitted and do not increment `shot_number` unless an instantaneous hard camera cut is completely certain. In continuous non-cut segments, describe actual observed view movement using only the matching allowed directional motion term without writing the words 'camera' or 'shot' and without stating a destination angle, end framing, or reveal target (do not invent movement when the view is static).")

    bounds_notes: list[str] = []
    pics = resolved_config["declared_downstream_pictures"]
    vids = resolved_config["declared_downstream_videos"]
    auds = resolved_config["declared_downstream_audios"]
    if pics == 0:
        bounds_notes.append("NO <Picture N> tags allowed")
    elif pics is not None:
        bounds_notes.append(f"at most {pics} pictures (IDs 1..{pics})" if pics > 1 else "at most 1 picture (<Picture 1>)")
    if vids == 0:
        bounds_notes.append("NO <Video N> tags allowed")
    elif vids is not None:
        if int(resolved_config.get("required_standalone_videos") or 0) > 0:
            bounds_notes.append(f"at least 1 and at most {vids} videos (IDs 1..{vids}, <Video 1> MUST be declared in standalone_media and retention_analysis)" if vids > 1 else "1 required video (<Video 1>, MUST be declared in standalone_media and retention_analysis)")
        else:
            bounds_notes.append(f"at most {vids} videos (IDs 1..{vids})" if vids > 1 else "at most 1 video (<Video 1>)")
    if auds == 0:
        bounds_notes.append("NO <Audio N> tags allowed")
    elif auds is not None:
        if int(resolved_config.get("required_standalone_audios") or 0) > 0:
            bounds_notes.append(f"at least 1 and at most {auds} audios (IDs 1..{auds}, <Audio 1> MUST be declared in standalone_media and retention_analysis)" if auds > 1 else "1 required audio (<Audio 1>, MUST be declared in standalone_media and retention_analysis)")
        else:
            bounds_notes.append(f"at most {auds} audios (IDs 1..{auds})" if auds > 1 else "at most 1 audio (<Audio 1>)")
    if bounds_notes:
        mapping_lines.append(f"- Declared media tag limits: {', '.join(bounds_notes)}.")
    mapping_lines.extend(media_availability_lines)
    if resolved_config["video_scope"] == "retention_only":
        mapping_lines.append("- `<Video N>` visibility: allowed ONLY inside `retention_analysis` (never in `subjects`, `standalone_media`, `summary`, or `timeline`).")
    elif resolved_config["video_scope"] == "no_timeline":
        mapping_lines.append("- `<Video N>` visibility: never cite `<Video N>` inside `timeline`.")
    if resolved_config["fl2va"] and pics == 1:
        mapping_lines.append("- FL2VA 1-image mode: `<Picture 1>` only. Never invent `<Picture 2>`.")
    if resolved_config["separate_audio1_override"]:
        mapping_lines.append("- Supplied-audio override: when the user request states reference audio is supplied separately, omit `speech_lines` and `sounds` unless explicitly added/changed, set `audio_channels.overall_soundscape` to `'Supplied by <Audio 1>.'` and `audio_channels.non_diegetic_music` to `'No additional music requested.'`.")
    if resolved_config.get("in_place_replacement") and resolved_config.get("has_vids"):
        mapping_lines.append("- Downstream `<Video N>` vs VLM-only In-Place Replacement: VLM-only In-Place Replacement applies ONLY when no downstream `<Video N>` tag is referenced. Whenever the request names or edits downstream `<Video N>`, declare `<Video N>` in `standalone_media`, put `'video editing'` first in `summary.task_types`, and open `summary.caption` with `'The target video is an edited version of <Video 1>...'`. Track `<Picture N>` subjects (`provenance_pictures` only, `provenance_videos: []`), use 'attribute_transfer' for replaced subjects and 'partially_preserved' for added subjects, alongside `<Video 1>: partially_preserved` (or `<Video 1>: attribute_transfer` with `['reference generation']` for motion-only transfer with zero `<Video 1>` scene pixels, and NEVER `<Video 1>: fully_preserved` when edited). Isolate non-replaced `<Video 1>` subjects as their own `<Subject N>` (`provenance_videos: [1]`) (if any actually speak or sing in `<Video 1>` or by explicit user request, attribute their `speech_lines` strictly to their own `<Subject N> (Sx)`; otherwise omit `speech_lines`), numbering `(Sx)` strictly by chronological first vocal event rather than matching `<Subject N>`, and re-anchor `<Picture N>` visual and garment traits positively across `timeline[*].visual`.")
    if resolved_config.get("dual_role_pic1") and resolved_config.get("has_pics"):
        mapping_lines.append("- Dual-role `<Picture 1>` + turnaround `<Picture 2..K>`: when `<Picture 1>` is assigned as a fixed first-frame anchor alongside `<Picture 2..K>` subject turnaround images, include `<Picture 1>` in `standalone_media` (`<Picture 1>: fully_preserved` in `retention_analysis`) AND list `[1, 2, ...]` in `<Subject 1>`'s `provenance_pictures` with `['keyframe completion', 'reference generation']`.")

    alias_policy = resolved_config.get("alias_policy", "relaxed")
    if alias_policy in ("strict_ext", "strict_compact"):
        banned_terms = "he, she, him, her, his, their, theirs, they, them, both, the subjects, the couple, the pair" if alias_policy == "strict_ext" else "he, she, him, her, his, their, they, them, both, the subjects, the couple"
        mapping_lines.append(f"- Subject aliasing ({alias_policy}): State exact `<Subject N>` tags in `summary` and `timeline[*].visual`. Forbidden in `summary` and `timeline[*].visual`: {banned_terms}. Pronouns remain allowed inside `speech_lines` dialogue. Never attach possessive `'s` or suffixes directly to `<Subject N>` (write `of <Subject 1>`, not `<Subject 1>'s`).")
    elif "subjects" in active_keys:
        mapping_lines.append("- Subject tags: Never attach possessive `'s` or suffixes directly to `<Subject N>` (write `of <Subject 1>`, not `<Subject 1>'s`).")

    mapping_lines.append(f"Return ONLY valid JSON matching: {skeleton}")
    footer = "\n".join(mapping_lines)

    parts: list[str] = []
    if assembled_instruction:
        parts.append(assembled_instruction.rstrip("\n") if assembled_instruction.endswith("\n\n") else assembled_instruction)
    parts.append(top_header)
    if query_block:
        parts.append(query_block)
    parts.append(footer)
    sep = "\n\n"
    out = ""
    for part in parts:
        if not out:
            out = part
        elif out.endswith("\n") or part.startswith("\n"):
            out = out + ("\n" if not out.endswith("\n\n") and not part.startswith("\n\n") else "") + part
        else:
            out = out + sep + part
    return out


def _extract_h3_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse one JSON object from raw VLM output using the shared JSON repair helper."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("vlm_json is empty; expected a JSON object matching the MiniMax H3 response schema.")

    parsed, ok, error_detail, diagnostics = parse_llm_json(raw_text, expect_array=False, allow_alt_root=False, repair=True, allow_truncated=False)
    if not ok:
        if error_detail == "empty":
            raise ValueError("vlm_json is empty; expected a JSON object matching the MiniMax H3 response schema.")
        if error_detail == "no_json":
            raise ValueError("vlm_json does not contain a JSON object.")
        raise ValueError(f"vlm_json contains invalid JSON: {error_detail}.")
    for note in diagnostics:
        if note.startswith("Repaired JSON syntax"):
            logging.warning("[MiniMax H3 JSON] %s", note)
    if not isinstance(parsed, dict):
        raise ValueError("vlm_json must decode to a JSON object.")
    return parsed


def find_undeclared_h3_tags(text: str, config: dict[str, Any] | None) -> list[str]:
    """Return deduplicated downstream media tags violating declared bounds (always rejects <= 0; None bound = flexible >= 1)."""
    if not config or not text:
        return []

    raw_pics = config.get("declared_downstream_pictures")
    raw_vids = config.get("declared_downstream_videos")
    raw_auds = config.get("declared_downstream_audios")

    bounds: dict[str, int | None] = {
        "Picture": None if raw_pics is None else max(0, int(raw_pics)),
        "Video": None if raw_vids is None else max(0, int(raw_vids)),
        "Audio": None if raw_auds is None else max(0, int(raw_auds)),
    }
    invalid: list[str] = []
    for kind, raw_num in _H3_MEDIA_TAG_RE.findall(text):
        num = int(raw_num)
        max_bound = bounds[kind]
        if num < 1 or (max_bound is not None and num > max_bound):
            tag = f"<{kind} {num}>"
            if tag not in invalid:
                invalid.append(tag)
    return invalid


def _is_h3_placeholder(value: Any) -> bool:
    if value is None:
        return True
    cleaned = str(value).strip().lower()
    return cleaned in _H3_PLACEHOLDER_VALUES


def _safe_positive_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
        return parsed if parsed >= 1 else default
    except (TypeError, ValueError):
        m = _H3_FIRST_INT_RE.search(str(value))
        if m:
            parsed = int(m.group(0))
            return parsed if parsed >= 1 else default
        return default


def _format_media_provenance_list(pic_ids: list[int] | None = None, vid_ids: list[int] | None = None) -> str:
    tags = [f"<Picture {int(pid)}>" for pid in (pic_ids or []) if int(pid) >= 1]
    tags.extend(f"<Video {int(vid)}>" for vid in (vid_ids or []) if int(vid) >= 1)
    if not tags:
        return ""
    if len(tags) == 1:
        return tags[0]
    if len(tags) == 2:
        return f"{tags[0]} and {tags[1]}"
    return ", ".join(tags[:-1]) + f", and {tags[-1]}"


_H3_LEADING_ARTICLE_RE = re.compile(r"^(?:(An?)(\s+(?=[A-Za-z0-9]))|(The)(\s+(?=[a-z0-9])))")


def _lowercase_leading_article(text: str) -> str:
    return _H3_LEADING_ARTICLE_RE.sub(lambda m: (m.group(1) or m.group(3)).lower() + (m.group(2) or m.group(4)), text, count=1)


_TRAILING_PROVENANCE_RE = re.compile(
    r"(?:,\s*|\s+)(?:weakly\s+)?referenced\s+from\s+(?:<?(?:Picture|Video)\s+\d+>?(?:\s*(?:,|and)\s*<?(?:Picture|Video)\s+\d+>?)*)\s*\.?$",
    re.IGNORECASE,
)

_H3_LEADING_LABEL_PREFIX_RE = re.compile(r"^([A-Za-z0-9'_-]+(?:\s+[A-Za-z0-9'_-]+){0,3})\s+(?=(?:is|are)\s+)", re.IGNORECASE)
_H3_LABEL_CLAUSE_GUARD_RE = re.compile(
    r"^(?:an?\s+)|\b(?:who|whom|whose|which|that|where|when|while|and|or|but|with|without|in|on|at|by|for|from|to|of|into|onto|near|beside|behind|under|over|above|below|between|through|across|around|during|before|after|against|towards?|wearing|holding|carrying|standing|sitting|walking|running|smiling|looking|talking|speaking|playing|leaning|kneeling|lying|crouching|pointing|waving|reaching|facing|turning|dancing|singing|eating|drinking|reading|writing|driving|riding|flying|swimming|jumping|climbing|falling|staring|glancing|gazing|laughing|crying|shouting|whispering|dressed|seated|positioned|located)\b",
    re.IGNORECASE,
)


def _strip_redundant_subject_label_prefix(desc: str, name: str = "") -> str:
    clean_name = name.strip()
    if clean_name:
        m_name = re.match(rf"^{re.escape(clean_name)}\s+(?=(?:is|are)\s+)", desc, re.IGNORECASE)
        if m_name:
            return desc[m_name.end():].lstrip()
    m_label = _H3_LEADING_LABEL_PREFIX_RE.match(desc)
    if m_label and not _H3_LABEL_CLAUSE_GUARD_RE.search(m_label.group(1)):
        return desc[m_label.end():].lstrip()
    return desc


_H3_RETENTION_MARKERS_RE_ALT = "fully_preserved|partially_preserved|attribute_transfer|weak_reference|fully_copy|partially_copy|reference"


def _strip_redundant_retention_prefix(descriptor: str, target: str = "", marker: str = "") -> str:
    """Strip echoed leading '<Target N>: <marker> -', '<Target N>:', or '<marker> -' prefixes."""
    text = descriptor.strip()
    if not text:
        return ""
    clean_target = target.strip()
    clean_marker = marker.strip()
    m_tag = re.match(r"^<?\s*(Subject|Picture|Video|Audio)\s+(\d+)\s*>?$", clean_target, re.IGNORECASE)
    if m_tag:
        t_kind, t_id = m_tag.group(1), m_tag.group(2)
        target_pat = rf"(?:<\s*{re.escape(t_kind)}\s+{t_id}\s*>|\b{re.escape(t_kind)}\s+{t_id}\b)"
    elif clean_target:
        target_pat = re.escape(clean_target)
    else:
        target_pat = ""
    marker_pat = rf"(?:{re.escape(clean_marker)}|{_H3_RETENTION_MARKERS_RE_ALT})" if clean_marker else _H3_RETENTION_MARKERS_RE_ALT

    while text:
        updated = text
        if target_pat:
            updated = re.sub(rf"^{target_pat}\s*:\s*{marker_pat}(?:\s*[-–—:]\s*|\s*$)", "", updated, count=1, flags=re.IGNORECASE).strip()
            if updated == text:
                updated = re.sub(rf"^{target_pat}\s*:\s*", "", updated, count=1, flags=re.IGNORECASE).strip()
        if updated == text and clean_marker:
            updated = re.sub(rf"^{re.escape(clean_marker)}\s*[-–—:]\s*", "", updated, count=1, flags=re.IGNORECASE).strip()
        if updated == text:
            break
        text = updated
    return text


def _dedupe_retention_line(line: str) -> str:
    m_head = re.match(r"^\s*(<[^>\n]+>|\b(?:Subject|Picture|Video|Audio)\s+\d+)\s*:\s*([a-z_]+)\s*-\s*(.+?)\s*$", line, re.IGNORECASE)
    if not m_head:
        return line.strip()
    raw_target, marker, body = m_head.group(1).strip(), m_head.group(2).strip(), m_head.group(3).strip()
    m_tag = re.match(r"^<?\s*(Subject|Picture|Video|Audio)\s+(\d+)\s*>?$", raw_target, re.IGNORECASE)
    target = f"<{m_tag.group(1).capitalize()} {m_tag.group(2)}>" if m_tag else raw_target
    cleaned_body = _strip_redundant_retention_prefix(body, target=target, marker=marker)
    return f"{target}: {marker} - {cleaned_body}" if cleaned_body else f"{target}: {marker}"


def _format_subject_line(subj_id: int, description: str, def_syntax: str, provenance_mode: str | None = None, provenance_pictures: list[int] | None = None, raw_provenance: str = "", provenance_videos: list[int] | None = None, name: str = "") -> str:
    tag = f"<Subject {subj_id}>"
    desc = re.sub(r"^<Subject\s+\d+>\s*:?\s*", "", description.strip(), flags=re.IGNORECASE).strip()
    if provenance_mode != "none" and (provenance_pictures or provenance_videos):
        desc = _TRAILING_PROVENANCE_RE.sub("", desc).rstrip(" ,.")
    missing_pics = [int(p) for p in (provenance_pictures or []) if int(p) >= 1 and f"<Picture {int(p)}>" not in desc]
    missing_vids = [int(v) for v in (provenance_videos or []) if int(v) >= 1 and f"<Video {int(v)}>" not in desc]
    prov_phrase = ""
    if provenance_mode != "none":
        if missing_pics or missing_vids:
            media_str = _format_media_provenance_list(missing_pics, missing_vids)
            if media_str:
                verb = "weakly referenced from" if provenance_mode == "weakly_referenced" else "referenced from"
                prov_phrase = f"{verb} {media_str}"
        elif raw_provenance.strip():
            cand_prov = raw_provenance.strip().rstrip(".")
            prov_tags = [f"<{k} {n}>" for k, n in _H3_MEDIA_TAG_RE.findall(cand_prov)]
            if not prov_tags or any(pt not in desc for pt in prov_tags):
                prov_phrase = cand_prov

    if def_syntax == "colon":
        body = desc.rstrip(".")
        if prov_phrase:
            return f"{tag}: {body}, {prov_phrase}." if body else f"{tag}: {prov_phrase}."
        return f"{tag}: {desc}" if desc else f"{tag}:"

    if def_syntax != "colon":
        desc = _strip_redundant_subject_label_prefix(desc, name=name)

    if desc.lower().startswith(("is ", "are ")):
        body = re.sub(r"^(is|are)\b", lambda m: m.group(1).lower(), desc.rstrip("."), count=1, flags=re.IGNORECASE)
    else:
        clean_desc = _lowercase_leading_article(desc.rstrip("."))
        body = f"is {clean_desc}" if clean_desc else "is a primary visual subject"
    if prov_phrase:
        return f"{tag} {body}, {prov_phrase}."
    return f"{tag} {body}."


def _format_standalone_media_line(media_type: str, media_id: int, declaration: str, def_syntax: str) -> str:
    tag = f"<{media_type} {media_id}>"
    decl = re.sub(r"^<(?:Picture|Video|Audio)\s+\d+>\s*:?\s*", "", declaration.strip(), flags=re.IGNORECASE).strip()
    if def_syntax == "colon":
        return f"{tag}: {decl}" if decl else f"{tag}:"
    if decl.lower().startswith(("is ", "are ", "provides ", "serves ", "supplies ")):
        return f"{tag} {decl}"
    return f"{tag} is {_lowercase_leading_article(decl)}" if decl else f"{tag}:"


def _normalize_bare_h3_media_tags(text: str, config: dict[str, Any] | None = None, defined_subject_ids: set[int] | None = None) -> str:
    """Wrap bare Subject N / Picture N / Video N / Audio N mentions in <...> only within declared downstream bounds, and normalize em-dashes."""
    if not text:
        return text
    if "\u2014" in text:
        text = re.sub(r"\s*\u2014\s*", ", ", text)
    if defined_subject_ids:
        text = _H3_BARE_SUBJECT_NUM_RE.sub(
            lambda m: f"<Subject {int(m.group(1))}>" if int(m.group(1)) in defined_subject_ids else m.group(0),
            text,
        )
    if isinstance(config, dict) and config.get("forbid_all_reference_tags"):
        return text
    limits = None
    if isinstance(config, dict):
        raw_pics = config.get("declared_downstream_pictures", config.get("max_pictures"))
        raw_vids = config.get("declared_downstream_videos", config.get("max_videos"))
        raw_auds = config.get("declared_downstream_audios", config.get("max_audios"))
        limits = {
            "Picture": None if raw_pics is None else max(0, int(raw_pics)),
            "Video": None if raw_vids is None else max(0, int(raw_vids)),
            "Audio": None if raw_auds is None else max(0, int(raw_auds)),
        }

    def _replace(match: re.Match[str]) -> str:
        kind = match.group(1)
        idx = int(match.group(2))
        if idx < 1:
            return match.group(0)
        if limits is not None:
            cap = limits.get(kind)
            if cap is not None and (cap <= 0 or idx > cap):
                return match.group(0)
        return f"<{kind} {idx}>"

    return _H3_BARE_MEDIA_TAG_RE.sub(_replace, text)


def _strip_invalid_h3_tags_from_text(text: str, invalid_tags: set[str]) -> str:
    if not text or not invalid_tags:
        return text
    had_trailing_period = text.rstrip().endswith(".")
    cleaned = text
    for tag in sorted(invalid_tags, key=len, reverse=True):
        escaped = re.escape(tag)
        cleaned = re.sub(rf",?\s*(?:weakly\s+)?referenced\s+from\s+{escaped}(?:\s+and\s+{escaped})*\.?", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.replace(tag, "")
    cleaned = re.sub(r"\b(is|are)\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned).strip()
    if had_trailing_period and cleaned and not cleaned.endswith((".", "!", "?", ":")):
        cleaned += "."
    return cleaned


def _salvage_animal_sound_speech_entry(raw_speech: dict[str, Any], valid_subjects: set[str] | None = None) -> tuple[str, str] | None:
    spoken_raw = str(raw_speech.get("spoken_content") or "").strip()
    spoken_raw = _H3_LEADING_CHANNEL_RE.sub("", spoken_raw).strip()
    inline_d = _H3_INLINE_D_TAG_RE.match(spoken_raw)
    spoken_content = inline_d.group(2).strip() if inline_d else spoken_raw
    m_animal = _H3_ANIMAL_SOUND_D_RE.match(spoken_content)
    if not m_animal:
        return None
    sound_token = m_animal.group(1).lower()
    alias = _H3_LEADING_CHANNEL_RE.sub("", str(raw_speech.get("speaker_alias") or "").strip()).strip()
    subj_match = _H3_SUBJECT_TAG_RE.search(alias)
    subj_tag = f"<Subject {subj_match.group(1)}>" if subj_match else ""
    if subj_tag and valid_subjects is not None and subj_tag not in valid_subjects:
        subj_tag = ""
    return (sound_token, f"{subj_tag} produces a {sound_token} sound." if subj_tag else f"Distinct {sound_token} animal vocalization.")


_H3_GENERIC_DELIVERY_FILLER_RE = re.compile(r"(?:(?:says|asks|replies|speaks|murmurs|mumbles)\s+(?:with|in)\b.*|in\s+(?:a|an)\s+\w+\s+voice\b.*)", re.IGNORECASE)


def _strip_generic_delivery_filler(delivery: str) -> str:
    """Drop generic speech-tag filler while preserving genuine vocal/acoustic cues."""
    text = str(delivery or "").strip()
    if not text:
        return ""
    return _H3_GENERIC_DELIVERY_FILLER_RE.sub("", text).strip(" ,;:-")


def _normalize_h3_speech_entry(raw_speech: dict[str, Any], default_lang: str) -> dict[str, Any] | None:
    spoken_raw = str(raw_speech.get("spoken_content") or "").strip()
    spoken_raw = _H3_LEADING_CHANNEL_RE.sub("", spoken_raw).strip()
    lang = str(raw_speech.get("language") or default_lang).strip() or default_lang

    inline_d = _H3_INLINE_D_TAG_RE.match(spoken_raw)
    if inline_d:
        if inline_d.group(1) and not raw_speech.get("language"):
            lang = inline_d.group(1).strip()
        spoken_content = inline_d.group(2).strip()
    else:
        spoken_content = spoken_raw

    if _is_h3_placeholder(spoken_content) or _H3_NON_VERBAL_D_RE.match(spoken_content) or _H3_ANIMAL_SOUND_D_RE.match(spoken_content):
        return None

    alias = _H3_LEADING_CHANNEL_RE.sub("", str(raw_speech.get("speaker_alias") or "S1").strip()).strip()
    delivery_before = _strip_generic_delivery_filler(raw_speech.get("delivery_before") or raw_speech.get("delivery_cue") or "")
    post_note = str(raw_speech.get("post_dialogue_note") or "").strip()

    audio_match = _H3_AUDIO_TAG_RE.search(alias)
    spk_match = _H3_SPEAKER_GROUP_RE.search(alias)
    subj_match = _H3_SUBJECT_TAG_RE.search(alias)

    if audio_match and not spk_match:
        audio_tag = f"<Audio {audio_match.group(1)}>"
        delivery_prefix = f" {delivery_before}" if delivery_before else ""
        post_suffix = f" {post_note}" if post_note else ""
        return {"enabled": True, "raw": f"{audio_tag}{delivery_prefix} <d>[{lang}] {spoken_content}</d>{post_suffix}".strip(), "text": spoken_content, "subject": "", "speaker": "", "language": lang, "delivery": delivery_before, "post_note": post_note}

    speaker_id = re.sub(r"\s+", "", spk_match.group(1)) if spk_match else "S1"
    if subj_match:
        subject_tag = f"<Subject {subj_match.group(1)}>"
    else:
        desc_prefix = re.sub(r"\(?\bS[1-9][0-9]*(?:,\s*S[1-9][0-9]*)*\)?", "", alias).strip()
        subject_tag = desc_prefix if desc_prefix else ""

    return {"enabled": True, "speaker": speaker_id, "subject": subject_tag, "language": lang, "delivery": delivery_before, "text": spoken_content, "post_note": post_note}


_AUTO_DEFAULT_AUDIO_REF_SX_DECL = "the vocal-timbre reference providing voice characteristics and delivery style for <Subject 1> (S1)."


def _renumber_h3_timeline_speakers(segments: list[dict[str, Any]], definitions: list[dict[str, Any]], retention_lines: list[str]) -> list[str]:
    """Deterministically renumber timeline `(Sx)` IDs in chronological first-vocal-event order and sync `<Audio k>` declarations."""
    next_idx = 1

    def _alloc_sx() -> str:
        nonlocal next_idx
        tok = f"S{next_idx}"
        next_idx += 1
        return tok

    subject_to_sx: dict[str, str] = {}
    raw_to_sx: dict[str, str] = {}
    raw_claimed_by_subject: dict[str, str] = {}
    desc_to_sx: dict[str, str] = {}

    for seg in segments:
        raw_speech = seg.get("speech")
        sp_items = raw_speech if isinstance(raw_speech, list) else ([raw_speech] if isinstance(raw_speech, dict) else [])
        for sp in sp_items:
            if not isinstance(sp, dict) or not sp.get("enabled"):
                continue
            raw_speaker = str(sp.get("speaker") or "").strip()
            if not raw_speaker:
                continue
            atomic_tokens = re.findall(r"S[1-9][0-9]*", raw_speaker)
            if not atomic_tokens:
                continue
            subj = str(sp.get("subject") or "").strip()
            subj_tags = [f"<Subject {m}>" for m in _H3_SUBJECT_TAG_RE.findall(subj)]

            if len(atomic_tokens) == 1:
                raw_tok = atomic_tokens[0]
                if len(subj_tags) == 1:
                    subj_key = subj_tags[0]
                    if subj_key not in subject_to_sx:
                        subject_to_sx[subj_key] = _alloc_sx()
                    canon_sx = subject_to_sx[subj_key]
                    raw_to_sx.setdefault(raw_tok, canon_sx)
                    raw_claimed_by_subject.setdefault(raw_tok, subj_key)
                elif subj and not subj_tags:
                    norm_desc = " ".join(subj.lower().split())
                    if norm_desc in desc_to_sx:
                        canon_sx = desc_to_sx[norm_desc]
                    elif raw_tok in raw_to_sx and raw_tok not in raw_claimed_by_subject:
                        canon_sx = raw_to_sx[raw_tok]
                        desc_to_sx[norm_desc] = canon_sx
                    else:
                        canon_sx = _alloc_sx()
                        desc_to_sx[norm_desc] = canon_sx
                        if raw_tok not in raw_claimed_by_subject:
                            raw_to_sx.setdefault(raw_tok, canon_sx)
                else:
                    if raw_tok not in raw_to_sx:
                        raw_to_sx[raw_tok] = _alloc_sx()
                    canon_sx = raw_to_sx[raw_tok]
            else:
                mapped_toks: list[str] = []
                if len(subj_tags) == len(atomic_tokens) and len(subj_tags) > 1:
                    for s_tag, r_tok in zip(subj_tags, atomic_tokens):
                        if s_tag not in subject_to_sx:
                            subject_to_sx[s_tag] = _alloc_sx()
                        c_tok = subject_to_sx[s_tag]
                        raw_to_sx.setdefault(r_tok, c_tok)
                        raw_claimed_by_subject.setdefault(r_tok, s_tag)
                        mapped_toks.append(c_tok)
                else:
                    for r_tok in atomic_tokens:
                        if r_tok not in raw_to_sx:
                            raw_to_sx[r_tok] = _alloc_sx()
                        mapped_toks.append(raw_to_sx[r_tok])
                canon_sx = ",".join(sorted(set(mapped_toks), key=lambda t: int(t[1:])))

            sp["speaker"] = canon_sx
            if sp.get("raw"):
                d_split = str(sp["raw"]).split("<d>", 1)
                if len(d_split) == 2:
                    d_head = re.sub(r"\(\s*S[1-9][0-9]*(?:\s*,\s*S[1-9][0-9]*)*\s*\)", f"({canon_sx})", d_split[0], count=1)
                    sp["raw"] = f"{d_head}<d>{d_split[1]}"

    if not subject_to_sx:
        return retention_lines

    first_speaking_subject = next((subj for subj, sx in subject_to_sx.items() if sx == "S1"), None)

    def _sync_audio_sx_text(text: str, *, is_auto_default: bool = False) -> str:

        def _repl(m: re.Match[str]) -> str:
            subj_num, ws = m.group(1), m.group(2)
            canon_subj = f"<Subject {subj_num}>"
            if is_auto_default and canon_subj == "<Subject 1>" and "<Subject 1>" not in subject_to_sx and first_speaking_subject:
                return f"{first_speaking_subject}{ws}(S1)"
            if canon_subj in subject_to_sx:
                return f"{canon_subj}{ws}({subject_to_sx[canon_subj]})"
            return m.group(0)

        return re.sub(r"<Subject\s+(\d+)>(\s*)\(\s*S[1-9][0-9]*\s*\)", _repl, text)

    for entry in definitions:
        is_audio_def = entry.get("kind") == "audio" or str(entry.get("subject_id") or "").startswith("<Audio ") or bool(re.match(r"^\s*<Audio\s+\d+>", str(entry.get("raw") or "")))
        if not is_audio_def:
            continue
        is_auto = bool(entry.get("auto_default_decl")) or _AUTO_DEFAULT_AUDIO_REF_SX_DECL in str(entry.get("text") or "") or _AUTO_DEFAULT_AUDIO_REF_SX_DECL in str(entry.get("raw") or "")
        if entry.get("text"):
            entry["text"] = _sync_audio_sx_text(str(entry["text"]), is_auto_default=is_auto)
        if entry.get("raw"):
            entry["raw"] = _sync_audio_sx_text(str(entry["raw"]), is_auto_default=is_auto)

    synced_retention: list[str] = []
    for line in retention_lines:
        if re.match(r"^\s*<Audio\s+\d+>\s*:", line):
            synced_retention.append(_sync_audio_sx_text(line, is_auto_default=False))
        else:
            synced_retention.append(line)
    return synced_retention


_VALIDATION_CONFIG_KEYS = (
    "base_preset",
    "envelope",
    "alias_policy",
    "storyboard_ban",
    "video_scope",
    "def_tags",
    "ret_tags",
    "allow_audio_ref_sx",
    "retention_schema_mode",
    "fl2va",
    "audio_mode",
    "separate_audio1_override",
    "required_standalone_videos",
    "required_standalone_audios",
    "single_subject_per_speech",
    "min_segments",
    "max_segments",
    "_empty_visual_segments",
    "declared_downstream_pictures",
    "declared_downstream_videos",
    "declared_downstream_audios",
)


def _mask_dialogue_only(text: str) -> str:
    """Mask `<d>...</d>` dialogue spans via `mask_h3_tags` while keeping non-dialogue tags intact."""
    if not text or "<" not in text:
        return text
    masked, meta = mask_h3_tags(text)
    for tok, raw_tag in meta["tag_map"].items():
        masked = masked.replace(tok, raw_tag)
    return masked


def validate_compiled_h3_prompt(prompt: str, config: dict[str, Any] | None = None, *, alias_errors_as_warnings: bool = False) -> dict[str, Any]:
    """Run preset-grounded deterministic H3 contract validation on a compiled prompt and return structured diagnostics."""
    cfg = config if isinstance(config, dict) else {}
    envelope = str(cfg.get("envelope") or ("standalone_4" if "integrated_multimodal_description:" in prompt else "reference_6"))
    errors: list[str] = []
    warnings: list[str] = []
    alias_target = warnings if alias_errors_as_warnings else errors
    dialogue_masked_prompt = _mask_dialogue_only(prompt)

    if _H3_MEDIA_RANGE_RE.search(prompt):
        errors.append("Media identifier ranges (e.g. '<Picture 1>-<Picture 3>') are forbidden; list every tag individually.")
    if _H3_BAD_SUBJECT_SUFFIX_RE.search(dialogue_masked_prompt):
        alias_target.append("Forbidden possessive or suffix attached directly to '<Subject N>' (e.g. \"<Subject 1>'s\").")
    if cfg.get("storyboard_ban") and _H3_STORYBOARD_LEAK_RE.search(prompt):
        errors.append("Storyboard or comic-strip terminology leaked into compiled prompt.")

    undeclared = find_undeclared_h3_tags(prompt, cfg)
    if undeclared:
        errors.append(f"Compiled prompt contains undeclared downstream media tag(s): {', '.join(undeclared)}.")

    headers = ["subject_definitions:", "summary:", "retention_analysis:", "detailed_description:", "integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:"]
    header_re = re.compile(r"^(" + "|".join(re.escape(h) for h in headers) + r")$", re.MULTILINE)
    matches = list(header_re.finditer(prompt))
    sec_map: dict[str, str] = {}
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(prompt)
        sec_map[m.group(1)] = prompt[start:end].strip()

    if envelope == "standalone_4":
        for forbidden in ("subject_definitions:", "summary:", "retention_analysis:", "detailed_description:"):
            if forbidden in sec_map:
                errors.append(f"Standalone 4-field envelope must not contain '{forbidden}'.")
        if "integrated_multimodal_description:" not in sec_map:
            errors.append("Standalone 4-field envelope must contain 'integrated_multimodal_description:'.")
    elif envelope == "standalone_5":
        if "retention_analysis:" in sec_map:
            errors.append("Standalone 5-field envelope must omit 'retention_analysis:'.")
        if _H3_MEDIA_TAG_RE.search(prompt):
            errors.append("Standalone 5-field envelope must not emit '<Picture/Video/Audio N>' tags.")

    def_text = sec_map.get("subject_definitions:", "")
    sum_text = sec_map.get("summary:", "")
    ret_text = sec_map.get("retention_analysis:", "")
    tl_section = sec_map.get("integrated_multimodal_description:") or sec_map.get("detailed_description:") or ""
    soundscape_val = sec_map.get("overall_soundscape:", "")
    music_val = sec_map.get("non_diegetic_music:", "")

    vague_vid = _H3_VAGUE_VIDEO_RE.findall("\n".join([sum_text, tl_section]))
    if vague_vid and not _H3_VIDEO_TAG_RE.search(prompt):
        errors.append(f"Forbidden vague video reference(s) {sorted(set(v.lower() for v in vague_vid))} without an active '<Video N>' tag.")
    elif vague_vid:
        warnings.append(f"Prefer literal '<Video N>' tags over vague video prose {sorted(set(v.lower() for v in vague_vid))}.")

    # Check preset-specific video_scope visibility rules (alt, mixed, mixed_new, forbid).
    video_scope = cfg.get("video_scope")
    if video_scope == "forbid" and _H3_VIDEO_TAG_RE.search(prompt):
        errors.append("Active preset forbids '<Video N>' tags.")
    elif video_scope == "retention_only":
        for sec_name, body in (("subject_definitions:", def_text), ("summary:", sum_text), ("Timeline:", tl_section)):
            if _H3_VIDEO_TAG_RE.search(body):
                errors.append(f"Active preset permits '<Video N>' ONLY in retention_analysis (found in {sec_name}).")
    elif video_scope == "no_timeline" and _H3_VIDEO_TAG_RE.search(tl_section):
        errors.append("Active preset forbids '<Video N>' inside Timeline segments.")

    # Check allowed definition & retention tag classes.
    allowed_def_tags = set(cfg.get("def_tags") or ())
    if def_text and allowed_def_tags:
        for raw_line in def_text.splitlines():
            line = raw_line.strip()
            tm = re.match(r"^<(Subject|Picture|Video|Audio)\s+\d+>", line)
            if tm and tm.group(1) not in allowed_def_tags:
                errors.append(f"Active preset forbids '<{tm.group(1)} N>' lines inside subject_definitions: '{line[:60]}'.")

    ret_entries: dict[str, str] = {}
    allowed_ret_tags = set(cfg.get("ret_tags") or ())
    allow_audio_ref_sx = bool(cfg.get("allow_audio_ref_sx", False))
    if ret_text:
        for raw_line in ret_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            rm = re.match(r"^([^:]+):\s*([a-z_]+)\s+-\s+(.+)$", line)
            if not rm:
                errors.append(f"Malformed retention_analysis line: '{line}'.")
                continue
            label, marker, _ = rm.group(1).strip(), rm.group(2).strip(), rm.group(3).strip()
            ret_entries[label] = marker
            tm = re.match(r"^<(Subject|Picture|Video|Audio)\s+\d+>$", label)
            if tm and allowed_ret_tags and tm.group(1) not in allowed_ret_tags:
                errors.append(f"Active preset forbids '<{tm.group(1)} N>' lines inside retention_analysis: '{line[:60]}'.")
            if re.search(r"\(S\d+\)", line) and not (allow_audio_ref_sx and label.startswith("<Audio") and marker == "reference"):
                errors.append(f"Speaker ID '(Sx)' forbidden in retention_analysis line: '{line}'.")
            if label.startswith("<Audio"):
                if marker not in MINIMAX_H3_AUDIO_RELATIONSHIP_MARKERS:
                    errors.append(f"Invalid audio retention marker '{marker}' on '{label}'.")
            elif marker not in MINIMAX_H3_VISUAL_RELATIONSHIP_MARKERS:
                errors.append(f"Invalid visible retention marker '{marker}' on '{label}'.")

    if cfg.get("retention_schema_mode") == "require" and not ret_text:
        errors.append("Missing required 'retention_analysis:' section for active preset.")

    # ANY2VA / reference referential integrity: any media tag used must have matching retention_analysis & subject_definitions.
    if envelope in ("any2va_5_or_6", "reference_6"):
        all_media_used = {f"<{k} {n}>" for k, n in _H3_MEDIA_TAG_RE.findall("\n".join([def_text, sum_text, tl_section, soundscape_val, music_val]))}
        timeline_audio_used = {f"<{k} {n}>" for k, n in _H3_MEDIA_TAG_RE.findall("\n".join([tl_section, soundscape_val, music_val]))}
        if all_media_used and not ret_text:
            errors.append(f"Downstream media tag(s) {sorted(all_media_used)} used without a 'retention_analysis:' section.")
        elif timeline_audio_used:
            for tag in sorted(timeline_audio_used):
                if cfg.get("video_scope") == "retention_only" and tag.startswith("<Video "):
                    continue
                if tag not in def_text:
                    warnings.append(f"Media tag '{tag}' appears in Timeline/audio without a matching declaration in subject_definitions.")
                if tag not in ret_text:
                    warnings.append(f"Media tag '{tag}' appears in Timeline/audio without a matching entry in retention_analysis.")

    if cfg.get("fl2va"):
        if ret_entries.get("<Picture 1>") != "fully_preserved":
            warnings.append("FL2VA preset expects '<Picture 1>: fully_preserved - ...' in retention_analysis.")
        first_vis = re.search(r"^\[VISUAL\]:\s*(.+)$", tl_section, re.MULTILINE)
        if first_vis and "<Picture 1>" not in first_vis.group(1):
            warnings.append("FL2VA preset expects opening [VISUAL] segment to reference '<Picture 1>'.")

    seen_sx_order: list[str] = []
    seen_sx_set: set[str] = set()
    subject_sx_map: dict[str, str] = {}
    sx_order_error: str | None = None
    subj_sx_consistency_error: str | None = None
    for m_sp in re.finditer(r"^\[SPEECH\]:\s*(.+)$", tl_section, re.MULTILINE):
        sp_line = m_sp.group(1).strip()
        pre_d = sp_line.split("<d>", 1)[0].strip()
        spk_m = re.search(r"\(\s*(S[1-9][0-9]*(?:\s*,\s*S[1-9][0-9]*)*)\s*\)", pre_d)
        if not spk_m:
            continue
        atomic_sx = [tok.strip() for tok in spk_m.group(1).split(",") if tok.strip()]
        speaker_head = pre_d[:spk_m.start()].strip()
        for tok in atomic_sx:
            if tok not in seen_sx_set:
                expected_tok = f"S{len(seen_sx_order) + 1}"
                if tok != expected_tok and sx_order_error is None:
                    sx_order_error = f"Timeline '[SPEECH]:' speaker IDs must appear in strict chronological order starting at (S1); found '({tok})' before '({expected_tok})' in '[SPEECH]: {sp_line[:80]}'."
                seen_sx_set.add(tok)
                seen_sx_order.append(tok)
        head_subjects = [f"<Subject {n}>" for n in _H3_SUBJECT_TAG_RE.findall(speaker_head)]
        if len(atomic_sx) == 1 and len(head_subjects) == 1:
            subj_label, cur_sx = head_subjects[0], atomic_sx[0]
            prev_sx = subject_sx_map.get(subj_label)
            if prev_sx is None:
                subject_sx_map[subj_label] = cur_sx
            elif prev_sx != cur_sx and subj_sx_consistency_error is None:
                subj_sx_consistency_error = f"Timeline '[SPEECH]:' assigns inconsistent speaker IDs '({prev_sx})' and '({cur_sx})' to '{subj_label}'."
    if sx_order_error:
        errors.append(sx_order_error)
    if subj_sx_consistency_error:
        errors.append(subj_sx_consistency_error)

    summary_task_tags: list[str] = []
    if sum_text:
        tm_sum = re.match(r"^\s*\[([^\]]+)\]", sum_text)
        if tm_sum:
            summary_task_tags = [part.strip() for part in tm_sum.group(1).split("+") if part.strip()]
    if "video editing" in summary_task_tags:
        if any(lbl.startswith("<Video") and marker == "fully_preserved" for lbl, marker in ret_entries.items()):
            errors.append("Active 'video editing' task forbids '<Video N>: fully_preserved' in retention_analysis (use 'partially_preserved' when scene/camera content remains visible, or 'attribute_transfer' under '[reference generation]' for pure motion-only transfer).")
        if summary_task_tags[0] != "video editing":
            warnings.append("'video editing' should be placed first in summary: task brackets.")
        if not re.search(r"edited version of <Video \d+>", sum_text, re.IGNORECASE):
            warnings.append("Active 'video editing' task expects summary: to open with 'The target video is an edited version of <Video N>...'.")

    if "<d>" in soundscape_val or "</d>" in soundscape_val:
        errors.append("Dialogue tags '<d>...</d>' are forbidden inside 'overall_soundscape:'.")

    audio_mode = cfg.get("audio_mode")
    sep_audio1_override = bool(cfg.get("separate_audio1_override", False))
    if audio_mode == "audio_reuse":
        if not any(lbl.startswith("<Audio") and m in ("fully_copy", "partially_copy") for lbl, m in ret_entries.items()):
            warnings.append("Audio-reuse mode expects an '<Audio N>: fully_copy' (or 'partially_copy') entry in retention_analysis.")
        if soundscape_val and not soundscape_val.startswith("<Audio") and not (sep_audio1_override and soundscape_val.strip() == "Supplied by <Audio 1>."):
            warnings.append("Audio-reuse mode expects 'overall_soundscape:' to begin with '<Audio N>'.")
        if music_val and not music_val.startswith("<Audio") and not (sep_audio1_override and music_val.strip() == "No additional music requested."):
            warnings.append("Audio-reuse mode expects 'non_diegetic_music:' to begin with '<Audio N>'.")
    elif audio_mode == "audio_reference":
        if music_val.startswith("<Audio"):
            errors.append("Audio-reference (timbre) mode must not begin 'non_diegetic_music:' with copied '<Audio N>'.")
    if int(cfg.get("required_standalone_videos") or 0) > 0 and not re.search(r"<Video\s+1>", def_text):
        errors.append("Active preset/settings require '<Video 1>' to be declared in 'subject_definitions:'.")
    if int(cfg.get("required_standalone_audios") or 0) > 0 and not re.search(r"<Audio\s+1>", def_text):
        errors.append(f"Audio mode '{audio_mode}' requires '<Audio 1>' to be declared in 'subject_definitions:'.")

    # Pronoun / bare-subject check strictly gated by preset alias_policy (NEVER flag sparse_allowed or relaxed presets!).
    alias_policy = cfg.get("alias_policy", "relaxed")
    if alias_policy in ("strict_ext", "strict_compact"):
        if sum_text:
            masked_sum = _mask_dialogue_only(sum_text)
            sum_pm = find_h3_pronoun_matches(masked_sum, alias_policy)
            if sum_pm:
                alias_target.append(f"'summary:' uses banned pronoun/group word(s) {sorted(set(p.lower() for p in sum_pm))} under {alias_policy} alias policy.")
            sum_bm = _H3_BARE_SUBJECT_RE.findall(masked_sum)
            if sum_bm:
                alias_target.append(f"'summary:' uses bare subject token(s) {sorted(set(b.lower() for b in sum_bm))} without '<Subject N>' syntax.")
        for vis_line in re.findall(r"^\[VISUAL\]:\s*(.+)$", tl_section, re.MULTILINE):
            masked_vis = _mask_dialogue_only(vis_line)
            pm = find_h3_pronoun_matches(masked_vis, alias_policy)
            if pm:
                alias_target.append(f"[VISUAL] uses banned pronoun/group word(s) {sorted(set(p.lower() for p in pm))} under {alias_policy} alias policy.")
            bm = _H3_BARE_SUBJECT_RE.findall(masked_vis)
            if bm:
                alias_target.append(f"[VISUAL] uses bare subject token(s) {sorted(set(b.lower() for b in bm))} without '<Subject N>' syntax.")
        for sp_line in re.findall(r"^\[SPEECH\]:\s*(.+)$", tl_section, re.MULTILINE):
            masked_sp = _mask_dialogue_only(sp_line)
            sp_pm = find_h3_pronoun_matches(masked_sp, alias_policy)
            if sp_pm:
                alias_target.append(f"[SPEECH] uses banned pronoun/group word(s) {sorted(set(p.lower() for p in sp_pm))} under {alias_policy} alias policy.")
            sp_bm = _H3_BARE_SUBJECT_RE.findall(masked_sp)
            if sp_bm:
                alias_target.append(f"[SPEECH] uses bare subject token(s) {sorted(set(b.lower() for b in sp_bm))} without '<Subject N>' syntax.")

    if cfg.get("single_subject_per_speech"):
        for sp_line in re.findall(r"^\[SPEECH\]:\s*(.+)$", tl_section, re.MULTILINE):
            if len(set(_H3_SUBJECT_TAG_RE.findall(sp_line))) > 1:
                errors.append(f"Active preset permits at most one '<Subject N>' per [SPEECH] line: '{sp_line[:80]}'.")

    if tl_section:
        if int(cfg.get("_empty_visual_segments") or 0) > 0 or re.search(r"^\[VISUAL\]:(?:\s*\[Shot\s+\d+\])?[ \t]*$", tl_section, re.MULTILINE):
            errors.append("Timeline contains an empty '[VISUAL]:' segment.")
        seg_count = len(re.findall(r"^\[VISUAL\]:", tl_section, re.MULTILINE))
        min_seg = int(cfg.get("min_segments") or 0)
        max_seg = int(cfg.get("max_segments") or 0)
        if min_seg > 0 and max_seg > 0 and max_seg < min_seg:
            max_seg = min_seg
        if min_seg > 0 and seg_count < min_seg:
            errors.append(f"Timeline has {seg_count} segment(s), below min_segments={min_seg}.")
        if max_seg > 0 and seg_count > max_seg:
            errors.append(f"Timeline has {seg_count} segment(s), exceeding max_segments={max_seg}.")

    return {
        "valid": len(errors) == 0,
        "envelope": envelope,
        "base_preset": cfg.get("base_preset", "auto"),
        "alias_policy": alias_policy,
        "errors": errors,
        "warnings": warnings,
        "autocorrections": [],
        "flagged_lines": [],
    }


def compile_h3_json_to_prompt_state(
    vlm_json: str,
    coordinator_config: dict[str, Any] | None = None,
    tag_validation_policy: str = "raise_error",
    time_precision: int = 2,
    fallback_segment_duration: float = 2.5,
    auto_correct_aliases: bool = True,
) -> tuple[str, str, str]:
    """Parse structured MiniMax H3 VLM JSON, validate bounds, rectify timeline, compile to exact preset envelope, and validate."""
    doc = _extract_h3_json_object(vlm_json)
    config = coordinator_config if isinstance(coordinator_config, dict) else None
    if config is not None:
        cfg_preset = str(config.get("preset") or config.get("preset_name") or "").strip()
        if cfg_preset:
            raw_pics = config.get("declared_downstream_pictures", config.get("downstream_pictures", -1))
            raw_vids = config.get("declared_downstream_videos", config.get("downstream_videos", -1))
            raw_auds = config.get("declared_downstream_audios", config.get("downstream_audios", -1))
            raw_audio_mode = str(config.get("audio_mode") or "preset_default").strip()
            pics_arg = -1
            if raw_pics is not None:
                pics_arg = int(raw_pics)
            vids_arg = -1
            if raw_vids is not None:
                vids_arg = int(raw_vids)
            auds_arg = -1
            if raw_auds is not None:
                auds_arg = int(raw_auds)
            audio_mode_arg = raw_audio_mode
            if raw_audio_mode == "flexible":
                audio_mode_arg = "preset_default"
            resolved_cfg = resolve_minimax_h3_preset_settings(
                preset=cfg_preset,
                downstream_pictures=pics_arg,
                downstream_videos=vids_arg,
                downstream_audios=auds_arg,
                audio_mode=audio_mode_arg,
            )
            _media_policy_keys = (
                "declared_downstream_pictures",
                "declared_downstream_videos",
                "declared_downstream_audios",
                "audio_mode",
                "retention_schema_mode",
                "allowed_task_types",
                "required_task_types",
                "required_standalone_videos",
                "required_standalone_audios",
                "has_pics",
                "has_vids",
                "has_audios",
            )
            merged_config = dict(config)
            for key in _media_policy_keys:
                if key in resolved_cfg:
                    merged_config[key] = resolved_cfg[key]
            config = merged_config
    policy = str(tag_validation_policy or "raise_error").strip()
    precision = 3 if int(time_precision) == 3 else 2
    fallback_dur = max(0.1, float(fallback_segment_duration or 2.5))

    if config and config.get("envelope"):
        envelope = str(config["envelope"])
        compiler_mode = str(config.get("compiler") or ("base" if envelope == "standalone_4" else "detailed"))
        def_syntax = str(config.get("def_syntax") or ("none" if envelope == "standalone_4" else "natural_is"))
    else:
        has_defs = "subjects" in doc or "subject_definitions" in doc
        if not has_defs and "summary" not in doc:
            envelope = "standalone_4"
            compiler_mode = "base"
            def_syntax = "none"
        elif "retention_analysis" in doc or (isinstance(doc.get("summary"), dict) and bool(doc["summary"].get("task_types"))):
            envelope = "reference_6"
            compiler_mode = "detailed"
            def_syntax = "natural_is"
        else:
            envelope = "standalone_5"
            compiler_mode = "detailed"
            def_syntax = "colon"

    if envelope == "standalone_4":
        missing = [k for k in ("timeline", "audio_channels") if k not in doc]
    else:
        missing = [k for k in ("summary", "timeline", "audio_channels") if k not in doc]
        if "subjects" not in doc and "subject_definitions" not in doc:
            missing.insert(0, "subjects")
    if missing:
        raise ValueError(f"vlm_json is missing required root keys for {envelope}: {', '.join(missing)}.")

    audio_mode = str((config or {}).get("audio_mode", "flexible") or "flexible").strip()
    definitions: list[dict[str, Any]] = []
    task_types: list[str] = []
    summary_caption = ""
    retention_lines: list[str] = []

    if envelope != "standalone_4":
        attr_transfer_subject_ids: set[int] = set()
        if isinstance(doc.get("retention_analysis"), list):
            for ret_item in doc["retention_analysis"]:
                if isinstance(ret_item, dict):
                    t_type = str(ret_item.get("target_type") or "").strip()
                    t_marker = str(ret_item.get("marker") or ret_item.get("relationship_marker") or "").strip()
                    if t_type == "Subject" and t_marker == "attribute_transfer":
                        t_id = _safe_positive_int(ret_item.get("target_id"), 0)
                        if t_id >= 1:
                            attr_transfer_subject_ids.add(t_id)
                elif isinstance(ret_item, str):
                    m_str = re.match(r"^\s*<Subject\s+(\d+)>\s*:\s*attribute_transfer\b", ret_item)
                    if m_str:
                        attr_transfer_subject_ids.add(int(m_str.group(1)))

        is_state_c_omit = envelope == "any2va_5_or_6" and config is not None and config.get("retention_schema_mode") == "omit"

        # 1. Subjects (supports new `subjects` array and legacy `subject_definitions` array).
        if isinstance(doc.get("subjects"), list):
            for idx, item in enumerate(doc["subjects"], 1):
                if isinstance(item, str) and item.strip():
                    definitions.append({"raw": item.strip()})
                    continue
                if not isinstance(item, dict):
                    continue
                s_id = _safe_positive_int(item.get("id"), idx)
                desc = str(item.get("description") or "").strip()
                misfiled_media = re.match(r"^<(Picture|Video|Audio)\s+(\d+)>(.*)$", desc, re.IGNORECASE)
                if misfiled_media:
                    m_type = misfiled_media.group(1).capitalize()
                    m_id = int(misfiled_media.group(2))
                    m_decl = misfiled_media.group(3).lstrip(" :.-").strip()
                    raw_line = _format_standalone_media_line(m_type, m_id, m_decl, def_syntax)
                    definitions.append({"kind": m_type.lower(), "id": m_id, "text": m_decl, "subject_id": f"<{m_type} {m_id}>", "raw": raw_line})
                    continue
                raw_prov_mode = item.get("provenance_mode")
                prov_mode = str(raw_prov_mode).strip() if raw_prov_mode is not None and str(raw_prov_mode).strip() else None
                raw_pics = item.get("provenance_pictures")
                pic_ids = [_safe_positive_int(p, 0) for p in raw_pics] if isinstance(raw_pics, list) else []
                pic_ids = [p for p in pic_ids if p >= 1]
                raw_vids = item.get("provenance_videos")
                vid_ids = [_safe_positive_int(v, 0) for v in raw_vids] if isinstance(raw_vids, list) else []
                vid_ids = [v for v in vid_ids if v >= 1]
                raw_prov = str(item.get("provenance_reference") or "").strip()
                if (envelope == "standalone_5" and policy == "ignore") or is_state_c_omit:
                    prov_mode, pic_ids, vid_ids, raw_prov = "none", [], [], ""
                elif pic_ids and vid_ids and s_id in attr_transfer_subject_ids:
                    vid_ids = []
                subj_name = str(item.get("name") or "").strip()
                raw_line = _format_subject_line(s_id, desc, def_syntax, prov_mode, pic_ids, raw_prov, vid_ids, name=subj_name)
                definitions.append({"kind": "subject", "id": s_id, "text": desc, "subject_id": f"<Subject {s_id}>", "raw": raw_line})
        elif isinstance(doc.get("subject_definitions"), list):
            for idx, item in enumerate(doc["subject_definitions"], 1):
                if isinstance(item, str) and item.strip():
                    definitions.append({"raw": item.strip()})
                    continue
                if not isinstance(item, dict):
                    continue
                subj_id = str(item.get("subject_id") or f"<Subject {idx}>").strip()
                raw_kind = str(item.get("role_kind") or "subject").strip().lower()
                kind_map = {"subject": "subject", "picture": "picture", "picture_anchor": "picture", "video": "video", "video_source": "video", "audio": "audio", "audio_track": "audio"}
                kind = kind_map.get(raw_kind, "subject")
                num_match = _H3_FIRST_INT_RE.search(subj_id)
                d_id = int(num_match.group(0)) if num_match else idx
                desc = str(item.get("description") or "").strip()
                prov = "" if (envelope == "standalone_5" or is_state_c_omit) else str(item.get("provenance_reference") or "").strip()
                subj_name = str(item.get("name") or "").strip()
                if kind == "subject":
                    raw_line = _format_subject_line(d_id, desc, def_syntax, raw_provenance=prov, name=subj_name)
                else:
                    raw_line = _format_standalone_media_line(kind.capitalize(), d_id, desc, def_syntax)
                definitions.append({"kind": kind, "id": d_id, "text": desc, "subject_id": subj_id, "raw": raw_line})

        # Standalone media declarations (first/final frame anchors, video sources, audio tracks, supporting dual-role <Picture 1>).
        if envelope != "standalone_5" and isinstance(doc.get("standalone_media"), list):
            for item in doc["standalone_media"]:
                if not isinstance(item, dict):
                    continue
                m_type = str(item.get("media_type") or "").strip()
                if m_type not in ("Picture", "Video", "Audio"):
                    continue
                m_id = _safe_positive_int(item.get("id"), 1)
                decl = str(item.get("declaration") or "").strip()
                raw_line = _format_standalone_media_line(m_type, m_id, decl, def_syntax)
                definitions.append({"kind": m_type.lower(), "id": m_id, "text": decl, "subject_id": f"<{m_type} {m_id}>", "raw": raw_line})

        # 2. Summary.
        summary_obj = doc.get("summary")
        if not isinstance(summary_obj, dict):
            raise ValueError("vlm_json.summary must be an object.")
        summary_caption = str(summary_obj.get("caption") or "").strip()
        summary_caption = re.sub(r"^(?:\[[^\]]+\]\s*)+", "", summary_caption).strip()

        if envelope in ("reference_6", "any2va_5_or_6"):
            allowed_tasks = set((config or {}).get("allowed_task_types") or MINIMAX_H3_TASK_TYPES)
            raw_tasks = summary_obj.get("task_types")
            if isinstance(raw_tasks, list):
                for t in raw_tasks:
                    clean_t = str(t).strip()
                    if clean_t in allowed_tasks and clean_t not in task_types:
                        task_types.append(clean_t)
            for req_t in (config or {}).get("required_task_types") or []:
                if req_t not in task_types:
                    task_types.append(req_t)
            if not task_types:
                task_types = ["reference generation"]
            if "video editing" in task_types:
                task_types = ["video editing"] + [t for t in task_types if t != "video editing"]

        # 3. Retention analysis (emitted iff non-empty, supporting ANY2VA 5-field vs 6-field).
        if envelope in ("reference_6", "any2va_5_or_6") and (config is None or config.get("retention_schema_mode") != "omit"):
            raw_retention = doc.get("retention_analysis") or []
            if isinstance(raw_retention, list):
                for entry in raw_retention:
                    if isinstance(entry, str) and entry.strip():
                        retention_lines.append(_dedupe_retention_line(entry.strip()))
                    elif isinstance(entry, dict):
                        if "target_type" in entry and "target_id" in entry:
                            t_type = str(entry.get("target_type") or "").strip()
                            t_id = _safe_positive_int(entry.get("target_id"), 1)
                            target = f"<{t_type} {t_id}>"
                            marker = str(entry.get("marker") or entry.get("relationship_marker") or "").strip()
                        else:
                            target = str(entry.get("media_target") or "").strip()
                            marker = str(entry.get("relationship_marker") or entry.get("marker") or "").strip()
                        raw_descriptor = str(entry.get("descriptor") or "").strip()
                        descriptor = raw_descriptor if policy == "ignore" else _normalize_bare_h3_media_tags(raw_descriptor, config)
                        descriptor = _strip_redundant_retention_prefix(descriptor, target=target, marker=marker)
                        if target and marker:
                            retention_lines.append(f"{target}: {marker} - {descriptor}" if descriptor else f"{target}: {marker}")

        if envelope != "standalone_5":
            allowed_def_tags = set((config or {}).get("def_tags") or ("Subject", "Picture", "Video", "Audio"))
            video_scope = str((config or {}).get("video_scope") or "")
            defined_standalone_keys: set[tuple[str, int]] = set()
            for d in definitions:
                dkind = str(d.get("kind") or "").lower()
                if dkind in ("picture", "video", "audio") and isinstance(d.get("id"), int):
                    defined_standalone_keys.add((dkind.capitalize(), int(d["id"])))
                else:
                    m_lead = re.match(r"^\s*<(Picture|Video|Audio)\s+(\d+)>", str(d.get("raw") or ""))
                    if m_lead:
                        defined_standalone_keys.add((m_lead.group(1), int(m_lead.group(2))))

            def _default_video_decl() -> str:
                if "video editing" in task_types:
                    return "the source video supplying camera movement, choreography, timing, and scene progression for the target edit."
                if "video continuation" in task_types:
                    return "the source video continued into the target timeline."
                return "the reference video supplying motion, camera movement, and timing."

            def _default_audio_decl(marker: str = "") -> str:
                if marker in ("fully_copy", "partially_copy") or (not marker and config and config.get("audio_mode") != "audio_reference"):
                    return "the reused soundtrack audio track."
                has_subj1 = any(d.get("kind") == "subject" and d.get("id") == 1 for d in definitions)
                if config and config.get("allow_audio_ref_sx") and has_subj1:
                    return _AUTO_DEFAULT_AUDIO_REF_SX_DECL
                return "the vocal-timbre reference providing voice characteristics and delivery style."

            if config and int(config.get("required_standalone_videos") or 0) > 0 and ("Video", 1) not in defined_standalone_keys:
                video1_decl = ""
                for rl in retention_lines:
                    m_ret = re.match(r"^\s*<Video\s+1>\s*:\s*[^-]+-\s*(.+?)\s*$", rl)
                    if m_ret and m_ret.group(1).strip():
                        video1_decl = m_ret.group(1).strip()
                        if not video1_decl.endswith("."):
                            video1_decl += "."
                        break
                if not video1_decl:
                    video1_decl = _default_video_decl()
                raw_video1 = _format_standalone_media_line("Video", 1, video1_decl, def_syntax)
                definitions.append({"kind": "video", "id": 1, "text": video1_decl, "subject_id": "<Video 1>", "raw": raw_video1})
                defined_standalone_keys.add(("Video", 1))

            if config and int(config.get("required_standalone_audios") or 0) > 0 and ("Audio", 1) not in defined_standalone_keys:
                audio1_decl = ""
                audio1_marker = ""
                for rl in retention_lines:
                    m_ret = re.match(r"^\s*<Audio\s+1>\s*:\s*([a-z_]+)\s*-\s*(.+?)\s*$", rl)
                    if m_ret:
                        audio1_marker = m_ret.group(1).strip()
                        if m_ret.group(2).strip():
                            audio1_decl = m_ret.group(2).strip()
                            if not audio1_decl.endswith("."):
                                audio1_decl += "."
                        break
                if not audio1_decl:
                    audio1_decl = _default_audio_decl(audio1_marker)
                raw_audio1 = _format_standalone_media_line("Audio", 1, audio1_decl, def_syntax)
                definitions.append({"kind": "audio", "id": 1, "text": audio1_decl, "subject_id": "<Audio 1>", "raw": raw_audio1})
                defined_standalone_keys.add(("Audio", 1))

            for rl in retention_lines:
                m_ret = re.match(r"^\s*<(Video|Audio)\s+(\d+)>\s*:\s*([a-z_]+)(?:\s*-\s*(.+?))?\s*$", rl)
                if not m_ret:
                    continue
                r_kind, r_id, r_marker = m_ret.group(1), int(m_ret.group(2)), m_ret.group(3).strip()
                if (r_kind, r_id) in defined_standalone_keys:
                    continue
                if r_kind == "Video":
                    if video_scope == "retention_only" or "Video" not in allowed_def_tags:
                        continue
                    v_decl = _default_video_decl()
                    raw_v = _format_standalone_media_line("Video", r_id, v_decl, def_syntax)
                    definitions.append({"kind": "video", "id": r_id, "text": v_decl, "subject_id": f"<Video {r_id}>", "raw": raw_v})
                    defined_standalone_keys.add(("Video", r_id))
                elif r_kind == "Audio":
                    if "Audio" not in allowed_def_tags:
                        continue
                    a_decl = _default_audio_decl(r_marker)
                    raw_a = _format_standalone_media_line("Audio", r_id, a_decl, def_syntax)
                    definitions.append({"kind": "audio", "id": r_id, "text": a_decl, "subject_id": f"<Audio {r_id}>", "raw": raw_a})
                    defined_standalone_keys.add(("Audio", r_id))

    # 4. Timeline.
    raw_timeline = doc.get("timeline")
    if not isinstance(raw_timeline, list) or not raw_timeline:
        raise ValueError("vlm_json.timeline must be a non-empty list.")

    parsed_segments: list[tuple[float, int, dict[str, Any]]] = []
    empty_visual_count = 0
    cursor = 0.0
    for orig_idx, seg in enumerate(raw_timeline):
        if not isinstance(seg, dict):
            continue
        vis_probe = _normalize_h3_visual_field(seg.get("visual"))
        if not vis_probe:
            empty_visual_count += 1
            has_other = bool(seg.get("speech_lines") or seg.get("speech") or str(seg.get("sounds") or "").strip() or str(seg.get("music") or "").strip())
            if not has_other:
                continue
        raw_start = seg.get("start_seconds")
        raw_end = seg.get("end_seconds")
        try:
            start_val = max(0.0, float(raw_start)) if raw_start is not None else cursor
        except (TypeError, ValueError):
            start_val = cursor
        try:
            end_val = float(raw_end) if raw_end is not None else start_val + fallback_dur
        except (TypeError, ValueError):
            end_val = start_val + fallback_dur
        if end_val <= start_val:
            end_val = start_val + fallback_dur
        cursor = end_val
        parsed_segments.append((start_val, orig_idx, {**seg, "_start": start_val, "_end": end_val}))

    if not parsed_segments:
        raise ValueError("vlm_json.timeline does not contain any valid segment objects.")
    parsed_segments.sort(key=lambda item: (item[0], item[1]))

    audio_obj = doc.get("audio_channels")
    if not isinstance(audio_obj, dict):
        raise ValueError("vlm_json.audio_channels must be an object.")
    overall_soundscape = str(audio_obj.get("overall_soundscape") or "").strip()
    non_diegetic_music = str(audio_obj.get("non_diegetic_music") or "N/A").strip() or "N/A"

    if "definitions" in locals():
        valid_subjects: set[str] = {f"<Subject {d['id']}>" for d in definitions if isinstance(d, dict) and d.get("kind") == "subject" and isinstance(d.get("id"), int) and d["id"] >= 1}
    elif isinstance(doc.get("subjects"), list) and (config or {}).get("envelope") != "standalone_5":
        valid_subjects = {f"<Subject {int(s['id'])}>" for s in doc["subjects"] if isinstance(s, dict) and isinstance(s.get("id"), int) and int(s["id"]) >= 1}
    else:
        valid_subjects = set()

    segments: list[dict[str, Any]] = []
    prev_end = 0.0
    shot_counter = 1
    prev_speech_sig: tuple[str, ...] | None = None
    for seg_idx, (_, _, seg) in enumerate(parsed_segments, 1):
        start_val = seg["_start"] if seg_idx == 1 else max(seg["_start"], prev_end)
        end_val = seg["_end"]
        if end_val <= start_val:
            end_val = start_val + fallback_dur
        prev_end = end_val

        visual_raw = _normalize_h3_visual_field(seg.get("visual"))
        inline_shot = _H3_LEADING_SHOT_RE.match(visual_raw)
        if inline_shot:
            visual_text = visual_raw[inline_shot.end():].strip()
        else:
            visual_text = visual_raw

        if seg_idx == 1:
            has_shot = True
            shot_num = 1
        else:
            raw_cut = seg.get("is_hard_cut")
            raw_shot = seg.get("shot_number")
            parsed_raw_shot = _safe_positive_int(raw_shot, 0) if raw_shot is not None else 0
            parsed_inline_shot = int(inline_shot.group(1)) if inline_shot is not None else 0
            is_cut = bool(raw_cut) or (raw_cut is None and parsed_raw_shot > shot_counter) or (parsed_inline_shot > shot_counter)
            has_shot = is_cut
            if is_cut:
                cand_shot = parsed_raw_shot if parsed_raw_shot > 0 else (parsed_inline_shot if parsed_inline_shot > 0 else shot_counter + 1)
                shot_counter = max(shot_counter + 1, cand_shot)
            shot_num = shot_counter
        if has_shot and re.search(rf"\[Shot\s+{shot_num}\]", visual_text, re.IGNORECASE):
            if seg_idx == 1:
                visual_text = re.sub(rf"\s*\[Shot\s+{shot_num}\]\s*", " ", visual_text, flags=re.IGNORECASE).strip()
            else:
                has_shot = False

        raw_sounds = _H3_LEADING_CHANNEL_RE.sub("", str(seg.get("sounds") or "").strip()).strip()
        sounds_text = "" if _is_h3_placeholder(raw_sounds) else raw_sounds

        normalized_speech: list[dict[str, Any]] = []
        raw_speech_list = seg.get("speech_lines")
        if isinstance(raw_speech_list, list):
            candidates = [entry for entry in raw_speech_list if isinstance(entry, dict)]
        elif isinstance(seg.get("speech"), dict):
            candidates = [seg["speech"]]
        elif isinstance(seg.get("speech"), list):
            candidates = [entry for entry in seg["speech"] if isinstance(entry, dict)]
        else:
            candidates = []
        for sp_cand in candidates:
            salvaged = _salvage_animal_sound_speech_entry(sp_cand, valid_subjects)
            if salvaged is not None:
                if not re.search(rf"\b{re.escape(salvaged[0][:4])}", sounds_text, re.IGNORECASE):
                    if sounds_text:
                        if not sounds_text.endswith((".", "!", "?")):
                            sounds_text += "."
                        sounds_text = f"{sounds_text} {salvaged[1]}"
                    else:
                        sounds_text = salvaged[1]
                continue
            norm_sp = _normalize_h3_speech_entry(sp_cand, "English")
            if norm_sp is not None:
                normalized_speech.append(norm_sp)
        cur_sig = tuple(f"{sp.get('subject', '')}|{sp.get('speaker', '')}|{sp.get('text', '')}" for sp in normalized_speech)
        if cur_sig and cur_sig == prev_speech_sig:
            normalized_speech = []
        elif cur_sig:
            prev_speech_sig = cur_sig

        speech_field: Any
        if not normalized_speech:
            speech_field = {"enabled": False, "speaker": "S1", "subject": "", "language": "English", "text": ""}
        elif len(normalized_speech) == 1:
            speech_field = normalized_speech[0]
        else:
            speech_field = normalized_speech

        raw_music = _H3_LEADING_CHANNEL_RE.sub("", str(seg.get("music") or "").strip()).strip()
        music_text = "" if _is_h3_placeholder(raw_music) else raw_music
        if audio_mode == "audio_reference" and _H3_AUDIO_TAG_RE.search(music_text):
            music_text = _strip_invalid_h3_tags_from_text(music_text, {f"<Audio {n}>" for n in _H3_AUDIO_TAG_RE.findall(music_text)})

        segments.append({
            "start": round(start_val, precision),
            "end": round(end_val, precision),
            "has_shot": has_shot,
            "shot": shot_num,
            "visual": visual_text,
            "speech": speech_field,
            "sounds": {
                "enabled": bool(sounds_text),
                "text": sounds_text
            },
            "music": {
                "enabled": bool(music_text),
                "text": music_text
            },
        })

    scene_cut_warnings: list[str] = []
    scene_cut_log_summary = ""
    if config and config.get("detected_scene_cuts") is not None:
        raw_cfg_cuts = _parse_detected_scene_cuts(config.get("detected_scene_cuts"))
        if raw_cfg_cuts is not None:
            cut_tol = max(0.0, float(config.get("scene_cut_tolerance", 0.5) if config.get("scene_cut_tolerance") is not None else 0.5))
            scene_cut_warnings, scene_cut_log_summary = _apply_detected_scene_cuts_to_segments(segments, raw_cfg_cuts, cut_tol, precision)

    # Normalize bare tags and run deterministic Tier 1 alias/possessive/pronoun autocorrection when active.
    defined_subject_ids = {int(d["id"]) for d in definitions if d.get("kind") == "subject" and isinstance(d.get("id"), int)}
    for entry in definitions:
        if entry.get("kind") is None and entry.get("raw"):
            for sid_str in _H3_SUBJECT_TAG_RE.findall(str(entry["raw"])):
                defined_subject_ids.add(int(sid_str))

    alias_policy = str((config or {}).get("alias_policy") or "relaxed")
    autocorrections_log: list[dict[str, str]] = []
    autocorrect_warnings: list[str] = []
    tier1_flags: list[dict[str, Any]] = []

    if policy != "ignore":
        if auto_correct_aliases:
            fields_bundle = {
                "definitions": definitions,
                "summary_caption": summary_caption,
                "retention_lines": retention_lines,
                "overall_soundscape": overall_soundscape,
                "non_diegetic_music": non_diegetic_music,
                "segments": segments,
            }
            autocorrections_log, autocorrect_warnings, tier1_flags = autocorrect_h3_compiled_fields(
                fields_bundle,
                defined_subject_ids=defined_subject_ids,
                alias_policy=alias_policy,
                config=config,
                normalize_media_tags=True,
                auto_correct_aliases=True,
            )
            summary_caption = fields_bundle["summary_caption"]
            overall_soundscape = fields_bundle["overall_soundscape"]
            non_diegetic_music = fields_bundle["non_diegetic_music"]
        else:
            for entry in definitions:
                if entry.get("raw"):
                    entry["raw"] = _normalize_bare_h3_media_tags(entry["raw"], config, defined_subject_ids)
                if entry.get("text"):
                    entry["text"] = _normalize_bare_h3_media_tags(entry["text"], config, defined_subject_ids)
            retention_lines = [_normalize_bare_h3_media_tags(line, config, defined_subject_ids) for line in retention_lines]
            summary_caption = _normalize_bare_h3_media_tags(summary_caption, config, defined_subject_ids)
            overall_soundscape = _normalize_bare_h3_media_tags(overall_soundscape, config, defined_subject_ids)
            non_diegetic_music = _normalize_bare_h3_media_tags(non_diegetic_music, config, defined_subject_ids)
            for seg in segments:
                seg["visual"] = _normalize_bare_h3_media_tags(seg["visual"], config, defined_subject_ids)
                seg["sounds"]["text"] = _normalize_bare_h3_media_tags(seg["sounds"]["text"], config, defined_subject_ids)
                seg["music"]["text"] = _normalize_bare_h3_media_tags(seg["music"]["text"], config, defined_subject_ids)
                sp_items = seg["speech"] if isinstance(seg["speech"], list) else [seg["speech"]]
                for sp in sp_items:
                    if isinstance(sp, dict) and sp.get("enabled"):
                        if sp.get("subject"):
                            sp["subject"] = _normalize_bare_h3_media_tags(sp["subject"], config, defined_subject_ids)
                        if sp.get("delivery"):
                            sp["delivery"] = _normalize_bare_h3_media_tags(sp["delivery"], config, defined_subject_ids)
                        if sp.get("post_note"):
                            sp["post_note"] = _normalize_bare_h3_media_tags(sp["post_note"], config, defined_subject_ids)
                        if sp.get("raw"):
                            d_match = re.match(r"^(.*?)(<d>\[[^\]]*\]\s*.*?</d>)(.*)$", str(sp["raw"]), flags=re.DOTALL)
                            if d_match:
                                pre = _normalize_bare_h3_media_tags(d_match.group(1), config, defined_subject_ids)
                                post = _normalize_bare_h3_media_tags(d_match.group(3), config, defined_subject_ids)
                                sp["raw"] = f"{pre}{d_match.group(2)}{post}".strip()

    # Tag bound verification (honors flexible None bounds while rejecting <= 0 or > explicit max).
    if config and policy != "ignore":
        probe_texts = [d.get("raw", "") for d in definitions] + [summary_caption] + retention_lines + [overall_soundscape, non_diegetic_music]
        for seg in segments:
            probe_texts.extend([seg["visual"], seg["sounds"]["text"], seg["music"]["text"]])
            sp_items = seg["speech"] if isinstance(seg["speech"], list) else [seg["speech"]]
            for sp in sp_items:
                if isinstance(sp, dict):
                    probe_texts.extend([sp.get("raw", ""), sp.get("subject", ""), sp.get("text", ""), sp.get("delivery", ""), sp.get("post_note", "")])
        invalid_tags = find_undeclared_h3_tags("\n".join(probe_texts), config)
        if invalid_tags:
            msg = f"VLM output contains undeclared downstream reference tags: {', '.join(invalid_tags)}. The downstream video model will not receive these media inputs."
            if policy == "raise_error":
                raise ValueError(msg)
            if policy == "sanitize_and_warn":
                logging.warning("[UC_MiniMaxH3JSONToPrompt] %s Sanitizing undeclared tags.", msg)
                invalid_set = set(invalid_tags)
                cleaned_defs: list[dict[str, Any]] = []
                for entry in definitions:
                    if entry.get("subject_id", "") in invalid_set:
                        continue
                    if entry.get("raw"):
                        entry["raw"] = _strip_invalid_h3_tags_from_text(entry["raw"], invalid_set)
                    if entry.get("text"):
                        entry["text"] = _strip_invalid_h3_tags_from_text(entry["text"], invalid_set)
                    if entry.get("kind") == "subject" and re.fullmatch(r"<Subject\s+\d+>\s*(?::|\bis\b|\bare\b)?\s*\.?", str(entry.get("raw") or "").strip(), re.IGNORECASE):
                        continue
                    cleaned_defs.append(entry)
                definitions = cleaned_defs
                retention_lines = [line for line in retention_lines if not any(tag in line for tag in invalid_set)]
                summary_caption = _strip_invalid_h3_tags_from_text(summary_caption, invalid_set)
                overall_soundscape = _strip_invalid_h3_tags_from_text(overall_soundscape, invalid_set)
                non_diegetic_music = _strip_invalid_h3_tags_from_text(non_diegetic_music, invalid_set) or "N/A"
                for seg in segments:
                    seg["visual"] = _strip_invalid_h3_tags_from_text(seg["visual"], invalid_set)
                    sp_items = seg["speech"] if isinstance(seg["speech"], list) else [seg["speech"]]
                    for sp in sp_items:
                        if isinstance(sp, dict):
                            for field_name in ("raw", "subject", "text", "delivery", "post_note"):
                                if sp.get(field_name):
                                    sp[field_name] = _strip_invalid_h3_tags_from_text(sp[field_name], invalid_set)
                    seg["sounds"]["text"] = _strip_invalid_h3_tags_from_text(seg["sounds"]["text"], invalid_set)
                    seg["sounds"]["enabled"] = bool(seg["sounds"]["text"])
                    seg["music"]["text"] = _strip_invalid_h3_tags_from_text(seg["music"]["text"], invalid_set)
                    seg["music"]["enabled"] = bool(seg["music"]["text"])

    retention_lines = _renumber_h3_timeline_speakers(segments, definitions, retention_lines)

    if config and config.get("audio_mode") == "audio_reuse":
        sep_audio1_override = bool(config.get("separate_audio1_override", False))
        music_stripped = non_diegetic_music.strip()
        if not music_stripped.startswith("<Audio") and not (sep_audio1_override and music_stripped == "No additional music requested."):
            reuse_audio_tag = ""
            for rline in retention_lines:
                rm = re.search(r"<Audio\s+(\d+)>\s*:\s*(?:fully_copy|partially_copy)\b", rline, re.IGNORECASE)
                if rm:
                    reuse_audio_tag = f"<Audio {int(rm.group(1))}>"
                    break
            if not reuse_audio_tag:
                sm = re.match(r"^<Audio\s+(\d+)>", overall_soundscape.strip())
                if sm:
                    reuse_audio_tag = f"<Audio {int(sm.group(1))}>"
            if not reuse_audio_tag:
                for entry in definitions:
                    dm = re.search(r"<Audio\s+(\d+)>", str(entry.get("subject_id") or entry.get("raw") or ""))
                    if dm:
                        reuse_audio_tag = f"<Audio {int(dm.group(1))}>"
                        break
            if not reuse_audio_tag:
                reuse_audio_tag = "<Audio 1>"
            if not music_stripped or re.fullmatch(r"(?:n/?a|none)\.?", music_stripped, re.IGNORECASE):
                non_diegetic_music = f"{reuse_audio_tag} provides the reused music and soundtrack across the video."
            else:
                non_diegetic_music = f"{reuse_audio_tag} {music_stripped}"

    if compiler_mode == "base":
        base_state = default_h3_base_prompt_state()
        base_state["task"] = "T2VA"
        base_state["precision"] = precision
        base_state["duration"] = round(prev_end, precision) if prev_end > 0 else fallback_dur
        base_state["description"]["mode"] = "timeline"
        base_state["description"]["segment_duration"] = fallback_dur
        base_state["segments"] = segments
        base_state["overall_soundscape"] = overall_soundscape
        base_state["non_diegetic_music"] = non_diegetic_music
        prompt_state_str = json.dumps(base_state, ensure_ascii=False)
        compiled_prompt = compile_h3_base_prompt(prompt_state_str)
    else:
        state = default_h3_prompt_state()
        state["precision"] = precision
        state["definitions"] = definitions
        state["summary"] = {"task_types": task_types, "text": summary_caption}
        state["retention"] = retention_lines
        state["detailed"]["has_timeline"] = True
        state["detailed"]["segment_duration"] = fallback_dur
        state["segments"] = segments
        state["overall_soundscape"] = overall_soundscape
        state["non_diegetic_music"] = non_diegetic_music
        prompt_state_str = json.dumps(state, ensure_ascii=False)
        compiled_prompt = compile_h3_prompt(prompt_state_str)

    validation_cfg = dict(config) if config else {"envelope": envelope}
    if empty_visual_count > 0:
        validation_cfg["_empty_visual_segments"] = empty_visual_count
    alias_errors_as_warnings = policy == "sanitize_and_warn"
    report = validate_compiled_h3_prompt(compiled_prompt, validation_cfg, alias_errors_as_warnings=alias_errors_as_warnings)
    if autocorrect_warnings:
        report["warnings"].extend(autocorrect_warnings)
    if scene_cut_warnings:
        report["warnings"].extend(scene_cut_warnings)
    report["autocorrections"] = autocorrections_log
    report["flagged_lines"] = ([] if policy == "ignore" else detect_h3_flagged_lines(
        compiled_prompt,
        report,
        defined_subject_ids=defined_subject_ids,
        alias_policy=alias_policy,
        tier1_flags=tier1_flags,
    ))
    persisted_validation_cfg: dict[str, Any] = {}
    for k in _VALIDATION_CONFIG_KEYS:
        if k in validation_cfg:
            val = validation_cfg[k]
            persisted_validation_cfg[k] = list(val) if isinstance(val, tuple) else val
    persisted_validation_cfg["alias_errors_as_warnings"] = alias_errors_as_warnings
    report["validation_config"] = persisted_validation_cfg
    final_shots = max((int(seg.get("shot", 1)) for seg in segments), default=1)
    total_dur = float(segments[-1]["end"]) if segments else 0.0
    cut_part = f" | scene_cuts={scene_cut_log_summary}" if scene_cut_log_summary else ""
    logging.info(
        "[UC_MiniMaxH3JSONToPrompt] preset=%s (%s) | segments=%d (%.2fs) | shots=%d%s | valid=%s (errors=%d, warnings=%d)",
        report["base_preset"],
        report["envelope"],
        len(segments),
        total_dur,
        final_shots,
        cut_part,
        report["valid"],
        len(report["errors"]),
        len(report["warnings"]),
    )
    if report["errors"] or report["warnings"]:
        logging.warning("[UC_MiniMaxH3JSONToPrompt] Diagnostics | errors=%s | warnings=%s", report["errors"], report["warnings"])
    return compiled_prompt, prompt_state_str, json.dumps(report, ensure_ascii=False)

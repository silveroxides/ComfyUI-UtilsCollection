"""Window-aligned timeline parsing and slicing for long MiniMax H3 prompts."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from typing import Any

H3_FPS = 24.0
H3_FRAME_BASE = 5
H3_FRAME_GROUP = 17
H3_LATENT_BASE = 2
H3_LATENT_GROUP = 5
MINIMAX_H3_CONTEXT_CONFIG_TYPE = "MINIMAX_H3_CONTEXT_CONFIG"
H3_TIMELINE_MODES = ("context_windows", "clip_continuation")
H3_STRADDLING_SPEECH_MODES = ("split_by_words", "majority_window", "duplicate")


def h3_snap_frame_count(n: int) -> int:
    """Snap frame count upward onto MiniMax H3's 17n+5 temporal grid (minimum 5)."""
    frames = max(H3_FRAME_BASE, int(n))
    rem = (frames - H3_FRAME_BASE) % H3_FRAME_GROUP
    return frames if rem == 0 else frames + (H3_FRAME_GROUP - rem)


_TIME_TOKEN_PATTERN = r"(?:(?P<{p}m>\d+):)?(?P<{p}s>\d+(?:\.\d+)?)(?P<{p}u>s)?"
_TIMESTAMP_HEADER_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<open>\[)?" + _TIME_TOKEN_PATTERN.format(p="a") + r"\s*[-–—]\s*" + _TIME_TOKEN_PATTERN.format(p="b") + r"(?P<close>\])?(?P<colon>:)?(?P<rest>[ \t]*.*)$")
_FOOTER_HEADER_RE = re.compile(r"^[ \t]*(?:summary|overall_soundscape|non_diegetic_music|audio_channels)\s*:", re.IGNORECASE)
_TOP_LEVEL_SECTION_RE = re.compile(r"^[ \t]*(?:subject_definitions|retention_analysis|summary|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music|audio_channels|timeline)\s*:", re.IGNORECASE)
_SUMMARY_HEADER_RE = re.compile(r"^([ \t]*summary\s*:)(.*)$", re.IGNORECASE)
_SQUARE_BRACKET_TAG_RE = re.compile(r"\[[^\[\]\r\n]+\]")
_SHOT_TAG_RE = re.compile(r"\[Shot\s+\d+\]")
_VISUAL_PREFIX_RE = re.compile(r"^([ \t]*\[VISUAL\]\s*:\s*)(.*)$", re.IGNORECASE)
_CHANNEL_HEADER_RE = re.compile(r"^[ \t]*\[(?:VISUAL|SPEECH|SOUNDS|MUSIC)\]\s*:", re.IGNORECASE)
_SUBJECT_APPOSITIVE_RE = re.compile(r"<Subject\s+(\d+)>\s*,\s*([^.,;\n]{4,140}?)\s*,")
_SUBJECT_IS_RE = re.compile(r"<Subject\s+(\d+)>\s+is\s+([^.\n]{4,160}?)\.")
_SUBJECT_TAG_RE = re.compile(r"<Subject\s+(\d+)>")


def h3_frames_to_video_latents(frame_count: int) -> int:
    frames = max(H3_FRAME_BASE, int(frame_count))
    return H3_LATENT_BASE if frames <= H3_FRAME_BASE else ((frames - H3_FRAME_BASE) // H3_FRAME_GROUP) * H3_LATENT_GROUP + H3_LATENT_BASE


def h3_latent_pixel_starts(latent_t: int) -> list[int]:
    """Pixel frame index where each H3 video latent starts (plus final end frame)."""
    starts = [0]
    for k in range(max(0, int(latent_t))):
        starts.append(starts[-1] + (1 if k % H3_LATENT_GROUP == 0 else 4))
    return starts


def _parse_time_parts(minutes: str | None, seconds: str) -> float:
    sec = float(seconds)
    if minutes is not None:
        return int(minutes) * 60.0 + sec
    return sec


def _detect_time_style(match: re.Match[str]) -> dict[str, Any]:
    raw_a = match.group("as")
    raw_b = match.group("bs")
    decimals = 2
    for token in (raw_a, raw_b):
        if "." in token:
            decimals = max(decimals, len(token.split(".", 1)[1]))
    decimals = min(3, decimals)
    return {
        "bracketed": bool(match.group("open") and match.group("close")),
        "colon": bool(match.group("colon")),
        "suffix_s": bool(match.group("au") or match.group("bu")),
        "use_mmss": match.group("am") is not None or match.group("bm") is not None,
        "decimals": decimals,
    }


def _format_timestamp(seconds: float, style: dict[str, Any]) -> str:
    val = max(0.0, float(seconds))
    decimals = int(style.get("decimals", 2))
    if style.get("use_mmss"):
        mins = int(val // 60)
        rem = val - mins * 60.0
        width = 3 + decimals
        body = f"{mins:02d}:{rem:0{width}.{decimals}f}"
    else:
        width = 3 + decimals
        body = f"{val:0{width}.{decimals}f}"
    if style.get("suffix_s"):
        body += "s"
    return body


def _format_interval_header(start_s: float, end_s: float, style: dict[str, Any]) -> str:
    a = _format_timestamp(start_s, style)
    b = _format_timestamp(end_s, style)
    core = f"{a}-{b}"
    if style.get("bracketed", True):
        core = f"[{core}]"
    if style.get("colon", True):
        core += ":"
    return core


def _parse_explicit_overlap_frames(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("tail_frames must be an integer or frame count string, not a boolean.")
    if isinstance(value, (int, float)):
        return max(0, int(value))
    text = str(value).strip()
    if not text:
        return None
    match = re.search(r"\((\d+)\s*frames?\)", text, re.IGNORECASE)
    if match:
        return max(0, int(match.group(1)))
    try:
        return max(0, int(float(text)))
    except ValueError as exc:
        raise ValueError(f"Unsupported tail_frames overlap value {value!r}.") from exc


def compute_h3_timeline_windows(
    total_frames: int,
    context_length: int = 124,
    context_overlap: int = 5,
    mode: str = "context_windows",
    segment_lengths: list[int] | tuple[int, ...] | None = None,
    tail_frames: int | str | None = None,
    trim_trailing_frames: list[int] | tuple[int, ...] | int | None = None,
) -> list[dict[str, Any]]:
    """Compute exact MiniMax H3 17n+5 temporal windows in both latent and frame/second coordinates."""
    resolved_mode = str(mode or "context_windows").strip().lower()
    if resolved_mode not in H3_TIMELINE_MODES:
        raise ValueError(f"Unsupported H3 timeline window mode '{mode}'. Expected one of {H3_TIMELINE_MODES}.")

    explicit_ov = _parse_explicit_overlap_frames(tail_frames)
    explicit_pads: list[int] | None = None
    if trim_trailing_frames is not None:
        raw_pads = trim_trailing_frames if isinstance(trim_trailing_frames, (list, tuple)) else [trim_trailing_frames]
        parsed_pads = [max(0, int(item)) for item in raw_pads if item is not None]
        if parsed_pads:
            explicit_pads = parsed_pads

    if segment_lengths:
        seg_windows: list[tuple[int, int, int, int, str, int, str]] = []
        curr_start = 0
        prev_real_end = 0
        for idx, raw_seg in enumerate(segment_lengths):
            seg_len = h3_snap_frame_count(max(H3_FRAME_BASE, int(raw_seg)))
            if explicit_pads is not None:
                seg_pad = explicit_pads[idx] if idx < len(explicit_pads) else explicit_pads[-1]
                pad_source = "trim_trailing_frames"
            elif hasattr(raw_seg, "_uc_padded_frames"):
                seg_pad = max(0, int(getattr(raw_seg, "_uc_padded_frames") or 0))
                pad_source = "lengths_metadata"
            else:
                seg_pad = 0
                pad_source = "none"

            if idx == 0:
                start_frame = 0
                seg_ov = 0
                ov_source = "first_segment"
            else:
                if explicit_ov is not None:
                    seg_ov = explicit_ov
                    ov_source = "tail_frames"
                elif hasattr(raw_seg, "_uc_overlap_frames"):
                    seg_ov = max(0, int(getattr(raw_seg, "_uc_overlap_frames")))
                    ov_source = "lengths_metadata"
                else:
                    seg_ov = max(0, int(context_overlap or 0))
                    ov_source = "chunk_overlap"
                seg_ov = min(seg_ov, max(0, prev_real_end - curr_start - 1), max(0, seg_len - 1))
                start_frame = max(0, prev_real_end - seg_ov)
            end_frame = start_frame + seg_len
            real_end = max(start_frame + 1, end_frame - seg_pad)
            seg_windows.append((start_frame, end_frame, seg_len, seg_ov, ov_source, seg_pad, pad_source))
            curr_start = start_frame
            prev_real_end = real_end

        max_end_frame = max(end_frame for _, end_frame, *_ in seg_windows)
        snapped_total = h3_snap_frame_count(max(max_end_frame, int(total_frames))) if int(total_frames or 0) > 0 else max_end_frame
        grid_lat = h3_frames_to_video_latents(h3_snap_frame_count(snapped_total))
        starts = h3_latent_pixel_starts(grid_lat)
        total_lat = max(1, bisect_left(starts, snapped_total, 1, len(starts)))
        windows: list[dict[str, Any]] = []
        for idx, (start_frame, end_frame, frame_span, seg_ov, ov_source, seg_pad, pad_source) in enumerate(seg_windows):
            # Map cumulative pixel offsets against MiniMax H3's (1, 4, 4, 4, 4) latent-start schedule rather than duration math.
            start_lat = max(0, bisect_right(starts, start_frame, 0, grid_lat) - 1) if start_frame > 0 else 0
            end_lat = max(start_lat, min(grid_lat - 1, bisect_left(starts, end_frame, 1, len(starts)) - 1))
            windows.append({
                "window_index": idx,
                "start_latent": start_lat,
                "end_latent": end_lat,
                "latent_length": end_lat - start_lat + 1,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "frame_length": frame_span,
                "overlap_frames": seg_ov,
                "overlap_source": ov_source,
                "padded_frames": seg_pad,
                "padding_source": pad_source,
                "start_seconds": start_frame / H3_FPS,
                "end_seconds": end_frame / H3_FPS,
                "duration_seconds": frame_span / H3_FPS,
                "total_frames": snapped_total,
                "total_latents": total_lat,
            })
        return windows

    snapped_total = h3_snap_frame_count(max(H3_FRAME_BASE, int(total_frames)))
    snapped_len = h3_snap_frame_count(max(22, int(context_length)))
    snapped_ov = h3_snap_frame_count(max(H3_FRAME_BASE, int(context_overlap)))

    total_lat = h3_frames_to_video_latents(snapped_total)
    ctx_len = h3_frames_to_video_latents(snapped_len)
    ctx_ov = min(h3_frames_to_video_latents(snapped_ov), max(0, ctx_len - H3_LATENT_GROUP))
    starts = h3_latent_pixel_starts(total_lat)

    latent_spans: list[tuple[int, int]] = []
    if total_lat <= ctx_len:
        latent_spans.append((0, total_lat - 1))
    elif resolved_mode == "context_windows":
        # Exact mirror of comfy.context_windows.create_windows_static_standard
        delta = max(H3_LATENT_GROUP, ctx_len - ctx_ov)
        for start_idx in range(0, total_lat, delta):
            ending = start_idx + ctx_len
            if ending >= total_lat:
                final_start = max(0, total_lat - ctx_len)
                latent_spans.append((final_start, final_start + ctx_len - 1))
                break
            latent_spans.append((start_idx, ending - 1))
    else:
        # Sequential clip continuation advancing by (ctx_len - ctx_ov); final clip shrinks to exact remaining frames
        delta = max(H3_LATENT_GROUP, ctx_len - ctx_ov)
        start_idx = 0
        while start_idx < total_lat:
            ending = min(total_lat, start_idx + ctx_len)
            if ending - start_idx < H3_LATENT_BASE + H3_LATENT_GROUP and latent_spans:
                # Avoid a tiny stub clip shorter than 22 frames; pull start back one chunk if needed
                start_idx = max(0, total_lat - max(ctx_ov + H3_LATENT_GROUP, H3_LATENT_BASE + H3_LATENT_GROUP))
                ending = total_lat
            latent_spans.append((start_idx, ending - 1))
            if ending >= total_lat:
                break
            start_idx += delta

    windows: list[dict[str, Any]] = []
    for idx, (start_lat, end_lat) in enumerate(latent_spans):
        start_frame = starts[start_lat]
        end_frame = starts[end_lat + 1]
        frame_span = end_frame - start_frame
        start_s = start_frame / H3_FPS
        end_s = end_frame / H3_FPS
        windows.append({
            "window_index": idx,
            "start_latent": start_lat,
            "end_latent": end_lat,
            "latent_length": end_lat - start_lat + 1,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "frame_length": frame_span,
            "start_seconds": start_s,
            "end_seconds": end_s,
            "duration_seconds": frame_span / H3_FPS,
            "total_frames": snapped_total,
            "total_latents": total_lat,
        })
    return windows


def _extract_inline_anchors(segments: list[dict[str, Any]]) -> tuple[str, dict[int, str]]:
    """Extract opening setting sentence and inline <Subject N> appositive descriptors from earlier segments."""
    setting_sentence = ""
    subject_descriptors: dict[int, str] = {}

    for seg_idx, seg in enumerate(segments):
        in_visual = False
        for line in seg["lines"]:
            vm = _VISUAL_PREFIX_RE.match(line)
            if vm:
                in_visual = True
                vis_body = _SHOT_TAG_RE.sub("", vm.group(2)).strip()
            elif in_visual and not _CHANNEL_HEADER_RE.match(line):
                vis_body = line.strip()
            else:
                in_visual = False
                continue
            if seg_idx == 0 and vm and not setting_sentence:
                first_sent = vis_body.split(".", 1)[0].strip()
                if len(first_sent) >= 20 and not _SUBJECT_TAG_RE.search(first_sent):
                    setting_sentence = first_sent + "."
            for m in _SUBJECT_APPOSITIVE_RE.finditer(vis_body):
                sid = int(m.group(1))
                desc = m.group(2).strip()
                if sid not in subject_descriptors and desc:
                    subject_descriptors[sid] = desc
            for m in _SUBJECT_IS_RE.finditer(vis_body):
                sid = int(m.group(1))
                desc = m.group(2).strip()
                if sid not in subject_descriptors and desc:
                    subject_descriptors[sid] = desc

    return setting_sentence, subject_descriptors


def parse_h3_timeline_prompt(prompt: str) -> dict[str, Any] | None:
    """Parse a MiniMax H3 timeline prompt into prefix envelope, timestamped segments, and suffix envelope."""
    text = str(prompt or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    seg_starts: list[tuple[int, float, float, str, dict[str, Any]]] = []
    for idx, line in enumerate(lines):
        m = _TIMESTAMP_HEADER_RE.match(line)
        if not m:
            continue
        rest = (m.group("rest") or "").strip()
        has_brackets = bool(m.group("open") and m.group("close"))
        has_mmss = m.group("am") is not None or m.group("bm") is not None
        has_s_unit = bool(m.group("au") or m.group("bu"))
        both_decimal = "." in m.group("as") and "." in m.group("bs")
        has_colon_header = bool(m.group("colon")) and (not rest or bool(_CHANNEL_HEADER_RE.match(rest)))
        # Reject prose number ranges like "1-2 minutes later..." lacking explicit timestamp cues
        if not (has_brackets or has_mmss or has_s_unit or both_decimal or has_colon_header):
            continue
        start_s = _parse_time_parts(m.group("am"), m.group("as"))
        end_s = _parse_time_parts(m.group("bm"), m.group("bs"))
        if end_s < start_s:
            continue
        seg_starts.append((idx, start_s, end_s, rest, _detect_time_style(m)))

    if len(seg_starts) < 2:
        return None

    first_idx = seg_starts[0][0]
    prefix = "\n".join(lines[:first_idx]).rstrip("\n")
    style = seg_starts[0][4]

    footer_idx = len(lines)
    last_seg_start = seg_starts[-1][0]
    for idx in range(last_seg_start + 1, len(lines)):
        if _FOOTER_HEADER_RE.match(lines[idx]):
            footer_idx = idx
            break
    suffix = "\n".join(lines[footer_idx:]).strip("\n")

    segments: list[dict[str, Any]] = []
    for pos, (line_idx, start_s, end_s, rest, _seg_style) in enumerate(seg_starts):
        next_idx = seg_starts[pos + 1][0] if pos + 1 < len(seg_starts) else footer_idx
        body_lines = []
        if rest:
            body_lines.append(rest)
        body_lines.extend(lines[line_idx + 1:next_idx])
        while body_lines and not body_lines[-1].strip():
            body_lines.pop()
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        segments.append({
            "start_s": start_s,
            "end_s": end_s,
            "lines": body_lines,
        })

    has_subject_definitions = bool(re.search(r"(?mi)^\s*subject_definitions\s*:", prefix))
    uses_shot_tags = any(_SHOT_TAG_RE.search(line) for seg in segments for line in seg["lines"])
    setting_sentence, subject_descriptors = _extract_inline_anchors(segments)
    max_end_s = max(seg["end_s"] for seg in segments)

    return {
        "prefix": prefix,
        "segments": segments,
        "suffix": suffix,
        "style": style,
        "has_subject_definitions": has_subject_definitions,
        "uses_shot_tags": uses_shot_tags,
        "setting_sentence": setting_sentence,
        "subject_descriptors": subject_descriptors,
        "max_end_seconds": max_end_s,
    }


def _select_window_segments(segments: list[dict[str, Any]], win_start_s: float, win_end_s: float, min_segment_overlap_seconds: float = 0.25) -> list[dict[str, Any]]:
    overlapping: list[tuple[float, dict[str, Any]]] = []
    for seg in segments:
        ov_start = max(seg["start_s"], win_start_s)
        ov_end = min(seg["end_s"], win_end_s)
        ov_dur = ov_end - ov_start
        if ov_dur > 1e-4:
            overlapping.append((ov_dur, seg))
    if not overlapping:
        # Fallback to nearest segment by midpoint distance
        mid = 0.5 * (win_start_s + win_end_s)
        nearest = min(segments, key=lambda s: abs(0.5 * (s["start_s"] + s["end_s"]) - mid))
        return [nearest]

    threshold = max(0.0, float(min_segment_overlap_seconds))
    if threshold <= 0.0:
        return [seg for _, seg in overlapping]

    kept: list[dict[str, Any]] = []
    for ov_dur, seg in overlapping:
        seg_dur = max(1e-4, seg["end_s"] - seg["start_s"])
        min_keep = min(threshold, 0.25 * seg_dur)
        if ov_dur >= min_keep:
            kept.append(seg)
    if not kept:
        kept = [max(overlapping, key=lambda pair: pair[0])[1]]
    return kept


def _renumber_and_anchor_lines(
    selected: list[dict[str, Any]],
    *,
    uses_shot_tags: bool,
    inject_anchors: bool,
    setting_sentence: str,
    subject_descriptors: dict[int, str],
) -> list[list[str]]:
    shot_counter = 0
    injected_subjects: set[int] = set()
    injected_setting = False
    rendered: list[list[str]] = []

    for seg_pos, seg in enumerate(selected):
        out_lines: list[str] = []
        in_visual = False
        for line in seg["lines"]:
            vm = _VISUAL_PREFIX_RE.match(line)
            if vm:
                in_visual = True
                vis_prefix, vis_body = vm.group(1), vm.group(2).strip()
            elif in_visual and not _CHANNEL_HEADER_RE.match(line):
                vis_prefix, vis_body = "", line
            else:
                in_visual = False
                out_lines.append(line)
                continue

            if _SHOT_TAG_RE.search(vis_body):

                def _next_shot(_m: re.Match[str]) -> str:
                    nonlocal shot_counter
                    shot_counter += 1
                    return f"[Shot {shot_counter}]"

                vis_body = _SHOT_TAG_RE.sub(_next_shot, vis_body)
            elif vm and seg_pos == 0 and uses_shot_tags:
                shot_counter = 1
                vis_body = f"[Shot 1] {vis_body}"

            if inject_anchors:
                if vm and seg_pos == 0 and not injected_setting and setting_sentence:
                    setting_core = setting_sentence.rstrip(".")
                    if setting_core.lower() not in vis_body.lower():
                        shot_match = re.match(r"^(\[Shot\s+\d+\]\s*)(.*)$", vis_body)
                        if shot_match:
                            vis_body = f"{shot_match.group(1)}{setting_sentence} {shot_match.group(2)}"
                        else:
                            vis_body = f"{setting_sentence} {vis_body}"
                    injected_setting = True

                if subject_descriptors:

                    def _inject_subject_desc(match: re.Match[str], _body: str = vis_body) -> str:
                        sid = int(match.group(1))
                        tag = match.group(0)
                        if sid in injected_subjects or sid not in subject_descriptors:
                            return tag
                        desc = subject_descriptors[sid]
                        after_raw = _body[match.end():]
                        # Skip possessive forms like "<Subject 2>'s shoulder" so we inject on a clean mention
                        if after_raw.startswith(("'s", "\u2019s")):
                            return tag
                        injected_subjects.add(sid)
                        after = after_raw[:len(desc) + 8]
                        if desc.lower() in after.lower():
                            return tag
                        next_ch = after_raw[:1]
                        if next_ch in ".,;:!?":
                            return f"{tag}, {desc}"
                        return f"{tag}, {desc},"

                    vis_body = _SUBJECT_TAG_RE.sub(_inject_subject_desc, vis_body)

            out_lines.append(f"{vis_prefix}{vis_body}")
        rendered.append(out_lines)
    return rendered


def _prune_summary_section(text: str) -> str:
    """Keep only square-bracket task tags (e.g. [reference generation + audio reuse]) in any summary: section."""
    if not text or not re.search(r"(?mi)^[ \t]*summary\s*:", text):
        return text
    lines = text.split("\n")
    out: list[str] = []
    idx = 0
    n = len(lines)
    while idx < n:
        match = _SUMMARY_HEADER_RE.match(lines[idx])
        if not match:
            out.append(lines[idx])
            idx += 1
            continue
        header = match.group(1)
        inline_rest = match.group(2)
        body_lines = [inline_rest] if inline_rest.strip() else []
        idx += 1
        trailing_blanks = 0
        while idx < n and not _TOP_LEVEL_SECTION_RE.match(lines[idx]):
            if lines[idx].strip():
                body_lines.append(lines[idx])
                trailing_blanks = 0
            else:
                trailing_blanks += 1
            idx += 1
        tags = _SQUARE_BRACKET_TAG_RE.findall("\n".join(body_lines))
        if tags:
            joined = " ".join(tags)
            if inline_rest.strip():
                out.append(f"{header} {joined}")
            else:
                out.append(header)
                out.append(joined)
            if trailing_blanks > 0 and idx < n:
                out.append("")
        else:
            # Drop dangling blank line before the removed summary section if another blank line follows.
            while out and not out[-1].strip() and idx < n:
                out.pop()
    return "\n".join(out).strip("\n")


_SPEECH_D_TAG_RE = re.compile(r"^(\[SPEECH\]:.*?<d>(?:\[[^\]]+\]\s*)?)(.*?)(</d>.*)$", re.IGNORECASE | re.DOTALL)
_CLAUSE_PUNCT = (",", ";", ".", "!", "?", "\u2014")


def _split_words_across_slices(words: list[str], slice_durs: list[float], min_split_dur: float = 0.35) -> list[list[str]]:
    """Partition dialogue words across chronological window slices without duplication or ellipsis insertion."""
    if len(slice_durs) <= 1:
        return [list(words)] if slice_durs else []
    best_idx = max(range(len(slice_durs)), key=lambda i: slice_durs[i])
    eligible = [i for i, dur in enumerate(slice_durs) if dur >= min_split_dur]
    if len(words) < 2 or len(eligible) < 2:
        out = [[] for _ in slice_durs]
        out[best_idx] = list(words)
        return out

    sum_eligible = sum(slice_durs[i] for i in eligible)
    if sum_eligible <= 0.0:
        out = [[] for _ in slice_durs]
        out[best_idx] = list(words)
        return out

    n_words = len(words)
    n_elig = len(eligible)
    splits: list[int] = []
    cum_dur = 0.0
    prev_idx = 0
    for pos in range(1, n_elig):
        cum_dur += slice_durs[eligible[pos - 1]]
        raw_idx = round(n_words * (cum_dur / sum_eligible))
        min_idx = prev_idx + 1 if n_words >= n_elig else prev_idx
        max_idx = n_words - (n_elig - pos) if n_words >= n_elig else n_words
        idx = max(min_idx, min(max_idx, raw_idx))
        if idx > 0 and not words[idx - 1].endswith(_CLAUSE_PUNCT):
            if idx - 1 >= min_idx and idx >= 2 and words[idx - 2].endswith(_CLAUSE_PUNCT):
                idx -= 1
            elif idx + 1 <= max_idx and words[idx].endswith(_CLAUSE_PUNCT):
                idx += 1
        splits.append(idx)
        prev_idx = idx

    out = [[] for _ in slice_durs]
    bounds = [0, *splits, n_words]
    for pos, win_pos in enumerate(eligible):
        out[win_pos] = words[bounds[pos]:bounds[pos + 1]]
    return out


def _build_window_speech_overrides(
    windows: list[dict[str, Any]],
    selected_per_win: list[list[dict[str, Any]]],
    straddling_speech_mode: str = "split_by_words",
) -> dict[tuple[int, int], dict[int, str | None]]:
    """Compute per-window [SPEECH] line overrides for segments selected across multiple windows."""
    if straddling_speech_mode == "duplicate":
        return {}
    occurrences: dict[int, list[tuple[int, dict[str, Any], float]]] = {}
    prev_claimed_end: dict[int, float] = {}
    for w_idx, (win, win_segs) in enumerate(zip(windows, selected_per_win)):
        for seg in win_segs:
            seg_id = id(seg)
            prev_end = prev_claimed_end.get(seg_id, seg["start_s"])
            eff_start = max(seg["start_s"], win["start_seconds"], prev_end)
            eff_end = min(seg["end_s"], win["end_seconds"])
            eff_dur = max(0.0, eff_end - eff_start)
            prev_claimed_end[seg_id] = max(prev_end, eff_end)
            occurrences.setdefault(seg_id, []).append((w_idx, seg, eff_dur))

    overrides: dict[tuple[int, int], dict[int, str | None]] = {}
    for seg_id, occs in occurrences.items():
        if len(occs) < 2:
            continue
        sample_seg = occs[0][1]
        slice_durs = [dur for _, _, dur in occs]
        best_occ_idx = max(range(len(slice_durs)), key=lambda i: slice_durs[i])
        for line_idx, line in enumerate(sample_seg["lines"]):
            if not line.lstrip().startswith("[SPEECH]:"):
                continue
            match = _SPEECH_D_TAG_RE.match(line) if straddling_speech_mode == "split_by_words" else None
            if match:
                prefix_tag, body_text, suffix_tag = match.group(1), match.group(2), match.group(3)
                chunks = _split_words_across_slices(body_text.split(), slice_durs)
                for (w_idx, _, _), chunk_words in zip(occs, chunks):
                    overrides.setdefault((w_idx, seg_id), {})[line_idx] = (f"{prefix_tag}{' '.join(chunk_words)}{suffix_tag}" if chunk_words else None)
            else:
                for occ_i, (w_idx, _, _) in enumerate(occs):
                    if occ_i != best_occ_idx:
                        overrides.setdefault((w_idx, seg_id), {})[line_idx] = None
    return overrides


_SPEAKER_PAREN_GROUP_RE = re.compile(r"\(\s*(S[1-9][0-9]*(?:\s*,\s*S[1-9][0-9]*)*)\s*\)")


def _renumber_window_speakers(rendered_lines: list[list[str]], prefix: str) -> tuple[list[list[str]], str]:
    """Renumber per-window (Sx) speaker IDs sequentially from S1 and sync prefix metadata."""
    old_to_new: dict[str, str] = {}
    for seg_lines in rendered_lines:
        for line in seg_lines:
            if not line.lstrip().startswith("[SPEECH]:"):
                continue
            head = line.split("<d>", 1)[0] if "<d>" in line else line
            for m in _SPEAKER_PAREN_GROUP_RE.finditer(head):
                for tok in re.findall(r"S[1-9][0-9]*", m.group(1)):
                    if tok not in old_to_new:
                        old_to_new[tok] = f"S{len(old_to_new) + 1}"

    def _remap_group(match: re.Match[str], *, drop_unseen: bool) -> str:
        tokens = re.findall(r"S[1-9][0-9]*", match.group(1))
        mapped: list[str] = []
        seen: set[str] = set()
        for tok in tokens:
            new_tok = old_to_new.get(tok) if drop_unseen else old_to_new.get(tok, tok)
            if new_tok and new_tok not in seen:
                seen.add(new_tok)
                mapped.append(new_tok)
        if not mapped:
            return ""
        mapped.sort(key=lambda t: int(t[1:]))
        return f"({','.join(mapped)})"

    if old_to_new:
        new_rendered: list[list[str]] = []
        for seg_lines in rendered_lines:
            updated_seg: list[str] = []
            for line in seg_lines:
                if line.lstrip().startswith("[SPEECH]:"):
                    if "<d>" in line:
                        head, tail = line.split("<d>", 1)
                        head = _SPEAKER_PAREN_GROUP_RE.sub(lambda m: _remap_group(m, drop_unseen=False), head)
                        line = f"{head}<d>{tail}"
                    else:
                        line = _SPEAKER_PAREN_GROUP_RE.sub(lambda m: _remap_group(m, drop_unseen=False), line)
                updated_seg.append(line)
            new_rendered.append(updated_seg)
    else:
        new_rendered = rendered_lines

    if prefix and _SPEAKER_PAREN_GROUP_RE.search(prefix):
        new_prefix = _SPEAKER_PAREN_GROUP_RE.sub(lambda m: _remap_group(m, drop_unseen=True), prefix)
        new_prefix = re.sub(r" +([.,;:!?])", r"\1", re.sub(r" +(?=\n|$)", "", re.sub(r" {2,}", " ", new_prefix)))
    else:
        new_prefix = prefix

    return new_rendered, new_prefix


def slice_h3_timeline_prompt_for_windows(
    prompt: str,
    total_frames: int = 0,
    context_length: int = 124,
    context_overlap: int = 5,
    mode: str = "context_windows",
    rezero_timestamps: bool = True,
    preserve_subject_anchors: bool = True,
    repeat_if_no_timeline: bool = False,
    segment_lengths: list[int] | tuple[int, ...] | None = None,
    min_segment_overlap_seconds: float = 0.25,
    tail_frames: int | str | None = None,
    trim_trailing_frames: list[int] | tuple[int, ...] | int | None = None,
    prune_summary_prose: bool = False,
    straddling_speech_mode: str = "split_by_words",
) -> tuple[list[str], list[dict[str, Any]]]:
    """Slice a long MiniMax H3 timeline prompt into per-window prompts matching exact H3 temporal windows."""
    resolved_speech_mode = str(straddling_speech_mode or "split_by_words").strip().lower()
    if resolved_speech_mode not in H3_STRADDLING_SPEECH_MODES:
        raise ValueError(f"Unsupported H3 straddling speech mode '{straddling_speech_mode}'. Expected one of {H3_STRADDLING_SPEECH_MODES}.")
    parsed = parse_h3_timeline_prompt(prompt)
    resolved_total_frames = int(total_frames or 0)
    if resolved_total_frames <= 0 and not segment_lengths:
        if parsed is not None:
            resolved_total_frames = h3_snap_frame_count(max(22, int(round(parsed["max_end_seconds"] * H3_FPS))))
        else:
            resolved_total_frames = h3_snap_frame_count(max(22, int(context_length)))

    windows = compute_h3_timeline_windows(
        total_frames=resolved_total_frames,
        context_length=context_length,
        context_overlap=context_overlap,
        mode=mode,
        segment_lengths=segment_lengths,
        tail_frames=tail_frames,
        trim_trailing_frames=trim_trailing_frames,
    )

    if parsed is None or len(windows) <= 1:
        if repeat_if_no_timeline:
            return [str(prompt or "")] * len(windows), windows
        return [str(prompt or "")], windows[:1]

    prefix = parsed["prefix"]
    suffix = parsed["suffix"]
    if prune_summary_prose:
        prefix = _prune_summary_section(prefix)
        suffix = _prune_summary_section(suffix)
    style = parsed["style"]
    segments = parsed["segments"]
    need_inline_anchors = bool(preserve_subject_anchors) and not parsed["has_subject_definitions"]

    selected_per_win = [_select_window_segments(segments, w["start_seconds"], w["end_seconds"], min_segment_overlap_seconds=min_segment_overlap_seconds) for w in windows]
    speech_overrides = _build_window_speech_overrides(windows, selected_per_win, straddling_speech_mode=resolved_speech_mode)

    window_prompts: list[str] = []
    for w_idx, win in enumerate(windows):
        win_start_s = win["start_seconds"]
        win_dur_s = win["duration_seconds"]
        raw_selected = selected_per_win[w_idx]
        selected: list[dict[str, Any]] = []
        for seg in raw_selected:
            seg_ovr = speech_overrides.get((w_idx, id(seg)))
            if not seg_ovr:
                selected.append(seg)
                continue
            new_lines = [seg_ovr[li] if li in seg_ovr else line for li, line in enumerate(seg["lines"])]
            selected.append({**seg, "lines": [line for line in new_lines if line is not None]})
        rendered_lines = _renumber_and_anchor_lines(
            selected,
            uses_shot_tags=parsed["uses_shot_tags"],
            inject_anchors=need_inline_anchors and win["window_index"] > 0,
            setting_sentence=parsed["setting_sentence"],
            subject_descriptors=parsed["subject_descriptors"],
        )
        win_prefix = prefix
        rendered_lines, win_prefix = _renumber_window_speakers(rendered_lines, win_prefix)

        # Compute contiguous window-local or original-time intervals
        intervals: list[tuple[float, float]] = []
        if rezero_timestamps:
            for seg in selected:
                rel_start = max(0.0, seg["start_s"] - win_start_s)
                rel_end = min(win_dur_s, seg["end_s"] - win_start_s)
                if rel_end <= rel_start:
                    rel_end = min(win_dur_s, rel_start + max(0.2, seg["end_s"] - seg["start_s"]))
                intervals.append((rel_start, rel_end))
            # Snap boundaries so timeline covers [0.00, win_dur_s] contiguously with positive durations
            n_seg = len(intervals)
            min_step = min(0.05, win_dur_s / max(1, n_seg))
            if n_seg == 1:
                intervals[0] = (0.0, win_dur_s)
            else:
                intervals[0] = (0.0, min(max(min_step, intervals[0][1]), win_dur_s - min_step * (n_seg - 1)))
                for idx in range(1, n_seg - 1):
                    prev_end = intervals[idx - 1][1]
                    max_end = win_dur_s - min_step * (n_seg - 1 - idx)
                    cur_end = min(max(prev_end + min_step, intervals[idx][1]), max_end)
                    intervals[idx] = (prev_end, cur_end)
                intervals[-1] = (intervals[-2][1], win_dur_s)
        else:
            for seg in selected:
                intervals.append((seg["start_s"], seg["end_s"]))

        blocks: list[str] = []
        for (a_s, b_s), seg_lines in zip(intervals, rendered_lines):
            header = _format_interval_header(a_s, b_s, style)
            block_text = "\n".join([header, *seg_lines]) if seg_lines else header
            blocks.append(block_text)

        timeline_body = "\n\n".join(blocks)
        parts = []
        if win_prefix:
            parts.append(win_prefix + "\n" + timeline_body)
        else:
            parts.append(timeline_body)
        if suffix:
            parts.append(suffix)
        window_prompts.append("\n\n".join(parts))

    return window_prompts, windows


def format_h3_window_preview_markdown(window_prompts: list[str], windows: list[dict[str, Any]], mode: str) -> str:
    """Format a concise Markdown inspection view of sliced H3 window prompts."""
    if not windows:
        return "No windows generated."
    total_frames = windows[0].get("total_frames", 0)
    header = (f"## MiniMax H3 Timeline Split ({mode})\n\n"
              f"- **Windows**: {len(window_prompts)}\n"
              f"- **Total frames**: {total_frames} ({total_frames / H3_FPS:.2f}s @ 24 fps)\n")
    sections = [header]
    for win, text in zip(windows, window_prompts):
        meta_parts = [f"frames {win['start_frame']}..{win['end_frame']}", f"{win['frame_length']}f"]
        if "overlap_frames" in win:
            meta_parts.append(f"overlap {win['overlap_frames']}f [{win.get('overlap_source', 'chunk_overlap')}]")
        if "padded_frames" in win and (win["padded_frames"] > 0 or win.get("padding_source") not in (None, "none")):
            meta_parts.append(f"padded {win['padded_frames']}f [{win.get('padding_source', 'none')}]")
        meta_parts.append(f"latents {win['start_latent']}..{win['end_latent']}")
        title = (f"### Window {win['window_index'] + 1} — "
                 f"{win['start_seconds']:.2f}s..{win['end_seconds']:.2f}s "
                 f"({', '.join(meta_parts)})")
        sections.append(f"{title}\n\n```text\n{text}\n```")
    return "\n\n".join(sections)

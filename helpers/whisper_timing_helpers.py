"""Word alignment adapted from OpenAI Whisper (MIT).

Native attention stays on ComfyUI's selected backend. The alignment pass captures
only the calibrated cross-attention heads; DTW runs on CPU without Triton/Numba.
"""
from __future__ import annotations

import base64
import gzip
import itertools
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from comfy.model_management import throw_exception_if_processing_interrupted

TOKENS_PER_SECOND = 50

_ALIGNMENT_HEADS = {
    "tiny.en": b"ABzY8J1N>@0{>%R00Bk>$p{7v037`oCl~+#00",
    "tiny": b"ABzY8bu8Lr0{>%RKn9Fp%m@SkK7Kt=7ytkO",
    "base.en": b"ABzY8;40c<0{>%RzzG;p*o+Vo09|#PsxSZm00",
    "base": b"ABzY8KQ!870{>%RzyTQH3`Q^yNP!>##QT-<FaQ7m",
    "small.en": b"ABzY8>?_)10{>%RpeA61k&I|OI3I$65C{;;pbCHh0B{qLQ;+}v00",
    "small": b"ABzY8DmU6=0{>%Rpa?J`kvJ6qF(V^F86#Xh7JUGMK}P<N0000",
    "medium.en": b"ABzY8usPae0{>%R7<zz_OvQ{)4kMa0BMw6u5rT}kRKX;$NfYBv00*Hl@qhsU00",
    "medium": b"ABzY8B0Jh+0{>%R7}kK1fFL7w6%<-Pf*t^=N)Qr&0RR9",
    "large-v1": b"ABzY8r9j$a0{>%R7#4sLmoOs{s)o3~84-RPdcFk!JR<kSfC2yj",
    "large-v2": b"ABzY8zd+h!0{>%R7=D0pU<_bnWW*tkYAhobTNnu$jnkEkXqp)j;w1Tzk)UH3X%SZd&fFZ2fC2yj",
    "large-v3": b"ABzY8gWO1E0{>%R7(9S+Kn!D~%ngiGaR?*L!iJG9p-nab0JQ=-{D1-g00",
    "large": b"ABzY8gWO1E0{>%R7(9S+Kn!D~%ngiGaR?*L!iJG9p-nab0JQ=-{D1-g00",
    "large-v3-turbo": b"ABzY8j^C+e0{>%RARaKHP%t(lGR*)0g!tONPyhe`",
    "turbo": b"ABzY8j^C+e0{>%RARaKHP%t(lGR*)0g!tONPyhe`",
}


def alignment_heads(model_name, dims):
    mask = np.frombuffer(gzip.decompress(base64.b85decode(_ALIGNMENT_HEADS[model_name])), dtype=bool)
    mask = mask.reshape(dims.n_text_layer, dims.n_text_head)
    return {layer: np.flatnonzero(row).tolist() for layer, row in enumerate(mask) if row.any()}


def median_filter(x, filter_width):
    if x.shape[-1] <= filter_width // 2:
        return x
    padded = F.pad(x, (filter_width // 2, filter_width // 2), mode="reflect")
    return padded.unfold(-1, filter_width, 1).sort()[0][..., filter_width // 2]


def backtrace(trace: np.ndarray):
    i = trace.shape[0] - 1
    j = trace.shape[1] - 1
    trace[0, :] = 2
    trace[:, 0] = 1

    result = []
    while i > 0 or j > 0:
        result.append((i - 1, j - 1))

        if trace[i, j] == 0:
            i -= 1
            j -= 1
        elif trace[i, j] == 1:
            i -= 1
        elif trace[i, j] == 2:
            j -= 1
        else:
            raise ValueError("Unexpected trace[i, j]")

    result = np.array(result)
    return result[::-1, :].T


def dtw_cpu(x: np.ndarray):
    N, M = x.shape
    cost = np.ones((N + 1, M + 1), dtype=np.float32) * np.inf
    trace = -np.ones((N + 1, M + 1), dtype=np.float32)

    cost[0, 0] = 0
    for j in range(1, M + 1):
        if j % 100 == 0:
            throw_exception_if_processing_interrupted()
        for i in range(1, N + 1):
            c0 = cost[i - 1, j - 1]
            c1 = cost[i - 1, j]
            c2 = cost[i, j - 1]

            if c0 < c1 and c0 < c2:
                c, t = c0, 0
            elif c1 < c0 and c1 < c2:
                c, t = c1, 1
            else:
                c, t = c2, 2

            cost[i, j] = x[i - 1, j - 1] + c
            trace[i, j] = t

    return backtrace(trace)


def dtw(x):
    return dtw_cpu(x.double().cpu().numpy())


@dataclass
class WordTiming:
    word: str
    tokens: List[int]
    start: float
    end: float
    probability: float


def find_alignment(
    model: "Whisper",
    tokenizer: Tokenizer,
    text_tokens: List[int],
    mel: torch.Tensor,
    num_frames: int,
    *,
    medfilt_width: int = 7,
    qk_scale: float = 1.0,
) -> List[WordTiming]:
    if len(text_tokens) == 0:
        return []

    tokens = torch.tensor([
        *tokenizer.sot_sequence,
        tokenizer.no_timestamps,
        *text_tokens,
        tokenizer.eot,
    ]).to(model.device)

    scores = []
    logits = model(mel.unsqueeze(0), tokens.unsqueeze(0), alignment_scores=scores)[0]
    sampled_logits = logits[len(tokenizer.sot_sequence):, :tokenizer.eot]
    token_probs = sampled_logits.softmax(dim=-1)
    text_token_probs = token_probs[torch.arange(len(text_tokens), device=tokens.device), tokens[len(tokenizer.sot_sequence) + 1:-1]].tolist()
    weights = torch.cat(scores, dim=0)
    weights = weights[:, :, :num_frames // 2]
    weights = (weights * qk_scale).softmax(dim=-1)
    std, mean = torch.std_mean(weights, dim=-2, keepdim=True, unbiased=False)
    weights = (weights - mean) / std
    weights = median_filter(weights, medfilt_width)

    matrix = weights.mean(axis=0)
    matrix = matrix[len(tokenizer.sot_sequence):-1]
    text_indices, time_indices = dtw(-matrix)

    words, word_tokens = tokenizer.split_to_word_tokens(text_tokens + [tokenizer.eot])
    if len(word_tokens) <= 1:
        # return on eot only
        # >>> np.pad([], (1, 0))
        # array([0.])
        # This results in crashes when we lookup jump_times with float, like
        # IndexError: arrays used as indices must be of integer (or boolean) type
        return []
    word_boundaries = np.pad(np.cumsum([len(t) for t in word_tokens[:-1]]), (1, 0))

    jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
    jump_times = time_indices[jumps] / TOKENS_PER_SECOND
    start_times = jump_times[word_boundaries[:-1]]
    end_times = jump_times[word_boundaries[1:]]
    word_probabilities = [np.mean(text_token_probs[i:j]) for i, j in zip(word_boundaries[:-1], word_boundaries[1:])]

    return [WordTiming(word, tokens, start, end, probability) for word, tokens, start, end, probability in zip(words, word_tokens, start_times, end_times, word_probabilities)]


def merge_punctuations(alignment: List[WordTiming], prepended: str, appended: str):
    # merge prepended punctuations
    i = len(alignment) - 2
    j = len(alignment) - 1
    while i >= 0:
        previous = alignment[i]
        following = alignment[j]
        if previous.word.startswith(" ") and previous.word.strip() in prepended:
            # prepend it to the following word
            following.word = previous.word + following.word
            following.tokens = previous.tokens + following.tokens
            previous.word = ""
            previous.tokens = []
        else:
            j = i
        i -= 1

    # merge appended punctuations
    i = 0
    j = 1
    while j < len(alignment):
        previous = alignment[i]
        following = alignment[j]
        if not previous.word.endswith(" ") and following.word in appended:
            # append it to the previous word
            previous.word = previous.word + following.word
            previous.tokens = previous.tokens + following.tokens
            following.word = ""
            following.tokens = []
        else:
            i = j
        j += 1


def add_word_timestamps(
    *,
    segments: List[dict],
    model: "Whisper",
    tokenizer: Tokenizer,
    mel: torch.Tensor,
    num_frames: int,
    prepend_punctuations: str = "\"'“¿([{-",
    append_punctuations: str = "\"'.。,，!！?？:：”)]}、",
    last_speech_timestamp: float,
    time_offset: float,
    **kwargs,
):
    if len(segments) == 0:
        return

    text_tokens_per_segment = [[token for token in segment["tokens"] if token < tokenizer.eot] for segment in segments]

    text_tokens = list(itertools.chain.from_iterable(text_tokens_per_segment))
    alignment = find_alignment(model, tokenizer, text_tokens, mel, num_frames, **kwargs)
    word_durations = np.array([t.end - t.start for t in alignment])
    word_durations = word_durations[word_durations.nonzero()]
    median_duration = np.median(word_durations) if len(word_durations) > 0 else 0.0
    median_duration = min(0.7, float(median_duration))
    max_duration = median_duration * 2

    # hack: truncate long words at sentence boundaries.
    # a better segmentation algorithm based on VAD should be able to replace this.
    if len(word_durations) > 0:
        sentence_end_marks = ".。!！?？"
        # ensure words at sentence boundaries are not longer than twice the median word duration.
        for i in range(1, len(alignment)):
            if alignment[i].end - alignment[i].start > max_duration:
                if alignment[i].word in sentence_end_marks:
                    alignment[i].end = alignment[i].start + max_duration
                elif alignment[i - 1].word in sentence_end_marks:
                    alignment[i].start = alignment[i].end - max_duration

    merge_punctuations(alignment, prepend_punctuations, append_punctuations)

    word_index = 0

    for segment, text_tokens in zip(segments, text_tokens_per_segment):
        saved_tokens = 0
        words = []

        while word_index < len(alignment) and saved_tokens < len(text_tokens):
            timing = alignment[word_index]

            if timing.word:
                words.append(dict(
                    word=timing.word,
                    start=round(time_offset + timing.start, 2),
                    end=round(time_offset + timing.end, 2),
                    probability=timing.probability,
                ))

            saved_tokens += len(timing.tokens)
            word_index += 1

        # hack: truncate long words at segment boundaries.
        # a better segmentation algorithm based on VAD should be able to replace this.
        if len(words) > 0:
            # ensure the first and second word after a pause is not longer than
            # twice the median word duration.
            if words[0]["end"] - last_speech_timestamp > median_duration * 4 and (words[0]["end"] - words[0]["start"] > max_duration or (len(words) > 1 and words[1]["end"] - words[0]["start"] > max_duration * 2)):
                if (len(words) > 1 and words[1]["end"] - words[1]["start"] > max_duration):
                    boundary = max(words[1]["end"] / 2, words[1]["end"] - max_duration)
                    words[0]["end"] = words[1]["start"] = boundary
                words[0]["start"] = max(0, words[0]["end"] - max_duration)

            # prefer the segment-level start timestamp if the first word is too long.
            if (segment["start"] < words[0]["end"] and segment["start"] - 0.5 > words[0]["start"]):
                words[0]["start"] = max(0, min(words[0]["end"] - median_duration, segment["start"]))
            else:
                segment["start"] = words[0]["start"]

            # prefer the segment-level end timestamp if the last word is too long.
            if (segment["end"] > words[-1]["start"] and segment["end"] + 0.5 < words[-1]["end"]):
                words[-1]["end"] = max(words[-1]["start"] + median_duration, segment["end"])
            else:
                segment["end"] = words[-1]["end"]

            last_speech_timestamp = segment["end"]

        segment["words"] = words


_ANOMALY_PUNCTUATION = set("\"'“¿([{- .。,，!！?？:：”)]}、")
_SPEECH_FRAME_HOP = 160
_SPEECH_FRAME_LEN = 320
_SPEECH_N_FFT = 512
_SPEECH_ABS_FLOOR = 1.5e-3
_SPEECH_DEAD_PEAK = 1e-4


def compute_speech_frame_mask(waveform: torch.Tensor, sample_rate: int = 16000) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a 10 ms speech-band (300-3400 Hz) activity mask and Parseval-normalized RMS."""
    wav = waveform.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    n_samples = int(wav.numel())
    if n_samples == 0:
        return torch.zeros(0, dtype=torch.bool), torch.zeros(0, dtype=torch.float32)

    hop = _SPEECH_FRAME_HOP if sample_rate == 16000 else max(1, round(sample_rate * 0.01))
    frame_len = _SPEECH_FRAME_LEN if sample_rate == 16000 else hop * 2
    n_fft = _SPEECH_N_FFT if frame_len <= _SPEECH_N_FFT else 1 << (frame_len - 1).bit_length()
    n_frames = max(1, (n_samples + hop - 1) // hop)

    if float(wav.abs().max().item()) < _SPEECH_DEAD_PEAK:
        return torch.zeros(n_frames, dtype=torch.bool), torch.zeros(n_frames, dtype=torch.float32)

    pad_needed = max(0, (n_frames - 1) * hop + frame_len - n_samples)
    padded = F.pad(wav, (0, pad_needed)) if pad_needed > 0 else wav
    window = torch.hann_window(frame_len, dtype=torch.float32)
    frames = padded.unfold(0, frame_len, hop) * window
    spec = torch.fft.rfft(frames, n=n_fft)
    power = spec.real.square() + spec.imag.square()

    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    band_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    if not bool(band_mask.any().item()):
        band_mask = torch.ones_like(freqs, dtype=torch.bool)
    weights = torch.full((spec.shape[-1], ), 2.0, dtype=torch.float32)
    weights[0] = 1.0
    if n_fft % 2 == 0:
        weights[-1] = 1.0

    window_energy = float(window.square().sum().item())
    band_power = (power[:, band_mask] * weights[band_mask]).sum(dim=-1)
    band_rms = (band_power / (n_fft * window_energy)).clamp_min(0.0).sqrt()

    peak_rms = float(band_rms.max().item())
    if peak_rms < _SPEECH_ABS_FLOOR:
        return torch.zeros(n_frames, dtype=torch.bool), band_rms

    noise_floor = float(torch.quantile(band_rms, 0.15).item())
    if peak_rms > max(3e-3, noise_floor * 3.0):
        thresh = max(_SPEECH_ABS_FLOOR, min(noise_floor * 2.2, peak_rms * 0.25))
    else:
        thresh = _SPEECH_ABS_FLOOR

    raw_mask = band_rms > thresh
    dilated = F.max_pool1d(raw_mask.to(dtype=torch.float32).view(1, 1, -1), kernel_size=3, stride=1, padding=1).view(-1) > 0.5
    return dilated, band_rms


def detect_whisper_speech_regions(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    *,
    min_speech_ms: int = 120,
    min_silence_ms: int = 700,
    speech_pad_ms: int = 250,
    max_region_seconds: float = 29.0,
) -> tuple[list[tuple[int, int]], torch.Tensor]:
    """Detect speech sample spans and return (regions, 10 ms speech_mask)."""
    total_samples = int(waveform.shape[-1]) if waveform.ndim > 0 else 0
    if total_samples == 0:
        return [], torch.zeros(0, dtype=torch.bool)

    speech_mask, band_rms = compute_speech_frame_mask(waveform, sample_rate=sample_rate)
    n_frames = int(speech_mask.numel())
    if n_frames == 0 or not bool(speech_mask.any().item()):
        return [], speech_mask

    hop = _SPEECH_FRAME_HOP if sample_rate == 16000 else max(1, round(sample_rate * 0.01))
    hop_ms = hop * 1000.0 / sample_rate
    min_speech_frames = max(1, round(min_speech_ms / hop_ms))
    min_silence_frames = max(1, round(min_silence_ms / hop_ms))
    pad_frames = max(0, round(speech_pad_ms / hop_ms))
    max_region_frames = max(1, round(max_region_seconds * sample_rate / hop))
    valley_search_frames = max(1, round(10.0 * sample_rate / hop))
    valley_avg_frames = max(1, round(0.2 * sample_rate / hop))

    mask_list = speech_mask.tolist()
    runs: list[tuple[int, int]] = []
    run_start = None
    for idx, active in enumerate(mask_list):
        if active and run_start is None:
            run_start = idx
        elif not active and run_start is not None:
            if idx - run_start >= min_speech_frames:
                runs.append((run_start, idx))
            run_start = None
    if run_start is not None and n_frames - run_start >= min_speech_frames:
        runs.append((run_start, n_frames))

    if not runs:
        return [], speech_mask

    merged: list[list[int]] = [[runs[0][0], runs[0][1]]]
    for start_f, end_f in runs[1:]:
        if start_f - merged[-1][1] < min_silence_frames:
            merged[-1][1] = end_f
        else:
            merged.append([start_f, end_f])

    padded: list[list[int]] = []
    for start_f, end_f in merged:
        p_start = max(0, start_f - pad_frames)
        p_end = min(n_frames, end_f + pad_frames)
        if padded and p_start <= padded[-1][1]:
            padded[-1][1] = max(padded[-1][1], p_end)
        else:
            padded.append([p_start, p_end])

    split_spans: list[tuple[int, int]] = []
    for start_f, end_f in padded:
        cur_start = start_f
        while end_f - cur_start > max_region_frames:
            window_end = cur_start + max_region_frames
            search_start = max(cur_start + 1, window_end - valley_search_frames)
            sub_rms = band_rms[search_start:window_end]
            sub_len = int(sub_rms.numel())
            if sub_len >= valley_avg_frames:
                avg_rms = F.avg_pool1d(sub_rms.view(1, 1, -1), kernel_size=valley_avg_frames, stride=1).view(-1)
                split_f = search_start + int(torch.argmin(avg_rms).item()) + valley_avg_frames // 2
            elif sub_len > 0:
                split_f = search_start + int(torch.argmin(sub_rms).item())
            else:
                split_f = window_end
            split_f = max(cur_start + 1, min(window_end, split_f))
            split_spans.append((cur_start, split_f))
            cur_start = split_f
        split_spans.append((cur_start, end_f))

    regions: list[tuple[int, int]] = []
    for start_f, end_f in split_spans:
        start_s = max(0, min(total_samples, start_f * hop))
        end_s = max(0, min(total_samples, end_f * hop))
        if end_s > start_s:
            regions.append((start_s, end_s))
    return regions, speech_mask


def word_anomaly_score(word: dict) -> float:
    probability = word.get("probability", 0.0)
    duration = word["end"] - word["start"]
    score = 0.0
    if probability < 0.15:
        score += 1.0
    if duration < 0.133:
        score += (0.133 - duration) * 15.0
    if duration > 2.0:
        score += duration - 2.0
    return score


def is_segment_anomaly(segment: dict | None) -> bool:
    if segment is None or not segment.get("words"):
        return False
    words = [w for w in segment["words"] if any(ch not in _ANOMALY_PUNCTUATION for ch in w["word"])]
    words = words[:8]
    if not words:
        return False
    score = sum(word_anomaly_score(w) for w in words)
    return score >= 3.0 or score + 0.01 >= len(words)


def next_words_segment(segments: list[dict]) -> dict | None:
    return next((s for s in segments if s.get("words")), None)


def prune_silent_tail_words(
    segments: list[dict],
    speech_mask: torch.Tensor,
    *,
    hop_seconds: float = 0.01,
    release_pad_seconds: float = 0.15,
    low_prob_threshold: float = 0.35,
) -> list[dict]:
    """Prune trailing phantom words lying in silence and clamp final word end to speech release."""
    n_frames = int(speech_mask.numel())
    if not segments or n_frames == 0:
        return segments

    active_indices = torch.nonzero(speech_mask, as_tuple=False).reshape(-1)
    if active_indices.numel() == 0:
        last_active_time = 0.0
        max_tail_end = 0.0
    else:
        last_active_time = (int(active_indices[-1].item()) + 1) * hop_seconds
        max_tail_end = last_active_time + release_pad_seconds

    def _word_has_speech(word: dict) -> bool:
        start_idx = max(0, int(word["start"] / hop_seconds))
        end_idx = min(n_frames, max(start_idx + 1, int(word["end"] / hop_seconds) + 1))
        if start_idx >= n_frames or end_idx <= start_idx:
            return False
        return bool(speech_mask[start_idx:end_idx].any().item())

    pruned = list(segments)
    while pruned:
        segment = pruned[-1]
        words = segment.get("words")
        if not words:
            if segment["start"] >= max_tail_end:
                pruned.pop()
                continue
            if segment["end"] > max_tail_end:
                segment["end"] = max(segment["start"] + 0.05, max_tail_end)
            break

        seg_anomalous = is_segment_anomaly(segment)
        original_count = len(words)
        kept_words = list(words)
        while kept_words:
            word = kept_words[-1]
            if word["start"] >= max_tail_end:
                kept_words.pop()
                continue
            if not _word_has_speech(word) and (word.get("probability", 1.0) < low_prob_threshold or seg_anomalous):
                kept_words.pop()
                continue
            break

        if not kept_words:
            pruned.pop()
            continue

        last_word = kept_words[-1]
        if last_word["end"] > max_tail_end:
            last_word["end"] = max(last_word["start"] + 0.05, max_tail_end)
        segment["words"] = kept_words
        if len(kept_words) != original_count:
            segment["text"] = "".join(w["word"] for w in kept_words)
        segment["start"] = kept_words[0]["start"]
        segment["end"] = kept_words[-1]["end"]
        break

    return pruned

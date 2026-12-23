import inspect
import json
import re
from collections import Counter
from typing import Any

from .text_helpers import compile_h3_base_prompt, compile_h3_prompt

_H3_SUBJECT_TAG_RE = re.compile(r"<Subject\s+([1-9][0-9]*)>")
_H3_BAD_SUBJECT_SUFFIX_RE = re.compile(r"<Subject\s+\d+>(?:\s*['\u2019][sS]?|[a-zA-Z]|-)")
_H3_PRONOUN_EXT_RE = re.compile(r"\b(?:he|she|him|her|his|their|theirs|they|them|both|the\s+subjects|the\s+couple|the\s+pair)\b", re.IGNORECASE)
_H3_PRONOUN_COMPACT_RE = re.compile(r"\b(?:he|she|him|her|his|their|they|them|both|the\s+subjects|the\s+couple)\b", re.IGNORECASE)
_H3_BARE_SUBJECT_RE = re.compile(r"(?<!<)\bSubject\s+\d+\b|\bthe\s+subjects?\b", re.IGNORECASE)
_H3_BARE_SUBJECT_NUM_OR_TYPO_RE = re.compile(r"(?<!<)\bSubject\s+([1-9][0-9]*)(?:>|(?!>)\b)", re.IGNORECASE)
_H3_BARE_MEDIA_TAG_RE = re.compile(r"(?<!<)\b(Picture|Video|Audio)\s+([1-9][0-9]*)\b(?!>)")

_D_OPEN_RE = re.compile(r"`?<\s*d\b[^>]*>", re.IGNORECASE)
_D_CLOSE_RE = re.compile(r"<\s*/\s*d\s*>`?", re.IGNORECASE)
_SECTION_OR_CHANNEL_BOUNDARY_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:"
    r"(?:subject_definitions|summary|retention_analysis|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music|Timeline):"
    r"|\[\d+(?::\d+)?(?:\.\d+)?s?\s*-\s*\d+(?::\d+)?(?:\.\d+)?s?\]:"
    r"|\[(?:VISUAL|SPEECH|SOUNDS|MUSIC)\]:"
    r")",
    re.IGNORECASE,
)

_KNOWN_AND_FUTURE_TAG_RE = re.compile(r"<Subject\s+[1-9][0-9]*>"
                                      r"|<Picture\s+[1-9][0-9]*>"
                                      r"|<Video\s+[1-9][0-9]*>"
                                      r"|<Audio\s+[1-9][0-9]*>"
                                      r"|\(S[1-9][0-9]*(?:\s*,\s*S[1-9][0-9]*)*\)"
                                      r"|<scenetrans>"
                                      r"|<cutoff>"
                                      r"|<[A-Za-z_][A-Za-z0-9_:-]*(?:\s+[0-9]+)?>"
                                      r"|</[A-Za-z_][A-Za-z0-9_:-]*>")

_BOTH_CORRELATIVE_RE = re.compile(r"\bboth\s+(?!of\s+them\b)(?!and\b)[^.!?;:]{1,60}?\band\b", re.IGNORECASE)
_BOTH_PLURAL_NOUN_RE = re.compile(r"\bboth\s+(?:(the|of\s+the)\s+)?([a-z]+s)\b", re.IGNORECASE)
_BOTH_NON_NOUN_S_WORDS = frozenset({
    "as",
    "is",
    "was",
    "has",
    "does",
    "goes",
    "his",
    "hers",
    "its",
    "ours",
    "theirs",
    "us",
    "this",
    "thus",
    "yes",
    "across",
    "towards",
    "always",
    "sometimes",
    "perhaps",
    "besides",
})
_BOTH_STANDALONE_FOLLOW_RE = re.compile(
    r"^(?:[.,;:!?]|$|\s+(?:of\s+them|and|as|while|when|before|after|because|if|"
    r"though|although|since|until|unless|"
    r"is|are|was|were|have|has|had|can|could|will|would|do|does|did|"
    r"across|towards|toward|along|around|through|"
    r"always|sometimes|often|never|still|also|even|just|then|now|here|there|"
    r"away|back|down|up|in|out|off|on|over|together|alone|"
    r"turn|turns|walk|walks|look|looks|stand|stands|sit|sits|smile|smiles|"
    r"nod|nods|move|moves|step|steps|run|runs|speak|speaks|lean|leans|hold|holds|"
    r"wave|waves|glance|glances|gaze|gazes|pause|pauses|stop|stops|start|starts|"
    r"continue|continues|react|reacts|appear|appears|enter|enters|exit|exits)\b)",
    re.IGNORECASE,
)

_H3_SECTION_HEADERS = (
    "subject_definitions:",
    "summary:",
    "retention_analysis:",
    "detailed_description:",
    "integrated_multimodal_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
)
_H3_SECTION_HEADER_RE = re.compile(r"^(" + "|".join(re.escape(h) for h in _H3_SECTION_HEADERS) + r")$", re.MULTILINE)
_H3_TIMELINE_SEGMENT_RE = re.compile(r"^\[\d+(?::\d+)?(?:\.\d+)?s?\s*-\s*\d+(?::\d+)?(?:\.\d+)?s?\]:\s*$", re.IGNORECASE)
_H3_LEADING_SHOT_RE = re.compile(r"^\[Shot\s+\d+\]\s*", re.IGNORECASE)
_H3_LEADING_TASK_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")
_H3_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_H3_REPAIR_LINE_RE = re.compile(r"^[ \t]*LINE[ \t]+(\d+)[ \t]*:[ \t]*(.+)$", re.MULTILINE | re.IGNORECASE)

_ING_NOUN_WHITELIST = frozenset({
    "awning",
    "bedding",
    "blessing",
    "building",
    "ceiling",
    "clothing",
    "earring",
    "earrings",
    "ending",
    "evening",
    "feeling",
    "flooring",
    "framing",
    "lighting",
    "lining",
    "meaning",
    "morning",
    "opening",
    "padding",
    "painting",
    "piping",
    "railing",
    "ring",
    "rings",
    "setting",
    "spring",
    "springs",
    "stitching",
    "string",
    "strings",
    "thing",
    "things",
    "timing",
    "webbing",
    "wedding",
    "wing",
    "wings",
    "wrapping",
})

_NP_STOP_WORDS = frozenset({
    "is",
    "are",
    "was",
    "were",
    "am",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "does",
    "do",
    "did",
    "will",
    "would",
    "can",
    "could",
    "should",
    "may",
    "might",
    "must",
    "shall",
    "turns",
    "steps",
    "walks",
    "looks",
    "moves",
    "holds",
    "stands",
    "sits",
    "speaks",
    "smiles",
    "nods",
    "runs",
    "leans",
    "reaches",
    "raises",
    "drops",
    "opens",
    "closes",
    "enters",
    "exits",
    "watches",
    "tracks",
    "follows",
    "greets",
    "faces",
    "meets",
    "passes",
    "guides",
    "frames",
    "points",
    "waves",
    "carries",
    "wears",
    "picks",
    "puts",
    "sets",
    "pulls",
    "pushes",
    "lifts",
    "lowers",
    "tilts",
    "shakes",
    "blinks",
    "breathes",
    "sighs",
    "laughs",
    "cries",
    "whispers",
    "shouts",
    "sings",
    "plays",
    "drives",
    "rides",
    "flies",
    "swims",
    "jumps",
    "climbs",
    "falls",
    "stares",
    "glances",
    "gazes",
    "remains",
    "stays",
    "continues",
    "begins",
    "starts",
    "stops",
    "ends",
    "appears",
    "becomes",
    "seems",
    "feels",
    "sounds",
    "goes",
    "comes",
    "leaves",
    "arrives",
    "returns",
    "brings",
    "takes",
    "gives",
    "gets",
    "makes",
    "keeps",
    "lets",
    "shows",
    "tells",
    "asks",
    "says",
    "replies",
    "answers",
    "calls",
    "tries",
    "uses",
    "finds",
    "works",
    "waits",
    "listens",
    "hears",
    "sees",
    "knows",
    "thinks",
    "wants",
    "needs",
    "likes",
    "loves",
    "hates",
    "rests",
    "lies",
    "hangs",
    "glows",
    "shines",
    "trembles",
    "rises",
    "swings",
    "grips",
    "grasps",
    "touches",
    "matches",
    "fades",
    "shifts",
    "blends",
    "clashes",
    "aligns",
    "overlaps",
    "mirrors",
    "contrasts",
    "echoes",
    "lingers",
    "shimmers",
    "glistens",
    "gleams",
    "darkens",
    "brightens",
    "softens",
    "stiffens",
    "relaxes",
    "vanishes",
    "disappears",
    "collides",
    "sways",
    "flows",
    "billows",
    "drapes",
    "flutters",
    "ripples",
    "flickers",
    "dangles",
    "sweeps",
    "brushes",
    "trails",
    "catches",
    "reflects",
    "sparkles",
    "glints",
    "settles",
    "widens",
    "narrows",
    "match",
    "meet",
    "glow",
    "fade",
    "shift",
    "blend",
    "clash",
    "align",
    "overlap",
    "mirror",
    "contrast",
    "echo",
    "linger",
    "hang",
    "rest",
    "shake",
    "tremble",
    "shimmer",
    "glisten",
    "gleam",
    "darken",
    "brighten",
    "soften",
    "stiffen",
    "relax",
    "appear",
    "vanish",
    "disappear",
    "remain",
    "continue",
    "collide",
    "sway",
    "turned",
    "stepped",
    "walked",
    "looked",
    "moved",
    "held",
    "stood",
    "sat",
    "spoke",
    "smiled",
    "nodded",
    "ran",
    "leaned",
    "reached",
    "raised",
    "dropped",
    "opened",
    "closed",
    "fell",
    "rose",
    "matched",
    "met",
    "glowed",
    "faded",
    "shifted",
    "crossed",
    "touched",
    "remained",
    "stayed",
    "appeared",
    "disappeared",
    "vanished",
    "waved",
    "pointed",
    "pulled",
    "pushed",
    "lifted",
    "lowered",
    "tilted",
    "shook",
    "took",
    "gave",
    "made",
    "kept",
    "became",
    "seemed",
    "went",
    "came",
    "in",
    "on",
    "at",
    "to",
    "from",
    "with",
    "by",
    "into",
    "onto",
    "toward",
    "towards",
    "over",
    "under",
    "through",
    "across",
    "beside",
    "behind",
    "near",
    "around",
    "down",
    "up",
    "out",
    "off",
    "away",
    "forward",
    "for",
    "of",
    "about",
    "above",
    "below",
    "between",
    "among",
    "against",
    "during",
    "before",
    "after",
    "since",
    "until",
    "till",
    "without",
    "within",
    "upon",
    "past",
    "via",
    "per",
    "as",
    "and",
    "or",
    "but",
    "nor",
    "yet",
    "so",
    "while",
    "whereas",
    "although",
    "though",
    "because",
    "if",
    "unless",
    "when",
    "whenever",
    "where",
    "wherever",
    "then",
    "than",
    "who",
    "whom",
    "whose",
    "which",
    "that",
    "what",
    "whatever",
    "this",
    "these",
    "those",
    "the",
    "a",
    "an",
    "my",
    "your",
    "his",
    "her",
    "its",
    "our",
    "their",
    "some",
    "any",
    "no",
    "every",
    "each",
    "either",
    "neither",
    "both",
    "all",
    "many",
    "much",
    "more",
    "most",
    "few",
    "several",
    "such",
    "he",
    "she",
    "it",
    "they",
    "him",
    "them",
    "himself",
    "herself",
    "itself",
    "themselves",
    "here",
    "there",
    "now",
    "already",
    "still",
    "just",
    "only",
    "even",
    "also",
    "too",
    "not",
})

_ADVERB_MODIFIERS = (r"(?:not|slowly|quickly|gently|softly|calmly|quietly|suddenly|gradually|slightly|briefly|"
                     r"still|now|already|just|also|barely|nearly|clearly|closely|steadily|casually|lightly)")
_PREDICATIVE_ADJS = (r"(?:tall|short|seated|standing|dressed|calm|still|alone|visible|focused|wet|dry|"
                     r"ready|awake|asleep|silent|motionless|kneeling|crouching|leaning)")
_HER_OBJECT_PREV = (r"(?:watches|tracks|follows|greets|faces|meets|passes|holds|guides|frames|"
                    r"behind|beside|near|with|to|for|at|toward|towards|from|past|around|by|into|onto|on)")
_CLAUSE_FOLLOW_RE = re.compile(
    r"^(?:[.,;:!?]|$|\s+(?:and|or|but|as|while|then|before|after|because|so|yet|"
    r"in|on|at|to|from|with|by|into|onto|toward|towards|over|under|through|across|"
    r"beside|behind|near|around|down|up|out|off|away|forward|back|for|during|until|"
    r"closely|slowly|quickly|gently|softly|calmly|quietly|suddenly|gradually|slightly|"
    r"briefly|still|now|already|just|also|here|there|along)\b)",
    re.IGNORECASE,
)
_LY_NON_ADVERB_WORDS = frozenset({
    "ally",
    "anomaly",
    "assembly",
    "belly",
    "billy",
    "brotherly",
    "bully",
    "butterfly",
    "chilly",
    "comely",
    "costly",
    "cowardly",
    "curly",
    "daily",
    "deadly",
    "disorderly",
    "dolly",
    "early",
    "earthly",
    "elderly",
    "emily",
    "family",
    "fatherly",
    "fly",
    "folly",
    "friendly",
    "ghastly",
    "ghostly",
    "gully",
    "heavenly",
    "hilly",
    "holly",
    "holy",
    "homely",
    "homily",
    "italy",
    "jelly",
    "jolly",
    "kelly",
    "leisurely",
    "likely",
    "lily",
    "lively",
    "lonely",
    "lovely",
    "manly",
    "molly",
    "monopoly",
    "monthly",
    "motherly",
    "oily",
    "only",
    "orderly",
    "polly",
    "rally",
    "reply",
    "sally",
    "scholarly",
    "silly",
    "sisterly",
    "stately",
    "supply",
    "tally",
    "timely",
    "ugly",
    "unlikely",
    "valley",
    "weekly",
    "willy",
    "womanly",
    "worldly",
    "yearly",
})
_VING_CLAUSE_FOLLOW_RE = re.compile(
    r"^(?:[.,;:!?]|$|\s+(?:a|an|the|her|his|my|our|their|this|that|some|"
    r"in|on|at|to|from|with|by|into|onto|toward|towards|over|under|through|across|"
    r"beside|behind|near|around|down|up|out|off|away|forward|back|for|during|before|after|"
    r"and|but|or|as|while|then|"
    r"slowly|quickly|gently|softly|calmly|quietly|suddenly|gradually|slightly|briefly|"
    r"still|now|already|just|also|here|there|along|closely|steadily)\b)",
    re.IGNORECASE,
)
_VING_LY_FOLLOW_RE = re.compile(r"^[ \t]+([A-Za-z]+ly)\b", re.IGNORECASE)


def _is_ving_clause_follow(suffix: str) -> bool:
    """Return True when a `<Subject N>'s <V-ing>` is followed by a clause boundary, preposition, determiner, or `-ly` adverb."""
    if _VING_CLAUSE_FOLLOW_RE.match(suffix):
        return True
    ly_m = _VING_LY_FOLLOW_RE.match(suffix)
    if ly_m is None:
        return False
    ly_word = ly_m.group(1).lower()
    if ly_word in _LY_NON_ADVERB_WORDS:
        return False
    return _is_ving_clause_follow(suffix[ly_m.end():])


_PRED_FOLLOW_STOP_RE = re.compile(
    r"^(?:[.,;:!?]|$|\s+(?:and|or|but|as|while|then|in|on|at|to|from|with|by|into|onto|"
    r"toward|towards|over|under|through|across|beside|behind|near|around|down|up|out|off|"
    r"away|forward|back|for|during|before|after|because|so|yet|than|when|where)\b)",
    re.IGNORECASE,
)
_NP_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?:['\u2019]s)?")


def _find_protected_dialogue_spans(text: str) -> list[tuple[int, int]]:
    """Find balanced `<d>...</d>` dialogue spans without letting unclosed `<d>` swallow prompt sections."""
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        open_m = _D_OPEN_RE.search(text, pos)
        if open_m is None:
            break
        close_m = _D_CLOSE_RE.search(text, open_m.end())
        if close_m is None:
            break
        inner = text[open_m.end():close_m.start()]
        nested_open = _D_OPEN_RE.search(inner)
        if nested_open is not None:
            pos = open_m.end() + nested_open.start()
            continue
        if "\n" in inner and _SECTION_OR_CHANNEL_BOUNDARY_RE.search(inner):
            pos = open_m.end()
            continue
        spans.append((open_m.start(), close_m.end()))
        pos = close_m.end()
    return spans


def _strip_dialogue_spans(text: str) -> str:
    """Replace balanced `<d>...</d>` dialogue spans with spaces so non-dialogue checks ignore speech content."""
    spans = _find_protected_dialogue_spans(text)
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        parts.append(text[cursor:start])
        parts.append(" ")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _select_delimiters(text: str, use_ascii_markers: bool) -> tuple[str, str, str]:
    """Choose collision-free sentinel delimiters absent from `text`."""
    if use_ascii_markers:
        prefix = ""
        idx = 1
        while f"__{prefix}H3D" in text or f"__{prefix}H3T" in text:
            prefix = f"UC{idx}_"
            idx += 1
        return "__", "__", prefix

    open_ch = "\uE000"
    close_ch = "\uE001"
    if open_ch not in text and close_ch not in text:
        return open_ch, close_ch, ""

    candidates: list[str] = []
    for cp in range(0xE002, 0xF900):
        ch = chr(cp)
        if ch not in text:
            candidates.append(ch)
            if len(candidates) == 2:
                return candidates[0], candidates[1], ""
    raise ValueError("Unable to allocate collision-free PUA sentinel delimiters for text.")


def _make_token(kind: str, idx: int, open_ch: str, close_ch: str, prefix: str, use_ascii_markers: bool) -> str:
    if use_ascii_markers:
        return f"__{prefix}{kind}{idx}__"
    return f"{open_ch}{kind}{idx}{close_ch}"


def _build_token_regex(open_ch: str, close_ch: str, prefix: str, use_ascii_markers: bool) -> re.Pattern[str]:
    if use_ascii_markers:
        return re.compile(rf"__{re.escape(prefix)}H3([DT])(\d+)__")
    return re.compile(rf"{re.escape(open_ch)}H3([DT])(\d+){re.escape(close_ch)}")


def mask_h3_tags(text: str, *, use_ascii_markers: bool = False) -> tuple[str, dict[str, Any]]:
    """Atomically mask `<d>...</d>` dialogue spans and H3/arbitrary tags with collision-free sentinels."""
    src = text if isinstance(text, str) else str(text or "")
    open_ch, close_ch, prefix = _select_delimiters(src, use_ascii_markers)
    protected_map: dict[str, str] = {}
    tag_map: dict[str, str] = {}
    orig_protected_counts: Counter[str] = Counter()
    orig_tag_counts: Counter[str] = Counter()

    d_spans = _find_protected_dialogue_spans(src)
    d_idx = 0
    t_idx = 0
    out_parts: list[str] = []

    def _mask_non_dialogue_chunk(chunk: str) -> str:
        nonlocal t_idx
        if not chunk:
            return chunk
        pieces: list[str] = []
        last = 0
        for m in _KNOWN_AND_FUTURE_TAG_RE.finditer(chunk):
            pieces.append(chunk[last:m.start()])
            tok = _make_token("H3T", t_idx, open_ch, close_ch, prefix, use_ascii_markers)
            t_idx += 1
            raw_tag = m.group(0)
            tag_map[tok] = raw_tag
            orig_tag_counts[raw_tag] += 1
            pieces.append(tok)
            last = m.end()
        pieces.append(chunk[last:])
        return "".join(pieces)

    cursor = 0
    for start, end in d_spans:
        out_parts.append(_mask_non_dialogue_chunk(src[cursor:start]))
        tok = _make_token("H3D", d_idx, open_ch, close_ch, prefix, use_ascii_markers)
        d_idx += 1
        raw_d = src[start:end]
        protected_map[tok] = raw_d
        orig_protected_counts[raw_d] += 1
        out_parts.append(tok)
        cursor = end
    out_parts.append(_mask_non_dialogue_chunk(src[cursor:]))

    masked = "".join(out_parts)
    meta: dict[str, Any] = {
        "orig_text": src,
        "open_ch": open_ch,
        "close_ch": close_ch,
        "prefix": prefix,
        "protected_map": protected_map,
        "tag_map": tag_map,
        "inserted_tags": {},
        "promoted_media_counts": Counter(),
        "orig_protected_counts": orig_protected_counts,
        "orig_tag_counts": orig_tag_counts,
        "use_ascii_markers": use_ascii_markers,
        "_next_tag_idx": t_idx,
    }
    return masked, meta


def extract_protected_and_non_subject_tags(text: str) -> Counter[str]:
    """Extract multiset counts of all `<d>...</d>` spans and non-`<Subject N>` tags for round-trip checks."""
    src = text if isinstance(text, str) else str(text or "")
    counts: Counter[str] = Counter()
    d_spans = _find_protected_dialogue_spans(src)

    def _collect_tags(chunk: str) -> None:
        if not chunk:
            return
        for m in _KNOWN_AND_FUTURE_TAG_RE.finditer(chunk):
            val = m.group(0)
            if _H3_SUBJECT_TAG_RE.fullmatch(val):
                continue
            counts[val] += 1

    cursor = 0
    for start, end in d_spans:
        _collect_tags(src[cursor:start])
        counts[src[start:end]] += 1
        cursor = end
    _collect_tags(src[cursor:])
    return counts


def verify_and_unmask(
    rewritten_masked: str,
    mask_meta: dict[str, Any],
    *,
    defined_subject_ids: set[int] | None = None,
    allow_new_subject_tags: bool = True,
    require_existing_subjects_preserved: bool = False,
) -> tuple[str, bool, str | None]:
    """Verify sentinel integrity and tag multisets, unmask, and atomically roll back on any mismatch."""
    orig_text = str(mask_meta.get("orig_text", ""))
    if not isinstance(rewritten_masked, str):
        return orig_text, False, "non_string_output"

    open_ch = str(mask_meta.get("open_ch", "\uE000"))
    close_ch = str(mask_meta.get("close_ch", "\uE001"))
    prefix = str(mask_meta.get("prefix", ""))
    use_ascii_markers = bool(mask_meta.get("use_ascii_markers", False))
    protected_map: dict[str, str] = dict(mask_meta.get("protected_map") or {})
    tag_map: dict[str, str] = dict(mask_meta.get("tag_map") or {})
    inserted_tags: dict[str, str] = dict(mask_meta.get("inserted_tags") or {})
    all_tokens = {**protected_map, **tag_map, **inserted_tags}

    tok_re = _build_token_regex(open_ch, close_ch, prefix, use_ascii_markers)
    extracted_protected: Counter[str] = Counter()
    extracted_orig_tags: Counter[str] = Counter()

    remainder_parts: list[str] = []
    cursor = 0
    for m in tok_re.finditer(rewritten_masked):
        remainder_parts.append(rewritten_masked[cursor:m.start()])
        tok = m.group(0)
        if tok not in all_tokens:
            return orig_text, False, f"unknown_sentinel_token:{tok}"
        if tok in protected_map:
            extracted_protected[protected_map[tok]] += 1
        elif tok in tag_map:
            extracted_orig_tags[tag_map[tok]] += 1
        elif tok in inserted_tags:
            if not allow_new_subject_tags:
                return orig_text, False, f"unexpected_inserted_tag:{tok}"
            subj_val = inserted_tags[tok]
            sm = _H3_SUBJECT_TAG_RE.fullmatch(subj_val)
            if sm is None:
                return orig_text, False, f"non_subject_inserted_tag:{subj_val}"
            subj_id = int(sm.group(1))
            if defined_subject_ids is not None and subj_id not in defined_subject_ids:
                return orig_text, False, f"undeclared_inserted_subject:{subj_id}"
        cursor = m.end()
    remainder_parts.append(rewritten_masked[cursor:])
    remainder = "".join(remainder_parts)

    if use_ascii_markers:
        if f"__{prefix}H3D" in remainder or f"__{prefix}H3T" in remainder:
            return orig_text, False, "stray_ascii_sentinel"
    else:
        if open_ch in remainder or close_ch in remainder:
            return orig_text, False, "stray_pua_delimiter"

    if extracted_protected != mask_meta.get("orig_protected_counts", Counter()):
        return orig_text, False, "protected_dialogue_multiset_mismatch"
    if extracted_orig_tags != mask_meta.get("orig_tag_counts", Counter()):
        return orig_text, False, "tag_multiset_mismatch"

    out = tok_re.sub(lambda m: all_tokens[m.group(0)], rewritten_masked)

    if use_ascii_markers:
        if f"__{prefix}H3D" in out or f"__{prefix}H3T" in out:
            return orig_text, False, "leaked_ascii_sentinel_after_unmask"
    else:
        if open_ch in out or close_ch in out:
            return orig_text, False, "leaked_pua_delimiter_after_unmask"

    expected_post = extract_protected_and_non_subject_tags(orig_text) + mask_meta.get("promoted_media_counts", Counter())
    actual_post = extract_protected_and_non_subject_tags(out)
    if actual_post != expected_post:
        return orig_text, False, "post_unmask_non_subject_multiset_mismatch"

    if require_existing_subjects_preserved:
        orig_outside = _strip_dialogue_spans(orig_text)
        out_outside = _strip_dialogue_spans(out)
        orig_subj_counts = Counter(_H3_SUBJECT_TAG_RE.findall(orig_outside))
        out_subj_counts = Counter(_H3_SUBJECT_TAG_RE.findall(out_outside))
        for sid, cnt in orig_subj_counts.items():
            if out_subj_counts[sid] < cnt:
                return orig_text, False, f"dropped_existing_subject:<Subject {sid}>"
        if defined_subject_ids:
            for sid in out_subj_counts:
                if int(sid) not in defined_subject_ids:
                    return orig_text, False, f"undeclared_subject_in_output:<Subject {sid}>"

    return out, True, None


def _alloc_inserted_subject_token(mask_meta: dict[str, Any], subject_id: int) -> str:
    """Register or reuse a masked token for `<Subject N>` in `mask_meta['inserted_tags']`."""
    target = f"<Subject {subject_id}>"
    inserted_tags: dict[str, str] = mask_meta["inserted_tags"]
    for tok, val in inserted_tags.items():
        if val == target:
            return tok
    idx = int(mask_meta.get("_next_tag_idx", 0))
    mask_meta["_next_tag_idx"] = idx + 1
    tok = _make_token(
        "H3T",
        idx,
        str(mask_meta["open_ch"]),
        str(mask_meta["close_ch"]),
        str(mask_meta["prefix"]),
        bool(mask_meta["use_ascii_markers"]),
    )
    inserted_tags[tok] = target
    return tok


def _is_sentence_start(text: str, start_idx: int) -> bool:
    if start_idx <= 0:
        return True
    prefix = text[:start_idx]
    if not prefix.strip():
        return True
    if re.search(r"(?:[.!?][ \t]+|\n[ \t]*)$", prefix):
        return True
    if re.search(r"(?:^|\n)\[(?:VISUAL|SPEECH|SOUNDS|MUSIC)\]:[ \t]*(?:\[Shot[ \t]+\d+\][ \t]*)?$", prefix, re.IGNORECASE):
        return True
    if re.search(r"^\[Shot[ \t]+\d+\][ \t]*$", prefix, re.IGNORECASE):
        return True
    return False


def _match_np_after(text: str, pos: int, sentinel_re: re.Pattern[str] | None, *, max_words: int = 5) -> tuple[str, int] | None:
    """Extract a bounded noun phrase `<NP>` starting at `pos` while stopping before verbs, prepositions, clauses, and masked tags."""
    n = len(text)
    cur = pos
    while cur < n and text[cur] in " \t":
        cur += 1
    if cur >= n:
        return None
    if sentinel_re is not None and sentinel_re.match(text, cur):
        return None

    words: list[tuple[int, int, str]] = []
    scan = cur
    while len(words) < max_words and scan < n:
        if sentinel_re is not None and sentinel_re.match(text, scan):
            break
        m = _NP_TOKEN_RE.match(text, scan)
        if m is None:
            break
        word = m.group(0)
        base = re.sub(r"['\u2019]s$", "", word).lower()
        if base in _NP_STOP_WORDS:
            break
        words.append((m.start(), m.end(), word))
        scan = m.end()
        ws = scan
        while ws < n and text[ws] in " \t":
            ws += 1
        if ws == scan or ws >= n:
            break
        if text[ws] in ".,;:!?()[]\n":
            break
        scan = ws

    while words and re.search(r"['\u2019]s$", words[-1][2]):
        words.pop()
    if not words:
        return None

    np_text = text[words[0][0]:words[-1][1]]
    return np_text, words[-1][1]


def _is_bare_participle_head(np_text: str) -> bool:
    """Return True when an extracted `<NP>` is a single `-ing` participle/gerund not in the `-ing` noun whitelist."""
    parts = np_text.strip().split()
    if len(parts) != 1:
        return False
    low = parts[0].lower()
    return low.endswith("ing") and low not in _ING_NOUN_WHITELIST


def find_h3_pronoun_matches(masked_text: str, alias_policy: str) -> list[str]:
    """Find pronoun/group violations on dialogue-masked text while excluding `both ... and ...` and `both + plural noun`."""
    if alias_policy not in ("strict_ext", "strict_compact"):
        return []
    pronoun_re = _H3_PRONOUN_EXT_RE if alias_policy == "strict_ext" else _H3_PRONOUN_COMPACT_RE
    matches: list[str] = []
    for m in pronoun_re.finditer(masked_text):
        word = m.group(0)
        if word.lower() == "both" and _is_false_positive_both(masked_text, m.start(), m.end()):
            continue
        matches.append(word)
    return matches


def _is_false_positive_both(text: str, start: int, end: int) -> bool:
    """Return True if `both` at `[start:end]` is part of `both ... and ...` or `both + plural noun`."""
    if _BOTH_STANDALONE_FOLLOW_RE.match(text[end:]):
        return False
    pm = _BOTH_PLURAL_NOUN_RE.match(text, start)
    if pm is not None:
        if pm.group(1) is not None or pm.group(2).lower() not in _BOTH_NON_NOUN_S_WORDS:
            return True
    return _BOTH_CORRELATIVE_RE.match(text, start) is not None


def _extract_media_limits(config: dict[str, Any] | None) -> dict[str, int | None] | None:
    if not isinstance(config, dict):
        return None
    raw_pics = config.get("declared_downstream_pictures", config.get("max_pictures"))
    raw_vids = config.get("declared_downstream_videos", config.get("max_videos"))
    raw_auds = config.get("declared_downstream_audios", config.get("max_audios"))
    return {
        "Picture": None if raw_pics is None else max(0, int(raw_pics)),
        "Video": None if raw_vids is None else max(0, int(raw_vids)),
        "Audio": None if raw_auds is None else max(0, int(raw_auds)),
    }


def autocorrect_h3_text(
    text: str,
    *,
    defined_subject_ids: set[int] | None = None,
    alias_policy: str = "relaxed",
    config: dict[str, Any] | None = None,
    field_name: str = "",
    normalize_media_tags: bool = True,
) -> dict[str, Any]:
    """Run deterministic single-pass idempotent Tier 1 H3 normalization/autocorrection with atomic rollback."""
    if not isinstance(text, str) or not text:
        return {"text": text, "changed": False, "rewrites": [], "warnings": [], "flags": []}

    subj_ids = {int(s) for s in defined_subject_ids} if defined_subject_ids else set()
    rewrites: list[dict[str, str]] = []
    warnings: list[str] = []
    flags: list[dict[str, Any]] = []

    # Step 1 — Mask protected <d>...</d> spans and all existing tags.
    current, meta = mask_h3_tags(text, use_ascii_markers=False)
    sentinel_re = _build_token_regex(meta["open_ch"], meta["close_ch"], meta["prefix"], False)

    def _record_rewrite(rule: str, before: str, after: str) -> None:
        if before == after:
            return
        all_tokens = {**meta["protected_map"], **meta["tag_map"], **meta["inserted_tags"]}
        readable_before = sentinel_re.sub(lambda m: all_tokens.get(m.group(0), m.group(0)), before)
        readable_after = sentinel_re.sub(lambda m: all_tokens.get(m.group(0), m.group(0)), after)
        if readable_before != readable_after:
            rewrites.append({"field": field_name, "rule": rule, "before": readable_before, "after": readable_after})

    def _record_flag(reason: str, tokens: list[str]) -> None:
        if tokens:
            flags.append({"field": field_name, "reason": reason, "tokens": tokens})

    # Step 2 — Bare Tag & Em-Dash Normalization (on masked text).
    if "\u2014" in current:
        updated = re.sub(r"\s*\u2014\s*", ", ", current)
        _record_rewrite("em_dash_normalization", current, updated)
        current = updated

    if subj_ids:

        def _replace_bare_subj(m: re.Match[str]) -> str:
            sid = int(m.group(1))
            if sid in subj_ids:
                return _alloc_inserted_subject_token(meta, sid)
            return m.group(0)

        updated = _H3_BARE_SUBJECT_NUM_OR_TYPO_RE.sub(_replace_bare_subj, current)
        if updated != current:
            _record_rewrite("bare_subject_tag", current, updated)
            current = updated

    if normalize_media_tags and not (isinstance(config, dict) and config.get("forbid_all_reference_tags")):
        limits = _extract_media_limits(config)

        def _replace_bare_media(m: re.Match[str]) -> str:
            kind = m.group(1)
            idx = int(m.group(2))
            if idx < 1:
                return m.group(0)
            if limits is not None:
                cap = limits.get(kind)
                if cap is not None and (cap <= 0 or idx > cap):
                    return m.group(0)
            promoted = f"<{kind} {idx}>"
            meta["promoted_media_counts"][promoted] += 1
            return promoted

        updated = _H3_BARE_MEDIA_TAG_RE.sub(_replace_bare_media, current)
        if updated != current:
            _record_rewrite("bare_media_tag", current, updated)
            current = updated

    the_subject_re = re.compile(r"\bthe\s+subject\b", re.IGNORECASE)
    if the_subject_re.search(current):
        if len(subj_ids) == 1:
            only_id = next(iter(subj_ids))
            tok = _alloc_inserted_subject_token(meta, only_id)
            updated = the_subject_re.sub(tok, current)
            _record_rewrite("bare_the_subject", current, updated)
            current = updated
        elif alias_policy in ("strict_ext", "strict_compact"):
            _record_flag("ambiguous_the_subject", the_subject_re.findall(current))

    the_subjects_re = re.compile(r"\bthe\s+subjects\b", re.IGNORECASE)
    if the_subjects_re.search(current):
        if subj_ids == {1, 2}:
            tok1 = _alloc_inserted_subject_token(meta, 1)
            tok2 = _alloc_inserted_subject_token(meta, 2)
            updated = the_subjects_re.sub(f"{tok1} and {tok2}", current)
            _record_rewrite("bare_the_subjects", current, updated)
            current = updated
        elif alias_policy in ("strict_ext", "strict_compact"):
            _record_flag("ambiguous_the_subjects", the_subjects_re.findall(current))

    if alias_policy == "strict_ext":
        couple_pair = re.findall(r"\b(?:the\s+couple|the\s+pair)\b", current, flags=re.IGNORECASE)
        if couple_pair:
            _record_flag("ambiguous_group_alias", couple_pair)
    elif alias_policy == "strict_compact":
        couple_only = re.findall(r"\bthe\s+couple\b", current, flags=re.IGNORECASE)
        if couple_only:
            _record_flag("ambiguous_group_alias", couple_only)

    # Step 3 — Pronoun resolution (single-subject resolution + multi-subject / plural flagging).
    if alias_policy in ("strict_ext", "strict_compact"):
        if len(subj_ids) == 1:
            only_id = next(iter(subj_ids))
            subj_tok = _alloc_inserted_subject_token(meta, only_id)

            # 3a. `his <NP>` (determiner) vs standalone predicative `his`.
            his_re = re.compile(r"\bhis\b", re.IGNORECASE)
            his_pieces: list[str] = []
            his_cursor = 0
            his_flagged: list[str] = []
            for m in his_re.finditer(current):
                if m.start() < his_cursor:
                    continue
                np_match = _match_np_after(current, m.end(), sentinel_re)
                if np_match is not None and not _is_bare_participle_head(np_match[0]):
                    np_text, np_end = np_match
                    lead = "The" if _is_sentence_start(current, m.start()) else "the"
                    his_pieces.append(current[his_cursor:m.start()])
                    his_pieces.append(f"{lead} {np_text} of {subj_tok}")
                    his_cursor = np_end
                else:
                    his_flagged.append(m.group(0))
            if his_pieces:
                his_pieces.append(current[his_cursor:])
                updated = "".join(his_pieces)
                _record_rewrite("single_subject_his_np", current, updated)
                current = updated
            if his_flagged:
                _record_flag("predicative_his_ambiguous", his_flagged)

            # 3b. `her` (object vs determiner vs ambiguous).
            her_re = re.compile(r"\bher\b", re.IGNORECASE)
            her_obj_prev_re = re.compile(rf"(?:^|\b{_HER_OBJECT_PREV})\s+$", re.IGNORECASE)
            her_pieces: list[str] = []
            her_cursor = 0
            her_flagged: list[str] = []
            for m in her_re.finditer(current):
                if m.start() < her_cursor:
                    continue
                prefix = current[:m.start()]
                suffix = current[m.end():]
                if her_obj_prev_re.search(prefix) and _CLAUSE_FOLLOW_RE.match(suffix):
                    her_pieces.append(current[her_cursor:m.start()])
                    her_pieces.append(subj_tok)
                    her_cursor = m.end()
                    continue
                np_match = _match_np_after(current, m.end(), sentinel_re)
                if np_match is not None and not _is_bare_participle_head(np_match[0]):
                    np_text, np_end = np_match
                    lead = "The" if _is_sentence_start(current, m.start()) else "the"
                    her_pieces.append(current[her_cursor:m.start()])
                    her_pieces.append(f"{lead} {np_text} of {subj_tok}")
                    her_cursor = np_end
                    continue
                her_flagged.append(m.group(0))
            if her_pieces:
                her_pieces.append(current[her_cursor:])
                updated = "".join(her_pieces)
                _record_rewrite("single_subject_her", current, updated)
                current = updated
            if her_flagged:
                _record_flag("ambiguous_her", her_flagged)

            # 3c. `he` / `she` / `him` -> `{subj_tok}`.
            subj_pron_re = re.compile(r"\b(?:he|she|him)\b", re.IGNORECASE)
            if subj_pron_re.search(current):
                updated = subj_pron_re.sub(subj_tok, current)
                _record_rewrite("single_subject_pronoun", current, updated)
                current = updated

            # 3d. Plural pronouns in single-subject scenes -> never guess, flag.
            plural_tokens = re.findall(r"\b(?:they|them|their|theirs)\b", current, flags=re.IGNORECASE)
            if plural_tokens:
                _record_flag("plural_pronoun_ambiguous", plural_tokens)

            # 3e. Non-false-positive `both` in single-subject scenes -> flag without guessing.
            both_flagged = [m.group(0) for m in re.finditer(r"\bboth\b", current, flags=re.IGNORECASE) if not _is_false_positive_both(current, m.start(), m.end())]
            if both_flagged:
                _record_flag("ambiguous_both", both_flagged)

        else:
            # Multi-subject or zero-subject scene: resolve standalone `both` ONLY when len(subj_ids) == 2; flag all other non-FP pronouns.
            if len(subj_ids) == 2:
                sorted_ids = sorted(subj_ids)
                tok1 = _alloc_inserted_subject_token(meta, sorted_ids[0])
                tok2 = _alloc_inserted_subject_token(meta, sorted_ids[1])
                both_re = re.compile(r"\bboth(?:\s+of\s+them)?\b", re.IGNORECASE)
                both_pieces: list[str] = []
                both_cursor = 0
                for m in both_re.finditer(current):
                    if _is_false_positive_both(current, m.start(), m.end()):
                        continue
                    both_pieces.append(current[both_cursor:m.start()])
                    both_pieces.append(f"{tok1} and {tok2}")
                    both_cursor = m.end()
                if both_pieces:
                    both_pieces.append(current[both_cursor:])
                    updated = "".join(both_pieces)
                    _record_rewrite("two_subject_both", current, updated)
                    current = updated

            residual_pronouns = find_h3_pronoun_matches(current, alias_policy)
            # Filter out `the subjects` / `the couple` / `the pair` already flagged in Step 2.
            residual_pronouns = [p for p in residual_pronouns if p.lower() not in ("the subjects", "the couple", "the pair")]
            if residual_pronouns:
                _record_flag("multi_subject_pronoun_ambiguous", residual_pronouns)

    # Step 4 — Possessive, Contraction, & Suffix Resolution on Masked <Subject N> Tokens (All Subject Counts).
    subject_tokens = sorted(
        {tok
         for tok, val in {
             **meta["tag_map"],
             **meta["inserted_tags"]
         }.items() if _H3_SUBJECT_TAG_RE.fullmatch(val)},
        key=len,
        reverse=True,
    )
    if subject_tokens:
        m_pat = "(?:" + "|".join(re.escape(t) for t in subject_tokens) + ")"

        # Normalize curly apostrophes, uppercase 'S, and spaces before apostrophe on masked subject tokens only.
        norm_apos_re = re.compile(rf"({m_pat})[ \t]*(['\u2019])(?:([sS])\b|(?![A-Za-z0-9]))")

        def _norm_apos(m: re.Match[str]) -> str:
            tok = m.group(1)
            return f"{tok}'s" if m.group(3) else f"{tok}'"

        updated = norm_apos_re.sub(_norm_apos, current)
        if updated != current:
            _record_rewrite("subject_apostrophe_normalize", current, updated)
            current = updated

        # 4a. Contractions first (only on masked <Subject N> tokens).
        c_perf_re = re.compile(rf"({m_pat})'s[ \t]+(not[ \t]+)?(been|got|gotten)\b", re.IGNORECASE)
        updated = c_perf_re.sub(lambda m: f"{m.group(1)} has {m.group(2) or ''}{m.group(3)}", current)
        if updated != current:
            _record_rewrite("subject_contraction_has", current, updated)
            current = updated

        c_going_re = re.compile(rf"({m_pat})'s[ \t]+((?:not[ \t]+)?(?:going\s+to|about\s+to|ready\s+to|trying\s+to|able\s+to|unable\s+to))\b", re.IGNORECASE)
        updated = c_going_re.sub(lambda m: f"{m.group(1)} is {m.group(2)}", current)
        if updated != current:
            _record_rewrite("subject_contraction_is_phrase", current, updated)
            current = updated

        c_ving_re = re.compile(rf"({m_pat})'s[ \t]+((?:[A-Za-z]+ly|{_ADVERB_MODIFIERS})[ \t]+)?([A-Za-z]+ing)\b", re.IGNORECASE)
        ving_pieces: list[str] = []
        ving_cursor = 0
        for m in c_ving_re.finditer(current):
            if m.start() < ving_cursor:
                continue
            adv_raw = m.group(2) or ""
            if adv_raw:
                adv_word = adv_raw.strip().lower()
                if adv_word.endswith("ly") and adv_word in _LY_NON_ADVERB_WORDS:
                    continue
            verb_word = m.group(3)
            if verb_word.lower() in _ING_NOUN_WHITELIST:
                continue
            if _is_ving_clause_follow(current[m.end():]):
                ving_pieces.append(current[ving_cursor:m.start()])
                ving_pieces.append(f"{m.group(1)} is {adv_raw}{verb_word}")
                ving_cursor = m.end()
        if ving_pieces:
            ving_pieces.append(current[ving_cursor:])
            updated = "".join(ving_pieces)
            _record_rewrite("subject_contraction_progressive", current, updated)
            current = updated

        c_pred_re = re.compile(rf"({m_pat})'s[ \t]+({_ADVERB_MODIFIERS}[ \t]+)?({_PREDICATIVE_ADJS})\b", re.IGNORECASE)
        pred_pieces: list[str] = []
        pred_cursor = 0
        for m in c_pred_re.finditer(current):
            if m.start() < pred_cursor:
                continue
            if _PRED_FOLLOW_STOP_RE.match(current[m.end():]):
                adv = m.group(2) or ""
                pred_pieces.append(current[pred_cursor:m.start()])
                pred_pieces.append(f"{m.group(1)} is {adv}{m.group(3)}")
                pred_cursor = m.end()
        if pred_pieces:
            pred_pieces.append(current[pred_cursor:])
            updated = "".join(pred_pieces)
            _record_rewrite("subject_contraction_predicative", current, updated)
            current = updated

        # 4b. Coordinated possessives (split and joint, 2 or 3+ subjects).
        split_coord_re = re.compile(rf"((?:{m_pat}'s,[ \t]*)*{m_pat}'s(?:,)?[ \t]+and[ \t]+{m_pat}'s)(?=[ \t])")
        joint_coord_re = re.compile(rf"((?:{m_pat},[ \t]*)*{m_pat}(?:,)?[ \t]+and[ \t]+{m_pat}'s?)(?=[ \t])")

        def _apply_coord(text_in: str, coord_re: re.Pattern[str], rule_name: str) -> str:
            pieces: list[str] = []
            cursor = 0
            for m in coord_re.finditer(text_in):
                if m.start() < cursor:
                    continue
                np_match = _match_np_after(text_in, m.end(), sentinel_re)
                if np_match is None:
                    continue
                np_text, np_end = np_match
                tok_strs = [m_tok_match.group(0) for m_tok_match in sentinel_re.finditer(m.group(1))]
                if len(tok_strs) < 2:
                    continue
                if len(tok_strs) == 2:
                    coord_rhs = f"{tok_strs[0]} and {tok_strs[1]}"
                else:
                    coord_rhs = ", ".join(tok_strs[:-1]) + f", and {tok_strs[-1]}"
                lead = "The" if _is_sentence_start(text_in, m.start()) else "the"
                pieces.append(text_in[cursor:m.start()])
                pieces.append(f"{lead} {np_text} of {coord_rhs}")
                cursor = np_end
            if not pieces:
                return text_in
            pieces.append(text_in[cursor:])
            res = "".join(pieces)
            _record_rewrite(rule_name, text_in, res)
            return res

        current = _apply_coord(current, split_coord_re, "coordinated_possessive_split")
        current = _apply_coord(current, joint_coord_re, "coordinated_possessive_joint")

        # 4c. Standard & nested possessive NP inversion + bare trailing apostrophe cleanup.
        poss_re = re.compile(rf"({m_pat})'(s)?")
        poss_pieces: list[str] = []
        poss_cursor = 0
        for m in poss_re.finditer(current):
            if m.start() < poss_cursor:
                continue
            tok = m.group(1)
            has_s = bool(m.group(2))
            np_match = _match_np_after(current, m.end(), sentinel_re)
            if np_match is not None:
                np_text, np_end = np_match
                lead = "The" if _is_sentence_start(current, m.start()) else "the"
                poss_pieces.append(current[poss_cursor:m.start()])
                poss_pieces.append(f"{lead} {np_text} of {tok}")
                poss_cursor = np_end
            elif not has_s:
                poss_pieces.append(current[poss_cursor:m.start()])
                poss_pieces.append(tok)
                poss_cursor = m.end()
        if poss_pieces:
            poss_pieces.append(current[poss_cursor:])
            updated = "".join(poss_pieces)
            _record_rewrite("subject_possessive_inversion", current, updated)
            current = updated

    # Step 5 — Unmask & Multiset Verify with Atomic Rollback.
    unmasked, ok, err_reason = verify_and_unmask(
        current,
        meta,
        defined_subject_ids=subj_ids,
        allow_new_subject_tags=True,
    )
    if not ok:
        warnings.append(f"Autocorrect rollback in {field_name or 'text'}: {err_reason}")
        return {
            "text": text,
            "changed": False,
            "rewrites": [],
            "warnings": warnings,
            "flags": [{
                "field": field_name,
                "reason": f"rollback:{err_reason}",
                "tokens": []
            }],
        }

    return {
        "text": unmasked,
        "changed": unmasked != text,
        "rewrites": rewrites,
        "warnings": warnings,
        "flags": flags,
    }


def autocorrect_h3_compiled_fields(
    fields: dict[str, Any],
    *,
    defined_subject_ids: set[int] | None = None,
    alias_policy: str = "relaxed",
    config: dict[str, Any] | None = None,
    normalize_media_tags: bool = True,
    auto_correct_aliases: bool = True,
) -> tuple[list[dict[str, str]], list[str], list[dict[str, Any]]]:
    """Autocorrect active rendered H3 fields in-place while skipping raw-overridden dead fields."""
    autocorrections_log: list[dict[str, str]] = []
    warnings_log: list[str] = []
    tier1_flags: list[dict[str, Any]] = []
    subj_ids = {int(s) for s in defined_subject_ids} if defined_subject_ids else set()

    def _run_field(val: str, f_name: str) -> str:
        if not val:
            return val
        if not auto_correct_aliases:
            return val
        res = autocorrect_h3_text(
            val,
            defined_subject_ids=subj_ids,
            alias_policy=alias_policy,
            config=config,
            field_name=f_name,
            normalize_media_tags=normalize_media_tags,
        )
        autocorrections_log.extend(res["rewrites"])
        warnings_log.extend(res["warnings"])
        tier1_flags.extend(res["flags"])
        return str(res["text"])

    definitions = fields.get("definitions")
    if isinstance(definitions, list):
        for idx, entry in enumerate(definitions):
            if isinstance(entry, dict):
                if str(entry.get("raw") or "").strip():
                    entry["raw"] = _run_field(str(entry["raw"]), f"definitions[{idx}].raw")
                elif str(entry.get("text") or "").strip():
                    entry["text"] = _run_field(str(entry["text"]), f"definitions[{idx}].text")

    if "summary_caption" in fields:
        fields["summary_caption"] = _run_field(str(fields.get("summary_caption") or ""), "summary")
    elif isinstance(fields.get("summary"), dict):
        fields["summary"]["text"] = _run_field(str(fields["summary"].get("text") or ""), "summary")

    ret_key = "retention_lines" if "retention_lines" in fields else ("retention" if "retention" in fields else None)
    if ret_key is not None and isinstance(fields.get(ret_key), list):
        ret_list = fields[ret_key]
        for idx, item in enumerate(ret_list):
            if isinstance(item, str):
                ret_list[idx] = _run_field(item, f"retention[{idx}]")
            elif isinstance(item, dict) and str(item.get("text") or "").strip():
                item["text"] = _run_field(str(item["text"]), f"retention[{idx}].text")

    for scalar_key in ("overall_soundscape", "non_diegetic_music"):
        if scalar_key in fields:
            fields[scalar_key] = _run_field(str(fields.get(scalar_key) or ""), scalar_key)

    segments = fields.get("segments")
    if isinstance(segments, list):
        for seg_idx, seg in enumerate(segments):
            if not isinstance(seg, dict):
                continue
            if str(seg.get("visual") or "").strip():
                seg["visual"] = _run_field(str(seg["visual"]), f"segments[{seg_idx}].visual")
            sounds = seg.get("sounds")
            if isinstance(sounds, dict) and sounds.get("enabled") and str(sounds.get("text") or "").strip():
                sounds["text"] = _run_field(str(sounds["text"]), f"segments[{seg_idx}].sounds")
            music = seg.get("music")
            if isinstance(music, dict) and music.get("enabled") and str(music.get("text") or "").strip():
                music["text"] = _run_field(str(music["text"]), f"segments[{seg_idx}].music")
            raw_speech = seg.get("speech")
            sp_items = raw_speech if isinstance(raw_speech, list) else ([raw_speech] if isinstance(raw_speech, dict) else [])
            for sp_idx, sp in enumerate(sp_items):
                if not isinstance(sp, dict) or not sp.get("enabled"):
                    continue
                if str(sp.get("raw") or "").strip():
                    sp["raw"] = _run_field(str(sp["raw"]), f"segments[{seg_idx}].speech[{sp_idx}].raw")
                else:
                    for sub_key in ("subject", "delivery", "post_note"):
                        if str(sp.get(sub_key) or "").strip():
                            sp[sub_key] = _run_field(str(sp[sub_key]), f"segments[{seg_idx}].speech[{sp_idx}].{sub_key}")

    return autocorrections_log, warnings_log, tier1_flags


def _scan_line_violations(
    line_text: str,
    *,
    alias_policy: str,
    check_pronouns_and_bare: bool,
) -> tuple[list[str], list[str]]:
    """Scan a single editable prompt body with `<d>...</d>` masked for residual tag/alias violations."""
    masked = _strip_dialogue_spans(line_text)
    reasons: list[str] = []
    tokens: list[str] = []

    bad_suffixes = _H3_BAD_SUBJECT_SUFFIX_RE.findall(masked)
    if bad_suffixes:
        reasons.append("bad_subject_suffix")
        tokens.extend(bad_suffixes)

    if check_pronouns_and_bare and alias_policy in ("strict_ext", "strict_compact"):
        bare_matches = _H3_BARE_SUBJECT_RE.findall(masked)
        if bare_matches:
            reasons.append("bare_subject")
            tokens.extend(bare_matches)
        pronoun_matches = find_h3_pronoun_matches(masked, alias_policy)
        if pronoun_matches:
            reasons.append("pronoun_alias")
            tokens.extend(pronoun_matches)

    return reasons, tokens


def detect_h3_flagged_lines(
    prompt: str,
    validation_report: dict[str, Any],
    *,
    defined_subject_ids: set[int] | None = None,
    alias_policy: str = "relaxed",
    tier1_flags: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Scan compiled `summary:`, `[VISUAL]:`, and `[SPEECH]:` lines for residual repairable alias/suffix issues."""
    if not isinstance(prompt, str) or not prompt.strip():
        return []

    policy = str(alias_policy or (validation_report or {}).get("alias_policy") or "relaxed")
    check_pronouns_and_bare = policy in ("strict_ext", "strict_compact")

    flags_by_field: dict[str, list[dict[str, Any]]] = {}
    for fl in tier1_flags or []:
        if isinstance(fl, dict) and fl.get("field"):
            flags_by_field.setdefault(str(fl["field"]), []).append(fl)

    matches = list(_H3_SECTION_HEADER_RE.finditer(prompt))
    sec_map: dict[str, str] = {}
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(prompt)
        sec_map[m.group(1)] = prompt[start:end].strip()

    flagged_lines: list[dict[str, Any]] = []

    def _add_flagged(
        section: str,
        segment_index: int | None,
        speech_index: int | None,
        text_val: str,
        context_line: str | None,
        reasons: list[str],
        tokens: list[str],
        extra_flags: list[dict[str, Any]] | None = None,
    ) -> None:
        merged_reasons = list(reasons)
        merged_tokens = list(tokens)
        for ef in extra_flags or []:
            r = str(ef.get("reason") or "")
            if r and r not in merged_reasons:
                merged_reasons.append(r)
            for t in ef.get("tokens") or []:
                if t not in merged_tokens:
                    merged_tokens.append(str(t))
        if not merged_reasons:
            return
        flagged_lines.append({
            "section": section,
            "segment_index": segment_index,
            "speech_index": speech_index,
            "line_index": len(flagged_lines),
            "text": text_val,
            "context_line": context_line,
            "reasons": merged_reasons,
            "tokens": merged_tokens,
        })

    # 1. summary:
    sum_body = sec_map.get("summary:", "")
    if sum_body:
        sum_editable = _H3_LEADING_TASK_PREFIX_RE.sub("", sum_body).strip()
        s_reasons, s_tokens = _scan_line_violations(
            sum_editable,
            alias_policy=policy,
            check_pronouns_and_bare=check_pronouns_and_bare,
        )
        _add_flagged("summary", None, None, sum_editable, None, s_reasons, s_tokens, flags_by_field.get("summary"))

    # 2. Timeline [VISUAL]: and [SPEECH]: lines.
    tl_body = sec_map.get("integrated_multimodal_description:") or sec_map.get("detailed_description:") or ""
    if tl_body:
        seg_index = -1
        speech_index = 0
        prev_visual_text: str | None = None
        curr_seg_visual: str | None = None
        saw_seg_header = False

        for raw_line in tl_body.splitlines():
            line = raw_line.strip()
            if not line or line == "Timeline:":
                continue
            if _H3_TIMELINE_SEGMENT_RE.match(line):
                saw_seg_header = True
                seg_index += 1
                speech_index = 0
                curr_seg_visual = None
                continue

            active_seg_idx = seg_index if saw_seg_header else 0
            if line.startswith("[VISUAL]:"):
                vis_body = line[len("[VISUAL]:"):].strip()
                vis_editable = _H3_LEADING_SHOT_RE.sub("", vis_body).strip()
                v_reasons, v_tokens = _scan_line_violations(
                    vis_editable,
                    alias_policy=policy,
                    check_pronouns_and_bare=check_pronouns_and_bare,
                )
                _add_flagged(
                    "visual",
                    active_seg_idx,
                    None,
                    vis_editable,
                    prev_visual_text,
                    v_reasons,
                    v_tokens,
                    flags_by_field.get(f"segments[{active_seg_idx}].visual"),
                )
                curr_seg_visual = vis_editable
                prev_visual_text = vis_editable
            elif line.startswith("[SPEECH]:"):
                sp_body = line[len("[SPEECH]:"):].strip()
                sp_reasons, sp_tokens = _scan_line_violations(
                    sp_body,
                    alias_policy=policy,
                    check_pronouns_and_bare=check_pronouns_and_bare,
                )
                sp_extra_flags: list[dict[str, Any]] = []
                sp_prefix = f"segments[{active_seg_idx}].speech[{speech_index}]"
                for fk, fv in flags_by_field.items():
                    if fk.startswith(sp_prefix):
                        sp_extra_flags.extend(fv)
                _add_flagged(
                    "speech",
                    active_seg_idx,
                    speech_index,
                    sp_body,
                    curr_seg_visual or prev_visual_text,
                    sp_reasons,
                    sp_tokens,
                    sp_extra_flags,
                )
                speech_index += 1

    return flagged_lines


def build_h3_repair_messages(
    subject_definitions: list[str],
    flagged_lines: list[dict[str, Any]],
) -> tuple[str, str, list[dict[str, Any]]]:
    """Build masked text-only Qwen repair system/user messages and metadata for flagged H3 prompt lines."""
    masked_items: list[dict[str, Any]] = []
    prompt_blocks: list[str] = []

    for pos, item in enumerate(flagged_lines):
        idx = int(item.get("line_index", pos))
        orig_text = str(item.get("text") or "")
        masked_line, mask_meta = mask_h3_tags(orig_text, use_ascii_markers=True)
        ctx = item.get("context_line")
        masked_ctx = mask_h3_tags(str(ctx), use_ascii_markers=True)[0] if ctx else None

        masked_items.append({
            "line_index": idx,
            "section": item.get("section"),
            "segment_index": item.get("segment_index"),
            "speech_index": item.get("speech_index"),
            "orig_text": orig_text,
            "masked_text": masked_line,
            "mask_meta": mask_meta,
            "reasons": list(item.get("reasons") or []),
            "tokens": list(item.get("tokens") or []),
        })
        if masked_ctx:
            prompt_blocks.append(f"CONTEXT: {masked_ctx}")
        prompt_blocks.append(f"LINE {idx}: {masked_line}")

    sys_msg = ("You repair MiniMax H3 prompt lines that still contain ambiguous pronouns, bare subject words, or invalid <Subject N>'s possessives.\n"
               "Rules:\n"
               "1. Rewrite ONLY the offending pronoun, bare subject word, or <Subject N>'s suffix using the declared <Subject N> tags from subject_definitions.\n"
               "2. Never attach 's, ', letters, or hyphens to <Subject N>; write 'the <noun phrase> of <Subject N>' instead.\n"
               "3. Preserve every __H3T*__, __UC*_H3T*__, __H3D*__, and __UC*_H3D*__ placeholder token identically in place. Do not alter, drop, or invent non-subject tags or spoken dialogue.\n"
               "4. Output strictly one line per input in the exact format 'LINE <idx>: <rewritten line>' with no extra explanation.")

    defs_block = "\n".join(str(d).strip() for d in subject_definitions if str(d).strip()) or "(none)"
    user_msg = f"Subject definitions:\n{defs_block}\n\nLines to repair:\n" + "\n".join(prompt_blocks)
    return sys_msg, user_msg, masked_items


def _compile_h3_state(state: dict[str, Any]) -> str:
    if "task" in state and "definitions" not in state:
        return compile_h3_base_prompt(state)
    return compile_h3_prompt(json.dumps(state, ensure_ascii=False))


def _split_structured_speech_body(repaired_body: str, orig_sp: dict[str, Any]) -> tuple[str, str, str]:
    """Split a repaired structured `[SPEECH]:` body back into `(subject, delivery, post_note)` around `(speaker)` and `<d>...</d>`."""
    d_spans = _find_protected_dialogue_spans(repaired_body)
    if d_spans:
        d_start, d_end = d_spans[0]
        before_d = repaired_body[:d_start].strip()
        post_note = repaired_body[d_end:].strip()
    else:
        before_d = repaired_body.strip()
        post_note = str(orig_sp.get("post_note") or "").strip()

    speaker = str(orig_sp.get("speaker") or "").strip()
    if speaker:
        spk_m = re.search(rf"\(\s*{re.escape(speaker)}\s*\)", before_d)
        if spk_m is not None:
            subject = before_d[:spk_m.start()].strip()
            delivery = before_d[spk_m.end():].strip()
            return subject, delivery, post_note

    orig_subj = str(orig_sp.get("subject") or "").strip()
    orig_deliv = str(orig_sp.get("delivery") or "").strip()
    if orig_subj and orig_deliv:
        if before_d.endswith(orig_deliv) and len(before_d) > len(orig_deliv):
            return before_d[:-len(orig_deliv)].strip(), orig_deliv, post_note
        if before_d.startswith(orig_subj):
            return orig_subj, before_d[len(orig_subj):].strip(), post_note
        return before_d, "", post_note
    if orig_subj or not orig_deliv:
        return before_d, "", post_note
    return "", before_d, post_note


def apply_h3_repair_output(
    raw_output: str,
    masked_items: list[dict[str, Any]],
    prompt_state_obj: dict[str, Any] | str,
    *,
    defined_subject_ids: set[int],
    validation_cfg: dict[str, Any],
    incoming_report: dict[str, Any] | None = None,
    orig_prompt: str | None = None,
    orig_prompt_state: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Verify per-line Qwen repairs, apply safe edits to `prompt_state_obj`, recompile, and update `validation_report`."""
    from .minimax_h3_response_schema_helpers import validate_compiled_h3_prompt

    def _fallback_preserve(warn_msg: str) -> tuple[str, str, dict[str, Any]]:
        out_report = dict(incoming_report or {})
        warnings_list = list(out_report.get("warnings") or [])
        if warn_msg not in warnings_list:
            warnings_list.append(warn_msg)
        out_report["warnings"] = warnings_list
        fallback_state = orig_prompt_state if orig_prompt_state is not None else (prompt_state_obj if isinstance(prompt_state_obj, str) else json.dumps(prompt_state_obj if prompt_state_obj is not None else {}, ensure_ascii=False))
        fallback_prompt = orig_prompt if orig_prompt is not None else ""
        return fallback_prompt, fallback_state, out_report

    parsed_state_obj: Any = prompt_state_obj
    if isinstance(parsed_state_obj, str):
        raw_ps = parsed_state_obj.strip()
        if not raw_ps:
            return _fallback_preserve("Tier 2 repair skipped: prompt_state is empty.")
        try:
            parsed_state_obj = json.loads(raw_ps)
        except (TypeError, json.JSONDecodeError):
            return _fallback_preserve("Tier 2 repair skipped: prompt_state is malformed JSON.")

    if not isinstance(parsed_state_obj, dict) or not parsed_state_obj:
        return _fallback_preserve("Tier 2 repair skipped: prompt_state must be a non-empty JSON object.")

    has_summary = (isinstance(parsed_state_obj.get("summary"), dict) and bool(str(parsed_state_obj["summary"].get("text") or "").strip())) or (isinstance(parsed_state_obj.get("summary"), str) and bool(parsed_state_obj["summary"].strip()))
    has_segments = isinstance(parsed_state_obj.get("segments"), list) and len(parsed_state_obj["segments"]) > 0
    has_continuous = (isinstance(parsed_state_obj.get("detailed"), dict) and bool(str(parsed_state_obj["detailed"].get("continuous_text") or "").strip())) or (isinstance(parsed_state_obj.get("description"), dict) and bool(str(parsed_state_obj["description"].get("continuous_text") or "").strip()))
    if not (has_summary or has_segments or has_continuous):
        return _fallback_preserve("Tier 2 repair skipped: prompt_state has neither summary nor timeline segments.")

    cleaned_output = _H3_THINK_BLOCK_RE.sub("", str(raw_output or "")).strip()
    parsed_lines: dict[int, str] = {}
    for m in _H3_REPAIR_LINE_RE.finditer(cleaned_output):
        parsed_lines[int(m.group(1))] = m.group(2).strip()

    state = json.loads(json.dumps(parsed_state_obj))
    cfg = dict(validation_cfg or {})
    alias_errors_as_warnings = bool(cfg.get("alias_errors_as_warnings", False))
    supports_alias_kwarg = "alias_errors_as_warnings" in inspect.signature(validate_compiled_h3_prompt).parameters

    def _run_validate(prompt_text: str) -> dict[str, Any]:
        if supports_alias_kwarg:
            return validate_compiled_h3_prompt(prompt_text, cfg, alias_errors_as_warnings=alias_errors_as_warnings)
        return validate_compiled_h3_prompt(prompt_text, cfg)

    baseline_prompt = _compile_h3_state(state)
    baseline_report = _run_validate(baseline_prompt)
    current_errors = list(baseline_report.get("errors") or [])

    repair_warnings: list[str] = []
    accepted_repairs: list[dict[str, str]] = []
    subj_ids = {int(s) for s in defined_subject_ids} if defined_subject_ids else set()

    for item in masked_items:
        idx = int(item["line_index"])
        if idx not in parsed_lines:
            repair_warnings.append(f"Tier 2 repair missing LINE {idx}; keeping original text.")
            continue

        unmasked, ok, err_reason = verify_and_unmask(
            parsed_lines[idx],
            item["mask_meta"],
            defined_subject_ids=subj_ids,
            allow_new_subject_tags=True,
            require_existing_subjects_preserved=True,
        )
        if not ok:
            repair_warnings.append(f"Tier 2 repair rejected for LINE {idx} ({item.get('section')}): {err_reason}.")
            continue

        if unmasked.strip() == str(item.get("orig_text") or "").strip():
            continue

        prev_state = json.loads(json.dumps(state))
        section = item.get("section")
        applied = False

        if section == "summary":
            cleaned_sum = _H3_LEADING_TASK_PREFIX_RE.sub("", unmasked).strip()
            if isinstance(state.get("summary"), dict):
                state["summary"]["text"] = cleaned_sum
                applied = True
            elif isinstance(state.get("summary"), str):
                state["summary"] = cleaned_sum
                applied = True
        elif section == "visual":
            seg_idx = item.get("segment_index")
            segments = state.get("segments")
            if isinstance(seg_idx, int) and isinstance(segments, list) and 0 <= seg_idx < len(segments) and isinstance(segments[seg_idx], dict):
                cleaned_vis = re.sub(r"^\[VISUAL\]:\s*", "", unmasked, flags=re.IGNORECASE).strip()
                cleaned_vis = _H3_LEADING_SHOT_RE.sub("", cleaned_vis).strip()
                segments[seg_idx]["visual"] = cleaned_vis
                applied = True
        elif section == "speech":
            seg_idx = item.get("segment_index")
            sp_idx = int(item.get("speech_index") or 0)
            segments = state.get("segments")
            if isinstance(seg_idx, int) and isinstance(segments, list) and 0 <= seg_idx < len(segments) and isinstance(segments[seg_idx], dict):
                raw_speech = segments[seg_idx].get("speech")
                sp_obj = raw_speech[sp_idx] if isinstance(raw_speech, list) and 0 <= sp_idx < len(raw_speech) else (raw_speech if isinstance(raw_speech, dict) and sp_idx == 0 else None)
                if isinstance(sp_obj, dict):
                    cleaned_sp = re.sub(r"^\[SPEECH\]:\s*", "", unmasked, flags=re.IGNORECASE).strip()
                    if str(sp_obj.get("raw") or "").strip():
                        sp_obj["raw"] = cleaned_sp
                    else:
                        subj, delivery, post_note = _split_structured_speech_body(cleaned_sp, sp_obj)
                        sp_obj["subject"] = subj
                        sp_obj["delivery"] = delivery
                        sp_obj["post_note"] = post_note
                    applied = True

        if not applied:
            state = prev_state
            repair_warnings.append(f"Tier 2 repair could not map LINE {idx} ({section}) back into prompt_state.")
            continue

        cand_prompt = _compile_h3_state(state)
        cand_report = _run_validate(cand_prompt)
        cand_errors = list(cand_report.get("errors") or [])
        introduced_new = [e for e in cand_errors if e not in current_errors]
        non_alias_introduced = [e for e in introduced_new if "alias policy" not in e and "bare subject" not in e]
        if non_alias_introduced or len(cand_errors) > len(current_errors):
            state = prev_state
            repair_warnings.append(f"Tier 2 repair rolled back for LINE {idx}: introduced validation error(s).")
            continue

        current_errors = cand_errors
        field_label = f"{section}[{item['segment_index']}]" if item.get("segment_index") is not None else str(section)
        accepted_repairs.append({
            "field": field_label,
            "rule": "tier2_qwen_repair",
            "before": str(item.get("orig_text") or ""),
            "after": unmasked,
        })

    repaired_prompt = _compile_h3_state(state)
    final_report = _run_validate(repaired_prompt)

    alias_policy = str(cfg.get("alias_policy") or final_report.get("alias_policy") or (incoming_report or {}).get("alias_policy") or "relaxed")
    prior_autocorrections = list((incoming_report or {}).get("autocorrections") or [])
    merged_warnings = list(final_report.get("warnings") or [])
    for w in repair_warnings:
        if w not in merged_warnings:
            merged_warnings.append(w)

    final_report["alias_policy"] = alias_policy
    final_report["autocorrections"] = prior_autocorrections + accepted_repairs
    final_report["warnings"] = merged_warnings
    final_report["flagged_lines"] = ([] if alias_policy == "ignore" else detect_h3_flagged_lines(
        repaired_prompt,
        final_report,
        defined_subject_ids=subj_ids,
        alias_policy=alias_policy,
    ))
    if incoming_report and "validation_config" in incoming_report:
        final_report["validation_config"] = incoming_report["validation_config"]
    elif cfg:
        final_report["validation_config"] = cfg

    return repaired_prompt, json.dumps(state, ensure_ascii=False), final_report

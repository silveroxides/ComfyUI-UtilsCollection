"""Pure-stdlib JSON extraction and conservative syntax repair for raw LLM outputs."""

import json
import re
from typing import Any

_VALID_JSON_ESCAPES = frozenset(('"', "\\", "/", "b", "f", "n", "r", "t", "u"))
_LLM_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_LLM_JSON_FENCE_RE = re.compile(r"```json\s*([\s\S]*?)```", re.IGNORECASE)
_LLM_ANY_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_LLM_GREEDY_OBJ_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.IGNORECASE | re.DOTALL)


def strip_llm_json_wrappers(text: str) -> tuple[str, str, list[str]]:
    """Strip reasoning tags and markdown code fences from raw LLM text.

    Returns ``(candidate, unstripped_cleaned, diagnostics)`` where
    ``unstripped_cleaned`` retains text after stripping reasoning tags so callers
    can fall back if a fence capture was truncated by embedded backticks.
    """
    raw = str(text or "")
    diagnostics: list[str] = []
    cleaned = _LLM_THINK_BLOCK_RE.sub("", raw)
    if cleaned != raw:
        diagnostics.append("Stripped <think> block.")
    cleaned = cleaned.strip()
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1].strip()
        if "Stripped <think> block." not in diagnostics:
            diagnostics.append("Stripped <think> block.")
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0].strip()

    fence_match = _LLM_GREEDY_OBJ_FENCE_RE.search(cleaned) or _LLM_JSON_FENCE_RE.search(cleaned) or _LLM_ANY_FENCE_RE.search(cleaned)
    if fence_match:
        diagnostics.append("Stripped markdown code fence.")
        return fence_match.group(1).strip(), cleaned, diagnostics
    return cleaned, cleaned, diagnostics


def _find_balanced_json_bounds(text: str, *, open_ch: str, allow_alt_root: bool = True) -> tuple[int, int, list[str], bool]:
    """Return ``(start, end, unclosed_closers, in_str)`` for the first JSON container."""
    start = text.find(open_ch)
    if allow_alt_root:
        alt_ch = "{" if open_ch == "[" else "["
        alt_start = text.find(alt_ch)
        if alt_start >= 0 and (start < 0 or alt_start < start):
            start = alt_start
    if start < 0:
        return -1, -1, [], False

    stack: list[str] = []
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
                if not stack:
                    return start, idx + 1, [], False
    return start, -1, stack, in_str


def _repair_json_syntax(text: str) -> str:
    """Repair common LLM JSON errors conservatively without corrupting valid text.

    Fixes:
    - Prompt-escaped parentheses (``\\(`` and ``\\)`` -> ``(`` and ``)``), leaving
      other non-JSON backslashes untouched so paths and regexes are not corrupted.
    - Dangling trailing backslash immediately before EOF inside a string.
    - Missing commas between consecutive values or object keys.
    - Trailing commas immediately before ``}`` or ``]`` (preserving explicit ``,,``).
    """
    out: list[str] = []
    stack: list[str] = []
    i = 0
    n = len(text)
    last_was_value = False

    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c == '"':
            if last_was_value and out and out[-1] not in ("{", "[", ":", ","):
                out.append(",")
            buf = ['"']
            i += 1
            while i < n:
                sc = text[i]
                if sc == "\\":
                    if i + 1 < n:
                        nxt = text[i + 1]
                        if nxt in ("(", ")"):
                            buf.append(nxt)
                        else:
                            buf.append("\\" + nxt)
                        i += 2
                        continue
                    # Drop dangling trailing backslash so closing quote is not escaped.
                    i += 1
                    break
                if sc == '"':
                    i += 1
                    break
                if sc == "\n":
                    buf.append("\\n")
                elif sc == "\r":
                    buf.append("\\r")
                elif sc == "\t":
                    buf.append("\\t")
                else:
                    buf.append(sc)
                i += 1
            buf.append('"')
            out.append("".join(buf))
            last_was_value = True
            continue
        if c in ("{", "["):
            if last_was_value and out and out[-1] not in (":", ","):
                out.append(",")
            out.append(c)
            stack.append("}" if c == "{" else "]")
            last_was_value = False
            i += 1
            continue
        if c in ("}", "]"):
            if out and out[-1] == ",":
                out.pop()
            if stack and stack[-1] == c:
                stack.pop()
            out.append(c)
            last_was_value = True
            i += 1
            continue
        if c == ":":
            out.append(":")
            last_was_value = False
            i += 1
            continue
        if c == ",":
            # Avoid leading commas right after { or [, but preserve explicit duplicate commas (,,).
            if out and out[-1] not in ("{", "["):
                out.append(",")
            last_was_value = False
            i += 1
            continue
        start = i
        while i < n and not text[i].isspace() and text[i] not in '{}[]:,"':
            i += 1
        token = text[start:i]
        if last_was_value and out and out[-1] not in (":", ","):
            out.append(",")
        out.append(token)
        last_was_value = True

    if out and out[-1] == ",":
        out.pop()
    if stack:
        out.extend(reversed(stack))
    return "".join(out)


def _format_json_error(exc: Exception | None) -> str:
    if isinstance(exc, json.JSONDecodeError):
        return f"{exc.msg} (line {exc.lineno}, col {exc.colno})"
    return str(exc or "invalid JSON")


def parse_llm_json(
    text: str,
    *,
    expect_array: bool = False,
    allow_alt_root: bool = True,
    repair: bool = True,
    allow_truncated: bool = False,
) -> tuple[Any, bool, str, list[str]]:
    """Extract and parse JSON from raw LLM output using shared wrapper stripping and conservative repair.

    Returns ``(parsed, ok, error_detail, diagnostics)``. ``error_detail`` is ``""`` on success,
    ``"empty"`` on blank input, ``"no_json"`` when no root container is found, or the underlying
    JSON decode error with line and column.
    """
    fallback: Any = [] if expect_array else {}
    if not isinstance(text, str) or not text.strip():
        return fallback, False, "empty", ["Input text is empty."]

    candidate, unstripped_cleaned, diagnostics = strip_llm_json_wrappers(text)
    if not candidate:
        return fallback, False, "empty", diagnostics or ["Input text is empty."]

    try:
        return json.loads(candidate), True, "", diagnostics
    except (ValueError, TypeError):
        pass

    open_ch = "[" if expect_array else "{"
    sources = [candidate]
    if unstripped_cleaned != candidate:
        sources.append(unstripped_cleaned)

    def _extract_snippet(src: str) -> tuple[str | None, bool, bool]:
        start, end, unclosed, in_str = _find_balanced_json_bounds(src, open_ch=open_ch, allow_alt_root=allow_alt_root)
        if start < 0:
            return None, False, False
        if end > start:
            return src[start:end], False, False
        if not allow_truncated:
            return src[start:], True, False
        snippet = src[start:]
        dropped_slash = False
        if in_str:
            trailing_slashes = len(snippet) - len(snippet.rstrip("\\"))
            if trailing_slashes % 2 == 1:
                snippet = snippet[:-1]
                dropped_slash = True
            snippet += '"'
        snippet = re.sub(r",\s*$", "", snippet)
        if unclosed:
            snippet += "".join(reversed(unclosed))
        return snippet, True, dropped_slash

    # First try strict balanced extraction across candidate and unstripped text (protects against embedded ``` fences).
    extracted: list[tuple[str, bool, bool]] = []
    last_exc: Exception | None = None
    for src in sources:
        snippet, was_truncated, dropped_slash = _extract_snippet(src)
        if snippet is None:
            continue
        if was_truncated and not allow_truncated:
            extracted.append((snippet, was_truncated, dropped_slash))
            continue
        try:
            parsed = json.loads(snippet)
            if was_truncated:
                if dropped_slash:
                    diagnostics.append("Stripped dangling trailing backslash before closing truncated string.")
                diagnostics.append("Closed truncated JSON container.")
            return parsed, True, "", diagnostics
        except (ValueError, TypeError) as exc:
            last_exc = exc
            extracted.append((snippet, was_truncated, dropped_slash))

    if not extracted:
        diagnostics.append("No balanced JSON object or array found.")
        return fallback, False, "no_json", diagnostics

    for snippet, was_truncated, dropped_slash in extracted:
        if was_truncated and not allow_truncated:
            try:
                json.loads(snippet)
            except (ValueError, TypeError) as exc:
                last_exc = exc
            continue
        if repair:
            repaired = _repair_json_syntax(snippet)
            try:
                parsed = json.loads(repaired)
                if was_truncated:
                    if dropped_slash:
                        diagnostics.append("Stripped dangling trailing backslash before closing truncated string.")
                    diagnostics.append("Closed truncated JSON container.")
                diagnostics.append("Repaired JSON syntax (escaped parentheses, missing commas, or trailing commas).")
                return parsed, True, "", diagnostics
            except (ValueError, TypeError) as exc:
                last_exc = exc

    detail = _format_json_error(last_exc)
    diagnostics.append(f"JSON decode failed: {detail}")
    return fallback, False, detail, diagnostics

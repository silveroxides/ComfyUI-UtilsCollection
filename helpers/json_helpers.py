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


def _skip_ws(text: str, idx: int) -> int:
    n = len(text)
    while idx < n and text[idx].isspace():
        idx += 1
    return idx


def _scan_simple_string_end(text: str, start: int) -> int:
    """Return index immediately after closing quote of a simple string starting at ``start``, or -1."""
    n = len(text)
    if start >= n or text[start] != '"':
        return -1
    i = start + 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return i + 1
        if ch in "\r\n":
            return -1
        i += 1
    return -1


def _is_json_primitive_at(text: str, idx: int) -> bool:
    n = len(text)
    if idx >= n:
        return False
    ch = text[idx]
    if ch == "-" or ch.isdigit():
        end = idx + 1
        while end < n and text[end] in "0123456789.eE+-":
            end += 1
        nxt = _skip_ws(text, end)
        return nxt >= n or text[nxt] in (",", "}", "]", '"', "{", "[")
    for lit in ("true", "false", "null"):
        if text.startswith(lit, idx):
            end = idx + len(lit)
            if end >= n or text[end].isspace() or text[end] in (",", "}", "]"):
                return True
    return False


def _looks_like_object_key_at(text: str, idx: int) -> bool:
    end = _scan_simple_string_end(text, idx)
    if end < 0:
        return False
    after = _skip_ws(text, end)
    return after < len(text) and text[after] == ":"


def _is_string_closer(text: str, quote_idx: int, stack: list[str], in_object_key: bool) -> bool:
    """Return True if ``text[quote_idx]`` closes the active string rather than being an unescaped inner quote."""
    n = len(text)
    j = _skip_ws(text, quote_idx + 1)
    if j >= n:
        return True
    nxt = text[j]
    if in_object_key:
        if nxt in (":", ",", "}", '"', "{", "["):
            return True
        return _is_json_primitive_at(text, j)

    in_object = bool(stack and stack[-1] == "}")
    in_array = bool(stack and stack[-1] == "]")
    if nxt == ":":
        return False
    if nxt in ("}", "]"):
        if stack and nxt != stack[-1]:
            return False
        return True
    if nxt == ",":
        k = _skip_ws(text, j + 1)
        if k >= n:
            return True
        after_comma = text[k]
        if in_object:
            if after_comma == "}":
                return True
            if after_comma == '"':
                if _looks_like_object_key_at(text, k):
                    return True
                end_k = _scan_simple_string_end(text, k)
                if end_k > 0:
                    after_k = _skip_ws(text, end_k)
                    if after_k < n:
                        if text[after_k] in ("{", "[") or (text[after_k] == '"' and after_k > end_k) or _is_json_primitive_at(text, after_k):
                            return True
                        if text[after_k] == ",":
                            m = _skip_ws(text, after_k + 1)
                            if m < n and text[m] not in (",", "}", "]") and not (text[m] == '"' and _looks_like_object_key_at(text, m)):
                                return True
            return False
        if in_array:
            return after_comma in ("]", '"', "{", "[") or _is_json_primitive_at(text, k)
        return True
    if nxt == '"':
        if in_object:
            return _looks_like_object_key_at(text, j)
        if in_array and j > quote_idx + 1:
            end2 = _scan_simple_string_end(text, j)
            if end2 > 0:
                after2 = _skip_ws(text, end2)
                if after2 >= n or text[after2] in (",", "]") or (text[after2] == '"' and after2 > end2):
                    return True
        return False
    if in_array:
        return nxt in ("{", "[") or _is_json_primitive_at(text, j)
    return False


def _repair_json_syntax(text: str, *, allow_eof_close: bool = True) -> str:
    """Repair common LLM JSON errors conservatively without corrupting valid text.

    Fixes:
    - Prompt-escaped parentheses (``\\(`` and ``\\)`` -> ``(`` and ``)``), leaving
      other non-JSON backslashes untouched so paths and regexes are not corrupted.
    - Dangling trailing backslash immediately before EOF inside a string.
    - Unescaped double quotes inside JSON string values using structural lookahead.
    - Missing colons (and commas substituted for colons) between object keys and values.
    - Missing commas between consecutive values or object keys.
    - Trailing commas immediately before ``}`` or ``]`` (preserving explicit ``,,``).
    """
    out: list[str] = []
    stack: list[str] = []
    container_state: list[str] = []
    i = 0
    n = len(text)
    last_was_value = False
    root_opened = False

    def _insert_missing_separator(is_string: bool) -> None:
        if container_state and container_state[-1] == "colon":
            out.append(":")
            container_state[-1] = "val"
            return
        if container_state and container_state[-1] == "after_val":
            out.append(",")
            container_state[-1] = "key"
            return
        if last_was_value and out and out[-1] not in ((("{", "[", ":", ",") if is_string else (":", ","))):
            out.append(",")

    def _advance_after_value() -> None:
        if container_state and container_state[-1] == "val":
            container_state[-1] = "after_val"

    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c == '"':
            _insert_missing_separator(is_string=True)
            in_object_key = bool(container_state and container_state[-1] == "key")
            buf = ['"']
            i += 1
            closed_str = False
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
                    if _is_string_closer(text, i, stack, in_object_key):
                        i += 1
                        closed_str = True
                        break
                    buf.append('\\"')
                    i += 1
                    continue
                if sc == "\n":
                    buf.append("\\n")
                elif sc == "\r":
                    buf.append("\\r")
                elif sc == "\t":
                    buf.append("\\t")
                else:
                    buf.append(sc)
                i += 1
            if closed_str or allow_eof_close:
                buf.append('"')
            out.append("".join(buf))
            if in_object_key:
                container_state[-1] = "colon"
            else:
                _advance_after_value()
            last_was_value = True
            continue
        if c in ("{", "["):
            _insert_missing_separator(is_string=False)
            _advance_after_value()
            out.append(c)
            stack.append("}" if c == "{" else "]")
            container_state.append("key" if c == "{" else "elem")
            root_opened = True
            last_was_value = False
            i += 1
            continue
        if c in ("}", "]"):
            if out and out[-1] == ",":
                out.pop()
            if stack and stack[-1] == c:
                stack.pop()
                container_state.pop()
            out.append(c)
            last_was_value = True
            i += 1
            if root_opened and not stack:
                break
            continue
        if c == ":":
            out.append(":")
            if container_state and container_state[-1] == "colon":
                container_state[-1] = "val"
            last_was_value = False
            i += 1
            continue
        if c == ",":
            if container_state and container_state[-1] == "colon":
                k = _skip_ws(text, i + 1)
                if k < n and text[k] not in (",", "}", "]") and not (text[k] == '"' and _looks_like_object_key_at(text, k)):
                    out.append(":")
                    container_state[-1] = "val"
                    last_was_value = False
                    i += 1
                    continue
            # Avoid leading commas right after { or [, but preserve explicit duplicate commas (,,).
            if out and out[-1] not in ("{", "["):
                out.append(",")
                if container_state and container_state[-1] == "after_val":
                    container_state[-1] = "key"
            last_was_value = False
            i += 1
            continue
        start = i
        while i < n and not text[i].isspace() and text[i] not in '{}[]:,"':
            i += 1
        token = text[start:i]
        _insert_missing_separator(is_string=False)
        out.append(token)
        _advance_after_value()
        last_was_value = True

    if out and out[-1] == ",":
        out.pop()
    if stack and allow_eof_close:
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

    def _extract_snippet(src: str) -> tuple[str | None, str | None, bool, bool]:
        start, end, unclosed, in_str = _find_balanced_json_bounds(src, open_ch=open_ch, allow_alt_root=allow_alt_root)
        if start < 0:
            return None, None, False, False
        if end > start:
            return src[start:end], src[start:end], False, False
        raw_slice = src[start:]
        if not allow_truncated:
            return raw_slice, raw_slice, True, False
        snippet = raw_slice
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
        return snippet, raw_slice, True, dropped_slash

    # First try strict balanced extraction across candidate and unstripped text (protects against embedded ``` fences).
    extracted: list[tuple[str, str, bool, bool]] = []
    last_exc: Exception | None = None
    for src in sources:
        snippet, raw_slice, was_truncated, dropped_slash = _extract_snippet(src)
        if snippet is None:
            continue
        if was_truncated and not allow_truncated:
            extracted.append((snippet, raw_slice, was_truncated, dropped_slash))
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
            extracted.append((snippet, raw_slice, was_truncated, dropped_slash))

    if not extracted:
        diagnostics.append("No balanced JSON object or array found.")
        return fallback, False, "no_json", diagnostics

    for snippet, raw_slice, was_truncated, dropped_slash in extracted:
        if was_truncated and not allow_truncated:
            if repair:
                repaired_raw = _repair_json_syntax(raw_slice, allow_eof_close=False)
                try:
                    parsed = json.loads(repaired_raw)
                    diagnostics.append("Repaired JSON syntax (escaped parentheses, missing colons/commas, unescaped quotes, or trailing commas).")
                    return parsed, True, "", diagnostics
                except (ValueError, TypeError):
                    pass
            try:
                json.loads(snippet)
            except (ValueError, TypeError) as exc:
                last_exc = exc
            continue
        if repair:
            repair_candidates = [snippet] if (not was_truncated or raw_slice == snippet) else [snippet, raw_slice]
            for cand in repair_candidates:
                repaired = _repair_json_syntax(cand, allow_eof_close=allow_truncated)
                try:
                    parsed = json.loads(repaired)
                    if was_truncated and cand == snippet:
                        if dropped_slash:
                            diagnostics.append("Stripped dangling trailing backslash before closing truncated string.")
                        diagnostics.append("Closed truncated JSON container.")
                    diagnostics.append("Repaired JSON syntax (escaped parentheses, missing colons/commas, unescaped quotes, or trailing commas).")
                    return parsed, True, "", diagnostics
                except (ValueError, TypeError) as exc:
                    last_exc = exc

    detail = _format_json_error(last_exc)
    diagnostics.append(f"JSON decode failed: {detail}")
    return fallback, False, detail, diagnostics

import os
import time
from collections.abc import Sequence

import folder_paths

INPUT_FILES_LIST_LIMIT = 5000
"""Default maximum number of entries returned by list_input_files_recursive."""

INPUT_FILES_LIST_CACHE_TTL_SECONDS = 10.0
"""How long a recursive input-folder listing is reused before re-walking."""

_INPUT_FILES_LIST_CACHE: dict[tuple[str, tuple[str, ...], tuple[str, ...]], tuple[float, list[str]]] = {}


def list_input_files_recursive(input_directory: str | None = None, content_types: Sequence[str] | None = ("image", ), exclude_content_types: Sequence[str] | None = None, limit: int = INPUT_FILES_LIST_LIMIT) -> list[str]:
    """List files of the given content types under the ComfyUI input folder, recursively.

    Pass ``content_types=None`` to list every non-hidden file regardless of
    type, optionally dropping ``exclude_content_types`` (for example media
    types when the caller loads text). Returns paths relative to the input
    folder (for example ``"subdir/file.mp4"``), newest first by file
    modification time, truncated to ``limit`` entries so unruly folders
    cannot bloat a node dropdown or the /object_info payload. Hidden files
    and directories are skipped. The full sorted listing is cached per input
    folder, content-type set, and exclusion set for
    INPUT_FILES_LIST_CACHE_TTL_SECONDS and truncated per call, so repeated
    schema fetches share one walk at any limit.
    """
    if input_directory is None:
        input_directory = folder_paths.get_input_directory()
    cache_key = (input_directory, tuple(content_types) if content_types is not None else (), tuple(exclude_content_types) if exclude_content_types is not None else ())
    cached = _INPUT_FILES_LIST_CACHE.get(cache_key)
    now = time.monotonic()
    if cached is not None and now - cached[0] < INPUT_FILES_LIST_CACHE_TTL_SECONDS:
        return cached[1][:limit]

    candidates: list[str] = []
    for dirpath, dirnames, filenames in os.walk(input_directory):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        for filename in filenames:
            if filename.startswith("."):
                continue
            candidates.append(os.path.relpath(os.path.join(dirpath, filename), input_directory))

    filtered = candidates if content_types is None else folder_paths.filter_files_content_types(candidates, list(content_types))
    if exclude_content_types:
        excluded = set(folder_paths.filter_files_content_types(candidates, list(exclude_content_types)))
        filtered = [relative for relative in filtered if relative not in excluded]
    staged: list[tuple[float, str]] = []
    for relative in filtered:
        try:
            staged.append((os.path.getmtime(os.path.join(input_directory, relative)), relative))
        except OSError:
            continue
    staged.sort(key=lambda item: (-item[0], item[1]))

    full = [relative for _mtime, relative in staged]
    _INPUT_FILES_LIST_CACHE[cache_key] = (now, full)
    return full[:limit]

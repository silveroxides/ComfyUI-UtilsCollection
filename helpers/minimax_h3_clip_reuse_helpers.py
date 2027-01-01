"""Disk reuse of finished MiniMax H3 Clip Continuation segments within one ComfyUI session."""

import hashlib
import json
import logging
import math
import os
import shutil
import uuid
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import comfy.model_management
import folder_paths
import torch
from comfy.nested_tensor import NestedTensor
from comfy_api.internal import _ComfyNodeInternal, first_real_override

import nodes

from .helper_functions import atomic_uel_writer, read_uel_safetensors_dict
from .minimax_h3_cache_helpers import _STORAGE_ERRORS, describe_value

CLIP_REUSE_DIRECTORY = "utilscollection_h3_clip_reuse"
CLIP_REUSE_MAX_BYTES = 2 * 1024**3
# Code and launch options can change between ComfyUI processes, so clips never outlive one.
_SESSION_ID = uuid.uuid4().hex
# Inputs that only affect a live preview. Following the other inputs of these nodes would
# tie every clip to the whole prompt when preview_frames is linked to a prompt splitter.
_PREVIEW_ONLY_NODE_INPUTS = {"ModelPreviewOverrideKJ": ("model", )}
_FIRST_SEEN_MODEL_FILES: dict[str, tuple[int, int]] = {}
# One worker keeps saves, cleanup and eviction in order while the next clip samples.
_WRITER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uc_h3_clip_reuse")
_PENDING_SAVES: dict[str, Future] = {}


def _canonical(value: Any) -> Any:
    """Describe a value by exact content; raises TypeError for anything that has no stable description."""

    def _plain(item):
        if isinstance(item, NestedTensor):
            return {"uc_nested_tensor": [_plain(part) for part in item.unbind()]}
        if isinstance(item, Mapping):
            return {key: _plain(entry) for key, entry in item.items()}
        if isinstance(item, (list, tuple)):
            return type(item)(_plain(entry) for entry in item) if type(item) in (list, tuple) else [_plain(entry) for entry in item]
        return item

    return describe_value(_plain(value))


def _digest(description: Any) -> str:
    return hashlib.sha256(json.dumps(description, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")).hexdigest()


def _contains_nan(value: Any) -> bool:
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, Mapping):
        return any(_contains_nan(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_nan(item) for item in value)
    return False


def _model_file_stats(value: Any) -> list[list[Any]]:
    """Return path, size and modified time of every model file a widget value names, including names inside JSON text.

    Loaders cache weights by path, so after a file is replaced the disk no longer shows which
    version is loaded. A file that changed since it was first seen therefore raises until
    ComfyUI restarts, and so does a model file name that can't be found.
    """
    if isinstance(value, Mapping):
        return [stat for item in value.values() for stat in _model_file_stats(item)]
    if isinstance(value, (list, tuple)):
        return [stat for item in value for stat in _model_file_stats(item)]
    if not isinstance(value, str):
        return []
    text = value.strip()
    if text[:1] in ("[", "{"):
        try:
            return _model_file_stats(json.loads(text))
        except ValueError:
            return []
    if os.path.splitext(text)[1].lower() not in folder_paths.supported_pt_extensions | {".gguf"}:
        return []
    paths = {path for path in (folder_paths.get_full_path(folder, text) for folder in list(folder_paths.folder_names_and_paths)) if path}
    if os.path.isfile(text):
        paths.add(os.path.abspath(text))
    if not paths:
        raise TypeError(f"model file {text} was not found")
    stats = []
    for path in sorted(paths):
        info = os.stat(path)
        current = (info.st_size, info.st_mtime_ns)
        if _FIRST_SEEN_MODEL_FILES.setdefault(path, current) != current:
            raise TypeError(f"model file {text} was replaced; restart ComfyUI to reuse clips with it")
        stats.append([path, *current])
    return stats


def _is_link(value: Any, dynprompt: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int) and not isinstance(value[1], bool) and dynprompt.has_node(value[0])


def _reports_changes(node_class: Any) -> bool:
    if issubclass(node_class, _ComfyNodeInternal):
        return first_real_override(node_class, "fingerprint_inputs") is not None
    return hasattr(node_class, "IS_CHANGED")


def _conditioning_inputs(node_class: Any) -> set[str]:
    input_types = node_class.INPUT_TYPES()
    return {name for section in ("required", "optional") for name, spec in input_types.get(section, {}).items() if spec and spec[0] == "CONDITIONING"}


def graph_signature(dynprompt: Any, unique_id: str, input_names: tuple[str, ...] = ("guider", "sampler")) -> str:
    """Identify the model, guider and sampler by the workflow that built them.

    Contract: live objects cannot identify them, because a prompt edit can rebuild
    an unchanged model and LoRA chain as new objects. Only the guider's own direct
    CONDITIONING links are skipped, since each clip hashes that content itself;
    conditioning used deeper in the model chain stays part of the signature. Raises
    when a node cannot be identified or reports that it always changes.
    """
    described: dict[str, str] = {}

    def _describe_node(node_id: str, guider: bool) -> str:
        if node_id in described:
            return described[node_id]
        node = dynprompt.get_node(node_id)
        class_type = node["class_type"]
        node_class = nodes.NODE_CLASS_MAPPINGS.get(class_type)
        if node_class is None:
            raise TypeError(f"unknown node {class_type}")
        if "is_changed" not in node and _reports_changes(node_class):
            raise TypeError(f"{class_type} has no change report")
        is_changed = node.get("is_changed")
        if _contains_nan(is_changed):
            raise TypeError(f"{class_type} always reports a change")
        followed = _PREVIEW_ONLY_NODE_INPUTS.get(class_type)
        skipped = _conditioning_inputs(node_class) if guider else set()
        inputs = {}
        for name, value in sorted(node["inputs"].items()):
            if name in skipped or (followed is not None and name not in followed):
                continue
            if _is_link(value, dynprompt):
                inputs[name] = ["link", _describe_node(value[0], False), value[1]]
            else:
                inputs[name] = ["value", value, _model_file_stats(value)]
        described[node_id] = _digest(_canonical([class_type, is_changed, inputs]))
        return described[node_id]

    sampler_inputs = dynprompt.get_node(unique_id)["inputs"]
    sources = []
    for name in input_names:
        link = sampler_inputs.get(name)
        if not _is_link(link, dynprompt):
            raise TypeError(f"{name} is not linked to a node")
        sources.append([name, _describe_node(link[0], name == "guider"), link[1]])
    return _digest(_canonical(sources))


class MiniMaxH3ClipReuse:
    """Loads finished clips whose complete inputs match, and saves each clip as soon as it is sampled.

    Any input without an exact description disables reuse for the rest of the run,
    so an uncertain match always samples. Storage failures also fall back to sampling.
    All writing and deleting happens on a background thread, so it never holds up the
    next clip; only loading a clip that is still being saved waits for that one save.
    """

    def __init__(self, dynprompt: Any, unique_id: str):
        root = Path(folder_paths.get_temp_directory()) / CLIP_REUSE_DIRECTORY
        self.directory = root / _SESSION_ID
        self.signature = None
        try:
            self.signature = graph_signature(dynprompt, unique_id)
        except Exception as error:
            self._disable(error)
        _WRITER.submit(self._remove_old_sessions, root)

    def _remove_old_sessions(self, root: Path) -> None:
        try:
            if root.is_dir():
                for entry in root.iterdir():
                    if entry.name != _SESSION_ID:
                        shutil.rmtree(entry, ignore_errors=True)
        except OSError as error:
            self._warn(error)

    def _disable(self, error: Exception) -> None:
        self.signature = None
        logging.info("[UC H3 Clip Reuse] Sampling every clip: inputs can't be compared (%s).", error)

    @staticmethod
    def _warn(error: Exception) -> None:
        logging.warning("[UC H3 Clip Reuse] Saved clips unavailable; sampling normally (%s: %s).", type(error).__name__, error)

    def clip_key(self, index: int, positive: Any, guider: Any, latent: dict[str, Any], sigmas: torch.Tensor, noise: Any) -> str | None:
        """Hash everything that decides one clip; ``positive`` must already contain the previous clip's ending."""
        if self.signature is None:
            return None
        try:
            # Core gives each converted condition a random uuid that does not affect sampling.
            other_conds = {name: [{key: value for key, value in cond.items() if key != "uuid"} for cond in conds] for name, conds in (getattr(guider, "original_conds", None) or {}).items() if name != "positive"}
            noise_description = [type(noise).__module__, type(noise).__qualname__, vars(noise)]
            return _digest(_canonical([self.signature, index, positive, other_conds, latent, sigmas, noise_description]))
        except Exception as error:
            self._disable(error)
            return None

    def load(self, key: str | None, latent: dict[str, Any], pack: Callable[..., dict[str, Any]]) -> dict[str, Any] | None:
        if key is None:
            return None
        path = self.directory / f"{key}.safetensors"
        pending = _PENDING_SAVES.get(key)
        if pending is not None:
            pending.result()
        try:
            tensors, metadata = read_uel_safetensors_dict(path)
            if metadata.get("uc_h3_clip_key") != key:
                raise ValueError("saved clip header mismatch")
            device = comfy.model_management.intermediate_device()
            video = tensors["video"].to(device)
            audio = tensors["audio"].to(device) if "audio" in tensors else None
            os.utime(path)
        except FileNotFoundError:
            return None
        except _STORAGE_ERRORS as error:
            self._warn(error)
            return None
        return pack(latent, video, audio)

    def save(self, key: str | None, video: torch.Tensor, audio: torch.Tensor | None) -> None:
        """Queue one clip for saving and return at once; the copy protects it from later in-place edits."""
        if key is None:
            return
        try:
            tensors = [("video", video.detach().to("cpu", copy=True).contiguous())]
            if audio is not None:
                tensors.append(("audio", audio.detach().to("cpu", copy=True).contiguous()))
        except _STORAGE_ERRORS as error:
            self._warn(error)
            return
        future = _WRITER.submit(self._write, key, tensors)
        _PENDING_SAVES[key] = future
        future.add_done_callback(lambda _done: _PENDING_SAVES.pop(key, None))

    def _write(self, key: str, tensors: list[tuple[str, torch.Tensor]]) -> None:
        """Run on the background thread; a failure is logged here because nothing else collects it."""
        try:
            with atomic_uel_writer(self.directory / f"{key}.safetensors", metadata={"uc_h3_clip_key": key}) as writer:
                writer.write_batch(tensors)
            self._evict()
        except Exception as error:
            self._warn(error)

    def _evict(self) -> None:
        """Delete the least recently used clips until the saved total fits the limit."""
        files = sorted(((info.st_mtime_ns, info.st_size, path) for path in self.directory.glob("*.safetensors") for info in (path.stat(), )), key=lambda item: item[0])
        total = sum(size for _, size, _ in files)
        for _, size, path in files:
            if total <= CLIP_REUSE_MAX_BYTES:
                break
            path.unlink(missing_ok=True)
            total -= size

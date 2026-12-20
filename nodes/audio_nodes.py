import os

import folder_paths
from comfy_api.latest import io

from ..helpers.audio_helpers import decode_audio_file
from ..helpers.helper_functions import get_allowed_io_roots, resolve_contained_path
from ..helpers.input_files_helpers import list_input_files_recursive


class UC_LoadAudio(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        files = list_input_files_recursive(content_types=("audio", ))
        return io.Schema(
            node_id="UC_LoadAudio",
            display_name="Load Audio (UC)",
            category="advanced/audio",
            search_aliases=["import audio", "open audio", "audio file", "upload audio", "audio input"],
            description="Loads an audio file from ComfyUI's input directory, including files in subfolders.",
            inputs=[io.Combo.Input("file", options=files, upload=io.UploadType.audio, image_folder=io.FolderType.input, tooltip="Audio file to load. Lists audio files from the input folder and its subfolders, newest first, limited to the 5000 most recent entries, or upload a new audio file.")],
            outputs=[io.Audio.Output("audio", display_name="AUDIO", tooltip="The loaded audio clip ready for downstream audio nodes.")],
        )

    @classmethod
    def _resolve(cls, file: str) -> str:
        if not folder_paths.exists_annotated_filepath(file):
            raise ValueError(f"Invalid audio file: {file}")
        audio_path = resolve_contained_path(folder_paths.get_annotated_filepath(file), get_allowed_io_roots(), label="file")
        if not audio_path or not os.path.isfile(audio_path):
            raise ValueError(f"Invalid audio file: {file}")
        return audio_path

    @classmethod
    def execute(cls, file: str) -> io.NodeOutput:
        return io.NodeOutput(decode_audio_file(cls._resolve(file)))

    @classmethod
    def fingerprint_inputs(cls, file: str):
        try:
            return str(os.path.getmtime(cls._resolve(file)))
        except ValueError:
            return ""

    @classmethod
    def validate_inputs(cls, file: str):
        try:
            cls._resolve(file)
        except ValueError:
            return f"Invalid audio file: {file}"
        return True

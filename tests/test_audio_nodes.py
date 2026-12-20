import pathlib
import sys
import types

import av
import pytest

CUSTOM_NODE_ROOT = pathlib.Path(__file__).parents[1]
PACKAGE_NAME = "utils_collection_audio_nodes_test"
package = types.ModuleType(PACKAGE_NAME)
package.__path__ = [str(CUSTOM_NODE_ROOT)]
sys.modules.setdefault(PACKAGE_NAME, package)

from utils_collection_audio_nodes_test.helpers import input_files_helpers
from utils_collection_audio_nodes_test.nodes import audio_nodes


@pytest.fixture(autouse=True)
def allow_tmp_input_dir(tmp_path, monkeypatch):
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))


def test_load_audio_dropdown_lists_subfolders_and_loads(tmp_path):
    import os

    import numpy as np

    (tmp_path / "nested").mkdir()
    (tmp_path / ".hidden").mkdir()
    for path in (tmp_path / "root.wav", tmp_path / "nested" / "deep.wav", tmp_path / ".hidden" / "secret.wav"):
        with av.open(str(path), mode="w", format="wav") as container:
            stream = container.add_stream("pcm_s16le", rate=8000)
            frame = av.AudioFrame(format="s16", layout="mono", samples=800)
            frame.planes[0].update(np.zeros((1, 800), dtype=np.int16).tobytes())
            frame.sample_rate = 8000
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    (tmp_path / "ignore.png").write_bytes(b"not audio")
    os.utime(tmp_path / "root.wav", (1_000_000_000.0, 1_000_000_000.0))
    os.utime(tmp_path / "nested" / "deep.wav", (1_000_000_100.0, 1_000_000_100.0))
    input_files_helpers._INPUT_FILES_LIST_CACHE.clear()

    schema = audio_nodes.UC_LoadAudio.define_schema()
    assert schema.inputs[0].options == ["nested/deep.wav", "root.wav"]
    assert "subfolders" in schema.inputs[0].tooltip
    output = audio_nodes.UC_LoadAudio.execute("nested/deep.wav")
    assert output.args[0]["waveform"].shape[0] == 1
    assert output.args[0]["sample_rate"] == 8000
    assert audio_nodes.UC_LoadAudio.validate_inputs("nested/deep.wav") is True
    assert isinstance(audio_nodes.UC_LoadAudio.validate_inputs("nested/missing.wav"), str)

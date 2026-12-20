import hashlib
import os
import pathlib
import sys
import types

import folder_paths

CUSTOM_NODE_ROOT = pathlib.Path(__file__).parents[1]
PACKAGE_NAME = "utils_collection_load_image_alpha_test"
package = types.ModuleType(PACKAGE_NAME)
package.__path__ = [str(CUSTOM_NODE_ROOT)]
sys.modules.setdefault(PACKAGE_NAME, package)

from utils_collection_load_image_alpha_test.nodes import image_nodes


def test_load_image_path_suggestions_are_recursive_and_relative_paths_load(monkeypatch, tmp_path):
    import folder_paths
    from PIL import Image
    from utils_collection_load_image_alpha_test.helpers import input_files_helpers

    (tmp_path / "nested").mkdir()
    (tmp_path / ".hidden").mkdir()
    Image.new("RGB", (8, 8), color="red").save(tmp_path / "root.png")
    Image.new("RGB", (8, 8), color="blue").save(tmp_path / "nested" / "deep.png")
    Image.new("RGB", (8, 8), color="green").save(tmp_path / ".hidden" / "secret.png")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    os.utime(tmp_path / "root.png", (1_000_000_000.0, 1_000_000_000.0))
    os.utime(tmp_path / "nested" / "deep.png", (1_000_000_100.0, 1_000_000_100.0))
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))
    input_files_helpers._INPUT_FILES_LIST_CACHE.clear()

    schema = image_nodes.UC_LoadImagePath.define_schema()
    assert schema.inputs[0].options == ["", "nested/deep.png", "root.png"]
    assert schema.inputs[0].default == ""
    assert "subfolders" in schema.inputs[0].tooltip
    assert "paste any explicit path" in schema.inputs[0].tooltip
    output = image_nodes.UC_LoadImagePath.execute("nested/deep.png")
    assert output.args[0].shape == (1, 8, 8, 3)
    assert output.args[1].shape == (1, 8, 8)
    assert output.args[2].shape == (1, 8, 8)
    assert image_nodes.UC_LoadImagePath.VALIDATE_INPUTS("nested/deep.png") is True


def test_load_image_alpha_v3_hooks_accept_annotated_input(monkeypatch, tmp_path):
    annotated_name = "clipspace-painted-masked-123.png [input]"
    image_path = tmp_path / "clipspace-painted-masked-123.png"
    image_path.write_bytes(b"edited-mask")

    monkeypatch.setattr(
        folder_paths,
        "exists_annotated_filepath",
        lambda value: value == annotated_name,
    )
    monkeypatch.setattr(
        folder_paths,
        "get_annotated_filepath",
        lambda value: str(image_path),
    )

    assert image_nodes.UC_LoadImageWithAlpha.validate_inputs(annotated_name) is True
    assert image_nodes.UC_LoadImageWithAlpha.fingerprint_inputs(annotated_name) == hashlib.sha256(b"edited-mask").hexdigest()


def test_recursive_input_listing_feeds_alpha_node_dropdown(monkeypatch, tmp_path):
    from utils_collection_load_image_alpha_test.helpers import image_helpers, input_files_helpers

    input_dir = tmp_path / "input"
    (input_dir / "nested").mkdir(parents=True)
    (input_dir / ".hidden").mkdir()
    (input_dir / "root.png").write_bytes(b"root")
    (input_dir / "nested" / "deep.png").write_bytes(b"deep")
    (input_dir / ".hidden" / "secret.png").write_bytes(b"secret")
    (input_dir / "notes.txt").write_bytes(b"notes")

    older, newer = 1_000_000_000.0, 1_000_000_100.0
    os.utime(input_dir / "root.png", (older, older))
    os.utime(input_dir / "nested" / "deep.png", (newer, newer))

    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(input_dir))
    input_files_helpers._INPUT_FILES_LIST_CACHE.clear()

    walks: list[str] = []
    real_walk = os.walk

    def counting_walk(root, *args, **kwargs):
        walks.append(str(root))
        return real_walk(root, *args, **kwargs)

    monkeypatch.setattr(image_helpers.os, "walk", counting_walk)

    listing = image_helpers.list_input_images_recursive(str(input_dir))
    assert listing == ["nested/deep.png", "root.png"]

    assert image_helpers.list_input_images_recursive(str(input_dir), limit=1) == ["nested/deep.png"]
    assert image_helpers.list_input_images_recursive(str(input_dir)) == listing
    assert len(walks) == 1

    schema = image_nodes.UC_LoadImageWithAlpha.define_schema()
    assert schema.inputs[0].options == listing
    assert len(walks) == 1

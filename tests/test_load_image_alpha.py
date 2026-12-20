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
    from utils_collection_load_image_alpha_test.helpers import input_files_helpers
    from utils_collection_load_image_alpha_test.helpers import image_helpers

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

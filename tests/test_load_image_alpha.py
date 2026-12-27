import hashlib
import os
import pathlib
import sys
import types

import folder_paths
import torch
from PIL import Image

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
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))

    assert image_nodes.UC_LoadImageWithAlpha.validate_inputs(annotated_name) is True
    assert image_nodes.UC_LoadImageWithAlpha.fingerprint_inputs(annotated_name) == hashlib.sha256(b"edited-mask").hexdigest()

    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path / "elsewhere"))
    assert "allowed directories" in image_nodes.UC_LoadImageWithAlpha.validate_inputs(annotated_name)
    assert image_nodes.UC_LoadImageWithAlpha.fingerprint_inputs(annotated_name) == ""


def test_recursive_input_listing_feeds_image_loader_dropdowns(monkeypatch, tmp_path):
    from utils_collection_load_image_alpha_test.helpers import helper_functions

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
    helper_functions._INPUT_FILES_LIST_CACHE.clear()

    walks: list[str] = []
    real_walk = os.walk

    def counting_walk(root, *args, **kwargs):
        walks.append(str(root))
        return real_walk(root, *args, **kwargs)

    monkeypatch.setattr(helper_functions.os, "walk", counting_walk)

    listing = helper_functions.list_input_files_recursive(str(input_dir), content_types=("image", ))
    assert listing == ["nested/deep.png", "root.png"]

    assert helper_functions.list_input_files_recursive(str(input_dir), content_types=("image", ), limit=1) == ["nested/deep.png"]
    assert helper_functions.list_input_files_recursive(str(input_dir), content_types=("image", )) == listing
    assert len(walks) == 1

    for node in (image_nodes.UC_LoadImage, image_nodes.UC_LoadImageWithAlpha):
        assert node.define_schema().inputs[0].options == listing
    assert len(walks) == 1


def test_load_image_uc_contract(monkeypatch, tmp_path):
    """UC_LoadImage matches Core Load Image: subfolder value in, IMAGE and inverted-alpha MASK out."""
    (tmp_path / "nested").mkdir()
    rgba = Image.new("RGBA", (4, 2), (255, 0, 0, 255))
    rgba.putpixel((0, 0), (0, 0, 0, 0))
    rgba.save(tmp_path / "nested" / "dot.png")
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))

    schema = image_nodes.UC_LoadImage.define_schema()
    assert schema.node_id == "UC_LoadImage"
    assert [output.display_name for output in schema.outputs] == ["IMAGE", "MASK"]
    assert all(item.tooltip for item in (*schema.inputs, *schema.outputs))

    assert image_nodes.UC_LoadImage.validate_inputs("nested/dot.png") is True
    image, mask = image_nodes.UC_LoadImage.execute("nested/dot.png").result
    assert image.shape == (1, 2, 4, 3)
    assert mask.shape == (1, 2, 4)
    assert mask[0, 0, 0].item() == 1.0 and mask[0, 1, 1].item() == 0.0
    assert torch.allclose(image[0, 1, 1], torch.tensor([1.0, 0.0, 0.0], dtype=image.dtype))


def test_load_image_with_alpha_output_cache_is_local_after_parent_initialization(monkeypatch):
    parent = image_nodes.UC_LoadImage
    child = image_nodes.UC_LoadImageWithAlpha
    properties = ("RETURN_TYPES", "RETURN_NAMES", "OUTPUT_IS_LIST", "OUTPUT_TOOLTIPS")
    for name in properties:
        monkeypatch.setattr(parent, f"_{name}", None)
        if f"_{name}" in child.__dict__:
            monkeypatch.setattr(child, f"_{name}", None)

    parent.GET_SCHEMA()
    expected = child.FINALIZE_SCHEMA().outputs

    assert [output.display_name for output in expected] == ["IMAGE", "MASK", "IMAGE_RGBA"]
    assert child.RETURN_TYPES == ["IMAGE", "MASK", "IMAGE"]
    assert child.RETURN_NAMES == ["IMAGE", "MASK", "IMAGE_RGBA"]
    assert child.OUTPUT_IS_LIST == [output.is_output_list for output in expected]
    assert child.OUTPUT_TOOLTIPS == [output.tooltip or None for output in expected]
    assert parent.RETURN_TYPES == ["IMAGE", "MASK"]

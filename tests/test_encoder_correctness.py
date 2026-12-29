import copy
import inspect
import pathlib
import sys
import types
from fractions import Fraction

import numpy as np
import pytest
import torch

CUSTOM_NODE_ROOT = pathlib.Path(__file__).parents[1]
PACKAGE_NAME = "utils_collection_encoder_test"
package = types.ModuleType(PACKAGE_NAME)
package.__path__ = [str(CUSTOM_NODE_ROOT)]
sys.modules.setdefault(PACKAGE_NAME, package)

from comfy.cli_args import args as cli_args

prior_cpu = cli_args.cpu
cli_args.cpu = True
try:
    from utils_collection_encoder_test.helpers import encoder_helpers
    from utils_collection_encoder_test.nodes import encoder_nodes
    from utils_collection_encoder_test.nodes.encoder_nodes import (
        TextEncodeKrea2SysEditScaledAdvAttn,
        TextEncodeKrea2SystemEditScaledAdv,
        UC_AdvancedMiniMaxH3ImageToVideo,
        UC_AdvancedMiniMaxH3RefMediaImageToVideo,
        UC_AdvancedVisualConditioningEncode,
        UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion,
        UC_AttentionBiasTextEncode,
        UC_ConditioningConsensusBlend,
        UC_Krea2TokenAttentionWeight,
        UC_MiniMaxH3MediaConfig,
        UC_MiniMaxH3ReferenceMedia,
        UC_Qwen3VLInputEmbeds,
        UC_TextConsensusBlendConfig,
        UC_VisualFusionConfig,
        UC_VisualFusionImages,
        UC_VLMInputEmbeds,
    )
finally:
    cli_args.cpu = prior_cpu


@pytest.mark.parametrize("side,expected_grid", [(128, 16), (4096, 256), (4352, 256)])
def test_h3_native_image_preprocessing_limits(side, expected_grid):
    from utils_collection_encoder_test.helpers.minimax_h3_preprocessing_helpers import preprocess_h3_embed

    seen = []

    def visual(image, grid):
        seen.append(image.shape[0])
        return "merged", ["deepstack"]

    model = types.SimpleNamespace(visual=visual)
    result, extra = preprocess_h3_embed(
        model,
        {
            "type": "image",
            "data": torch.empty(1, side, side, 3, device="meta")
        },
        "meta",
    )
    assert seen == [expected_grid * expected_grid]
    assert result == "merged"
    assert extra["deepstack"] == ["deepstack"]


def test_h3_rgba_preprocessing_preserves_rgb():
    from utils_collection_encoder_test.helpers.minimax_h3_preprocessing_helpers import preprocess_h3_embed

    rgb = torch.rand(1, 256, 256, 3)
    rgba = torch.cat((rgb, torch.zeros(1, 256, 256, 1)), dim=-1)
    seen = []

    def visual(image, grid):
        # Exercise the actual RGB-only patch reshape that failed for RGBA.
        seen.append(image.reshape(-1, 3, 2, 16, 16))
        return image, {"grid": grid}

    model = types.SimpleNamespace(visual=visual)
    for source in (rgb, rgba):
        preprocess_h3_embed(model, {"type": "image", "data": source}, "cpu")
    torch.testing.assert_close(seen[0], seen[1])
    assert rgba.shape[-1] == 4
    assert torch.count_nonzero(rgba[..., 3]) == 0


def test_h3_image_preprocessing_accepts_3d_and_4d():
    from utils_collection_encoder_test.helpers.minimax_h3_preprocessing_helpers import preprocess_h3_embed

    seen = []

    def visual(image, grid):
        seen.append(image.shape)
        return image, {"grid": grid}

    model = types.SimpleNamespace(visual=visual)
    preprocess_h3_embed(model, {"type": "image", "data": torch.rand(1, 256, 256, 3)}, "cpu")
    preprocess_h3_embed(model, {"type": "image", "data": torch.rand(256, 256, 3)}, "cpu")
    assert len(seen) == 2
    assert seen[0] == seen[1]


def test_h3_preprocessing_patch_is_clone_owned():
    from utils_collection_encoder_test.helpers.minimax_h3_preprocessing_helpers import MiniMaxQwen3VL, prepare_h3_preprocessing_clip

    model = MiniMaxQwen3VL.__new__(MiniMaxQwen3VL)
    torch.nn.Module.__init__(model)
    original = model.preprocess_embed
    patches = {}
    clone = types.SimpleNamespace(patcher=types.SimpleNamespace(add_object_patch=patches.__setitem__))
    clip = types.SimpleNamespace(
        cond_stage_model=types.SimpleNamespace(qwen3vl_32b=types.SimpleNamespace(transformer=model)),
        clone=lambda: clone,
    )
    assert prepare_h3_preprocessing_clip(clip) is clone
    assert model.preprocess_embed == original
    assert patches["qwen3vl_32b.transformer.preprocess_embed"].__self__ is model


def test_h3_native_image_token_spans_match_preprocessing():
    from utils_collection_encoder_test.helpers.minimax_h3_preprocessing_helpers import tokenize_h3_images

    image = torch.empty(1, 4096, 4096, 3, device="meta")

    class Clip:

        def tokenize(self):
            return {"qwen3vl_32b": [[({"type": "image", "data": image}, 1.0)]]}

    token = tokenize_h3_images(Clip())["qwen3vl_32b"][0][0]
    assert encoder_helpers._qwen3vl_image_span(token) == 16384
    assert encoder_helpers.visual_fusion_grid(image, 16384) == (128, 128)


VAE_MULTIPLE_ENCODERS = (
    "UC_ScaledBiasTextEncodeLtxv2SystemPrompt",
    "TextEncodeSystemEditPlus",
    "TextEncodeSystemEditPlusAdvanced",
    "TextEncodeKrea2SystemEditPlusAdvanced",
    "TextEncodeEditPlusAdvanced",
    "TextEncodeGemmaSystemEditPlusAdvanced",
    "UC_TextEncodeLtxv2SystemPrompt",
    "TextEncodeKrea2SystemEditScaledAdv",
    "TextEncodeKrea2SysEditScaledAdvAttn",
)


@pytest.fixture(autouse=True)
def isolated_h3_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(encoder_helpers.folder_paths, "get_temp_directory", lambda: str(tmp_path))


def test_power_blend_preset_matches_declared_widget_values():
    preset_input = next(value for value in UC_TextConsensusBlendConfig.define_schema().inputs if value.id == "blend_preset")

    assert "power_blend" in preset_input.options
    assert encoder_helpers.POWER_BLEND_PRESET == {
        "method": "consensus",
        "type": "median",
        "align": "similarity",
        "alignment_threshold": 0.9,
        "thresh": 0.75,
        "alpha": 8.0,
        "beta": 0.0,
        "norm": True,
        "scale": 1.0,
        "dsc": True,
        "soft_comfort": False,
    }


def test_text_blend_config_exposes_position_and_prefix_controls():
    inputs = {value.id: value for value in UC_TextConsensusBlendConfig.define_schema().inputs}
    assert inputs["position_weight"].default == 0.0
    assert inputs["preserve_common_prefix"].default is False
    config = UC_TextConsensusBlendConfig.execute(
        "power_blend",
        "consensus",
        "median",
        "similarity",
        0.4,
        0.0,
        2.0,
        0.0,
        True,
        1.0,
        position_weight=0.75,
        preserve_common_prefix=True,
    ).args[0]
    assert config["position_weight"] == 0.75
    assert config["preserve_common_prefix"] is True


def test_vae_reference_image_uses_configurable_dimension_multiple():
    samples = torch.zeros(1, 3, 101, 205)

    original = encoder_helpers.prepare_vae_reference_image(samples, None, 32)
    targeted = encoder_helpers.prepare_vae_reference_image(samples, 1024, 64)

    assert original.shape[-2:] == (96, 192)
    assert targeted.shape[-2] % 64 == 0
    assert targeted.shape[-1] % 64 == 0
    with pytest.raises(ValueError, match="at least 4"):
        encoder_helpers.prepare_vae_reference_image(samples, None, 3)


@pytest.mark.parametrize("mode", ["single", "parallel-single"])
def test_krea2_reference_latents_are_attached_to_conditioning(mode):
    krea2_stage = type("Krea2CLIP", (), {})()
    clip = types.SimpleNamespace(cond_stage_model=krea2_stage)
    reference = torch.zeros(1, 16, 8, 8)
    conditioning = [[torch.zeros(1, 2, 4), {}]]

    result = encoder_nodes.apply_parallel_ref_latents(clip, conditioning, [reference], mode)

    assert len(result) == 1
    assert result[0][1]["reference_latents"] == [reference]


def test_reference_latent_encoders_append_configurable_multiple():
    for class_name in VAE_MULTIPLE_ENCODERS:
        schema = getattr(encoder_nodes, class_name).define_schema()
        control = next(value for value in schema.inputs if value.id == "vae_dimension_multiple")
        assert control.default == 8
        assert control.min == 4
        assert control.step == 4
        assert control.advanced


def test_advanced_visual_encoder_applies_non_default_vae_alignment(monkeypatch):
    encoded_shapes = []

    class VAE:

        @staticmethod
        def encode(image):
            encoded_shapes.append(tuple(image.shape))
            return torch.zeros(1, 4, 1, 1)

    monkeypatch.setattr(encoder_nodes, "prepare_vlm_image", lambda image, _resolution: image)
    monkeypatch.setattr(
        encoder_nodes,
        "encode_embedding_classical_scaled_bias",
        lambda *_args, **_kwargs: [[torch.ones(1, 2, 3), {}]],
    )

    UC_AdvancedVisualConditioningEncode.execute(
        types.SimpleNamespace(),
        prompt="",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={"image_1": torch.zeros(1, 101, 205, 3)},
        visual_fusion_config={"visual_fusion_method": "off"},
        vae_resolution=0,
        ref_latent_mode="single",
        vae=VAE(),
        vae_dimension_multiple=32,
    )

    assert encoded_shapes == [(1, 96, 192, 3)]


def test_expression_grammar_and_nonfinite_rejection():
    value = torch.tensor([1.0, 2.0])
    assert torch.equal(encoder_helpers.evaluate_tensor_expression("clamp(a * 2, 0, 3)", {"a": value}), torch.tensor([2.0, 3.0]))
    with pytest.raises(ValueError, match="Unsupported expression element"):
        encoder_helpers.evaluate_tensor_expression("a.__class__", {"a": value})
    with pytest.raises(ValueError, match="NaN or infinite"):
        encoder_helpers.evaluate_tensor_expression("a / 0", {"a": value})


@pytest.mark.parametrize("first_property", ["RETURN_TYPES", "RETURN_NAMES", "OUTPUT_IS_LIST", "OUTPUT_TOOLTIPS"])
def test_advanced_consensus_output_cache_is_local_after_parent_initialization(monkeypatch, first_property):
    parent = UC_TextConsensusBlendConfig
    child = encoder_nodes.UC_AdvancedConsensusConfiguration
    properties = ("RETURN_TYPES", "RETURN_NAMES", "OUTPUT_IS_LIST", "OUTPUT_TOOLTIPS")
    for name in properties:
        # Reset existing caches while preserving whether the subclass owns them.
        monkeypatch.setattr(parent, f"_{name}", None)
        if f"_{name}" in child.__dict__:
            monkeypatch.setattr(child, f"_{name}", None)
    parent_schema = parent.GET_SCHEMA()
    parent_types = parent.RETURN_TYPES.copy()
    expected = child.FINALIZE_SCHEMA().outputs[0]

    getattr(child, first_property)

    assert child.RETURN_TYPES == [expected.io_type]
    assert child.RETURN_NAMES == [expected.display_name]
    assert child.OUTPUT_IS_LIST == [expected.is_output_list]
    assert child.OUTPUT_TOOLTIPS == [expected.tooltip or None]
    assert parent.RETURN_TYPES == parent_types == [parent_schema.outputs[0].io_type]
    assert child.RETURN_TYPES != parent.RETURN_TYPES


def test_visual_fusion_config_selects_real_encoder_path():
    config = UC_VisualFusionConfig.execute(
        visual_fusion_method="spatial-checkerboard",
        visual_block_size=2,
        dither_ratio=0.5,
        seed=0,
        visual_encoder_path="legacy-flat",
    )[0]
    assert config["visual_encoder_path"] == "legacy-flat"


def test_legacy_flat_temporarily_disables_grid_and_deepstack_inputs():

    class Transformer:

        @staticmethod
        def build_image_inputs(embeds, embeds_info):
            return "grid", "mask", "deepstack"

    transformer = Transformer()
    clip = types.SimpleNamespace(cond_stage_model=types.SimpleNamespace(clip_model=types.SimpleNamespace(transformer=transformer), ), )

    with encoder_helpers.qwen3vl_visual_encoder_path(clip, "legacy-flat"):
        assert transformer.build_image_inputs(None, None) == (None, None, None)

    assert transformer.build_image_inputs(None, None) == ("grid", "mask", "deepstack")


def test_inline_image_placeholders_honor_legacy_flat_encoder_path():

    class Transformer:

        @staticmethod
        def build_image_inputs(embeds, embeds_info):
            return "grid", "mask", "deepstack"

    transformer = Transformer()

    class Clip:
        cond_stage_model = types.SimpleNamespace(clip_model=types.SimpleNamespace(transformer=transformer), )

        @staticmethod
        def tokenize(*_args, **_kwargs):
            assert transformer.build_image_inputs(None, None) == (None, None, None)
            return {"fake": [[(1, 1.0)]]}

        @staticmethod
        def encode_from_tokens_scheduled(_tokens):
            assert transformer.build_image_inputs(None, None) == (None, None, None)
            return [[torch.ones(1, 1, 1), {}]]

    UC_AdvancedVisualConditioningEncode.execute(
        Clip(),
        prompt="image_input_1",
        system_prompt="",
        vlm_resolution=0,
        image_inputs={"image_1": torch.ones(1, 2, 2, 3)},
        visual_fusion_config={
            "visual_fusion_method": "off",
            "visual_encoder_path": "legacy-flat",
        },
    )

    assert transformer.build_image_inputs(None, None) == ("grid", "mask", "deepstack")


class _MiniMaxH3TestNamespace:

    def __init__(self, **values):
        self.__dict__.update(values)


class _MiniMaxH3TestPatcher:
    forced_hooks = None
    load_device = torch.device("cpu")

    def __init__(self):
        self.object_patches = {}

    def clone(self):
        cloned = copy.copy(self)
        cloned.object_patches = self.object_patches.copy()
        return cloned

    def get_model_object(self, name):
        return self.object_patches.get(name, self.preprocess_embed)

    def add_object_patch(self, name, value):
        self.object_patches[name] = value

    @staticmethod
    def preprocess_embed(embed, device):
        return embed["data"], None


class _MiniMaxH3TestClip:
    clip_name = "qwen3vl_32b"
    clip = clip_name

    def __init__(self):
        self.encoded_tokens = []
        self.tokenize_calls = []
        self.cond_stage_model = self
        self.tokenizer = self
        self.patcher = _MiniMaxH3TestPatcher()

    def clone(self):
        cloned = copy.copy(self)
        cloned.patcher = self.patcher.clone()
        return cloned

    def add_hooks_to_dict(self, metadata):
        pass

    @staticmethod
    def _text_entries(text):
        return [] if not text else [(text, 1.0)]

    def tokenize(self, text, images=None, minimax_ref_items=None, **_kwargs):
        self.tokenize_calls.append({
            "text": text,
            "images": images,
            "minimax_ref_items": minimax_ref_items,
        })
        if minimax_ref_items is not None:
            entries = []
            for item in minimax_ref_items:
                if item["type"] == "image":
                    entries.extend(self._text_entries("<Picture 1>: "))
                    entries.extend([(151652, 1.0), ({"type": "image", "data": item["data"]}, 1.0), (151653, 1.0)])
                elif item["type"] == "video":
                    entries.extend(self._text_entries("<Video 1>: "))
                    frames = item["data"]
                    timestamps = list(item["timestamps"])
                    if frames.shape[0] % 2 == 1:
                        frames = torch.cat([frames, frames[-1:]], dim=0)
                        timestamps.append(timestamps[-1])
                    for index in range(0, frames.shape[0], 2):
                        timestamp = (timestamps[index] + timestamps[index + 1]) / 2
                        entries.extend(self._text_entries(f"<{float(timestamp):.1f} seconds>"))
                        entries.extend([(151652, 1.0), ({"type": "image", "data": frames[index:index + 2], "minimax_video_block": True}, 1.0), (151653, 1.0)])
            entries.extend(self._text_entries(text))
            return {"qwen3vl_32b": [entries]}
        entries = []
        for index, image in enumerate(images or []):
            entries.extend(self._text_entries(f"<Picture {index + 1}>: "))
            entries.extend([
                (151652, 1.0),
                ({
                    "type": "image",
                    "data": image
                }, 1.0),
                (151653, 1.0),
            ])
        entries.extend(self._text_entries(text))
        if not entries:
            entries = [(151643, 1.0)]
        return {"qwen3vl_32b": [entries]}

    def encode_from_tokens_scheduled(self, tokens):
        self.encoded_tokens.append(tokens)
        entries = tokens["qwen3vl_32b"][0]
        tag_values = []
        for entry in entries:
            span = (encoder_helpers._qwen3vl_image_span(entry) if encoder_helpers.is_image_token(entry) else 1)
            tag_values.extend([0 if encoder_helpers.is_image_token(entry) or entry[0] in (151652, 151653) else 1] * span)
        length = len(tag_values)
        tags = torch.tensor(tag_values)
        return [[torch.ones(1, length, 4), {"minimax_token_tags": tags}]]


class _RecordingMiniMaxVAE:

    def __init__(self):
        self.images = []

    def encode(self, image):
        self.images.append(image)
        return torch.full((1, 4, 1, 1), float(image.mean()))


@pytest.mark.parametrize("mode", ["disabled", "all", "images_only", "video_only"])
def test_h3_cache_modes_preserve_joint_presentation(mode):
    clip = _MiniMaxH3TestClip()
    image = torch.ones(1, 64, 64, 3)

    def execute(prompt):
        return encoder_helpers.execute_advanced_minimax_h3_image_to_video(
            clip,
            None,
            prompt,
            64,
            64,
            5,
            first_frame=image,
            ref_image_size="none",
            vlm_resolution=0,
            enable_caching=mode,
        )[0]

    first = execute("subject")
    assert len(clip.encoded_tokens) == 1
    row = clip.encoded_tokens[0]["qwen3vl_32b"][0]
    assert any(encoder_helpers.is_image_token(entry) for entry in row)
    assert row[-1][0] == "subject"
    second = execute("subject")
    assert len(clip.encoded_tokens) == (2 if mode == "disabled" else 1)
    torch.testing.assert_close(first[0][0], second[0][0])
    execute("changed")
    assert len(clip.encoded_tokens) == (3 if mode == "disabled" else 2)


def test_minimax_h3_prompt_tokens_preserve_inline_order_and_raw_syntax():
    clip = _MiniMaxH3TestClip()
    first = torch.tensor([1.0])
    second = torch.tensor([2.0])
    prompt = encoder_helpers.format_minimax_h3_prompt(
        f"first {encoder_helpers.VISION_BLOCK} then {encoder_helpers.VISION_BLOCK}",
        "system",
    )

    tokens = encoder_helpers.tokenize_minimax_h3_prompt(clip, prompt, [second, first])["qwen3vl_32b"][0]
    image_entries = [entry[0]["data"] for entry in tokens if encoder_helpers.is_image_token(entry)]
    text = "".join(entry[0] for entry in tokens if isinstance(entry[0], str))

    assert torch.equal(image_entries[0], second)
    assert torch.equal(image_entries[1], first)
    assert text == "system\nfirst <Picture 1>:  then <Picture 2>: "
    assert "<|im_start|>" not in text


def test_minimax_h3_implicit_picture_stays_before_system_text():
    formatted = encoder_helpers.format_minimax_h3_prompt(encoder_helpers.VISION_BLOCK + "prompt", "system")
    assert formatted == encoder_helpers.VISION_BLOCK + "system\nprompt"


def test_advanced_visual_encoder_uses_minimax_inline_picture_syntax(monkeypatch):
    clip = _MiniMaxH3TestClip()
    first = torch.ones(1, 2, 2, 3)
    second = torch.full((1, 2, 2, 3), 2.0)
    monkeypatch.setattr(encoder_nodes, "prepare_vlm_image", lambda image, _resolution: image)

    output = UC_AdvancedVisualConditioningEncode.execute(
        clip,
        prompt="second image_input_2 then image_input_1",
        system_prompt="system",
        vlm_resolution=0,
        image_inputs={
            "image_1": first,
            "image_2": second
        },
        visual_fusion_config={
            "visual_fusion_method": "off"
        },
    ).args[0]

    entries = clip.encoded_tokens[-1]["qwen3vl_32b"][0]
    images = [entry[0]["data"] for entry in entries if encoder_helpers.is_image_token(entry)]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    assert torch.equal(images[0], second)
    assert torch.equal(images[1], first)
    assert "<Picture 1>: " in text and "<Picture 2>: " in text
    assert "<|im_start|>" not in text
    assert output[0][1]["minimax_token_tags"].numel() == output[0][0].shape[1]


def test_advanced_visual_encoder_rejects_generic_minimax_reference_latents():
    with pytest.raises(ValueError, match="MiniMax H3 reference latents require Core"):
        UC_AdvancedVisualConditioningEncode.execute(
            _MiniMaxH3TestClip(),
            prompt="prompt",
            system_prompt="",
            vlm_resolution=0,
            image_inputs={},
            visual_fusion_config={"visual_fusion_method": "off"},
            ref_latent_mode="single",
        )


def test_advanced_minimax_h3_node_schema_separates_visual_roles():
    schema = UC_AdvancedMiniMaxH3ImageToVideo.define_schema()
    inputs = {value.id: value for value in schema.inputs}

    assert schema.node_id == "UC_AdvancedMiniMaxH3ImageToVideo"
    assert schema.display_name == "Advanced MiniMax H3 Image to Video"
    assert [value.id for value in schema.inputs] == [
        "clip",
        "vae",
        "first_frame",
        "last_frame",
        "prompt",
        "width",
        "height",
        "length",
        "visual_fusion_config",
        "multiplier",
        "ref_image_size",
        "ref_image_pruning",
        "ref_image_prune_threshold",
        "vlm_resolution",
        "vlm_video_resolution",
        "enable_caching",
        "media_config",
        "context_config",
        "video",
        "audio",
        "audio_vae",
        "fusion_method",
        "reference_images",
        "fusion_images",
    ]
    assert inputs["vae"].optional is True
    assert inputs["first_frame"].optional is True
    assert inputs["last_frame"].optional is True
    assert inputs["video"].optional is True
    assert inputs["audio"].optional is True
    assert inputs["audio_vae"].optional is True
    assert "system_prompt" not in inputs
    assert "keyframe_mode" not in inputs
    assert inputs["reference_images"].template.names == [f"reference_image_{index}" for index in range(1, 33)]
    assert inputs["reference_images"].template.min == 0
    assert inputs["fusion_images"].io_type == "VISUAL_FUSION_IMAGES"
    assert inputs["fusion_images"].optional is True
    assert inputs["ref_image_size"].options == ["match", "max", "none"]
    assert inputs["ref_image_size"].default == "match"
    assert inputs["vlm_resolution"].default == 384
    assert "target size (256 to 4096)" in inputs["vlm_resolution"].tooltip.lower()
    assert inputs["vlm_video_resolution"].default == 384
    assert "more memory" in inputs["vlm_video_resolution"].tooltip
    fusion_tooltip = inputs["fusion_images"].tooltip
    assert "socket N blends into Picture N" in fusion_tooltip
    assert "a single fusion_image_1 applies to all of them" in fusion_tooltip
    assert "otherwise they pair by order" in fusion_tooltip
    assert "with no frames or references, all combine into Picture 1" in fusion_tooltip
    assert "ignored in reference-image mode" in fusion_tooltip
    assert "Video clips are never blended" in fusion_tooltip
    assert "Do not connect together with first_frame or last_frame" in (inputs["reference_images"].tooltip)
    assert [output.display_name for output in schema.outputs] == [
        "positive",
        None,
    ]


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("temporal", [False, True])
def test_minimax_h3_fusion_selector_preserves_legacy_defaults(monkeypatch, legacy, temporal):
    if temporal:
        node = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalTokenFusion if legacy else encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalFusion
    else:
        node = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTokenFusion if legacy else UC_AdvancedMiniMaxH3ImageToVideo
    schema = node.define_schema()
    selector = next(value for value in schema.inputs if value.id == "fusion_method")
    if not temporal:
        assert [value.id for value in schema.inputs[-2:]] == ["reference_images", "fusion_images"]
    assert selector.default == ("token_fusion" if legacy else "conds_fusion")
    assert schema.is_deprecated is (legacy or temporal)
    calls = []

    def execute(*args, **kwargs):
        assert kwargs.get("temporal_fusion", False) is temporal
        assert not kwargs.get("token_fusion" if temporal else "temporal_token_fusion", False)
        calls.append(kwargs["temporal_token_fusion" if temporal else "token_fusion"])
        return [], {}

    monkeypatch.setattr(encoder_nodes, "execute_advanced_minimax_h3_image_to_video", execute)
    # Old saved prompts have no fusion_method input. Their algorithms must not change.
    node.execute(object())
    node.execute(object(), fusion_method="conds_fusion")
    node.execute(object(), fusion_method="token_fusion")
    assert calls == [legacy, False, True]
    with pytest.raises(ValueError, match="Unsupported MiniMax H3 .*fusion method"):
        node.execute(object(), fusion_method="unknown")
    assert len(calls) == 3


def test_minimax_h3_list_batch_execution_and_disabled_fusion(monkeypatch):
    calls = []
    batch_caching = []

    def mock_execute(*args, **kwargs):
        prompt = kwargs.get("prompt", args[2] if len(args) > 2 else None)
        calls.append({
            "prompt": prompt,
            "token_fusion": kwargs.get("token_fusion"),
            "fusion_images": kwargs.get("fusion_images"),
            "reference_images": kwargs.get("reference_images"),
            "extra_keys": {k
                           for k in kwargs if "reference_image_" in k},
        })
        return [[torch.zeros(1, 4, 16), {}]], {"samples": torch.zeros(1, 16, 4, 4)}

    orig_exec = encoder_nodes.execute_advanced_minimax_h3_image_to_video
    monkeypatch.setattr(encoder_nodes, "execute_advanced_minimax_h3_image_to_video", mock_execute)

    def mock_batch(items, **kwargs):
        batch_caching.append(kwargs.get("enable_caching"))
        for it in items:
            mock_execute(**it)
        return [[[torch.zeros(1, 4, 16), {}]] for _ in items], [{"samples": torch.zeros(1, 16, 4, 4)} for _ in items], [0 for _ in items]

    monkeypatch.setattr(encoder_nodes, "execute_batch_minimax_h3_image_to_video", mock_batch)

    img_a = torch.zeros(1, 4, 4, 3)
    img_b = torch.ones(1, 4, 4, 3)
    fusion_dict = {"fusion_image_1": img_a}

    # 1. Test "off" and "disabled" normalize to token_fusion=False and suppress fusion_images
    UC_AdvancedMiniMaxH3ImageToVideo.execute(object(), prompt="single", fusion_images=fusion_dict, fusion_method="off")
    assert calls[-1]["token_fusion"] is False and calls[-1]["fusion_images"] is None
    UC_AdvancedMiniMaxH3ImageToVideo.execute(object(), prompt="single", fusion_images=fusion_dict, fusion_method="disabled")
    assert calls[-1]["token_fusion"] is False and calls[-1]["fusion_images"] is None
    UC_AdvancedMiniMaxH3ImageToVideo.execute(object(), prompt="single", fusion_images=fusion_dict, fusion_method=None, reference_image_1=img_a, **{"reference_images.reference_image_2": img_b})
    assert calls[-1]["fusion_images"] == fusion_dict
    assert calls[-1]["reference_images"] == {"reference_image_1": img_a, "reference_image_2": img_b}
    assert not calls[-1]["extra_keys"]

    # 2. Test ComfyUI list call with batch of 2 prompts, list-wrapped parameters, flat ref link, and disabled fusion
    calls.clear()
    out = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip=[object()],
        prompt=["prompt_alpha", "prompt_beta"],
        width=[1344],
        height=[768],
        length=[124],
        fusion_images=[fusion_dict],
        fusion_method=["disabled"],
        reference_image_1=[img_a],
    )
    assert len(calls) == 2
    assert calls[0]["prompt"] == "prompt_alpha"
    assert calls[1]["prompt"] == "prompt_beta"
    assert calls[0]["fusion_images"] is None and calls[1]["fusion_images"] is None
    assert calls[0]["reference_images"] == {"reference_image_1": img_a}
    assert not calls[0]["extra_keys"]
    assert len(out.args[0]) == 2  # list of 2 conditionings
    assert len(out.args[1]) == 2  # list of 2 latents

    # 3. Test enable_caching=[None] coalesces to "all" on batch dispatch
    monkeypatch.setattr(encoder_nodes, "execute_advanced_minimax_h3_image_to_video", orig_exec)
    UC_AdvancedMiniMaxH3ImageToVideo.execute(clip=[object()], prompt=["p"], enable_caching=[None])
    assert batch_caching[-1] == "all"
    encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(clip=[object()], prompt=["p"], enable_caching=[None])
    assert batch_caching[-1] == "all"


def test_continuation_encoder_list_batch_execution(monkeypatch):
    calls = []

    def mock_execute(*args, **kwargs):
        calls.append(kwargs)
        return [[torch.zeros(1, 4, 16), {"minimax_trim_frames": 22}]], {"samples": torch.zeros(1, 16, 4, 4)}

    monkeypatch.setattr(encoder_nodes, "execute_advanced_minimax_h3_image_to_video", mock_execute)

    def mock_batch(items, **kwargs):
        for it in items:
            mock_execute(**it)
        return [[[torch.zeros(1, 4, 16), {}]] for _ in items], [{"samples": torch.zeros(1, 16, 4, 4)} for _ in items], [22 for _ in items]

    monkeypatch.setattr(encoder_nodes, "execute_batch_minimax_h3_image_to_video", mock_batch)

    out = encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(
        clip=[object()],
        prompt=["scene 1", "scene 2"],
        width=[1344],
        fusion_method=["token_fusion"],
    )
    assert len(calls) == 2
    assert calls[0]["token_fusion"] is True
    assert calls[1]["token_fusion"] is True
    conds, latents, trim_frames = out.args
    assert len(conds) == 2
    assert len(latents) == 2
    assert trim_frames == [22, 22]


def test_ref_media_and_temporal_fusion_list_staged_execution():
    from utils_collection_encoder_test.helpers import minimax_h3_reference_media_helpers

    events = []

    class RecordingVideoVAE:

        def encode(self, frames):
            events.append(("vae", int(frames.shape[0]), round(float(frames.mean()), 4)))
            t_lat = 2 + max(0, (frames.shape[0] - 5) // 17) * 5
            return torch.full((1, 24, t_lat, frames.shape[1] // 16, frames.shape[2] // 16), float(frames.mean()))

    class RecordingAudioVAE:
        audio_sample_rate = 32000
        downscale_ratio = 800

        def encode(self, samples):
            events.append(("audio_vae", int(samples.shape[1])))
            return torch.full((1, 32, 2, max(1, samples.shape[1] // 800)), float(samples.mean()))

    class RecordingClip(_MiniMaxH3TestClip):

        def encode_from_tokens_scheduled(self, tokens):
            events.append(("clip", len(tokens["qwen3vl_32b"][0])))
            return super().encode_from_tokens_scheduled(tokens)

    ref_medias = [UC_MiniMaxH3ReferenceMedia.execute(
        reference_video_1=torch.full((22, 64, 64, 3),
                                     float(idx + 1) * 0.1),
        reference_video_audio_1={
            "waveform": torch.full((1, 2, 16000),
                                   float(idx + 1) * 0.05),
            "sample_rate": 32000
        },
    ).args[0] for idx in range(3)]
    prompts = ["scene one", "scene two", "scene three"]

    clip = RecordingClip()
    vae = RecordingVideoVAE()
    audio_vae = RecordingAudioVAE()

    conds, latents = UC_AdvancedMiniMaxH3RefMediaImageToVideo.execute(
        clip=[clip],
        vae=[vae],
        prompt=prompts,
        width=[64],
        height=[64],
        length=[22],
        reference_media=ref_medias,
        audio_vae=[audio_vae],
        enable_caching=["disabled"],
    ).args

    assert [e[0] for e in events] == [
        "clip",
        "clip",
        "clip",
        "vae",
        "vae",
        "vae",
        "audio_vae",
        "audio_vae",
        "audio_vae",
    ]
    assert len(conds) == 3
    assert len(latents) == 3

    for idx in range(3):
        single_cond, single_lat = UC_AdvancedMiniMaxH3RefMediaImageToVideo.execute(
            clip=_MiniMaxH3TestClip(),
            vae=RecordingVideoVAE(),
            prompt=prompts[idx],
            width=64,
            height=64,
            length=22,
            reference_media=ref_medias[idx],
            audio_vae=RecordingAudioVAE(),
            enable_caching="disabled",
        ).args
        assert torch.equal(conds[idx][0][0], single_cond[0][0])
        assert conds[idx][0][1]["uc_minimax_h3_vlm_layout"] == single_cond[0][1]["uc_minimax_h3_vlm_layout"]
        refs = conds[idx][0][1]["minimax_refs"]
        assert [r["kind"] for r in refs] == ["video_audio"]
        assert torch.equal(refs[0]["latent"], single_cond[0][1]["minimax_refs"][0]["latent"])
        assert torch.equal(refs[0]["audio_latent"], single_cond[0][1]["minimax_refs"][0]["audio_latent"])
        assert latents[idx].keys() == single_lat.keys()

    # RefMedia Temporal Fusion child node: staged list execution across 3 videos
    events.clear()
    tf_config = encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="full video", temporal_density=2)
    tf_conds, tf_latents = UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion.execute(
        clip=[RecordingClip()],
        vae=[RecordingVideoVAE()],
        prompt=prompts,
        width=[64],
        height=[64],
        length=[22],
        reference_media=ref_medias,
        audio_vae=[RecordingAudioVAE()],
        media_config=[tf_config],
        fusion_method=["conds_fusion"],
        enable_caching=["disabled"],
    ).args
    stage_order = [e[0] for e in events]
    assert all(stage == "clip" for stage in stage_order[:6])
    assert len(stage_order[:6]) == 6  # 3 entries * 2 temporal lanes
    assert stage_order[6:] == ["vae", "vae", "vae", "audio_vae", "audio_vae", "audio_vae"]
    assert len(tf_conds) == 3
    assert len(tf_latents) == 3

    # ImageToVideo Temporal Fusion (+ TokenFusion child): staged list execution & unwrapped media_config dict safety
    events.clear()
    videos = [torch.full((22, 64, 64, 3), 0.2), torch.full((22, 64, 64, 3), 0.4)]
    i2v_tf_conds, i2v_tf_latents = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalFusion.execute(
        clip=[RecordingClip()],
        vae=[RecordingVideoVAE()],
        prompt=["shot a", "shot b"],
        width=[64],
        height=[64],
        length=[22],
        video=videos,
        media_config=tf_config,
        fusion_method=["conds_fusion"],
        enable_caching=["disabled"],
    ).args
    i2v_stages = [e[0] for e in events]
    assert i2v_stages[:4] == ["clip", "clip", "clip", "clip"]
    assert i2v_stages[4:] == ["vae", "vae"]
    assert len(i2v_tf_conds) == 2
    assert len(i2v_tf_latents) == 2

    # RefMedia prepare_minimax_h3_reference_video OOM temporal chunking fallback on 39-frame (5 + 2*17) video
    chunk_lengths = []

    class OOMAbove22VAE:

        def encode(self, frames):
            if frames.shape[0] > 22:
                raise torch.OutOfMemoryError("simulated OOM on unchunked reference video")
            chunk_lengths.append(int(frames.shape[0]))
            t_lat = 2 + ((frames.shape[0] - 5) // 17) * 5
            return torch.ones(1, 24, t_lat, frames.shape[1] // 16, frames.shape[2] // 16)

    frames_out, ref_dict = minimax_h3_reference_media_helpers.prepare_minimax_h3_reference_video(torch.zeros(39, 64, 64, 3), OOMAbove22VAE(), 124, encode_reference=True)
    assert frames_out.shape[0] == 39
    assert chunk_lengths == [22, 22]
    assert ref_dict["latent_t"] == 12
    assert ref_dict["latent"].shape[2] == 12


def test_advanced_visual_conditioning_list_batch_execution(monkeypatch):
    calls = []

    def mock_conds_fusion(*args, **kwargs):
        calls.append(kwargs)
        return [[torch.zeros(1, 4, 16), {}]], {"samples": torch.zeros(1, 4, 8, 8)}

    monkeypatch.setattr(encoder_nodes.UC_AdvancedVisualConditioningEncode, "_execute_conds_fusion", classmethod(lambda cls, **kwargs: mock_conds_fusion(**kwargs)))

    out = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=[object()],
        prompt=["p1", "p2"],
        system_prompt=["sys"],
        vlm_resolution=[384],
        fusion_method=["off"],
    )
    assert len(calls) == 2
    assert calls[0]["prompt"] == "p1"
    assert calls[1]["prompt"] == "p2"
    assert len(out.args[0]) == 2
    assert len(out.args[1]) == 2


def test_visual_fusion_images_schema_and_passthrough():
    schema = UC_VisualFusionImages.define_schema()
    assert schema.node_id == "UC_VisualFusionImages"
    assert [output.io_type for output in schema.outputs] == ["VISUAL_FUSION_IMAGES"]
    inputs = {value.id: value for value in schema.inputs}
    assert "fusion_images" in inputs
    assert inputs["fusion_images"].template.names == [f"fusion_image_{index}" for index in range(1, 33)]
    test_dict = {"fusion_image_1": torch.ones(1, 3, 64, 64)}
    output = UC_VisualFusionImages.execute(test_dict)
    assert output.result == (test_dict, )


def test_minimax_h3_reference_media_schema_and_execution():
    schema = UC_MiniMaxH3ReferenceMedia.define_schema()
    assert schema.node_id == "UC_MiniMaxH3ReferenceMedia"
    assert [output.io_type for output in schema.outputs] == ["MINIMAX_H3_REFERENCE_MEDIA"]
    inputs = {value.id: value for value in schema.inputs}
    assert "reference_videos" in inputs
    assert "reference_video_audios" in inputs
    assert "reference_audios" in inputs

    out = UC_MiniMaxH3ReferenceMedia.execute(
        reference_videos={"reference_video_1": "vid1"},
        reference_video_audios={"reference_video_audio_1": "aud1"},
        reference_audios={"reference_audio_1": "aud2"},
    )
    data = out.args[0]
    assert data["reference_videos"] == {"reference_video_1": "vid1"}
    assert data["reference_video_audios"] == {"reference_video_audio_1": "aud1"}
    assert data["reference_audios"] == {"reference_audio_1": "aud2"}

    # Also verify dynamic kwargs inputs from ComfyUI autogrow sockets are properly gathered
    out_kwargs = UC_MiniMaxH3ReferenceMedia.execute(
        reference_video_1="vid1",
        reference_audio_1="aud1",
        reference_audio_2="aud2",
        reference_audio_3="aud3",
    )
    kw_data = out_kwargs.args[0]
    assert kw_data["reference_videos"] == {"reference_video_1": "vid1"}
    assert kw_data["reference_video_audios"] == {}
    assert kw_data["reference_audios"] == {
        "reference_audio_1": "aud1",
        "reference_audio_2": "aud2",
        "reference_audio_3": "aud3",
    }


def test_reference_media_list_batch_detection_and_slicing():
    from utils_collection_encoder_test.helpers import encoder_helpers

    ref_media_with_audio_list = {
        "reference_videos": {},
        "reference_video_audios": {},
        "reference_audios": {
            "reference_audio_1": ["aud0", "aud1", "aud2"],
            "reference_audio_2": ["aud_fixed"],
        },
    }
    args = {"reference_media": ref_media_with_audio_list}
    assert encoder_helpers.is_list_batch_call(args) is True
    assert encoder_helpers.get_list_batch_size(args) == 3

    sliced_0 = encoder_helpers.slice_item_inputs(args, 0)["reference_media"]
    assert sliced_0["reference_audios"]["reference_audio_1"] == "aud0"
    assert sliced_0["reference_audios"]["reference_audio_2"] == "aud_fixed"

    sliced_1 = encoder_helpers.slice_item_inputs(args, 1)["reference_media"]
    assert sliced_1["reference_audios"]["reference_audio_1"] == "aud1"
    assert sliced_1["reference_audios"]["reference_audio_2"] == "aud_fixed"

    sliced_2 = encoder_helpers.slice_item_inputs(args, 2)["reference_media"]
    assert sliced_2["reference_audios"]["reference_audio_1"] == "aud2"
    assert sliced_2["reference_audios"]["reference_audio_2"] == "aud_fixed"

    direct_ref_media = {"reference_video_1": ["vid0", "vid1"]}
    direct_args = {"reference_media": direct_ref_media}
    assert encoder_helpers.is_list_batch_call(direct_args) is True
    assert encoder_helpers.get_list_batch_size(direct_args) == 2
    assert encoder_helpers.slice_item_inputs(direct_args, 0)["reference_media"]["reference_video_1"] == "vid0"
    assert encoder_helpers.slice_item_inputs(direct_args, 1)["reference_media"]["reference_video_1"] == "vid1"


def test_advanced_minimax_h3_ref_media_node_schema():
    schema = UC_AdvancedMiniMaxH3RefMediaImageToVideo.define_schema()
    inputs = {value.id: value for value in schema.inputs}
    assert schema.node_id == "UC_AdvancedMiniMaxH3RefMediaImageToVideo"
    assert "reference_media" in inputs
    assert inputs["reference_media"].io_type == "MINIMAX_H3_REFERENCE_MEDIA"
    assert "first_frame" in inputs
    assert "last_frame" in inputs
    assert "audio_vae" in inputs
    assert "video" not in inputs
    assert "audio" not in inputs


def test_adv_minimax_h3_ref_media_temporal_fusion_schema():
    schema = UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion.define_schema()
    inputs = {value.id: value for value in schema.inputs}
    assert schema.node_id == "UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion"
    assert schema.is_deprecated is True
    assert schema.is_experimental is False
    assert "reference_media" in inputs
    assert inputs["reference_media"].io_type == "MINIMAX_H3_REFERENCE_MEDIA"
    assert "text_blend_config" in inputs
    assert inputs["text_blend_config"].io_type == "TEXT_BLEND_CONFIG"
    assert "visual_fusion_config" in inputs
    assert inputs["visual_fusion_config"].io_type == "VISUAL_FUSION_CONFIG"
    assert "fusion_method" in inputs
    assert inputs["fusion_method"].options == ["conds_fusion", "token_fusion"]
    assert inputs["fusion_method"].default == "conds_fusion"
    assert schema.inputs[-1].id == "reference_images"

    # Also verify base temporal fusion node keeps autogrow at the end
    image_temporal_schema = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalFusion.define_schema()
    assert image_temporal_schema.inputs[-1].id == "reference_images"


@pytest.mark.parametrize("fusion_method", ["conds_fusion", "token_fusion"])
@pytest.mark.parametrize("bypass", ["density_one", "no_video", "consensus_off", "spatial_off"])
def test_ref_media_temporal_fusion_bypass(monkeypatch, fusion_method, bypass):
    from utils_collection_encoder_test.helpers import minimax_h3_temporal_helpers

    def unexpected(*args, **kwargs):
        raise AssertionError("Bypass must not enter temporal lane encoding")

    monkeypatch.setattr(minimax_h3_temporal_helpers, "encode_temporal_conditioning", unexpected)

    kwargs = {"ref_image_size": "none", "vlm_video_resolution": 0, "fusion_method": fusion_method}
    config = encoder_helpers.build_minimax_h3_media_config(
        None,
        video_latent_mode="off",
        temporal_density=1 if bypass == "density_one" else 3,
        temporal_fusion_method="spatial" if bypass == "spatial_off" else "consensus",
    )
    if bypass != "no_video":
        ref_media = {"reference_videos": {"reference_video_1": torch.zeros(25, 32, 64, 3)}}
        kwargs.update(reference_media=ref_media, media_config=config)
    if bypass == "consensus_off":
        kwargs["text_blend_config"] = {"blend_preset": "off"}
    if bypass == "spatial_off":
        kwargs["visual_fusion_config"] = {"visual_fusion_method": "off"}

    clip = _MiniMaxH3TestClip()
    result, latent = UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion.execute(clip, None, "subject", 64, 32, 25, **kwargs, enable_caching="disabled").args
    assert len(clip.encoded_tokens) == 1

    ordinary = dict(kwargs)
    ordinary.pop("text_blend_config", None)
    ordinary.pop("visual_fusion_config", None)
    ordinary.pop("fusion_method", None)
    expected, expected_latent = UC_AdvancedMiniMaxH3RefMediaImageToVideo.execute(_MiniMaxH3TestClip(), None, "subject", 64, 32, 25, **ordinary, enable_caching="disabled").args
    assert torch.equal(result[0][0], expected[0][0])
    assert result[0][1]["uc_minimax_h3_vlm_layout"] == expected[0][1]["uc_minimax_h3_vlm_layout"]
    assert latent.keys() == expected_latent.keys()


def test_ref_media_temporal_fusion_execution():

    class VideoClip(_MiniMaxH3TestClip):

        def encode_from_tokens_scheduled(self, tokens):
            output = super().encode_from_tokens_scheduled(tokens)
            tensor = output[0][0]
            entries = tokens["qwen3vl_32b"][0]
            spans = encoder_helpers.build_token_to_conditioning_map(entries, tensor)
            for entry, (start, end) in zip(entries, spans):
                if isinstance(entry[0], dict) and entry[0].get("minimax_video_block"):
                    tensor[:, start:end] = float(entry[0]["data"].mean())
            return output

    video = torch.arange(25, dtype=torch.float32)[:, None, None, None].expand(25, 32, 64, 3) / 25
    ref_media = {"reference_videos": {"reference_video_1": video}}
    config = encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="off", temporal_density=2)
    clip = VideoClip()
    conditioning, _ = UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion.execute(
        clip,
        None,
        "(subject:2)",
        64,
        32,
        25,
        reference_media=ref_media,
        media_config=config,
        ref_image_size="none",
        vlm_video_resolution=0,
        text_blend_config={
            "blend_preset": "custom",
            "blend_method": "linear",
            "global_scale": 1.0
        },
        enable_caching="disabled",
    ).args
    tensor, metadata = conditioning[0]
    assert len(clip.encoded_tokens) == 2
    canonical, alternate = [value["qwen3vl_32b"][0] for value in clip.encoded_tokens]
    spans = encoder_helpers.build_token_to_conditioning_map(canonical, tensor)
    count = 0
    for entry, alt, (start, end) in zip(canonical, alternate, spans):
        if isinstance(entry[0], dict) and entry[0].get("minimax_video_block"):
            expected = (float(entry[0]["data"].mean()) + float(alt[0]["data"].mean())) / 2
            assert torch.allclose(tensor[:, start:end], torch.full_like(tensor[:, start:end], expected))
            count += 1
        else:
            assert entry == alt
            assert torch.all(tensor[:, start:end] == (2.0 if entry[0] == "subject" else 1.0))
    assert count == 1
    assert metadata["uc_minimax_h3_vlm_layout"]["prompt_start"] == tensor.shape[1] - 1


def test_minimax_h3_ref_media_image_to_video_with_all_reference_types():
    from utils_collection_encoder_test.helpers import minimax_h3_reference_media_helpers

    class MockVAE:

        def encode(self, frames):
            return torch.zeros(frames.shape[0], 24, 2, frames.shape[1] // 16, frames.shape[2] // 16)

    class MockAudioVAE:
        audio_sample_rate = 32000

        def encode(self, samples):
            return torch.zeros(1, 32, 2, 40)

    # 1. Verify prepare_vlm_image preserves 4D shape
    img_4d = torch.zeros(1, 100, 100, 3)
    prepared = minimax_h3_reference_media_helpers.prepare_vlm_image(img_4d, 384)
    assert prepared.ndim == 4
    assert prepared.shape[0] == 1
    assert prepared.shape[-1] == 3

    # 2. Test full execution with reference_image, reference_video, paired audio, and standalone audio
    clip = _MiniMaxH3TestClip()
    vae = MockVAE()
    audio_vae = MockAudioVAE()

    ref_images = {"reference_image_1": torch.zeros(1, 64, 64, 3)}
    ref_media = {
        "reference_videos": {
            "reference_video_1": torch.zeros(5, 64, 64, 3)
        },
        "reference_video_audios": {
            "reference_video_audio_1": {
                "waveform": torch.zeros(1, 2, 32000),
                "sample_rate": 32000
            }
        },
        "reference_audios": {
            "reference_audio_1": {
                "waveform": torch.zeros(1, 2, 32000),
                "sample_rate": 32000
            }
        },
    }

    conditioning, latent = minimax_h3_reference_media_helpers.execute_advanced_minimax_h3_reference_media_image_to_video(
        clip=clip,
        vae=vae,
        prompt="test prompt",
        width=1344,
        height=768,
        length=124,
        reference_images=ref_images,
        reference_media=ref_media,
        audio_vae=audio_vae,
        enable_caching="disabled",
    )

    assert conditioning is not None
    assert latent is not None
    token_call = clip.tokenize_calls[0]
    ref_items = token_call["minimax_ref_items"]
    img_items = [item for item in ref_items if item["type"] == "image"]
    assert len(img_items) == 1
    assert img_items[0]["data"].ndim == 4

    # Verify all references have strictly even latent spatial dimensions (multiples of 2 for DiT 2x2 patch)
    refs = conditioning[0][1]["minimax_refs"]
    for r in refs:
        if "latent_h" in r and "latent_w" in r:
            assert r["latent_h"] % 2 == 0, f"latent_h must be even, got {r['latent_h']}"
            assert r["latent_w"] % 2 == 0, f"latent_w must be even, got {r['latent_w']}"

    # 3. Test with an input image whose dimensions are multiples of 16 but NOT 32 (e.g. 2864x3520 where 2864//16 = 179)
    unaligned_img = {"reference_image_1": torch.zeros(1, 2864, 3520, 3)}
    conditioning_unaligned, _ = minimax_h3_reference_media_helpers.execute_advanced_minimax_h3_reference_media_image_to_video(
        clip=clip,
        vae=vae,
        prompt="test prompt",
        width=1344,
        height=768,
        length=124,
        reference_images=unaligned_img,
        enable_caching="disabled",
    )
    unaligned_refs = conditioning_unaligned[0][1]["minimax_refs"]
    img_ref = next(r for r in unaligned_refs if r.get("kind") == "image")
    assert img_ref["latent_h"] % 2 == 0, f"Latent height must be even, got {img_ref['latent_h']}"
    assert img_ref["latent_w"] % 2 == 0, f"Latent width must be even, got {img_ref['latent_w']}"
    # Verify DiT patchify_video reshape can succeed without remainder error
    from comfy.ldm.minimax.model import patchify_video
    patchified = patchify_video(img_ref["latent"])
    assert patchified is not None

    # 4. Test reference video temporal frame snapping to 17k+5
    unaligned_vid = torch.zeros(30, 200, 200, 3)
    frames, ref_dict = minimax_h3_reference_media_helpers.prepare_minimax_h3_reference_video(unaligned_vid, vae, 124, encode_reference=True)
    assert frames.shape[0] % 17 == 5, f"Frames must satisfy 17k+5, got {frames.shape[0]}"
    assert frames.shape[1] % 32 == 0, f"Height must be multiple of 32, got {frames.shape[1]}"
    assert frames.shape[2] % 32 == 0, f"Width must be multiple of 32, got {frames.shape[2]}"


def test_minimax_h3_audio_reference_encoding_and_resampling():
    from utils_collection_encoder_test.helpers import minimax_h3_reference_media_helpers

    encoded_samples = []

    class MockAudioVAE:
        audio_sample_rate = 32000
        downscale_ratio = 800

        def encode(self, samples):
            encoded_samples.append(samples.clone())
            t = max(1, samples.shape[1] // 800)
            return torch.zeros(1, 32, 2, t)

    audio_vae = MockAudioVAE()

    # 1. Test 2D mono waveform with non-matching 44.1kHz sample rate
    mono_44k = {"waveform": torch.zeros(1, 44100), "sample_rate": 44100}
    res = minimax_h3_reference_media_helpers._encode_minimax_h3_audio_reference(mono_44k, audio_vae)
    assert res is not None
    assert res["kind"] == "audio"
    # Samples passed to encode must be [1, samples, 2] (stereo) at 32000Hz (padded to multiple of 800)
    last = encoded_samples[-1]
    assert last.ndim == 3
    assert last.shape[0] == 1
    assert last.shape[2] == 2  # stereo duplicate
    assert last.shape[1] % 800 == 0  # padded to hop length

    # 2. Test 3D multi-channel (6-channel 5.1 surround) at 48kHz
    surround_48k = {"waveform": torch.zeros(1, 6, 48000), "sample_rate": 48000}
    res2 = minimax_h3_reference_media_helpers._encode_minimax_h3_audio_reference(surround_48k, audio_vae)
    assert res2 is not None
    last2 = encoded_samples[-1]
    assert last2.shape[2] == 2  # trimmed to stereo
    assert last2.shape[1] % 800 == 0

    # 3. Test full Reference Media workflow with 1 video and 3 standalone audios via dynamic kwargs
    ref_media_out = UC_MiniMaxH3ReferenceMedia.execute(
        reference_video_1=torch.zeros(5, 64, 64, 3),
        reference_audio_1={
            "waveform": torch.zeros(1, 2, 32000),
            "sample_rate": 32000
        },
        reference_audio_2={
            "waveform": torch.zeros(1, 2, 32000),
            "sample_rate": 32000
        },
        reference_audio_3={
            "waveform": torch.zeros(1, 2, 32000),
            "sample_rate": 32000
        },
    ).args[0]

    clip = _MiniMaxH3TestClip()
    cond, _ = minimax_h3_reference_media_helpers.execute_advanced_minimax_h3_reference_media_image_to_video(
        clip=clip,
        vae=None,
        prompt="prompt",
        width=1344,
        height=768,
        length=124,
        reference_media=ref_media_out,
        audio_vae=audio_vae,
        enable_caching="disabled",
    )

    # Verify reference items in tokenizer call: Video 1 first, then Audio 1, Audio 2, Audio 3
    ref_items = clip.tokenize_calls[0]["minimax_ref_items"]
    types = [item["type"] for item in ref_items]
    assert types == ["video", "audio", "audio", "audio"]

    # Verify conditioning refs metadata: 3 audio refs in order
    refs = cond[0][1]["minimax_refs"]
    audio_refs = [r for r in refs if r.get("kind") == "audio"]
    assert len(audio_refs) == 3


def test_reference_media_soundtrack_shares_video_time_origin():
    """A video's soundtrack must pack as one video_audio block, not an audio block after the video."""
    from comfy.ldm.minimax.model import PackedLayout
    from utils_collection_encoder_test.helpers import minimax_h3_reference_media_helpers

    class VideoVAE:

        def encode(self, frames):
            return torch.zeros(1, 48, 2 + (frames.shape[0] - 5) // 17 * 5, frames.shape[1] // 16, frames.shape[2] // 16)

    class AudioVAE:
        audio_sample_rate = 32000
        downscale_ratio = 800

        def encode(self, samples):
            return torch.zeros(1, 32, 2, samples.shape[1] // 800)

    ref_media = UC_MiniMaxH3ReferenceMedia.execute(
        reference_video_1=torch.zeros(22, 64, 64, 3),
        reference_video_audio_1={
            "waveform": torch.zeros(1, 2, 29333),
            "sample_rate": 32000
        },
    ).args[0]
    cond, _ = minimax_h3_reference_media_helpers.execute_advanced_minimax_h3_reference_media_image_to_video(
        clip=_MiniMaxH3TestClip(),
        vae=VideoVAE(),
        prompt="prompt",
        width=64,
        height=64,
        length=22,
        reference_media=ref_media,
        audio_vae=AudioVAE(),
        enable_caching="disabled",
    )

    refs = cond[0][1]["minimax_refs"]
    assert [ref["kind"] for ref in refs] == ["video_audio"]
    assert refs[0]["ref_audio_t"] == refs[0]["audio_latent"].shape[-1] > 0

    layout = PackedLayout(4, 7, 4, 4, 37, refs=refs)
    starts = {kind: float(layout.position_ids[a:b, 0].min()) for a, b, kind in layout.segments if kind in ("ref_audio", "ref_img")}
    assert starts["ref_audio"] == starts["ref_img"]


def test_minimax_h3_media_config_schema_and_payload():
    schema = UC_MiniMaxH3MediaConfig.define_schema()
    inputs = {value.id: value for value in schema.inputs}
    assert schema.is_input_list is True
    assert "timestamps" not in inputs
    assert "timestamp_format" not in inputs
    assert "structure" not in inputs
    assert inputs["video_fps"].default == 2
    assert inputs["video_fps"].min == 1
    assert inputs["video_fps"].max == 24
    assert len(schema.inputs) == 16
    assert [value.id for value in schema.inputs][:13] == [
        "video_reference_resolution",
        "video_latent_fps",
        "video_fps",
        "video_latent_mode",
        "refine_steps",
        "temporal_density",
        "temporal_fusion_method",
        "ref_video_size",
        "ref_token_pruning",
        "prune_drop_rate",
        "prune_motion_threshold",
        "prune_detail_threshold",
        "prune_vlm_tokens",
    ]
    assert [value.id for value in schema.inputs][13:] == [
        "temporal_fusion_mode",
        "text_blend_config",
        "visual_fusion_config",
    ]
    assert inputs["temporal_fusion_mode"].options == ["off", "conds_fusion", "token_fusion"]
    assert inputs["temporal_fusion_mode"].default == "off"
    assert inputs["temporal_fusion_mode"].optional is True
    assert inputs["temporal_fusion_mode"].tooltip
    assert inputs["text_blend_config"].optional is True
    assert inputs["text_blend_config"].tooltip
    assert inputs["visual_fusion_config"].optional is True
    assert inputs["visual_fusion_config"].tooltip
    assert inputs["ref_video_size"].options == ["core", "match"]
    assert inputs["ref_video_size"].default == "core"
    assert inputs["ref_token_pruning"].default == "off"
    assert inputs["ref_token_pruning"].optional is True
    assert inputs["prune_drop_rate"].default == 70
    assert inputs["prune_motion_threshold"].default == 5.0
    assert inputs["prune_detail_threshold"].default == 1.0
    assert inputs["prune_vlm_tokens"].default is True
    for enc_cls in (encoder_nodes.UC_AdvancedMiniMaxH3ImageToVideo, encoder_nodes.UC_AdvancedMiniMaxH3RefMediaImageToVideo, encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder):
        enc_inputs = {v.id: v for v in enc_cls.define_schema().inputs}
        assert "ref_image_pruning" in enc_inputs
        assert enc_inputs["ref_image_pruning"].options == ["off", "prune_latent", "prune_vlm", "prune_both"]
        assert enc_inputs["ref_image_pruning"].default == "off"
        assert enc_inputs["ref_image_pruning"].optional is True
        assert enc_inputs["ref_image_pruning"].tooltip
        assert enc_inputs["ref_image_prune_threshold"].default == 1.5
        assert enc_inputs["ref_image_prune_threshold"].optional is True
        assert enc_inputs["ref_image_prune_threshold"].tooltip
        assert enc_inputs["media_config"].tooltip
    cfg_out = UC_MiniMaxH3MediaConfig.execute(
        temporal_density=[3],
        temporal_fusion_method=["spatial"],
        temporal_fusion_mode=["token_fusion"],
        text_blend_config=[{
            "blend_preset": "custom"
        }],
        visual_fusion_config=[{
            "visual_fusion_method": "spatial-checkerboard"
        }],
    ).args[0]
    assert cfg_out["temporal_fusion_mode"] == "token_fusion"
    assert cfg_out["text_blend_config"] == {"blend_preset": "custom"}
    assert cfg_out["temporal_visual_fusion_config"] == {"visual_fusion_method": "spatial-checkerboard"}
    default_cfg = UC_MiniMaxH3MediaConfig.execute(legacy_unused=["x"]).args[0]
    assert default_cfg["video_reference_resolution"] == 512
    assert default_cfg["video_latent_fps"] == 24.0
    assert default_cfg["refine_steps"] == 200
    assert inputs["video_latent_mode"].default == "full video"
    assert inputs["video_latent_mode"].options == ["full video", "pooled", "refined", "off"]
    assert "video_latent_keyframes" not in inputs
    assert "video_structure" not in inputs
    assert "audio" not in inputs
    assert "audio_vae" not in inputs
    assert "video_images" not in inputs
    payload = encoder_helpers.build_minimax_h3_media_config([["0; 1.2"]], video_fps=[5])
    assert payload["schema_version"] == 3
    assert payload["timestamps_seconds"] == (Fraction(0), Fraction(6, 5))
    assert payload["video_fps"] == 5
    assert payload["video_latent_mode"] == "even keyframes"
    assert payload["video_latent_keyframes"] == 4
    assert payload["timestamp_format"] == "0.0s"
    assert payload["structure"] == encoder_helpers.MINIMAX_H3_MEDIA_STRUCTURE
    assert "video_structure" not in payload
    assert "audio" not in payload
    assert "audio_vae" not in payload
    default_payload = encoder_helpers.build_minimax_h3_media_config(None)
    assert default_payload["timestamps_seconds"] == (Fraction(0), )
    assert default_payload["default_single_visual"] is True


def test_minimax_h3_media_config_normalizes_video_latent_controls():
    payload = encoder_helpers.build_minimax_h3_media_config(
        None,
        video_latent_mode=["even keyframes"],
        video_latent_keyframes=[8],
    )
    assert payload["video_latent_mode"] == "even keyframes"
    assert payload["video_latent_keyframes"] == 8
    legacy_payload = payload.copy()
    legacy_payload.pop("video_latent_mode")
    legacy_payload.pop("video_latent_keyframes")
    validated = encoder_helpers._validate_minimax_h3_media_config(legacy_payload, 124)
    assert validated[-2:] == ("even keyframes", 4)


@pytest.mark.parametrize("value", [True, 1, 214, 2.5])
def test_minimax_h3_media_config_rejects_invalid_video_latent_keyframes(value):
    with pytest.raises(ValueError, match="video latent keyframes"):
        encoder_helpers.build_minimax_h3_media_config(None, video_latent_keyframes=value)


def test_minimax_h3_media_config_rejects_invalid_video_latent_mode():
    with pytest.raises(ValueError, match="video latent mode"):
        encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="unknown")


def test_minimax_h3_default_media_config_allows_multiple_visuals():
    clip = _MiniMaxH3TestClip()
    tokens = encoder_helpers.tokenize_minimax_h3_media_prompt(
        clip,
        "prompt",
        [torch.zeros(1, 64, 64, 3), torch.zeros(1, 64, 64, 3)],
        [Fraction(0)],
        "0.0s",
        encoder_helpers.MINIMAX_H3_MEDIA_STRUCTURE,
        default_single_visual=True,
    )
    assert len(tokens["qwen3vl_32b"][0]) > 0


@pytest.mark.parametrize("video_fps", [0, 25, 2.5, True])
def test_minimax_h3_media_config_rejects_invalid_video_fps(video_fps):
    with pytest.raises(ValueError, match="video_fps"):
        encoder_helpers.build_minimax_h3_media_config(None, video_fps=video_fps)


def test_minimax_h3_media_config_rejects_timestamp_beyond_output_duration():
    config = {
        "schema_version": 3,
        "timestamps_seconds": (Fraction("1.01"), ),
        "timestamp_format": "0.0s",
        "structure": encoder_helpers.MINIMAX_H3_MEDIA_STRUCTURE,
        "video_fps": 2,
    }
    with pytest.raises(ValueError, match="output duration"):
        encoder_helpers._validate_minimax_h3_media_config(config, 24)


@pytest.mark.parametrize("audio_vae", [None, object()])
def test_minimax_h3_missing_audio_skips_vae(audio_vae):
    assert encoder_helpers._encode_minimax_h3_audio_reference(None, audio_vae) is None


def test_minimax_h3_audio_requires_vae():
    audio = {"waveform": torch.ones(1, 2, 8), "sample_rate": 32000}
    with pytest.raises(ValueError, match="requires audio_vae when audio is provided"):
        encoder_helpers._encode_minimax_h3_audio_reference(audio, None)


@pytest.mark.parametrize("audio", [
    {},
    {
        "waveform": torch.ones(1, 2, 0),
        "sample_rate": 32000
    },
    {
        "waveform": torch.full((1, 2, 8), float("nan")),
        "sample_rate": 32000
    },
    {
        "waveform": torch.ones(1, 2, 8),
        "sample_rate": 0
    },
])
def test_minimax_h3_malformed_audio_still_fails(audio):
    with pytest.raises(ValueError, match="MiniMax H3 audio"):
        encoder_helpers._encode_minimax_h3_audio_reference(audio, object())


@pytest.mark.parametrize("helpers_module", ["encoder_helpers", "minimax_h3_reference_media_helpers"])
def test_minimax_h3_audio_reference_accepts_lazy_audio_mapping(helpers_module):
    """VHS Load Video emits a lazily decoded Mapping, not a dict, on its AUDIO output."""
    import collections.abc
    import importlib

    module = importlib.import_module(f"utils_collection_encoder_test.helpers.{helpers_module}")

    class LazyAudioMap(collections.abc.Mapping):

        def __init__(self):
            self._audio = {"waveform": torch.ones(1, 2, 800), "sample_rate": 32000}

        def __getitem__(self, key):
            return self._audio[key]

        def __iter__(self):
            return iter(self._audio)

        def __len__(self):
            return len(self._audio)

    class AudioVAE:
        audio_sample_rate = 32000
        downscale_ratio = 800

        def encode(self, waveform):
            return torch.ones(1, 32, 2, 1)

    block = module._encode_minimax_h3_audio_reference(LazyAudioMap(), AudioVAE())
    assert block["kind"] == "audio"


@pytest.mark.parametrize("node_name", [
    "UC_AdvancedMiniMaxH3ImageToVideo",
    "UC_AdvMiniMaxH3ImageToVideoTokenFusion",
])
def test_minimax_h3_audio_vae_is_conditionally_lazy(node_name):
    node = getattr(encoder_nodes, node_name)
    inputs = {value.id: value for value in node.define_schema().inputs}
    assert inputs["audio_vae"].optional is True
    assert inputs["audio_vae"].lazy is True
    assert not inputs["audio"].lazy
    assert node.check_lazy_status() == []
    assert node.check_lazy_status(audio=None, audio_vae=None, clip=object()) == []
    assert node.check_lazy_status(audio=None, audio_vae=object()) == []
    audio = {"waveform": torch.ones(1, 2, 8), "sample_rate": 32000}
    assert node.check_lazy_status(audio=audio, audio_vae=None) == ["audio_vae"]
    assert node.check_lazy_status(audio=audio, audio_vae=object()) == []


def test_clip_continuation_audio_requests_audio_vae_lazily():
    node = encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder
    media = {
        "format_version": 1,
        "frame_rate": 24,
        "frames": torch.ones(22, 8, 8, 3),
        "audio": {
            "waveform": torch.ones(1, 2, 8),
            "sample_rate": 32000
        },
    }
    assert node.check_lazy_status(continuation_media=media, audio_vae=None) == ["audio_vae"]
    assert node.check_lazy_status(continuation_media=media, audio_vae=object()) == []
    # Test with is_input_list=True list-wrapped inputs
    assert node.check_lazy_status(continuation_media=[media], audio_vae=[None]) == ["audio_vae"]
    assert node.check_lazy_status(continuation_media=[media], audio_vae=[object()]) == []
    assert node.check_lazy_status(audio=[{"waveform": torch.ones(1, 2, 8), "sample_rate": 32000}], audio_vae=[None]) == ["audio_vae"]


def test_minimax_h3_audio_reference_matches_core_contract(monkeypatch):

    class AudioVAE:
        audio_sample_rate = 32000

        def encode(self, waveform):
            assert waveform.shape == (1, 8, 2)
            return torch.ones(1, 32, 2, 4)

    called = []
    monkeypatch.setattr(encoder_helpers.torchaudio.functional, "resample", lambda waveform, source, target: called.append((source, target)) or waveform)
    block = encoder_helpers._encode_minimax_h3_audio_reference(
        {
            "waveform": torch.ones(2, 2, 8),
            "sample_rate": 16000
        },
        AudioVAE(),
    )
    assert called == [(16000, 32000)]
    assert block["kind"] == "audio"
    assert block["ref_audio_t"] == 4


def test_minimax_h3_audio_reference_pads_hop_length_for_vae():

    class HopAudioVAE:
        hop_length = 800
        audio_sample_rate = 32000

        def encode(self, waveform):
            assert waveform.shape == (1, 800, 2)
            return torch.ones(1, 32, 2, 1)

    block = encoder_helpers._encode_minimax_h3_audio_reference(
        {
            "waveform": torch.ones(1, 1, 500),
            "sample_rate": 32000
        },
        HopAudioVAE(),
    )
    assert block["kind"] == "audio"
    assert block["ref_audio_t"] == 1


def test_clip_continuation_replace_mode_slices_reference_audio():

    class MockAudioVAE:
        audio_sample_rate = 32000

        def encode(self, waveform):
            return torch.ones(1, 32, 2, waveform.shape[1] // 800)

    clip = _MiniMaxH3TestClip()
    vae = types.SimpleNamespace(encode=lambda frames: torch.ones(1, 4, 2, 4, 4))
    continuation = {
        "format_version": 1,
        "frame_rate": 24,
        "frames": torch.zeros(22, 64, 64, 3),
        "audio": {
            "waveform": torch.zeros(1, 2, 29600),
            "sample_rate": 32000
        },
        "video_merge_mode": "replace",
    }
    audio = {"waveform": torch.ones(1, 2, 74400), "sample_rate": 32000}
    conditioning, _ = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        vae,
        "prompt",
        64,
        64,
        56,
        continuation_media=continuation,
        audio=audio,
        audio_vae=MockAudioVAE(),
        enable_caching="disabled",
    )
    metadata = conditioning[0][1]
    audio_kf = next(kf for kf in metadata["minimax_keyframes"] if "audio_latent" in kf)
    assert audio_kf["resolved_frame_index"] == 0
    assert audio_kf["audio_latent"].shape[-1] == 37
    ref_audio = next(ref for ref in metadata["minimax_refs"] if ref["kind"] == "audio")
    assert ref_audio["ref_audio_t"] == 56


def test_clip_continuation_encoder_supports_audio_only_continuation():

    class MockAudioVAE:
        audio_sample_rate = 32000

        def encode(self, waveform):
            return torch.ones(1, 32, 2, waveform.shape[1] // 800)

    clip = _MiniMaxH3TestClip()
    continuation = {
        "format_version": 1,
        "frame_rate": 24,
        "frames": None,
        "audio": {
            "waveform": torch.zeros(1, 2, 29600),
            "sample_rate": 32000
        },
        "video_merge_mode": "replace",
    }
    conditioning, _ = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        None,
        "prompt",
        64,
        64,
        56,
        continuation_media=continuation,
        audio_vae=MockAudioVAE(),
        enable_caching="disabled",
    )
    metadata = conditioning[0][1]
    audio_kf = next(kf for kf in metadata["minimax_keyframes"] if "audio_latent" in kf)
    assert audio_kf["resolved_frame_index"] == 0
    assert audio_kf["audio_latent"].shape[-1] == 37
    assert all("latent" not in kf for kf in metadata["minimax_keyframes"])


def test_advanced_minimax_h3_reference_audio():

    class MockAudioVAE:
        audio_sample_rate = 32000

        def encode(self, waveform):
            return torch.ones(1, 32, 2, waveform.shape[1] // 800)

    clip = _MiniMaxH3TestClip()
    # 56 frames target: audio_t = round((56 / 24) * 40) = 93
    # Audio with 80000 samples -> 100 latent frames (longer than 93)
    audio = {"waveform": torch.ones(1, 2, 80000), "sample_rate": 32000}

    conditioning, _ = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        None,
        "prompt",
        64,
        64,
        56,
        audio=audio,
        audio_vae=MockAudioVAE(),
        enable_caching="disabled",
    )
    metadata = conditioning[0][1]
    assert "minimax_keyframes" not in metadata
    ref_audio = next(ref for ref in metadata["minimax_refs"] if ref["kind"] == "audio")
    assert ref_audio["ref_audio_t"] == 100


def test_minimax_h3_image_to_video_batched_multi_audio_preserves_unpadded_lengths():
    import collections.abc

    from utils_collection_encoder_test.nodes import utils_nodes

    class LazyClip(collections.abc.Mapping):

        def __init__(self, samples: int, rate: int = 32000):
            self._data = {"waveform": torch.ones(1, 1, samples), "sample_rate": rate}

        def __getitem__(self, key):
            return self._data[key]

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

    class MockAudioVAE:
        audio_sample_rate = 32000
        downscale_ratio = 800

        def encode(self, waveform):
            return torch.ones(1, 32, 2, waveform.shape[1] // 800)

    clip_short = LazyClip(16000)
    clip_long = {"waveform": torch.full((1, 2, 48000), 2.0), "sample_rate": 32000}
    batched = utils_nodes.UC_ListToAudioBatch.execute([clip_short, clip_long]).args[0]
    assert batched["waveform"].shape == (2, 2, 48000)
    assert batched["uc_audio_lengths"] == [16000, 48000]

    unpacked = utils_nodes.UC_AudioBatchToList.execute(batched).args[0]
    assert [item["waveform"].shape for item in unpacked] == [(1, 2, 48000), (1, 2, 48000)]

    clip = _MiniMaxH3TestClip()
    conditioning, _ = encoder_nodes.UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae=None,
        prompt="Speaker A and Speaker B converse.",
        width=64,
        height=64,
        length=56,
        ref_image_size="none",
        audio=batched,
        audio_vae=MockAudioVAE(),
        enable_caching="disabled",
    ).args
    audio_refs = [ref for ref in conditioning[0][1]["minimax_refs"] if ref["kind"] == "audio"]
    assert [ref["ref_audio_t"] for ref in audio_refs] == [20, 60]
    assert [item["type"] for item in clip.tokenize_calls[-1]["minimax_ref_items"]] == ["audio", "audio"]

    clip_cfg = _MiniMaxH3TestClip()
    media_cfg = encoder_helpers.build_minimax_h3_media_config(None)
    encoder_nodes.UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip_cfg,
        vae=None,
        prompt="Configured prompt.",
        width=64,
        height=64,
        length=56,
        ref_image_size="none",
        media_config=media_cfg,
        audio=batched,
        audio_vae=MockAudioVAE(),
        enable_caching="disabled",
    )
    cfg_tokens = clip_cfg.encoded_tokens[-1]["qwen3vl_32b"][0]
    cfg_text = "".join(str(tok[0]) for tok in cfg_tokens if isinstance(tok, tuple))
    assert "<Audio 1>: " in cfg_text and "<Audio 2>: " in cfg_text

    continuation = {
        "format_version": 1,
        "frame_rate": 24,
        "frames": None,
        "audio": {
            "waveform": torch.zeros(1, 2, 24000),
            "sample_rate": 32000
        },
        "video_merge_mode": "replace",
    }
    cont_cond, _, _ = encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(
        _MiniMaxH3TestClip(),
        vae=None,
        prompt="Continued dialogue.",
        width=64,
        height=64,
        length=56,
        ref_image_size="none",
        continuation_media=continuation,
        audio=batched,
        audio_vae=MockAudioVAE(),
        audio_merge_mode="keep_reference",
        enable_caching="disabled",
    ).args
    cont_refs = [ref for ref in cont_cond[0][1]["minimax_refs"] if ref["kind"] == "audio"]
    assert [ref["ref_audio_t"] for ref in cont_refs] == [20, 60]


def test_minimax_h3_reference_video_matches_core_resize_trim_and_payload(monkeypatch):
    resized = []

    def upscale(samples, width, height, method, crop):
        resized.append((samples.shape, width, height, method, crop))
        return torch.zeros(samples.shape[0], samples.shape[1], height, width)

    class VideoVAE:

        def encode(self, frames):
            assert frames.shape == (22, 96, 192, 3)
            return torch.ones(1, 4, 3, 6, 12)

    monkeypatch.setattr(encoder_helpers.comfy.utils, "common_upscale", upscale)
    frames, reference = encoder_helpers.prepare_minimax_h3_reference_video(torch.ones(30, 100, 200, 3), VideoVAE(), 23)
    assert frames.shape == (22, 96, 192, 3)
    assert resized == [((22, 3, 100, 200), 192, 96, "lanczos", "disabled")]
    assert reference["kind"] == "video"
    assert reference["latent_t"] == 3
    assert reference["latent_h"] == 6
    assert reference["latent_w"] == 12
    assert reference["ref_audio_t"] == 0
    assert reference["latent"].shape == (1, 4, 3, 6, 12)
    assert reference["audio_latent"] is None


def test_minimax_h3_reference_video_none_mode_skips_vae(monkeypatch):
    monkeypatch.setattr(
        encoder_helpers.comfy.utils,
        "common_upscale",
        lambda samples, _width, _height, _method, _crop: samples,
    )
    frames, reference = encoder_helpers.prepare_minimax_h3_reference_video(torch.ones(22, 64, 64, 3), None, 22, encode_reference=False)
    assert frames.shape == (22, 64, 64, 3)
    assert reference is None


def test_minimax_h3_reference_video_matches_output_resolution():
    from utils_collection_encoder_test.helpers import minimax_h3_reference_media_helpers
    from utils_collection_encoder_test.nodes.encoder_nodes import UC_AdvancedMiniMaxH3ImageToVideo, UC_AdvancedMiniMaxH3RefMediaImageToVideo

    for node_cls in (UC_AdvancedMiniMaxH3ImageToVideo, UC_AdvancedMiniMaxH3RefMediaImageToVideo):
        assert all(inp.id != "ref_video_size" for inp in node_cls.define_schema().inputs)
    cfg_input = next(inp for inp in encoder_nodes.UC_MiniMaxH3MediaConfig.define_schema().inputs if inp.id == "ref_video_size")
    assert cfg_input.options == ["core", "match"]
    assert cfg_input.default == "core"

    class RecordingVAE:

        def __init__(self):
            self.shapes = []

        def encode(self, frames):
            self.shapes.append(tuple(frames.shape))
            t_lat = 2 + ((frames.shape[0] - 5) // 17) * 5
            return torch.ones(1, 24, t_lat, frames.shape[1] // 16, frames.shape[2] // 16)

    vae = RecordingVAE()
    large_video = torch.zeros(5, 1080, 1920, 3)
    frames_core, _ = encoder_helpers.prepare_minimax_h3_reference_video(large_video, vae, 5)
    frames_i2v, _ = encoder_helpers.prepare_minimax_h3_reference_video(large_video, vae, 5, generation_width=832, generation_height=480)
    frames_ref, _ = minimax_h3_reference_media_helpers.prepare_minimax_h3_reference_video(large_video, vae, 5, generation_width=832, generation_height=480)
    assert frames_core.shape == (5, 768, 1344, 3)
    assert frames_i2v.shape == (5, 480, 832, 3)
    assert frames_ref.shape == (5, 480, 832, 3)
    assert vae.shapes == [(5, 768, 1344, 3), (5, 480, 832, 3), (5, 480, 832, 3)]


@pytest.mark.parametrize(
    ("source_frames", "expected_indices", "expected_positions"),
    [
        (362, [0, 7, 14, 21], [0, 119, 238, 357]),
        (345, [0, 7, 13, 20], [0, 119, 221, 340]),
    ],
)
def test_minimax_h3_positioned_video_keyframes_cover_complete_duration(monkeypatch, source_frames, expected_indices, expected_positions):
    encoded = {}

    def upscale(samples, width, height, method, crop):
        assert (width, height, method, crop) == (64, 64, "lanczos", "center")
        return torch.zeros(samples.shape[0], 3, height, width)

    class VideoVAE:

        def encode(self, frames):
            latent_t = ((frames.shape[0] - 5) // 17) * 5 + 2
            latent = torch.arange(latent_t * 4 * 4, dtype=torch.float32).reshape(1, 1, latent_t, 4, 4)
            encoded["latent"] = latent
            return latent

    monkeypatch.setattr(encoder_helpers.comfy.utils, "common_upscale", upscale)
    keyframes = encoder_helpers.prepare_minimax_h3_positioned_video_keyframes(
        torch.ones(source_frames, 8, 8, 3),
        VideoVAE(),
        source_frames,
        64,
        64,
        4,
    )
    assert [item["resolved_frame_index"] for item in keyframes] == expected_positions
    assert [item["resolved_frame_index"] // 17 for item in keyframes] == expected_indices
    assert [item["latent"].shape[2] for item in keyframes] == [5, 5, 5, 2]
    assert sum(item["latent"].shape[2] for item in keyframes) == 17
    assert all(item["latent"].shape[3:5] == (4, 4) for item in keyframes)
    assert all(item["latent"]._base is None for item in keyframes)
    assert all(item["latent"].untyped_storage().data_ptr() != encoded["latent"].untyped_storage().data_ptr() for item in keyframes)


def test_minimax_h3_positioned_video_keyframes_keep_single_final_chunk(monkeypatch):
    monkeypatch.setattr(
        encoder_helpers.comfy.utils,
        "common_upscale",
        lambda samples, width, height, _method, _crop: torch.zeros(samples.shape[0], 3, height, width),
    )

    class VideoVAE:

        def encode(self, _frames):
            return torch.ones(1, 1, 2, 4, 4)

    keyframes = encoder_helpers.prepare_minimax_h3_positioned_video_keyframes(torch.ones(5, 8, 8, 3), VideoVAE(), 5, 64, 64, 8)
    assert len(keyframes) == 1
    assert keyframes[0]["resolved_frame_index"] == 0
    assert keyframes[0]["latent"].shape == (1, 1, 2, 4, 4)


def test_minimax_h3_positioned_video_keyframes_reject_bad_vae_shape(monkeypatch):
    monkeypatch.setattr(
        encoder_helpers.comfy.utils,
        "common_upscale",
        lambda samples, width, height, _method, _crop: torch.zeros(samples.shape[0], 3, height, width),
    )

    class VideoVAE:

        def encode(self, _frames):
            return torch.ones(1, 1, 6, 4, 4)

    with pytest.raises(ValueError, match="unexpected temporal length"):
        encoder_helpers.prepare_minimax_h3_positioned_video_keyframes(torch.ones(22, 8, 8, 3), VideoVAE(), 22, 64, 64, 4)


@pytest.mark.parametrize("connect_media_config", [False, True])
def test_advanced_minimax_h3_media_config_uses_default_two_fps_presentation(connect_media_config, ):

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 7, frames.shape[1] // 16, frames.shape[2] // 16)

    clip = _MiniMaxH3TestClip()
    conditioning, _latent = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        VideoVAE(),
        "prompt",
        64,
        64,
        22,
        video=torch.ones(22, 64, 64, 3),
        media_config=(encoder_helpers.build_minimax_h3_media_config(None) if connect_media_config else None),
        enable_caching="disabled",
    )
    video_calls = [call for call in clip.tokenize_calls if call["minimax_ref_items"] and call["minimax_ref_items"][0]["type"] == "video"]
    assert len(video_calls) == 1
    video_item = video_calls[0]["minimax_ref_items"][0]
    assert video_item["data"].shape[0] == 2
    assert video_item["timestamps"] == [Fraction(0), Fraction(1, 2)]
    if connect_media_config:
        assert [item["resolved_frame_index"] for item in conditioning[0][1]["minimax_keyframes"]] == [0, 17]
        assert "minimax_refs" not in conditioning[0][1]
    else:
        assert "minimax_refs" not in conditioning[0][1]


def test_minimax_h3_video_sample_indices_support_non_divisor_rates():
    assert encoder_helpers.minimax_h3_video_sample_indices(24, 2) == [0, 12]
    assert encoder_helpers.minimax_h3_video_sample_indices(24, 5) == [0, 5, 10, 14, 19]
    assert encoder_helpers.minimax_h3_video_sample_indices(24, 24) == list(range(24))


def test_advanced_minimax_h3_video_fps_samples_source_and_keeps_latent():

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 2, frames.shape[1] // 16, frames.shape[2] // 16)

    clip = _MiniMaxH3TestClip()
    video = (torch.arange(24, dtype=torch.float32) / 23).view(24, 1, 1, 1).expand(24, 64, 64, 3)
    conditioning, _latent = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        VideoVAE(),
        "prompt",
        64,
        64,
        22,
        video=video,
        media_config=encoder_helpers.build_minimax_h3_media_config(None, video_fps=5, video_latent_mode="full video"),
        enable_caching="disabled",
    )
    video_call = next(call for call in clip.tokenize_calls if call["minimax_ref_items"] and call["minimax_ref_items"][0]["type"] == "video")
    video_item = video_call["minimax_ref_items"][0]
    assert video_item["data"].shape[0] == 6
    assert video_item["timestamps"] == [
        Fraction(0),
        Fraction(5, 24),
        Fraction(5, 12),
        Fraction(7, 12),
        Fraction(19, 24),
        Fraction(19, 24),
    ]
    assert conditioning[0][1]["minimax_refs"][0]["kind"] == "video"


def test_advanced_minimax_h3_explicit_full_video_is_independent_of_ref_image_size():

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 2, frames.shape[1] // 16, frames.shape[2] // 16)

    conditioning, _latent = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        _MiniMaxH3TestClip(),
        VideoVAE(),
        "prompt",
        64,
        64,
        22,
        video=torch.ones(22, 64, 64, 3),
        ref_image_size="none",
        media_config=encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="full video"),
        enable_caching="disabled",
    )
    assert conditioning[0][1]["minimax_refs"][0]["kind"] == "video"


def test_advanced_minimax_h3_disconnected_config_preserves_none_video_fallback():

    class FailingVAE:

        def encode(self, _frames):
            raise AssertionError("Disconnected legacy none mode must not encode Video")

    conditioning, _latent = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        _MiniMaxH3TestClip(),
        FailingVAE(),
        "prompt",
        64,
        64,
        22,
        video=torch.ones(22, 64, 64, 3),
        ref_image_size="none",
        media_config=None,
        enable_caching="disabled",
    )
    assert "minimax_refs" not in conditioning[0][1]
    assert "minimax_keyframes" not in conditioning[0][1]


def test_advanced_minimax_h3_video_latent_off_keeps_qwen_video_without_vae():

    class FailingVAE:

        def encode(self, _frames):
            raise AssertionError("Video VAE must not run in off mode")

    clip = _MiniMaxH3TestClip()
    conditioning, _latent = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        FailingVAE(),
        "prompt",
        64,
        64,
        22,
        video=torch.ones(22, 64, 64, 3),
        media_config=encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="off"),
        enable_caching="disabled",
    )
    assert "minimax_refs" not in conditioning[0][1]
    assert any(call["minimax_ref_items"] and call["minimax_ref_items"][0]["type"] == "video" for call in clip.tokenize_calls)


def test_advanced_minimax_h3_even_video_keyframes_override_none():

    class VideoVAE:

        def encode(self, frames):
            assert frames.shape == (22, 64, 64, 3)
            return torch.ones(1, 4, 7, 4, 4)

    conditioning, _latent = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        _MiniMaxH3TestClip(),
        VideoVAE(),
        "prompt",
        64,
        64,
        22,
        video=torch.ones(22, 64, 64, 3),
        ref_image_size="none",
        media_config=encoder_helpers.build_minimax_h3_media_config(
            None,
            video_latent_mode="even keyframes",
            video_latent_keyframes=4,
        ),
        enable_caching="disabled",
    )
    keyframes = conditioning[0][1]["minimax_keyframes"]
    assert [item["resolved_frame_index"] for item in keyframes] == [0, 17]
    assert [item["latent"].shape[2] for item in keyframes] == [5, 2]
    assert "minimax_refs" not in conditioning[0][1]


def test_minimax_h3_tokenfusion_uses_shared_even_video_keyframes():

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 7, frames.shape[1] // 16, frames.shape[2] // 16)

    config = encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="even keyframes")
    standard = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTokenFusion.execute(
        clip=_MiniMaxH3TestClip(),
        vae=VideoVAE(),
        prompt="prompt",
        width=64,
        height=64,
        length=22,
        ref_image_size="none",
        video=torch.ones(22, 64, 64, 3),
        media_config=config,
    ).args[0]
    keyframes = standard[0][1]["minimax_keyframes"]
    assert [item["resolved_frame_index"] for item in keyframes] == [0, 17]
    assert [item["latent"].shape[2] for item in keyframes] == [5, 2]


def test_minimax_h3_video_latent_modes_do_not_change_qwen_video_presentation():

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 7, frames.shape[1] // 16, frames.shape[2] // 16)

    video = (torch.arange(22, dtype=torch.float32) / 21).view(22, 1, 1, 1).expand(22, 64, 64, 3)
    presentations = []
    for mode in ("full video", "even keyframes", "off"):
        clip = _MiniMaxH3TestClip()
        encoder_helpers.execute_advanced_minimax_h3_image_to_video(
            clip,
            VideoVAE(),
            "prompt",
            64,
            64,
            22,
            video=video,
            ref_image_size="none",
            media_config=encoder_helpers.build_minimax_h3_media_config(None, video_fps=5, video_latent_mode=mode),
            enable_caching="disabled",
        )
        video_item = next(call["minimax_ref_items"][0] for call in clip.tokenize_calls if call["minimax_ref_items"] and call["minimax_ref_items"][0]["type"] == "video")
        presentations.append((video_item["data"], video_item["timestamps"]))
    assert all(torch.equal(data, presentations[0][0]) for data, _timestamps in presentations)
    assert all(timestamps == presentations[0][1] for _data, timestamps in presentations)


def test_minimax_h3_video_latent_mode_pooled_compresses_reference():

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 24, 7, frames.shape[1] // 16, frames.shape[2] // 16)

    video = torch.ones(22, 128, 128, 3)
    clip = _MiniMaxH3TestClip()
    config = encoder_helpers.build_minimax_h3_media_config(
        None,
        video_latent_mode="pooled",
        video_latent_fps=6.0,
        video_reference_resolution=64,
    )
    assert config["video_latent_fps"] == 6.0
    assert config["video_reference_resolution"] == 64
    conditioning, _ = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        VideoVAE(),
        "prompt",
        128,
        128,
        22,
        video=video,
        media_config=config,
        enable_caching="disabled",
    )
    refs = conditioning[0][1]["minimax_refs"]
    assert len(refs) == 1
    ref = refs[0]
    assert ref["kind"] == "video"
    assert ref["latent_t"] == 2
    assert ref["latent"].shape[2] == 2
    assert ref["latent_h"] == 4
    assert ref["latent_w"] == 4


def test_minimax_h3_video_latent_mode_refined_compresses_reference():

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 24, 7, frames.shape[1] // 16, frames.shape[2] // 16)

    video = torch.ones(22, 128, 128, 3)
    clip = _MiniMaxH3TestClip()
    config = encoder_helpers.build_minimax_h3_media_config(
        None,
        video_latent_mode="refined",
        video_latent_fps=6.0,
        video_reference_resolution=64,
        refine_steps=2,
    )
    assert config["video_latent_mode"] == "refined"
    assert config["refine_steps"] == 2
    conditioning, _ = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        VideoVAE(),
        "prompt",
        128,
        128,
        22,
        video=video,
        media_config=config,
        enable_caching="disabled",
    )
    refs = conditioning[0][1]["minimax_refs"]
    assert len(refs) == 1
    ref = refs[0]
    assert ref["kind"] == "video"
    assert ref["latent_t"] == 2
    assert ref["latent"].shape[2] == 2
    assert ref["latent_h"] == 4
    assert ref["latent_w"] == 4


def test_minimax_h3_video_latent_mode_equivalent_square_preserves_aspect_area():

    class WidescreenVAE:

        def encode(self, frames):
            return torch.ones(1, 24, 7, 4, 8)

    video = torch.ones(22, 72, 128, 3)
    clip = _MiniMaxH3TestClip()
    config = encoder_helpers.build_minimax_h3_media_config(
        None,
        video_latent_mode="pooled",
        video_latent_fps=6.0,
        video_reference_resolution=64,
    )
    conditioning, _ = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        WidescreenVAE(),
        "prompt",
        128,
        64,
        22,
        video=video,
        media_config=config,
        enable_caching="disabled",
    )
    refs = conditioning[0][1]["minimax_refs"]
    assert len(refs) == 1
    ref = refs[0]
    assert ref["kind"] == "video"
    assert ref["latent_h"] == 2
    assert ref["latent_w"] == 6


@pytest.mark.parametrize("configured_media", [False, True])
def test_clip_continuation_encoder_anchors_tail_start_without_renumbering_pictures(configured_media):

    class VideoVAE:

        def __init__(self):
            self.frames = []

        def encode(self, frames):
            self.frames.append(frames.clone())
            count = 2 if frames.shape[0] <= 5 else ((frames.shape[0] - 5) // 17) * 5 + 2
            return torch.full((1, 4, count, 4, 4), frames.mean())

    clip = _MiniMaxH3TestClip()
    vae = VideoVAE()
    continuation = torch.arange(22, dtype=torch.float32).view(22, 1, 1, 1).expand(22, 64, 64, 3) / 21
    reference = torch.full((1, 64, 64, 3), 0.5)
    result = encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(
        clip=clip,
        vae=vae,
        prompt="prompt",
        width=64,
        height=64,
        length=22,
        ref_image_size="none",
        reference_images={"reference_image_1": reference},
        continuation_media={
            "format_version": 1,
            "frame_rate": 24,
            "frames": continuation
        },
        media_config=encoder_helpers.build_minimax_h3_media_config(None) if configured_media else None,
        enable_caching="disabled",
    )
    video_item = next(call["minimax_ref_items"][0] for call in clip.tokenize_calls if call["minimax_ref_items"] and call["minimax_ref_items"][0]["type"] == "video")
    assert [float(frame.mean()) for frame in video_item["data"]] == pytest.approx([0 / 21, 12 / 21])
    assert video_item["timestamps"] == [Fraction(0, 24), Fraction(12, 24)]
    tokens = clip.encoded_tokens[-1]["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in tokens if isinstance(entry[0], str))
    assert text.index("<Picture 1>") < text.index("<Picture 2>") < text.index("<Video 1>")
    assert "For the target video, at 00.00s into the target video, <Picture 2> is fully referenced. prompt" in text
    assert "00.88s" not in text
    pictures = [entry[0] for entry in tokens if isinstance(entry[0], dict) and entry[0].get("type") == "image" and not entry[0].get("minimax_video_block")]
    assert len(pictures) == 2
    assert pictures[-1]["data"].eq(0).all()
    metadata = result.args[0][0][1]
    keyframes = metadata["minimax_keyframes"]
    assert [item["resolved_frame_index"] for item in keyframes] == [0, 1, 5, 9, 13, 17, 18]
    assert len(vae.frames) == 1
    assert vae.frames[0].shape[0] == 22
    assert result.args[2] == 22
    assert all(item["type"] != "audio" for call in clip.tokenize_calls for item in call["minimax_ref_items"] or [])


@pytest.mark.parametrize("merge_mode,expected,expected_means", [
    ("replace", [0, 1, 5, 9, 13, 17, 18, 34, 51], [0, 0, 0, 0, 0, 0, 0, 1, 1]),
    ("prepend", [0, 1, 5, 9, 13, 17, 18, 22, 39, 56, 73], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]),
    ("temporal fusion", [0, 0, 1, 5, 9, 13, 17, 17, 18, 34, 51], [0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1]),
])
def test_clip_continuation_preserves_all_native_video_keyframes(merge_mode, expected, expected_means):

    class VideoVAE:

        def encode(self, frames):
            count = 2 if frames.shape[0] == 1 else ((frames.shape[0] - 5) // 17) * 5 + 2
            return torch.full((1, 4, count, 4, 4), frames.mean())

    clip = _MiniMaxH3TestClip()
    prompt = "At 00.00s the subject enters; at 02.00s the subject turns."
    conditioning, _ = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        VideoVAE(),
        prompt,
        64,
        64,
        56,
        video=torch.ones(56, 64, 64, 3),
        continuation_media={
            "format_version": 1,
            "frame_rate": 24,
            "frames": torch.zeros(22, 64, 64, 3),
            "video_merge_mode": merge_mode,
        },
        media_config=encoder_helpers.build_minimax_h3_media_config(
            None,
            video_latent_mode="even keyframes",
            video_latent_keyframes=4,
        ),
        enable_caching="disabled",
    )
    keyframes = conditioning[0][1]["minimax_keyframes"]
    assert [item["resolved_frame_index"] for item in keyframes] == expected
    assert conditioning[0][1]["minimax_frame_count"] == 56
    assert [int(item["latent"].mean()) for item in keyframes] == expected_means
    text = "".join(entry[0] for entry in clip.encoded_tokens[-1]["qwen3vl_32b"][0] if isinstance(entry[0], str))
    assert prompt in text


def test_clip_continuation_temporal_fusion_keeps_text_times_and_fuses_video_only():

    class VideoClip(_MiniMaxH3TestClip):

        def encode_from_tokens_scheduled(self, tokens):
            output = super().encode_from_tokens_scheduled(tokens)
            tensor = output[0][0]
            entries = tokens["qwen3vl_32b"][0]
            spans = encoder_helpers.build_token_to_conditioning_map(entries, tensor)
            for entry, (start, end) in zip(entries, spans):
                if isinstance(entry[0], dict) and entry[0].get("minimax_video_block"):
                    tensor[:, start:end] = float(entry[0]["data"].mean())
            return output

    class VideoVAE:

        def encode(self, frames):
            return torch.full((1, 4, 2, 4, 4), frames.mean())

    clip = VideoClip()
    prompt = "At 00.00s enter. At 02.00s turn."
    video = torch.full((56, 64, 64, 3), 0.8)
    tail = torch.full((22, 64, 64, 3), 0.2)
    tail[0] = 0.1
    tail[-1] = 0.3
    output = encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(
        clip=clip,
        vae=VideoVAE(),
        prompt=prompt,
        width=64,
        height=64,
        length=56,
        video=video,
        continuation_media={
            "format_version": 1,
            "frame_rate": 24,
            "frames": tail,
            "video_merge_mode": "temporal fusion",
        },
        enable_caching="disabled",
    )
    assert len(clip.encoded_tokens) == 2
    canonical, alternate = [tokens["qwen3vl_32b"][0] for tokens in clip.encoded_tokens]
    alternate_frames = []
    for first, second in zip(canonical, alternate):
        if isinstance(first[0], dict) and first[0].get("minimax_video_block"):
            assert first[0]["data"].mean().item() == pytest.approx(0.8)
            alternate_frames.extend(frame.mean().item() for frame in second[0]["data"])
        else:
            assert first is second
    assert sum(abs(value - 0.2) < 1e-5 for value in alternate_frames) == 20
    assert sum(abs(value - 0.3) < 1e-5 for value in alternate_frames) == 1
    assert all(abs(value - 0.2) < 1e-5 or abs(value - 0.3) < 1e-5 or abs(value - 0.8) < 1e-5 for value in alternate_frames)
    tensor = output.args[0][0][0]
    spans = encoder_helpers.build_token_to_conditioning_map(canonical, tensor)
    for first, second, (start, end) in zip(canonical, alternate, spans):
        if isinstance(first[0], dict) and first[0].get("minimax_video_block"):
            expected = (first[0]["data"].mean() + second[0]["data"].mean()) / 2
            torch.testing.assert_close(tensor[:, start:end], torch.full_like(tensor[:, start:end], expected.item()))
    text = "".join(item[0] for item in canonical if isinstance(item[0], str))
    assert prompt in text
    video_item = next(call["minimax_ref_items"][0] for call in clip.tokenize_calls if call["minimax_ref_items"] and call["minimax_ref_items"][0]["type"] == "video")
    assert video_item["timestamps"] == [Fraction(index, 24) for index in [*range(22), 24, 36, 48, 48]]
    metadata = output.args[0][0][1]
    assert metadata["minimax_frame_count"] == 56
    assert [item["resolved_frame_index"] for item in metadata["minimax_keyframes"]] == [0, 21]


@pytest.mark.parametrize("token_fusion", [False, True])
@pytest.mark.parametrize("native_reference", [False, True])
def test_clip_continuation_temporal_fusion_composes_with_picture_fusion(monkeypatch, token_fusion, native_reference):

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 2, 4, 4)

    clip = _MiniMaxH3TestClip()
    slots = []
    if token_fusion:

        def capture_slots(clip, canonical, sources, *_args, **_kwargs):
            slots.append(sources)
            return clip.encode_from_tokens_scheduled(canonical)

        monkeypatch.setattr(encoder_helpers, "encode_token_fused_visual_slots", capture_slots)
    image = torch.ones(1, 64, 64, 3)
    encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(
        clip=clip,
        vae=VideoVAE(),
        prompt="unchanged timeline",
        width=64,
        height=64,
        length=22,
        video=torch.ones(22, 64, 64, 3),
        continuation_media={
            "format_version": 1,
            "frame_rate": 24,
            "frames": torch.zeros(5, 64, 64, 3),
            "video_merge_mode": "temporal fusion"
        },
        reference_images={"reference_image_1": image} if native_reference else None,
        fusion_images={"fusion_image_1": image * 0.5},
        ref_image_size="none",
        visual_fusion_config={"visual_fusion_method": "linear"},
        fusion_method="token_fusion" if token_fusion else "conds_fusion",
        enable_caching="disabled",
    )
    assert len(clip.encoded_tokens) >= 2
    assert any(entry[0]["data"].min() == 0 for tokens in clip.encoded_tokens for entry in tokens["qwen3vl_32b"][0] if isinstance(entry[0], dict) and entry[0].get("minimax_video_block"))
    if token_fusion:
        assert len(slots) == 2


def test_clip_continuation_keyframe_mapping_preserves_source_guides():
    latent = torch.ones(1, 4, 5, 4, 4)
    source = [{"resolved_frame_index": 0, "latent": latent}]
    shifted = encoder_helpers.align_minimax_h3_continuation_keyframes(source, 22, "prepend")
    assert source[0]["resolved_frame_index"] == 0
    assert shifted[0]["resolved_frame_index"] == 22
    assert shifted[0]["latent"] is latent


def test_clip_continuation_encoder_rejects_missing_vae_short_target_and_first_frame():
    continuation = {"format_version": 1, "frame_rate": 24, "frames": torch.ones(22, 64, 64, 3)}
    kwargs = {
        "clip": _MiniMaxH3TestClip(),
        "prompt": "prompt",
        "width": 64,
        "height": 64,
        "continuation_media": continuation,
        "enable_caching": "disabled",
    }
    with pytest.raises(ValueError, match="requires a video VAE"):
        encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(vae=None, length=22, **kwargs)
    with pytest.raises(ValueError, match="cannot exceed the target frame count"):
        encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(vae=object(), length=5, **kwargs)
    with pytest.raises(ValueError, match="Disconnect first_frame"):
        encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(vae=object(), length=22, first_frame=torch.ones(1, 64, 64, 3), **kwargs)


def test_clip_continuation_encoder_disconnected_matches_standard_encoder():
    standard_clip = _MiniMaxH3TestClip()
    continuation_clip = _MiniMaxH3TestClip()
    kwargs = {
        "vae": None,
        "prompt": "prompt",
        "width": 64,
        "height": 64,
        "length": 22,
        "enable_caching": "disabled",
    }
    standard = encoder_nodes.UC_AdvancedMiniMaxH3ImageToVideo.execute(clip=standard_clip, **kwargs)
    continuation = encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(clip=continuation_clip, continuation_media=None, **kwargs)
    torch.testing.assert_close(standard.args[0][0][0], continuation.args[0][0][0])
    assert standard.args[0][0][1] == continuation.args[0][0][1]
    assert standard_clip.tokenize_calls == continuation_clip.tokenize_calls


def test_clip_continuation_encoder_allows_empty_first_generation_with_media_config():
    clip = _MiniMaxH3TestClip()
    result = encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.execute(
        clip=clip,
        vae=None,
        prompt="prompt",
        width=64,
        height=64,
        length=22,
        media_config=encoder_helpers.build_minimax_h3_media_config(None),
        continuation_media=None,
        enable_caching="disabled",
    )
    assert result.args[0]


def test_clip_continuation_qwen_video_keeps_interior_tail_before_ordinary_video():
    continuation = torch.zeros(22, 64, 96, 3)
    video = torch.cat((continuation, torch.ones(17, 64, 96, 3)))
    frames, timestamps = encoder_helpers.minimax_h3_qwen_video_samples(continuation, video, 2)
    assert frames.shape == (4, 64, 96, 3)
    torch.testing.assert_close(frames[:2], continuation[[0, 12]])
    torch.testing.assert_close(frames[2:], torch.ones(2, 64, 96, 3))

    prepended, prepended_timestamps = encoder_helpers.minimax_h3_qwen_video_samples(continuation, video, 2, "prepend")
    assert prepended.shape == (6, 64, 96, 3)
    assert prepended_timestamps == [
        Fraction(0, 24),
        Fraction(12, 24),
        Fraction(22, 24),
        Fraction(34, 24),
        Fraction(46, 24),
        Fraction(58, 24),
    ]
    assert timestamps == [
        Fraction(0, 24),
        Fraction(12, 24),
        Fraction(22, 24),
        Fraction(34, 24),
    ]

    solo_frames, solo_timestamps = encoder_helpers.minimax_h3_qwen_video_samples(continuation, None, 2)
    assert solo_frames.shape == (2, 64, 96, 3)
    assert solo_timestamps == [Fraction(0, 24), Fraction(12, 24)]


def test_clip_continuation_encoder_keeps_autogrow_inputs_last():
    schema = encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder.define_schema()
    ids = [value.id for value in schema.inputs]
    assert ids[ids.index("video") + 1] == "continuation_media"
    assert ids[-3:] == ["reference_images", "fusion_images", "audio_merge_mode"]


@pytest.mark.parametrize("connect_media_config", [False, True])
def test_advanced_minimax_h3_video_qwen_frames_use_vlm_resolution(
    monkeypatch,
    connect_media_config,
):

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 2, max(1, frames.shape[1] // 16), max(1, frames.shape[2] // 16))

    calls = []

    def prepare(image, resolution):
        calls.append((tuple(image.shape), resolution))
        return image

    monkeypatch.setattr(encoder_helpers, "prepare_vlm_image", prepare)
    video = torch.ones(22, 64, 96, 3)
    media_config = (encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="full video") if connect_media_config else None)
    encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        _MiniMaxH3TestClip(),
        VideoVAE(),
        "prompt",
        64,
        64,
        22,
        video=video,
        media_config=media_config,
        vlm_resolution=256,
        vlm_video_resolution=512,
        enable_caching="disabled",
    )
    assert calls == [((1, 64, 96, 3), 512), ((1, 64, 96, 3), 512)]


@pytest.mark.parametrize("connect_media_config", [False, True])
def test_advanced_minimax_h3_keeps_reference_pictures_and_video_together(connect_media_config, ):

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 2, max(1, frames.shape[1] // 16), max(1, frames.shape[2] // 16))

    clip = _MiniMaxH3TestClip()
    reference = torch.full((1, 64, 64, 3), 0.25)
    video = torch.full((22, 64, 64, 3), 0.75)
    media_config = (encoder_helpers.build_minimax_h3_media_config([Fraction(0)], video_latent_mode="full video") if connect_media_config else None)
    conditioning, _latent = encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        VideoVAE(),
        "prompt",
        64,
        64,
        22,
        reference_images={"reference_image_1": reference},
        video=video,
        media_config=media_config,
        enable_caching="disabled",
    )
    entries = clip.encoded_tokens[-1]["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    assert text.index("<Picture 1>") < text.index("<Video 1>") < text.index("prompt")
    expected_kinds = ["image", "video"] if connect_media_config else ["image"]
    assert [reference["kind"] for reference in conditioning[0][1].get("minimax_refs", [])] == expected_kinds


def test_advanced_minimax_h3_default_media_keeps_all_pictures_with_video():

    class VideoVAE:

        def encode(self, frames):
            return torch.ones(1, 4, 2, max(1, frames.shape[1] // 16), max(1, frames.shape[2] // 16))

    clip = _MiniMaxH3TestClip()
    media_config = encoder_helpers.build_minimax_h3_media_config(
        None,
        timestamp_format="0.00s",
        video_fps=12,
        video_latent_mode="off",
    )
    encoder_helpers.execute_advanced_minimax_h3_image_to_video(
        clip,
        VideoVAE(),
        "prompt",
        64,
        64,
        22,
        reference_images={
            "reference_image_1": torch.full((1, 64, 64, 3), 0.25),
            "reference_image_2": torch.full((1, 64, 64, 3), 0.75),
        },
        video=torch.full((22, 64, 64, 3), 0.5),
        media_config=media_config,
        ref_image_size="none",
        enable_caching="disabled",
    )

    entries = clip.encoded_tokens[-1]["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    visuals = [entry[0] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert "<Picture 1>: <Picture 2>: <Video 1>: " in text
    assert [float(visuals[index]["data"].mean()) for index in range(2)] == pytest.approx([0.25, 0.75])


def test_advanced_minimax_h3_even_video_keyframes_reject_native_image_latents():

    class VideoVAE:

        def encode(self, frames):
            latent_t = 7 if frames.shape[0] == 22 else 1
            return torch.ones(1, 4, latent_t, frames.shape[1] // 16, frames.shape[2] // 16)

    with pytest.raises(ValueError, match="require ref_image_size none"):
        encoder_helpers.execute_advanced_minimax_h3_image_to_video(
            _MiniMaxH3TestClip(),
            VideoVAE(),
            "prompt",
            64,
            64,
            22,
            reference_images={"reference_image_1": torch.ones(1, 64, 64, 3)},
            video=torch.ones(22, 64, 64, 3),
            media_config=encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="even keyframes"),
            enable_caching="disabled",
        )


def test_minimax_h3_media_tokenization_default_matches_core_picture_constructor():
    clip = _MiniMaxH3TestClip()
    tokens = encoder_helpers.tokenize_minimax_h3_media_prompt(
        clip,
        "prompt",
        [torch.ones(1, 2, 2, 3)],
        [Fraction(0)],
        "0.00s",
        encoder_helpers.MINIMAX_H3_MEDIA_STRUCTURE,
    )
    entries = tokens["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    assert text == "<Picture 1>: prompt"


def test_minimax_h3_media_tokenization_builds_picture_anchors_before_prompt():
    clip = _MiniMaxH3TestClip()
    first = torch.ones(1, 2, 3, 3)
    second = torch.ones(1, 3, 2, 3)
    tokens = encoder_helpers.tokenize_minimax_h3_media_prompt(
        clip,
        "prompt",
        [first, second],
        [Fraction("1.21"), Fraction("2.46")],
        "0.00s",
        "At <<time>>, <<picture>>: <<visual>> (from <<shot>>) is fully anchored.",
    )
    entries = tokens["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    visuals = [entry[0] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert "At 1.21s, <Picture 1>: " in text
    assert "(from [Shot 1]) is fully anchored." in text
    assert "At 2.46s, <Picture 2>: " in text
    assert "(from [Shot 2]) is fully anchored." in text
    assert text.index("At 1.21s") < text.index("At 2.46s") < text.index("prompt")
    assert visuals[0]["data"].shape == (1, 2, 3, 3)
    assert visuals[1]["data"].shape == (1, 3, 2, 3)
    image_calls = [call for call in clip.tokenize_calls if call["images"] is not None]
    assert len(image_calls) == 1
    assert len(image_calls[0]["images"]) == 2
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    tensor, metadata = conditioning[0]
    assert metadata["minimax_token_tags"].numel() == tensor.shape[1]


def test_minimax_h3_media_tokenization_leaves_unanchored_pictures_once():
    clip = _MiniMaxH3TestClip()
    base = torch.zeros(1, 2, 2, 3)
    shot = torch.ones(1, 2, 2, 3)
    tokens = encoder_helpers.tokenize_minimax_h3_media_prompt(
        clip,
        "prompt",
        [base, shot],
        [Fraction("61.25")],
        "MM:SS.mmm",
        "<<shot>> @ <<time>> uses <<picture>> = <<visual>>",
    )
    entries = tokens["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    assert "[Shot 1] @ 01:01.250 uses <Picture 1> = " in text
    assert "<Picture 2>: " in text
    visuals = [entry[0] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert len(visuals) == 2


def test_minimax_h3_media_tokenization_rejects_more_timestamps_than_pictures():
    with pytest.raises(ValueError, match="2 timestamps for 1 available Pictures"):
        encoder_helpers.tokenize_minimax_h3_media_prompt(
            _MiniMaxH3TestClip(),
            "prompt",
            [torch.ones(1, 2, 2, 3)],
            [Fraction(0), Fraction(1)],
            "0.0s",
            encoder_helpers.MINIMAX_H3_MEDIA_STRUCTURE,
        )


def test_minimax_h3_media_tokenization_combines_picture_and_restricted_video():
    clip = _MiniMaxH3TestClip()
    picture = torch.ones(1, 2, 2, 3)
    frames = [
        torch.full((1, 2, 2, 3), 2.0),
        torch.full((1, 2, 2, 3), 3.0),
    ]
    tokens = encoder_helpers.tokenize_minimax_h3_media_prompt(
        clip,
        "prompt",
        [picture],
        [Fraction(0)],
        "0.00s",
        "At <<time>>, <<picture>>: <<visual>> (from <<shot>>) is fully anchored.",
        video_frames=frames,
        video_timestamps=[Fraction(1), Fraction(2)],
    )
    entries = tokens["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    visuals = [entry[0] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert "At 0.00s, <Picture 1>: " in text
    assert text.count("<Video 1>: ") == 1
    assert "<1.50s>" in text
    assert text.index("<Picture 1>") < text.index("<Video 1>") < text.index("prompt")
    assert visuals[1]["minimax_video_block"] is True
    assert visuals[1]["data"].shape[0] == 2


def test_minimax_h3_default_media_allows_multiple_pictures_with_video():
    clip = _MiniMaxH3TestClip()
    pictures = [
        torch.full((1, 2, 2, 3), 1.0),
        torch.full((1, 2, 2, 3), 2.0),
    ]
    frames = torch.full((3, 2, 2, 3), 3.0)

    tokens = encoder_helpers.tokenize_minimax_h3_media_prompt(
        clip,
        "prompt",
        pictures,
        [Fraction(0)],
        "0.0s",
        encoder_helpers.MINIMAX_H3_MEDIA_STRUCTURE,
        default_single_visual=True,
        default_video_frames=frames,
        default_video_timestamps=[Fraction(0), Fraction(1, 2), Fraction(1)],
    )

    entries = tokens["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    visuals = [entry[0] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert "<Picture 1>: <Picture 2>: <Video 1>: " in text
    assert text.index("<Picture 1>") < text.index("<Picture 2>") < text.index("<Video 1>")
    assert text.index("<Video 1>") < text.index("prompt")
    assert len(visuals) == 4
    assert [float(visuals[index]["data"].mean()) for index in range(2)] == [1.0, 2.0]


def test_minimax_h3_media_tokenization_formats_derived_video_timestamps():
    clip = _MiniMaxH3TestClip()
    frames = torch.ones(3, 2, 2, 3)
    tokens = encoder_helpers.tokenize_minimax_h3_media_prompt(
        clip,
        "prompt",
        [],
        [Fraction(0)],
        "0.0s",
        encoder_helpers.MINIMAX_H3_MEDIA_STRUCTURE,
        default_single_visual=True,
        default_video_frames=frames,
        default_video_timestamps=[Fraction(0), Fraction(1, 2), Fraction(1)],
    )
    entries = tokens["qwen3vl_32b"][0]
    text = "".join(entry[0] for entry in entries if isinstance(entry[0], str))
    visuals = [entry[0] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert "<Video 1>: " in text
    assert text.index("<Video 1>") < text.index("prompt")
    assert "<0.3s>" in text
    assert "<1.0s>" in text
    assert len(visuals) == 2
    assert torch.equal(visuals[0]["data"], frames[:2])
    assert torch.equal(visuals[1]["data"], frames[-1:].expand(2, -1, -1, -1))
    assert all(visual["minimax_video_block"] is True for visual in visuals)


@pytest.mark.parametrize(
    "structure, message",
    [
        ("", "must not be empty"),
        ("<<picture>> <<shot>>", "missing <<visual>>"),
        ("<<visual>> <<shot>>", "missing <<picture>>"),
        ("<<time>> <<picture>> <<visual>> <<shot>> <<unknown>>", "Unknown"),
        ("<<time>> <<picture>> <<visual>> <<visual>> <<shot>>", "exactly one <<visual>>"),
    ],
)
def test_minimax_h3_media_structure_validation(structure, message):
    with pytest.raises(ValueError, match=message):
        encoder_helpers._validate_minimax_h3_media_structure(structure)


def test_minimax_h3_media_structure_allows_optional_time_and_shot_labels():
    structure = "<<picture>>: <<visual>>"
    assert encoder_helpers._validate_minimax_h3_media_structure(structure) == structure


@pytest.mark.parametrize(
    ("image_width", "image_height", "generation_width", "generation_height", "mode", "expected"),
    [
        (128, 64, 64, 32, "match", (64, 32)),
        (100, 50, 1024, 1024, "match", (96, 64)),
        (4096, 4096, 64, 64, "max", (2048, 2048)),
        (4096, 3072, 64, 64, "max", (2720, 2048)),
    ],
)
def test_minimax_h3_reference_size_matches_core(
    image_width,
    image_height,
    generation_width,
    generation_height,
    mode,
    expected,
):
    assert encoder_helpers.minimax_h3_reference_size(
        image_width,
        image_height,
        generation_width,
        generation_height,
        mode,
    ) == expected


def test_advanced_minimax_h3_reference_mode_preserves_flat_order_and_pixels():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    first = torch.full((1, 32, 64, 3), 0.25)
    second = torch.full((1, 32, 64, 3), 0.5)
    third = torch.full((1, 64, 32, 3), 0.75)

    conditioning, latent = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        ref_image_size="match",
        vlm_resolution=0,
        width=64,
        height=32,
        length=5,
        reference_images={
            "reference_image_1": torch.cat([first, second], dim=0),
            "reference_image_2": third,
        },
        visual_fusion_config=None,
        enable_caching="disabled",
    ).args

    entries = clip.encoded_tokens[-1]["qwen3vl_32b"][0]
    qwen_images = [entry[0]["data"] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert [float(image.mean()) for image in qwen_images] == pytest.approx([0.25, 0.5, 0.75], abs=0.004)
    native_call = clip.tokenize_calls[-1]
    assert native_call["images"] is None
    assert native_call["minimax_ref_items"] is not None
    assert native_call["text"] == "subject"
    assert len(vae.images) == 3
    assert [float(image.mean()) for image in vae.images] == pytest.approx([0.25, 0.5, 0.75], abs=0.004)

    metadata = conditioning[0][1]
    references = metadata["minimax_refs"]
    assert [item["kind"] for item in references] == ["image", "image", "image"]
    assert [(item["latent_h"], item["latent_w"]) for item in references] == [
        (2, 4),
        (2, 4),
        (4, 2),
    ]
    assert [float(item["latent"].mean()) for item in references] == pytest.approx([0.25, 0.5, 0.75], abs=0.004)
    assert "minimax_keyframes" not in metadata
    assert "minimax_frame_count" not in metadata
    video, audio = latent["samples"].tensors
    assert video.shape == (1, 24, 2, 2, 4)
    assert audio.shape == (1, 32, 2, 8)


def test_advanced_minimax_h3_reference_fusion_pairs_flattened_inputs():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    references = [torch.full((1, 4, 6, 3), value) for value in (0.25, 0.5, 0.75)]
    fusion = [torch.full((1, 4, 6, 3), value) for value in (1.0, 0.125, 0.375, 0.625)]

    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        width=64,
        height=32,
        length=5,
        vlm_resolution=0,
        reference_images={
            "reference_image_1": torch.cat(references[:2], dim=0),
            "reference_image_2": references[2],
        },
        fusion_images={"fusion_image_1": torch.cat(fusion, dim=0)},
        visual_fusion_config={
            "visual_fusion_method": "linear",
            "visual_encoder_path": "grid-deepstack",
        },
        enable_caching="disabled",
    )

    encoded_images = [[float(entry[0]["data"].mean()) for entry in tokens["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry)] for tokens in clip.encoded_tokens]
    assert np.allclose(
        encoded_images,
        [
            [0.25, 0.5, 0.75],
            [1.0, 0.5, 0.75],
            [0.25, 0.125, 0.75],
            [0.25, 0.5, 0.375],
        ],
        atol=0.004,
    )
    assert [float(image.mean()) for image in vae.images] == pytest.approx([0.25, 0.5, 0.75], abs=0.004)


@pytest.mark.parametrize("token_fusion", [False, True])
@pytest.mark.parametrize("default_media", [False, True])
@pytest.mark.parametrize("role", ["reference", "first_frame"])
def test_minimax_h3_single_picture_receives_all_fusion_images(monkeypatch, token_fusion, default_media, role):
    clip = _MiniMaxH3TestClip()
    captured = []

    def capture_slots(clip, canonical, slots, *_args, **_kwargs):
        assert len(slots) == 1 and slots[0][0] == 0
        captured.extend([canonical, *slots[0][1]])
        return clip.encode_from_tokens_scheduled(canonical)

    if token_fusion:
        monkeypatch.setattr(encoder_helpers, "encode_token_fused_visual_slots", capture_slots)
    image = torch.full((1, 4, 6, 3), 0.25)
    fusion = [torch.full_like(image, value) for value in (0.5, 0.75, 1.0)]
    role_inputs = {"reference_images": {"reference_image_1": image}} if role == "reference" else {"first_frame": image}
    # Native-reference fan-in includes all autogrow sockets as well as their batches.
    fusion_inputs = {"fusion_image_1": torch.cat(fusion[:2]), "fusion_image_2": fusion[2]} if role == "reference" else {"fusion_image_1": torch.cat(fusion)}
    node = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTokenFusion if token_fusion else UC_AdvancedMiniMaxH3ImageToVideo
    output = node.execute(
        clip,
        prompt="subject",
        width=64,
        height=32,
        length=5,
        ref_image_size="none",
        vlm_resolution=0,
        fusion_images=fusion_inputs,
        visual_fusion_config={"visual_fusion_method": "linear"},
        media_config=encoder_helpers.build_minimax_h3_media_config(None) if default_media else None,
        enable_caching="disabled",
        **role_inputs,
    )
    tokens = captured if token_fusion else clip.encoded_tokens
    values = [[float(entry[0]["data"].mean()) for entry in item["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry)] for item in tokens]
    assert np.allclose(values, [[0.25], [0.5], [0.75], [1.0]], atol=0.004)
    assert "minimax_refs" not in output.result[0][0][1]


def test_advanced_minimax_h3_reference_fusion_singleton_broadcasts():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    references = [torch.full((1, 4, 6, 3), value) for value in (0.25, 0.5, 0.75)]
    fusion = torch.full((1, 4, 6, 3), 1.0)

    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        width=64,
        height=32,
        length=5,
        vlm_resolution=0,
        reference_images={"reference_image_1": torch.cat(references, dim=0)},
        fusion_images={"fusion_image_1": fusion},
        visual_fusion_config={
            "visual_fusion_method": "linear",
            "visual_encoder_path": "grid-deepstack",
        },
        enable_caching="disabled",
    )

    encoded_images = [[float(entry[0]["data"].mean()) for entry in tokens["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry)] for tokens in clip.encoded_tokens]
    assert np.allclose(
        encoded_images,
        [[0.25, 0.5, 0.75], [1.0, 0.5, 0.75], [0.25, 1.0, 0.75], [0.25, 0.5, 1.0]],
        atol=0.004,
    )


def test_advanced_minimax_h3_reference_fusion_second_socket_disables_broadcast():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    references = torch.stack([
        torch.full((4, 6, 3), 0.25),
        torch.full((4, 6, 3), 0.5),
        torch.full((4, 6, 3), 0.75),
    ])

    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        width=64,
        height=32,
        length=5,
        vlm_resolution=0,
        reference_images={"reference_image_1": references},
        fusion_images={
            "fusion_image_1": torch.full((1, 4, 6, 3), 1.0),
            "fusion_image_2": torch.full((1, 4, 6, 3), 0.125),
        },
        visual_fusion_config={
            "visual_fusion_method": "linear",
            "visual_encoder_path": "grid-deepstack",
        },
        enable_caching="disabled",
    )

    encoded_images = [[float(entry[0]["data"].mean()) for entry in tokens["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry)] for tokens in clip.encoded_tokens]
    assert np.allclose(
        encoded_images,
        [[0.25, 0.5, 0.75], [1.0, 0.5, 0.75], [0.25, 0.125, 0.75]],
        atol=0.004,
    )


def test_advanced_minimax_h3_reference_fusion_off_ignores_fusion_inputs():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    references = torch.stack([
        torch.full((4, 6, 3), 0.25),
        torch.full((4, 6, 3), 0.5),
    ])
    fusion = torch.full((1, 4, 6, 3), 1.0)

    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        width=64,
        height=32,
        length=5,
        vlm_resolution=0,
        reference_images={"reference_image_1": references},
        fusion_images={"fusion_image_1": fusion},
        visual_fusion_config=None,
        enable_caching="disabled",
    )

    entries = clip.encoded_tokens[-1]["qwen3vl_32b"][0]
    qwen_images = [entry[0]["data"] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert [float(image.mean()) for image in qwen_images] == pytest.approx([0.25, 0.5], abs=0.004)
    assert len(clip.encoded_tokens) == 1


def test_advanced_minimax_h3_reference_save_exports_each_visual_span(monkeypatch):
    clip = _MiniMaxH3TestClip()
    clip.cond_stage_model = _MiniMaxH3TestNamespace(clip_name="qwen3vl_8b", clip="qwen3vl_8b")
    clip.tokenizer = _MiniMaxH3TestNamespace(clip_name="qwen3vl_32b")
    vae = _RecordingMiniMaxVAE()
    exported = []
    monkeypatch.setattr(
        encoder_helpers,
        "save_source_visual_embeddings",
        lambda *args, cache=None: exported.append(args),
    )

    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        ref_image_size="match",
        vlm_resolution=0,
        width=64,
        height=32,
        length=5,
        reference_images={
            "reference_image_1": torch.full((1, 32, 64, 3), 0.25),
            "reference_image_2": torch.full((1, 32, 64, 3), 0.5),
        },
        visual_fusion_config={
            "visual_fusion_method": "linear",
            "save_blended_embeds": True,
        },
        enable_caching="disabled",
    )

    assert len(exported) == 1
    _, tokens, _config, key, _device, visual_indices = exported[0]
    assert key == "qwen3vl_8b"
    assert visual_indices == [0, 1]
    assert sum(encoder_helpers.is_image_token(entry) for entry in tokens["qwen3vl_32b"][0]) == 2


def test_advanced_minimax_h3_pruned_save_blended_embeds(monkeypatch, tmp_path):
    from utils_collection_encoder_test.helpers.helper_functions import read_uel_safetensors_dict

    monkeypatch.setattr(
        encoder_helpers.folder_paths,
        "get_folder_paths",
        lambda kind: [str(tmp_path)] if kind == "embeddings" else [],
    )

    monkeypatch.setattr(
        encoder_helpers,
        "_encode_preprocessed_clip_model",
        lambda _m, embeds, _mask, _counts, info, **_kw: (
            embeds.clone(),
            {
                "minimax_token_tags": encoder_helpers.token_tags_from_embeds_info(embeds.shape[1], info)
            },
        ),
    )

    class _GridClipModel:
        transformer = object()

        def process_tokens(self, rows, device):
            chunks = []
            info = []
            idx = 0
            for tok in rows[0]:
                if isinstance(tok, dict) and tok.get("type") == "image":
                    data = tok["data"]
                    frames = data if data.ndim == 4 else data[None]
                    # 64x64 -> 2x2 merged token grid; encode per-quadrant mean in col 0 and token index in col 1
                    quads = [
                        frames[:, :32, :32].mean(),
                        frames[:, :32, 32:64].mean(),
                        frames[:, 32:64, :32].mean(),
                        frames[:, 32:64, 32:64].mean(),
                    ]
                    vis = torch.tensor([[float(q), float(qi), 5.0, 6.0] for qi, q in enumerate(quads)], dtype=torch.float32, device=device)
                    info.append({
                        "type": "image",
                        "index": idx,
                        "size": 4,
                        "extra": {
                            "grid": torch.tensor([[1, 4, 4]]),
                            "deepstack": [vis.clone()],
                        },
                    })
                    chunks.append(vis)
                    idx += 4
                elif tok == 151652:
                    chunks.append(torch.tensor([[-10.0, -10.0, -10.0, -10.0]], dtype=torch.float32, device=device))
                    idx += 1
                elif tok == 151653:
                    chunks.append(torch.tensor([[10.0, 10.0, 10.0, 10.0]], dtype=torch.float32, device=device))
                    idx += 1
                else:
                    chunks.append(torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=torch.float32, device=device))
                    idx += 1
            embeds = torch.cat(chunks, dim=0)[None]
            return embeds, torch.ones((1, embeds.shape[1]), dtype=torch.long, device=device), [embeds.shape[1]], info

        def __call__(self, _input_ids, attention_mask=None, embeds=None, **_kwargs):
            return embeds, embeds[:, -1, :]

    class _VideoCapableVAE(_RecordingMiniMaxVAE):

        def encode(self, image):
            self.images.append(image)
            if image.ndim == 4 and image.shape[0] > 1:
                return torch.ones(1, 24, 2, image.shape[1] // 16, image.shape[2] // 16)
            return torch.full((1, 24, 1, image.shape[1] // 16, image.shape[2] // 16), float(image.mean()))

    def _make_clip():
        clip = _MiniMaxH3TestClip()
        grid_model = _GridClipModel()
        clip.cond_stage_model = _MiniMaxH3TestNamespace(
            clip_name="qwen3vl_32b",
            clip="qwen3vl_32b",
            qwen3vl_32b=grid_model,
            reset_clip_options=lambda: None,
            set_clip_options=lambda _opts: None,
        )
        clip.layer_idx = None
        clip.use_clip_schedule = False
        clip.load_model = lambda *_a, **_kw: None

        def _scheduled(tokens):
            rows = [[t[0] for t in batch] for batch in tokens["qwen3vl_32b"]]
            embeds, _, _, info = grid_model.process_tokens(rows, "cpu")
            tags = encoder_helpers.token_tags_from_embeds_info(embeds.shape[1], info)
            return [[embeds.clone(), {"minimax_token_tags": tags, "embeds_info": info}]]

        clip.encode_from_tokens_scheduled = _scheduled
        return clip

    # 64x64 images: high-frequency checkerboard in only one 32x32 quadrant, flat 0.25 elsewhere
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    checker = (((yy + xx) % 2).float() * 0.9 + 0.05).unsqueeze(-1).expand(32, 32, 3)
    img_top_left = torch.full((1, 64, 64, 3), 0.25)
    img_top_left[0, :32, :32] = checker
    img_bottom_right = torch.full((1, 64, 64, 3), 0.25)
    img_bottom_right[0, 32:64, 32:64] = checker

    vid_frames = torch.full((5, 64, 64, 3), 0.25)
    for f_idx in range(5):
        vid_frames[f_idx, :32, :32] = checker if f_idx % 2 == 0 else (1.0 - checker)

    media_cfg = UC_MiniMaxH3MediaConfig.execute(
        video_latent_mode="full video",
        ref_token_pruning="threshold",
        prune_motion_threshold=5.0,
        prune_detail_threshold=1.5,
        prune_vlm_tokens=True,
    ).args[0]

    # 1. Unfused reference image + reference video export drops flat tokens in both saved files
    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        _make_clip(),
        _VideoCapableVAE(),
        prompt="subject",
        width=64,
        height=64,
        length=5,
        vlm_resolution=0,
        vlm_video_resolution=0,
        ref_image_pruning="prune_vlm",
        ref_image_prune_threshold=1.5,
        reference_images={"reference_image_1": img_top_left},
        video=vid_frames,
        media_config=media_cfg,
        visual_fusion_config={
            "visual_fusion_method": "off",
            "save_blended_embeds": True,
            "save_path": "unfused.safetensors",
            "combine_video_embeds": True,
        },
        enable_caching="disabled",
    )
    saved_img = read_uel_safetensors_dict(str(tmp_path / "unfused.safetensors"))[0]["qwen3vl_32b"]
    saved_vid = read_uel_safetensors_dict(str(tmp_path / "unfused_2.safetensors"))[0]["qwen3vl_32b"]
    assert saved_img.shape == (3, 4)
    assert saved_img[0].tolist() == [-10.0, -10.0, -10.0, -10.0]
    assert saved_img[1, 1].item() == 0.0
    assert saved_img[-1].tolist() == [10.0, 10.0, 10.0, 10.0]
    assert saved_vid.shape == (3, 4)
    assert saved_vid[1, 1].item() == 0.0

    # 2. Fused slot export (both token_fusion and conds_fusion) keeps union of detailed quadrants (0 and 3)
    for method_name, fname in (("token_fusion", "fused_tok.safetensors"), ("conds_fusion", "fused_cond.safetensors")):
        UC_AdvancedMiniMaxH3ImageToVideo.execute(
            _make_clip(),
            _VideoCapableVAE(),
            prompt="subject",
            width=64,
            height=64,
            length=5,
            vlm_resolution=0,
            ref_image_pruning="prune_vlm",
            ref_image_prune_threshold=1.5,
            fusion_method=method_name,
            reference_images={"reference_image_1": img_top_left},
            fusion_images={"fusion_image_1": img_bottom_right},
            visual_fusion_config={
                "visual_fusion_method": "linear",
                "save_blended_embeds": True,
                "save_path": fname,
            },
            enable_caching="disabled",
        )
        saved_fused = read_uel_safetensors_dict(str(tmp_path / fname))[0]["qwen3vl_32b"]
        assert saved_fused.shape == (4, 4)
        assert saved_fused[0].tolist() == [-10.0, -10.0, -10.0, -10.0]
        assert saved_fused[1:-1, 1].tolist() == [0.0, 3.0]
        assert saved_fused[-1].tolist() == [10.0, 10.0, 10.0, 10.0]

    # 3. Keyframe fusion slots remain unpruned
    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        _make_clip(),
        _VideoCapableVAE(),
        prompt="subject",
        width=64,
        height=64,
        length=5,
        vlm_resolution=0,
        ref_image_pruning="prune_vlm",
        ref_image_prune_threshold=1.5,
        fusion_method="token_fusion",
        first_frame=img_top_left,
        fusion_images={"fusion_image_1": img_bottom_right},
        visual_fusion_config={
            "visual_fusion_method": "linear",
            "save_blended_embeds": True,
            "save_path": "keyframe_fused.safetensors",
        },
        enable_caching="disabled",
    )
    saved_kf = read_uel_safetensors_dict(str(tmp_path / "keyframe_fused.safetensors"))[0]["qwen3vl_32b"]
    assert saved_kf.shape == (6, 4)


def test_advanced_minimax_h3_none_keeps_frame_pictures_without_vae_keyframes():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    first = torch.full((1, 32, 64, 3), 0.25)
    last = torch.full((1, 32, 64, 3), 0.75)

    conditioning, _latent = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        first_frame=first,
        last_frame=last,
        ref_image_size="none",
        width=64,
        height=32,
        length=5,
        enable_caching="disabled",
    ).args

    qwen_images = [entry[0]["data"] for entry in clip.encoded_tokens[-1]["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry)]
    assert [float(image.mean()) for image in qwen_images] == pytest.approx([0.25, 0.75], abs=0.004)
    assert vae.images == []
    metadata = conditioning[0][1]
    assert "minimax_keyframes" not in metadata
    assert "minimax_frame_count" not in metadata


def test_advanced_minimax_h3_reference_none_is_ordered_vlm_only():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    first = torch.full((1, 32, 64, 3), 0.25)
    second = torch.full((1, 32, 64, 3), 0.5)
    third = torch.full((1, 64, 32, 3), 0.75)

    conditioning, _latent = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        ref_image_size="none",
        vlm_resolution=256,
        width=64,
        height=32,
        length=5,
        reference_images={
            "reference_image_1": torch.cat([first, second], dim=0),
            "reference_image_2": third,
        },
        enable_caching="disabled",
    ).args

    native_call = clip.tokenize_calls[-1]
    assert native_call["images"] is None
    assert native_call["minimax_ref_items"] is not None
    assert len(native_call["minimax_ref_items"]) == 3
    qwen_images = [item["data"] for item in native_call["minimax_ref_items"]]
    assert [float(image.mean()) for image in qwen_images] == pytest.approx([0.25, 0.5, 0.75], abs=0.004)
    assert [image.shape[1:3] for image in qwen_images] == [
        encoder_helpers.vlm_target_dimensions(32, 64, 256),
        encoder_helpers.vlm_target_dimensions(32, 64, 256),
        encoder_helpers.vlm_target_dimensions(64, 32, 256),
    ]
    assert vae.images == []
    metadata = conditioning[0][1]
    assert "minimax_refs" not in metadata
    assert "minimax_keyframes" not in metadata
    assert "minimax_frame_count" not in metadata


def test_advanced_minimax_h3_vlm_resolution_is_independent_for_every_role():
    first = torch.full((1, 16, 32, 3), 0.125)
    reference = torch.full((1, 32, 64, 3), 0.25)
    fusion = torch.full((1, 64, 32, 3), 0.5)

    keyframe_clip = _MiniMaxH3TestClip()
    keyframe_vae = _RecordingMiniMaxVAE()
    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        keyframe_clip,
        keyframe_vae,
        prompt="subject",
        first_frame=first,
        vlm_resolution=256,
        width=64,
        height=32,
        length=5,
        fusion_images={"fusion_image_1": fusion},
        enable_caching="disabled",
    )
    keyframe_images = [entry[0]["data"] for entry in keyframe_clip.encoded_tokens[-1]["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry)]
    assert [image.shape[1:3] for image in keyframe_images] == [
        encoder_helpers.vlm_target_dimensions(16, 32, 256),
        encoder_helpers.vlm_target_dimensions(64, 32, 256),
    ]
    assert [image.shape[1:3] for image in keyframe_vae.images] == [(32, 64)]

    reference_clip = _MiniMaxH3TestClip()
    reference_vae = _RecordingMiniMaxVAE()
    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        reference_clip,
        reference_vae,
        prompt="subject",
        ref_image_size="match",
        vlm_resolution=256,
        width=64,
        height=32,
        length=5,
        reference_images={"reference_image_1": reference},
        enable_caching="disabled",
    )
    reference_qwen = next(entry[0]["data"] for entry in reference_clip.encoded_tokens[-1]["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry))
    assert reference_qwen.shape[1:3] == encoder_helpers.vlm_target_dimensions(32, 64, 256)
    assert [image.shape[1:3] for image in reference_vae.images] == [(32, 64)]


def test_advanced_minimax_h3_rejects_simultaneous_native_modes_before_encoding():
    first = torch.full((1, 32, 64, 3), 0.125)
    reference = torch.full((1, 32, 64, 3), 0.25)

    for kwargs, message in [
        (
            {
                "first_frame": first,
                "reference_images": {
                    "reference_image_1": reference
                }
            },
            "frame inputs cannot be combined",
        ),
    ]:
        clip = _MiniMaxH3TestClip()
        vae = _RecordingMiniMaxVAE()
        with pytest.raises(ValueError, match=message):
            UC_AdvancedMiniMaxH3ImageToVideo.execute(clip, vae, "subject", 64, 32, 5, **kwargs, enable_caching="disabled")
        assert clip.encoded_tokens == []
        assert vae.images == []


def test_advanced_minimax_h3_frame_fusion_targets_matching_picture_slots():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    first = torch.full((1, 4, 6, 3), 0.25)
    second = torch.full((1, 4, 6, 3), 0.5)
    third = torch.full((1, 4, 6, 3), 0.75)
    fourth = torch.full((1, 4, 6, 3), 1.0)

    output = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        first_frame=first,
        last_frame=second,
        vlm_resolution=0,
        width=64,
        height=32,
        length=22,
        fusion_images={
            "fusion_image_1": torch.cat([third, fourth], dim=0),
        },
        visual_fusion_config={
            "visual_fusion_method": "linear",
            "visual_encoder_path": "grid-deepstack",
        },
        enable_caching="disabled",
    )

    conditioning, latent = output.args
    encoded_images = []
    for tokens in clip.encoded_tokens:
        entries = tokens["qwen3vl_32b"][0]
        images = [entry[0]["data"] for entry in entries if encoder_helpers.is_image_token(entry)]
        if images:
            encoded_images.append(images)
    assert len(encoded_images) == 3
    assert [len(images) for images in encoded_images] == [2, 2, 2]
    assert np.allclose(
        [[float(image.mean()) for image in images] for images in encoded_images],
        [[0.25, 0.5], [0.75, 0.5], [1.0, 0.5]],
        atol=0.004,
    )
    assert [float(image.mean()) for image in vae.images] == pytest.approx([0.25, 0.5], abs=0.004)
    assert encoded_images[0][0].shape[1:3] == (4, 6)
    assert encoded_images[1][0].shape[1:3] == (4, 6)
    assert vae.images[0].shape[1:3] == (32, 64)
    assert vae.images[1].shape[1:3] == (32, 64)
    image_calls = [call for call in clip.tokenize_calls if call["images"]]
    assert image_calls
    assert all(call["minimax_ref_items"] is None for call in image_calls)
    assert all(call["text"] == "subject" for call in image_calls)

    metadata = conditioning[0][1]
    assert metadata["minimax_frame_count"] == 22
    assert [item["resolved_frame_index"] for item in metadata["minimax_keyframes"]] == [0, 21]
    assert metadata["minimax_token_tags"].numel() == conditioning[0][0].shape[1]
    video, audio = latent["samples"].tensors
    assert video.shape == (1, 24, 7, 2, 4)
    assert audio.shape == (1, 32, 2, 37)


def test_advanced_minimax_h3_first_frame_fusion_uses_only_picture_one():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    first = torch.full((1, 4, 6, 3), 0.25)
    fusion = torch.full((1, 4, 6, 3), 0.75)

    conditioning, _latent = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        first_frame=first,
        width=64,
        height=32,
        length=5,
        fusion_images={
            "fusion_image_1": fusion
        },
        visual_fusion_config={
            "visual_fusion_method": "linear"
        },
        enable_caching="disabled",
    ).args

    encoded_images = [[entry[0]["data"] for entry in tokens["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry)] for tokens in clip.encoded_tokens]
    assert [[float(image.mean()) for image in images] for images in encoded_images] == [
        [0.25],
        [0.75],
    ]
    assert [item["resolved_frame_index"] for item in conditioning[0][1]["minimax_keyframes"]] == [0]
    assert [float(image.mean()) for image in vae.images] == pytest.approx([0.25], abs=0.004)


def test_advanced_minimax_h3_fusion_batches_stay_on_their_socket_slots():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    first = torch.full((1, 4, 6, 3), 0.25)
    last = torch.full((1, 4, 6, 3), 0.5)
    first_fusion = torch.cat([
        torch.full((1, 4, 6, 3), 0.75),
        torch.full((1, 4, 6, 3), 1.0),
    ])
    last_fusion = torch.cat([
        torch.full((1, 4, 6, 3), 0.125),
        torch.full((1, 4, 6, 3), 0.375),
    ])

    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        first_frame=first,
        last_frame=last,
        width=64,
        height=32,
        length=5,
        fusion_images={
            "fusion_image_1": first_fusion,
            "fusion_image_2": last_fusion,
        },
        visual_fusion_config={"visual_fusion_method": "linear"},
        enable_caching="disabled",
    )

    encoded_images = [[entry[0]["data"] for entry in tokens["qwen3vl_32b"][0] if encoder_helpers.is_image_token(entry)] for tokens in clip.encoded_tokens]
    assert np.allclose(
        [[float(image.mean()) for image in images] for images in encoded_images],
        [
            [0.25, 0.5],
            [0.75, 0.5],
            [1.0, 0.5],
            [0.25, 0.125],
            [0.25, 0.375],
        ],
        atol=0.004,
    )
    assert [float(image.mean()) for image in vae.images] == pytest.approx([0.25, 0.5], abs=0.004)


def test_advanced_minimax_h3_rejects_unpaired_frame_fusion_input():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    first = torch.full((1, 4, 6, 3), 0.25)
    fusion = torch.full((1, 4, 6, 3), 0.75)

    with pytest.raises(ValueError, match="without a matching picture slot"):
        UC_AdvancedMiniMaxH3ImageToVideo.execute(
            clip,
            vae,
            prompt="subject",
            first_frame=first,
            width=64,
            height=32,
            length=5,
            fusion_images={
                "fusion_image_1": fusion,
                "fusion_image_2": fusion,
            },
            visual_fusion_config={"visual_fusion_method": "linear"},
            enable_caching="disabled",
        )
    assert clip.encoded_tokens == []
    assert vae.images == []


def test_advanced_minimax_h3_fusion_off_keeps_all_images_as_separate_pictures():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()
    images = torch.stack([
        torch.full((3, 5, 3), 0.25),
        torch.full((3, 5, 3), 0.5),
        torch.full((3, 5, 3), 0.75),
    ])

    first = torch.full((1, 3, 5, 3), 0.125)
    conditioning, _latent = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        prompt="subject",
        first_frame=first,
        width=64,
        height=32,
        length=5,
        fusion_images={
            "fusion_image_1": images
        },
        visual_fusion_config=None,
        enable_caching="disabled",
    ).args

    entries = clip.encoded_tokens[-1]["qwen3vl_32b"][0]
    qwen_images = [entry[0]["data"] for entry in entries if encoder_helpers.is_image_token(entry)]
    assert [float(image.mean()) for image in qwen_images] == pytest.approx([0.125, 0.25, 0.5, 0.75], abs=0.004)
    assert len(vae.images) == 1
    assert float(vae.images[0].mean()) == pytest.approx(0.125, abs=0.004)
    assert conditioning[0][1]["minimax_keyframes"][0]["resolved_frame_index"] == 0
    native_call = clip.tokenize_calls[-1]
    assert native_call["images"] is not None
    assert native_call["minimax_ref_items"] is None
    assert native_call["text"] == "subject"


def test_advanced_minimax_h3_keeps_placeholder_like_text_raw(monkeypatch):

    def reject_generic_placeholder_path(*_args, **_kwargs):
        raise AssertionError("Dedicated H3 execution used generic placeholder handling.")

    monkeypatch.setattr(
        encoder_helpers,
        "prepare_image_placeholder_prompt",
        reject_generic_placeholder_path,
    )
    clip = _MiniMaxH3TestClip()
    image = torch.ones(1, 4, 4, 3)

    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        _RecordingMiniMaxVAE(),
        prompt="image_input_fusion image_input_1 image_input_2",
        first_frame=image,
        width=64,
        height=32,
        length=5,
        enable_caching="disabled",
    )

    native_call = clip.tokenize_calls[-1]
    assert native_call["text"] == "image_input_fusion image_input_1 image_input_2"
    assert native_call["images"] is not None


def test_advanced_minimax_h3_validates_encoder():

    class WrongClip:
        tokenizer = types.SimpleNamespace(clip_name="qwen3vl_8b")

    with pytest.raises(ValueError, match="qwen3vl_32b"):
        UC_AdvancedMiniMaxH3ImageToVideo.execute(
            WrongClip(),
            _RecordingMiniMaxVAE(),
            "prompt",
            64,
            32,
            5,
            enable_caching="disabled",
        )


def test_advanced_minimax_h3_accepts_text_only_and_last_only():
    clip = _MiniMaxH3TestClip()
    vae = _RecordingMiniMaxVAE()

    conditioning, _latent = UC_AdvancedMiniMaxH3ImageToVideo.execute(clip, vae, "subject", 64, 32, 5, multiplier=2.0, enable_caching="disabled").args

    assert vae.images == []
    assert torch.all(conditioning[0][0] == 2.0)
    assert "minimax_keyframes" not in conditioning[0][1]
    assert "minimax_refs" not in conditioning[0][1]
    assert clip.tokenize_calls[-1]["images"] == []

    last = torch.full((1, 32, 64, 3), 0.75)
    conditioning, _latent = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        vae,
        "subject",
        64,
        32,
        5,
        last_frame=last,
        enable_caching="disabled",
    ).args

    assert [item["resolved_frame_index"] for item in conditioning[0][1]["minimax_keyframes"]] == [4]
    assert [float(image.mean()) for image in clip.tokenize_calls[-1]["images"]] == pytest.approx([0.75], abs=0.004)


@pytest.mark.parametrize("prompt", ["subject", "(subject:2)", ""])
@pytest.mark.parametrize("media", ["text", "picture", "video"])
def test_minimax_h3_layout_marks_actual_prompt_suffix(prompt, media):
    clip = _MiniMaxH3TestClip()
    kwargs = {"ref_image_size": "none", "vlm_resolution": 0, "vlm_video_resolution": 0}
    if media == "picture":
        kwargs["first_frame"] = torch.zeros(1, 32, 64, 3)
    elif media == "video":
        kwargs["video"] = torch.zeros(5, 32, 64, 3)
    conditioning, _ = UC_AdvancedMiniMaxH3ImageToVideo.execute(clip, None, prompt, 64, 32, 5, **kwargs, enable_caching="disabled").args
    tensor, metadata = conditioning[0]
    layout = metadata["uc_minimax_h3_vlm_layout"]
    expected = 0 if media == "text" else tensor.shape[1] - int(bool(prompt))
    assert layout == {"version": 1, "sequence_length": tensor.shape[1], "prompt_start": expected}
    assert len(clip.encoded_tokens) == 1
    assert clip.encoded_tokens[0]["qwen3vl_32b"][0][-1][0] == ("subject" if prompt else (151643 if media == "text" else 151653))


def test_minimax_h3_guide_integration_preserves_conditioning_and_native_timestamp():
    clip = _MiniMaxH3TestClip()
    base, _ = UC_AdvancedMiniMaxH3ImageToVideo.execute(clip, None, "subject", 64, 32, 5, ref_image_size="none", enable_caching="disabled").args
    result = encoder_nodes.UC_MiniMaxH3VLMGuide.execute(base, clip, torch.zeros(1, 32, 64, 3), 1.25, 0).args[0]
    assert torch.equal(result[0][0][:, -1:], base[0][0])
    assert base[0][1]["uc_minimax_h3_vlm_layout"]["prompt_start"] == 0
    assert result[0][1]["uc_minimax_h3_vlm_layout"]["prompt_start"] == result[0][0].shape[1] - 1
    assert clip.encoded_tokens[-1]["qwen3vl_32b"][0][0][0] == "<1.2 seconds>"
    assert len(clip.encoded_tokens) == 2


def test_minimax_h3_ref_vlm_uses_reserved_picture_and_video_numbers():
    clip = _MiniMaxH3TestClip()
    image = torch.zeros(1, 32, 64, 3)
    image_embedding, image_tags = encoder_helpers.encode_minimax_h3_ref_vlm(clip, "image", image, 0, 21)
    image_entries = clip.encoded_tokens[-1]["qwen3vl_32b"][0]
    assert image_entries[0][0] == "<Picture 21>: "
    assert image_embedding.shape[1] == image_tags.shape[0]
    assert sum(encoder_helpers.is_image_token(entry) for entry in image_entries) == 1

    video = torch.zeros(22, 32, 64, 3)
    video_embedding, video_tags = encoder_helpers.encode_minimax_h3_ref_vlm(clip, "video", video, 0, 24)
    video_items = next(call["minimax_ref_items"] for call in reversed(clip.tokenize_calls) if call["minimax_ref_items"])
    assert video_items[0]["type"] == "video"
    assert video_items[0]["data"].shape[0] == 2
    assert video_items[0]["timestamps"] == [Fraction(0), Fraction(1, 2)]
    assert video_embedding.shape[1] == video_tags.shape[0]
    assert clip.encoded_tokens[-1]["qwen3vl_32b"][0][0][0] == "<Video 24>: "


def test_minimax_h3_ref_vlm_fuses_image_batch_into_one_section(monkeypatch):
    seen = []

    def encode(_clip, media_type, image, resolution, number):
        seen.append((media_type, tuple(image.shape), resolution, number))
        value = float(image[0, 0, 0, 0])
        return torch.full((1, 2, 4), value), torch.tensor([1, 0], dtype=torch.long)

    monkeypatch.setattr(encoder_helpers, "encode_minimax_h3_ref_vlm", encode)
    images = torch.stack((torch.zeros(32, 64, 3), torch.ones(32, 64, 3), torch.full((32, 64, 3), 2.0)))
    fused, tags = encoder_helpers.fuse_minimax_h3_ref_vlm_images(object(), images, 384, 17)
    assert seen == [("image", (1, 32, 64, 3), 384, 17)] * 3
    assert fused.shape == (1, 2, 4)
    torch.testing.assert_close(fused, torch.ones_like(fused))
    assert tags.tolist() == [1, 0]


def test_minimax_h3_temporal_media_fields_are_additive_and_standard_ignores_them():
    config = encoder_helpers.build_minimax_h3_media_config(None, temporal_density=[4], temporal_fusion_method=["spatial"])
    assert config["temporal_density"] == 4
    assert config["temporal_fusion_method"] == "spatial"
    assert config["temporal_fusion_mode"] == "off"
    legacy = {key: value for key, value in config.items() if not key.startswith("temporal_")}
    image = torch.zeros(1, 32, 64, 3)
    outputs = []
    for payload in (config, legacy):
        clip = _MiniMaxH3TestClip()
        outputs.append(UC_AdvancedMiniMaxH3ImageToVideo.execute(clip, None, "subject", 64, 32, 5, first_frame=image, ref_image_size="none", vlm_resolution=0, media_config=payload, enable_caching="disabled").args[0])
        assert len(clip.encoded_tokens) == 1
    assert torch.equal(outputs[0][0][0], outputs[1][0][0])
    assert outputs[0][0][1]["uc_minimax_h3_vlm_layout"] == outputs[1][0][1]["uc_minimax_h3_vlm_layout"]

    video = torch.arange(25, dtype=torch.float32)[:, None, None, None].expand(25, 32, 64, 3) / 25
    conds_cfg = UC_MiniMaxH3MediaConfig.execute(
        video_latent_mode=["off"],
        temporal_density=[2],
        temporal_fusion_method=["consensus"],
        temporal_fusion_mode=["conds_fusion"],
        text_blend_config=[{
            "blend_preset": "custom",
            "blend_method": "linear",
            "global_scale": 1.0
        }],
    ).args[0]
    for enc_cls in (UC_AdvancedMiniMaxH3ImageToVideo, encoder_nodes.UC_MiniMaxH3ClipContinuationEncoder):
        c_clip = _MiniMaxH3TestClip()
        enc_cls.execute(c_clip, None, "subject", 64, 32, 25, video=video, media_config=conds_cfg, ref_image_size="none", vlm_video_resolution=0, enable_caching="disabled")
        assert len(c_clip.encoded_tokens) == 2

    rm_clip = _MiniMaxH3TestClip()
    ref_container = {"reference_videos": {"reference_video_1": video}}
    encoder_nodes.UC_AdvancedMiniMaxH3RefMediaImageToVideo.execute(rm_clip, None, "subject", 64, 32, 25, reference_media=ref_container, media_config=conds_cfg, ref_image_size="none", vlm_video_resolution=0, enable_caching="disabled")
    assert len(rm_clip.encoded_tokens) == 2

    ref_pic = torch.full((1, 64, 64, 3), 0.75)
    alt_pic = torch.full((1, 64, 64, 3), 0.25)
    pic_vis_cfg = {"visual_fusion_method": "spatial-checkerboard"}
    vid_spatial_cfg = UC_MiniMaxH3MediaConfig.execute(
        video_latent_mode=["off"],
        temporal_density=[2],
        temporal_fusion_method=["spatial"],
        temporal_fusion_mode=["conds_fusion"],
        visual_fusion_config=[{
            "visual_fusion_method": "spatial-checkerboard"
        }],
    ).args[0]
    sim_clip = _MiniMaxH3TestClip()
    UC_AdvancedMiniMaxH3ImageToVideo.execute(
        sim_clip,
        None,
        "subject",
        64,
        64,
        25,
        reference_images={"reference_image_1": ref_pic},
        fusion_images={"fusion_image_1": alt_pic},
        visual_fusion_config=pic_vis_cfg,
        fusion_method="conds_fusion",
        video=video,
        media_config=vid_spatial_cfg,
        ref_image_size="none",
        vlm_resolution=0,
        vlm_video_resolution=0,
        enable_caching="disabled",
    )
    assert len(sim_clip.encoded_tokens) == 4
    with pytest.raises(ValueError, match="grid-deepstack"):
        UC_AdvancedMiniMaxH3ImageToVideo.execute(
            _MiniMaxH3TestClip(),
            None,
            "subject",
            64,
            64,
            25,
            reference_images={"reference_image_1": ref_pic},
            fusion_images={"fusion_image_1": alt_pic},
            visual_fusion_config={
                "visual_fusion_method": "spatial-checkerboard",
                "visual_encoder_path": "legacy-flat"
            },
            fusion_method="conds_fusion",
            video=video,
            media_config=vid_spatial_cfg,
            ref_image_size="none",
            vlm_resolution=0,
            vlm_video_resolution=0,
            enable_caching="disabled",
        )

    qwen_calls = []

    class _TokTransformer:
        model_type = "qwen3vl_32b"

        def __call__(self, _ids, _mask, **kw):
            qwen_calls.append(kw)
            return kw["embeds"], None, None

    class _TokModel:
        transformer = _TokTransformer()
        enable_attention_masks = False
        layer = "last"
        layer_idx = None
        layer_norm_hidden_state = False
        zero_out_masked = False
        return_projected_pooled = True
        return_attention_masks = False

        def process_tokens(self, rows, device):
            vectors, info = [], []
            for value in rows[0]:
                if isinstance(value, dict):
                    px = float(value["data"].mean())
                    info.append({"type": "image", "index": len(vectors), "size": 4, "extra": {"grid": torch.tensor([[1, 4, 4]]), "deepstack": [torch.full((4, 2), px * 10)]}})
                    vectors.extend([[px] * 4] * 4)
                else:
                    vectors.append([1.0] * 4)
            return torch.tensor([vectors]), torch.ones(1, len(vectors)), [len(vectors)], info

    tok_clip = _MiniMaxH3TestClip()
    tok_clip.cond_stage_model = _MiniMaxH3TestNamespace(clip_name="qwen3vl_32b", clip="clip_model", clip_model=_TokModel(), reset_clip_options=lambda: None, set_clip_options=lambda _: None)
    tok_clip.layer_idx = None
    tok_clip.load_model = lambda _: None
    tok_clip.patcher = _MiniMaxH3TestPatcher()
    tok_clip.add_hooks_to_dict = lambda _: None
    tok_cfg = UC_MiniMaxH3MediaConfig.execute(video_latent_mode=["off"], temporal_density=[2], temporal_fusion_mode=["token_fusion"]).args[0]
    UC_AdvancedMiniMaxH3ImageToVideo.execute(tok_clip, None, "subject", 64, 64, 5, video=video[:5], media_config=tok_cfg, ref_image_size="none", vlm_video_resolution=0, enable_caching="disabled")
    assert len(qwen_calls) == 1


@pytest.mark.parametrize("node_name", ["UC_AdvMiniMaxH3ImageToVideoTemporalFusion", "UC_AdvMiniMaxH3ImageToVideoTemporalTokenFusion"])
@pytest.mark.parametrize("bypass", ["density_one", "no_video", "consensus_off", "spatial_off"])
def test_temporal_nodes_bypass_without_alternative_encoding(monkeypatch, node_name, bypass):

    def unexpected(*args, **kwargs):
        raise AssertionError("Bypass must not enter temporal lane encoding")

    monkeypatch.setattr(encoder_helpers, "encode_temporal_conditioning", unexpected)
    node = getattr(encoder_nodes, node_name)
    kwargs = {"ref_image_size": "none", "vlm_video_resolution": 0}
    config = encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="off", temporal_density=1 if bypass == "density_one" else 3, temporal_fusion_method="spatial" if bypass == "spatial_off" else "consensus")
    if bypass != "no_video":
        kwargs.update(video=torch.zeros(25, 32, 64, 3), media_config=config)
    if bypass == "consensus_off":
        kwargs["text_blend_config"] = {"blend_preset": "off"}
    if bypass == "spatial_off":
        kwargs["visual_fusion_config"] = {"visual_fusion_method": "off"}
    clip = _MiniMaxH3TestClip()
    result, latent = node.execute(clip, None, "subject", 64, 32, 25, **kwargs, enable_caching="disabled").args
    assert len(clip.encoded_tokens) == 1
    ordinary = dict(kwargs)
    ordinary.pop("text_blend_config", None)
    expected, expected_latent = UC_AdvancedMiniMaxH3ImageToVideo.execute(_MiniMaxH3TestClip(), None, "subject", 64, 32, 25, **ordinary, enable_caching="disabled").args
    assert torch.equal(result[0][0], expected[0][0])
    assert result[0][1]["uc_minimax_h3_vlm_layout"] == expected[0][1]["uc_minimax_h3_vlm_layout"]
    assert latent.keys() == expected_latent.keys()


def test_temporal_post_node_fuses_only_video_interiors_and_keeps_budget():

    class VideoClip(_MiniMaxH3TestClip):

        def encode_from_tokens_scheduled(self, tokens):
            output = super().encode_from_tokens_scheduled(tokens)
            tensor = output[0][0]
            entries = tokens["qwen3vl_32b"][0]
            spans = encoder_helpers.build_token_to_conditioning_map(entries, tensor)
            for entry, (start, end) in zip(entries, spans):
                if isinstance(entry[0], dict) and entry[0].get("minimax_video_block"):
                    tensor[:, start:end] = float(entry[0]["data"].mean())
            return output

    video = torch.arange(25, dtype=torch.float32)[:, None, None, None].expand(25, 32, 64, 3) / 25
    config = encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="off", temporal_density=2)
    clip = VideoClip()
    conditioning, _ = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalFusion.execute(
        clip,
        None,
        "(subject:2)",
        64,
        32,
        25,
        video=video,
        media_config=config,
        ref_image_size="none",
        vlm_video_resolution=0,
        text_blend_config={
            "blend_preset": "custom",
            "blend_method": "linear",
            "global_scale": 1.0
        },
        enable_caching="disabled",
    ).args
    tensor, metadata = conditioning[0]
    assert len(clip.encoded_tokens) == 2
    canonical, alternate = [value["qwen3vl_32b"][0] for value in clip.encoded_tokens]
    spans = encoder_helpers.build_token_to_conditioning_map(canonical, tensor)
    count = 0
    for entry, alt, (start, end) in zip(canonical, alternate, spans):
        if isinstance(entry[0], dict) and entry[0].get("minimax_video_block"):
            expected = (float(entry[0]["data"].mean()) + float(alt[0]["data"].mean())) / 2
            assert torch.allclose(tensor[:, start:end], torch.full_like(tensor[:, start:end], expected))
            count += 1
        else:
            assert entry == alt
            assert torch.all(tensor[:, start:end] == (2.0 if entry[0] == "subject" else 1.0))
    # Native H3 preparation trims 25 input frames to 22 (17n+5), yielding one pair.
    assert count == 1
    assert metadata["uc_minimax_h3_vlm_layout"]["prompt_start"] == tensor.shape[1] - 1
    assert "minimax_refs" not in metadata and "minimax_keyframes" not in metadata


@pytest.mark.parametrize("variant", ["disabled", "token", "temporal_token"])
def test_temporal_pre_node_uses_actual_preprocessed_encode_and_deepstack(variant, tmp_path):
    process_calls, qwen_calls = [], []

    class Transformer:
        model_type = "qwen3vl_32b"

        def __call__(self, _ids, _mask, **kwargs):
            qwen_calls.append(kwargs)
            return kwargs["embeds"], None, None

    class Model:
        transformer = Transformer()
        enable_attention_masks = False
        layer = "last"
        layer_idx = None
        layer_norm_hidden_state = False
        zero_out_masked = False
        return_projected_pooled = True
        return_attention_masks = False

        def process_tokens(self, rows, device):
            process_calls.append(rows)
            vectors, info = [], []
            for value in rows[0]:
                if isinstance(value, dict):
                    pixel = float(value["data"].mean())
                    info.append({"type": "image", "index": len(vectors), "size": 4, "extra": {"grid": torch.tensor([[1, 4, 4]]), "deepstack": [torch.full((4, 2), pixel * 10)]}})
                    vectors.extend([[pixel] * 4] * 4)
                else:
                    vectors.append([2. if value == "first" else 3. if value == "second" else 1.] * 4)
            tensor = torch.tensor([vectors])
            return tensor, torch.ones(1, len(vectors)), [len(vectors)], info

    clip = _MiniMaxH3TestClip()
    clip.cond_stage_model = _MiniMaxH3TestNamespace(clip_name="qwen3vl_32b", clip="clip_model", clip_model=Model(), reset_clip_options=lambda: None, set_clip_options=lambda _: None)
    clip.layer_idx = None
    clip.load_model = lambda _: None
    clip.patcher = _MiniMaxH3TestPatcher()
    clip.add_hooks_to_dict = lambda _: None
    video = torch.arange(5, dtype=torch.float32)[:, None, None, None].expand(5, 64, 64, 3) / 5
    config = encoder_helpers.build_minimax_h3_media_config(None, video_latent_mode="off", temporal_density=2)
    if variant != "disabled":
        source = torch.full((1, 64, 64, 3), .8)
        alternative = torch.full((1, 64, 64, 3), .2)
        kwargs = dict(reference_images={"reference_image_1": source}, ref_image_size="none", vlm_resolution=0, vlm_video_resolution=0, enable_caching="all")
        if variant == "token":
            kwargs.update(token_fusion=True, fusion_images={"fusion_image_1": alternative}, visual_fusion_config={"visual_fusion_method": "spatial-checkerboard"})
        else:
            kwargs.update(video=video, media_config=config, temporal_fusion=True, temporal_token_fusion=True)

        def execute(prompt):
            return encoder_helpers.execute_advanced_minimax_h3_image_to_video(clip, None, prompt, 64, 64, 5, **kwargs)

        execute("first")
        counts = (len(process_calls), len(qwen_calls))
        assert counts[0] >= 2 and counts[1] == 1
        execute("first")
        assert len(qwen_calls) == counts[1]
        execute("second")
        assert len(qwen_calls) == counts[1] + 1
        assert list(tmp_path.glob("utilscollection_h3_encoder_cache/v2/encoded_section/*.safetensors"))
        (alternative if variant == "token" else video)[0].add_(.1)
        execute("second")
        assert len(qwen_calls) == counts[1] + 2
        return
    conditioning, _ = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalTokenFusion.execute(
        clip,
        None,
        "(subject:2)",
        64,
        64,
        5,
        video=video,
        media_config=config,
        reference_images={
            "reference_image_1": torch.full((1, 64, 64, 3), .8)
        },
        ref_image_size="none",
        vlm_resolution=0,
        vlm_video_resolution=0,
        text_blend_config={
            "blend_preset": "custom",
            "blend_method": "linear"
        },
        enable_caching="disabled",
    ).args
    assert len(process_calls) == 2 and len(qwen_calls) == 1
    assert not clip.encoded_tokens
    info = qwen_calls[0]["embeds_info"]
    tensor, metadata = conditioning[0]
    for entry, expected in zip(info, (.8, .3)):
        start = entry["index"]
        assert torch.allclose(tensor[:, start:start + 4], torch.full((1, 4, 4), expected))
        assert torch.allclose(entry["extra"]["deepstack"][0], torch.full((4, 2), expected * 10))
    assert torch.all(tensor[:, -1] == 2.)
    assert metadata["uc_minimax_h3_vlm_layout"]["prompt_start"] == tensor.shape[1] - 1
    assert metadata["minimax_token_tags"].numel() == tensor.shape[1]


def test_temporal_node_schemas_keep_standard_sockets_except_picture_fusion():
    standard = encoder_nodes.UC_AdvancedMiniMaxH3ImageToVideo.GET_SCHEMA()
    assert not standard.is_experimental
    assert not encoder_nodes.UC_AdvancedMiniMaxH3ImageToVideo.EXPERIMENTAL
    assert not encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTokenFusion.GET_SCHEMA().is_experimental
    expected = [value.id for value in standard.inputs if value.id not in ("fusion_images", "fusion_method", "reference_images")] + ["text_blend_config", "fusion_method"] + [value.id for value in standard.inputs if value.id == "reference_images"]
    for node in (encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalFusion, encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalTokenFusion):
        schema = node.GET_SCHEMA()
        assert schema.is_deprecated
        assert not schema.is_experimental
        assert not node.EXPERIMENTAL
        assert [value.id for value in schema.inputs] == expected
        assert [value.io_type for value in schema.outputs] == ["CONDITIONING", "LATENT"]
        assert "model" not in expected


def test_embedding_output_cannot_escape_root(tmp_path):
    nested = encoder_helpers.resolve_embedding_output_path(str(tmp_path), "nested/item.safetensors")
    assert pathlib.Path(nested).is_relative_to(tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        encoder_helpers.resolve_embedding_output_path(str(tmp_path), "../outside.safetensors")
    with pytest.raises(ValueError, match="relative"):
        encoder_helpers.resolve_embedding_output_path(str(tmp_path), str(tmp_path / "absolute.safetensors"))


def test_krea2_mapping_mirrors_core_prefix_strip():
    tokens = [
        (np.int64(151644), 1.0),
        (8948, 1.0),
        (198, 1.0),
        (42, 1.0),
        (151645, 1.0),
        (np.int64(151644), 1.0),
        (872, 1.0),
        (198, 1.0),
        (100, 1.0),
        (101, 1.0),
        (151645, 1.0),
    ]
    conditioning = torch.zeros(1, 3, 12 * 2560)
    mapping = encoder_helpers.build_token_to_conditioning_map(tokens, conditioning)
    assert mapping[:8] == [(-1, -1)] * 8
    assert mapping[8:] == [(0, 1), (1, 2), (2, 3)]


def test_token_mapping_expands_prompt_embedding_entries():
    embedding = torch.zeros(3, 5120)
    tokens = [(100, 1.0), (embedding, 1.0), (101, 1.0)]
    conditioning = torch.zeros(1, 5, 5120)

    mapping = encoder_helpers.build_token_to_conditioning_map(tokens, conditioning)

    assert encoder_helpers.is_image_token(tokens[1]) is False
    assert mapping == [(0, 1), (1, 4), (4, 5)]


def test_mage_flow_mapping_mirrors_core_prefix_strip():
    image = torch.zeros(1, 832, 1248, 3)
    tokens = [(151644, 1.0), (8948, 1.0), (198, 1.0)]
    tokens.extend((token_id, 1.0) for token_id in range(28))
    tokens.extend([
        (np.int64(151644), 1.0),
        (872, 1.0),
        (198, 1.0),
        (74785, 1.0),
        ({
            "type": "image",
            "data": image
        }, 1.0),
        (100, 1.0),
        (101, 1.0),
        (102, 1.0),
        (103, 1.0),
        (104, 1.0),
        (151645, 1.0),
    ])
    conditioning = torch.zeros(1, 1021, 2560)

    mapping = encoder_helpers.build_token_to_conditioning_map(tokens, conditioning)

    assert mapping[:34] == [(-1, -1)] * 34
    assert mapping[34] == (0, 1)
    assert mapping[35] == (1, 1015)
    assert mapping[-1] == (1020, 1021)


def test_krea2_mapping_mirrors_custom_system_prefix_strip():
    image = torch.zeros(1, 32, 32, 3)
    tokens = [
        (151644, 1.0),
        (872, 1.0),
        (198, 1.0),
        (151645, 1.0),
        (198, 1.0),
        (151644, 1.0),
        (8948, 1.0),
        ({
            "type": "image",
            "data": image
        }, 1.0),
        (200, 1.0),
        (151645, 1.0),
    ]
    conditioning = torch.zeros(1, 8, 12 * 2560)

    mapping = encoder_helpers.build_token_to_conditioning_map(tokens, conditioning)

    assert mapping[:5] == [(-1, -1)] * 5
    assert mapping[5:] == [(0, 1), (1, 2), (2, 6), (6, 7), (7, 8)]


def test_krea2_mapping_rejects_unexplained_length_mismatch():
    image = torch.zeros(1, 32, 32, 3)
    tokens = [
        (151644, 1.0),
        (872, 1.0),
        (198, 1.0),
        (151645, 1.0),
        (198, 1.0),
        (151644, 1.0),
        (8948, 1.0),
        ({
            "type": "image",
            "data": image
        }, 1.0),
        (200, 1.0),
        (151645, 1.0),
    ]
    conditioning = torch.zeros(1, 6, 12 * 2560)

    with pytest.raises(ValueError, match="refusing to guess a visual range"):
        encoder_helpers.build_token_to_conditioning_map(tokens, conditioning)


def test_minimax_visual_range_uses_core_modality_tags():
    image = torch.zeros(1, 800, 832, 3)
    tokens = {
        "qwen3vl_32b": [[
            (100, 1.0),
            (151652, 1.0),
            ({
                "type": "image",
                "data": image
            }, 1.0),
            (151653, 1.0),
            (101, 1.0),
        ]],
    }
    conditioning = torch.zeros(1, 664, 5120)
    tags = torch.ones(664, dtype=torch.long)
    tags[5:657] = 0

    assert encoder_helpers.find_visual_token_range(tokens, conditioning, minimax_token_tags=tags) == (6, 656)


def test_minimax_visual_range_selects_one_numbered_block():
    first = torch.zeros(1, 32, 32, 3)
    second = torch.zeros(1, 32, 64, 3)
    tokens = {
        "qwen3vl_32b": [[
            (100, 1.0),
            (151652, 1.0),
            ({
                "type": "image",
                "data": first
            }, 1.0),
            (151653, 1.0),
            (101, 1.0),
            (151652, 1.0),
            ({
                "type": "image",
                "data": second
            }, 1.0),
            (151653, 1.0),
            (102, 1.0),
        ]],
    }
    conditioning = torch.zeros(1, 20, 5120)
    tags = torch.ones(20, dtype=torch.long)
    tags[2:6] = 0
    tags[10:15] = 0

    assert encoder_helpers.find_visual_token_range(
        tokens,
        conditioning,
        minimax_token_tags=tags,
        minimax_visual_index=1,
    ) == (11, 14)
    with pytest.raises(ValueError, match="requires a selected visual block"):
        encoder_helpers.find_visual_token_range(tokens, conditioning, minimax_token_tags=tags)


def test_minimax_visual_range_rejects_tag_run_count_mismatch():
    image = torch.zeros(1, 32, 32, 3)
    tokens = {
        "qwen3vl_32b": [[
            (151652, 1.0),
            ({
                "type": "image",
                "data": image
            }, 1.0),
            (151653, 1.0),
        ]],
    }
    conditioning = torch.zeros(1, 12, 5120)
    tags = torch.ones(12, dtype=torch.long)
    tags[1:4] = 0
    tags[7:10] = 0

    with pytest.raises(ValueError, match="numbered visual blocks"):
        encoder_helpers.find_visual_token_range(tokens, conditioning, minimax_token_tags=tags)


def test_legacy_flat_visual_range_preserves_pre_refactor_spatial_mapping():
    image = torch.zeros(1, 128, 128, 3)
    tokens = {
        "qwen3vl_4b": [[
            (151644, 1.0),
            (872, 1.0),
            (198, 1.0),
            (151645, 1.0),
            (198, 1.0),
            (151644, 1.0),
            (8948, 1.0),
            ({
                "type": "image",
                "data": image
            }, 1.0),
            (200, 1.0),
            (151645, 1.0),
        ]],
    }
    conditioning = torch.zeros(1, 20, 12 * 2560)

    assert encoder_helpers.find_visual_token_range(
        tokens,
        conditioning,
        legacy_krea_spatial=True,
    ) == (7, 18)


def test_legacy_flat_fusion_layout_uses_retained_visual_span():
    image = torch.zeros(1, 896, 1184, 3)
    assert encoder_helpers.qwen3vl_visual_grid(image) == (28, 37)
    assert encoder_helpers.visual_fusion_grid(image, 1002, legacy_flat=True) == (1, 1002)
    with pytest.raises(ValueError, match="does not match range length"):
        encoder_helpers.visual_fusion_grid(image, 1002)


def test_unknown_visual_expansion_is_rejected_when_length_has_no_solution():
    tokens = [({"type": "image"}, 1.0), (10, 1.0), ({"type": "image"}, 1.0)]
    conditioning = torch.zeros(1, 8, 16)
    with pytest.raises(ValueError, match="no usable Qwen3-VL tensor payload"):
        encoder_helpers.build_token_to_conditioning_map(tokens, conditioning)


def test_klein_visual_range_ignores_core_tail_padding():
    image = torch.zeros(1, 32, 32, 3)
    tokens = {
        "qwen3_4b": [[
            (151652, 1.0),
            ({
                "type": "image",
                "data": image
            }, 1.0),
            (151653, 1.0),
            (151652, 1.0),
            (151655, 1.0),
            (151653, 1.0),
            (10, 1.0),
        ]]
    }
    conditioning = torch.zeros(1, 512, 16)

    assert encoder_helpers.find_visual_token_range(tokens, conditioning) == (1, 5)


def test_klein_vl_detection_does_not_match_z_image_tokenizer():
    klein_type = type("KleinVLTokenizer", (), {"__module__": "comfy.text_encoders.flux"})
    z_image_type = type("ZImageTokenizer", (), {"__module__": "comfy.text_encoders.z_image"})

    assert encoder_helpers.is_klein_vl_text_encoder(types.SimpleNamespace(tokenizer=klein_type()))
    assert not encoder_helpers.is_klein_vl_text_encoder(types.SimpleNamespace(tokenizer=z_image_type()))


def test_consensus_off_returns_reference_and_fractional_weights_stay_finite():
    first = torch.tensor([[[1.0, 0.0]]])
    second = torch.tensor([[[-1.0, 0.0]]])
    off, _ = encoder_helpers.blend_text_vectors({"a": first, "b": second}, {"blend_preset": "off"})
    assert off is first
    blended, _ = encoder_helpers.blend_text_vectors(
        {
            "a": first,
            "b": second
        },
        {
            "blend_preset": "custom",
            "blend_method": "consensus",
            "consensus_type": "mean",
            "alignment_method": "index",
            "power_alpha": 1.5,
            "similarity_threshold": -1.0,
        },
    )
    assert torch.isfinite(blended).all()


def test_consensus_blend_restores_sequence_and_pooled_reference_dtype():
    sequences = {
        "a": torch.tensor([[[1.0, 0.0]]], dtype=torch.float64),
        "b": torch.tensor([[[0.0, 1.0]]]),
    }
    pooled = {
        "a": torch.tensor([[1.0, 0.0]], dtype=torch.float16),
        "b": torch.tensor([[0.0, 1.0]]),
    }

    blended, blended_pooled = encoder_helpers.blend_text_vectors(
        sequences,
        {"blend_preset": "baseline"},
        pooled_tensors=pooled,
        device=sequences["a"].device,
        compute_dtype=torch.float32,
    )

    assert blended.device == sequences["a"].device
    assert blended.dtype == sequences["a"].dtype
    assert blended_pooled.device == pooled["a"].device
    assert blended_pooled.dtype == pooled["a"].dtype


def test_common_prefix_is_preserved_before_power_blend():
    prefix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    first = torch.cat([prefix, torch.tensor([[1.0, 0.0], [0.0, 1.0]])])[None]
    second = torch.cat([prefix, torch.tensor([[0.8, 0.2], [0.2, 0.8]])])[None]
    blended, _ = encoder_helpers.blend_text_vectors(
        {
            "a": first,
            "b": second
        },
        {
            "blend_preset": "power_blend",
            "preserve_common_prefix": True
        },
        device=first.device,
        compute_dtype=torch.float32,
    )
    assert torch.equal(blended[0, :2], prefix)
    assert not torch.equal(blended[0, 2:], first[0, 2:])


def test_common_prefix_is_not_scaled_in_linear_mode():
    first = torch.tensor([[[2.0, 3.0], [1.0, 0.0]]])
    second = torch.tensor([[[2.0, 3.0], [3.0, 2.0]]])
    blended, _ = encoder_helpers.blend_text_vectors(
        {
            "a": first,
            "b": second
        },
        {
            "blend_preset": "custom",
            "blend_method": "linear",
            "global_scale": 2.0,
            "preserve_common_prefix": True
        },
        device=first.device,
        compute_dtype=torch.float32,
    )
    assert torch.equal(blended[0, 0], first[0, 0])
    assert torch.equal(blended[0, 1], torch.tensor([4.0, 2.0]))


def test_position_bias_prefers_nearby_normalized_positions():
    similarities = torch.tensor([[0.8, 0.9], [0.9, 0.8]])
    unbiased = encoder_helpers._position_biased_similarity_scores(similarities, 0.0)
    biased = encoder_helpers._position_biased_similarity_scores(similarities, 1.0)
    assert torch.equal(unbiased, similarities)
    assert biased[0, 0] > biased[0, 1]
    assert biased[1, 1] > biased[1, 0]


def test_position_bias_does_not_bypass_cosine_alignment_threshold():
    first = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    second = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    blended, _ = encoder_helpers.blend_text_vectors(
        {
            "a": first,
            "b": second
        },
        {
            "blend_preset": "custom",
            "blend_method": "consensus",
            "consensus_type": "mean",
            "alignment_method": "similarity",
            "alignment_threshold": 0.9,
            "similarity_threshold": -1.0,
            "power_alpha": 1.0,
            "position_weight": 1.0,
            "rescale_norm": False,
            "global_scale": 1.0
        },
        device=first.device,
        compute_dtype=torch.float32,
    )
    assert torch.equal(blended, first)


def test_zero_position_weight_matches_legacy_similarity_alignment():
    sequences = {
        "a": torch.tensor([[[1.0, 0.0], [0.2, 0.8]]]),
        "b": torch.tensor([[[0.9, 0.1], [0.0, 1.0]]]),
    }
    config = {"blend_preset": "baseline"}
    legacy, _ = encoder_helpers.blend_text_vectors(sequences, config)
    explicit_zero, _ = encoder_helpers.blend_text_vectors(sequences, {**config, "position_weight": 0.0})
    assert torch.equal(legacy, explicit_zero)


def test_position_weight_validation_rejects_out_of_range_values():
    sequences = {"a": torch.ones(1, 1, 2), "b": torch.ones(1, 1, 2)}
    with pytest.raises(ValueError, match="Position weight"):
        encoder_helpers.blend_text_vectors(sequences, {"blend_preset": "baseline", "position_weight": 1.1})


def test_consensus_node_passes_original_tensors_to_blender(monkeypatch):
    first = torch.ones(1, 2, 3, dtype=torch.float64)
    second = torch.zeros(1, 2, 3)
    first_pooled = torch.ones(1, 3, dtype=torch.float16)
    seen = {}

    def fake_blend(sequence_tensors, config, pooled_tensors, device, compute_dtype):
        seen["sequence"] = sequence_tensors["a"]
        seen["pooled"] = pooled_tensors["a"]
        return sequence_tensors["a"], pooled_tensors["a"]

    monkeypatch.setattr(encoder_helpers.comfy.model_management, "get_torch_device", lambda: first.device)
    monkeypatch.setattr(encoder_helpers.comfy.model_management, "intermediate_dtype", lambda: torch.float32)
    monkeypatch.setattr(encoder_nodes, "blend_text_vectors", fake_blend)

    output = UC_ConditioningConsensusBlend.execute(
        {
            "conditioning_1": [[first, {
                "pooled_output": first_pooled
            }]],
            "conditioning_2": [[second, {
                "pooled_output": torch.zeros(1, 3)
            }]],
        },
        {
            "blend_preset": "baseline"
        },
    ).result[0]

    assert seen["sequence"] is first
    assert seen["pooled"] is first_pooled
    assert output[0][0] is first
    assert output[0][1]["pooled_output"] is first_pooled


@pytest.mark.skipif(
    encoder_helpers.comfy.model_management.is_device_cpu(encoder_helpers.comfy.model_management.get_torch_device()),
    reason="No accelerator backend is selected",
)
def test_consensus_accelerator_compute_does_not_change_cpu_output_placement():
    sequences = {"a": torch.ones(1, 2, 3), "b": torch.zeros(1, 2, 3)}
    pooled = {"a": torch.ones(1, 3), "b": torch.zeros(1, 3)}
    compute_device = encoder_helpers.comfy.model_management.get_torch_device()
    compute_dtype = encoder_helpers.comfy.model_management.intermediate_dtype()

    blended, blended_pooled = encoder_helpers.blend_text_vectors(
        sequences,
        {"blend_preset": "baseline"},
        pooled_tensors=pooled,
        device=compute_device,
        compute_dtype=compute_dtype,
    )

    assert blended.device == sequences["a"].device
    assert blended_pooled.device == pooled["a"].device


def test_contextual_weighting_does_not_scale_pooled_output():

    class Clip:

        @staticmethod
        def tokenize(text, **kwargs):
            return {"fake": [[(ord(char), 1.0) for char in text]]}

        @staticmethod
        def encode_from_tokens_scheduled(tokens):
            length = len(tokens["fake"][0])
            sequence = torch.ones(1, length, 2)
            pooled = torch.full((1, 2), 7.0)
            return [[sequence, {"pooled_output": pooled}]]

    conditioning = encoder_helpers.encode_embedding_classical_scaled_bias(Clip(), "(ab:2)c")
    sequence, metadata = conditioning[0]
    assert torch.equal(sequence[0, :2], torch.full((2, 2), 2.0))
    assert torch.equal(sequence[0, 2:], torch.ones(1, 2))
    assert torch.equal(metadata["pooled_output"], torch.full((1, 2), 7.0))


def test_contextual_weight_syntax_clean_text_matches_encoder_input():
    assert encoder_helpers.strip_contextual_weight_syntax("a (painting:-1) and ((light:2):0.5)") == "a painting and light"


def test_contextual_weight_syntax_preserves_backslash_escaped_parentheses():
    assert encoder_helpers.strip_contextual_weight_syntax(r"pop culture \(Overwatch\) and \(banana\)") == ("pop culture (Overwatch) and (banana)")


def test_advanced_visual_text_only_path_preserves_custom_system_prompt():

    class Clip:
        tokenized_text = None

        @classmethod
        def tokenize(cls, text, **kwargs):
            cls.tokenized_text = text
            return {"fake": [[(1, 1.0)]]}

        @staticmethod
        def encode_from_tokens_scheduled(tokens):
            return [[torch.ones(1, 1, 1), {}]]

    UC_AdvancedVisualConditioningEncode.execute(
        Clip(),
        prompt="subject",
        system_prompt="custom rules",
        vlm_resolution=384,
        image_inputs={},
    )

    assert Clip.tokenized_text.startswith("<|im_start|>user\n<|im_end|>\n<|im_start|>system\ncustom rules")
    assert "<|im_start|>user\nsubject<|im_end|>" in Clip.tokenized_text

    UC_AdvancedVisualConditioningEncode.execute(
        Clip(),
        prompt="subject",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={},
    )

    assert Clip.tokenized_text.startswith("<|im_start|>system\nDescribe the image")
    assert not Clip.tokenized_text.startswith("<|im_start|>user\n<|im_end|>")


def test_advanced_visual_image_only_path_uses_anti_stripping_template(monkeypatch):

    class Clip:
        tokenized_text = None

        @classmethod
        def tokenize(cls, text, **kwargs):
            cls.tokenized_text = text
            return {"fake": [[(1, 1.0)]]}

        @staticmethod
        def encode_from_tokens_scheduled(tokens):
            return [[torch.ones(1, 1, 1), {}]]

    monkeypatch.setattr(encoder_nodes, "prepare_vlm_image", lambda image, _resolution: image)

    UC_AdvancedVisualConditioningEncode.execute(
        Clip(),
        prompt="",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={"image_1": torch.ones(1, 2, 2, 3)},
    )

    assert Clip.tokenized_text.startswith("<|im_start|>user\n<|im_end|>\n<|im_start|>system\n<|im_end|>")
    assert "Describe the image by detailing" not in Clip.tokenized_text
    assert "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" in Clip.tokenized_text


def test_advanced_visual_semantic_anchor_numbers_unfused_inputs(monkeypatch):
    encoded_prompts = []

    def encode(_clip, prompt, **_kwargs):
        encoded_prompts.append(prompt)
        return [[torch.ones(1, 1, 1), {}]]

    monkeypatch.setattr(encoder_nodes, "prepare_vlm_image", lambda image, _resolution: image)
    monkeypatch.setattr(encoder_nodes, "encode_embedding_classical_scaled_bias", encode)

    UC_AdvancedVisualConditioningEncode.execute(
        object(),
        prompt="describe",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={
            "image_1": torch.zeros(1, 2, 2, 3),
            "image_2": torch.ones(1, 2, 2, 3),
        },
        semantic_anchor=True,
    )

    assert f"<Picture 1>: {encoder_nodes.VISION_BLOCK}" in encoded_prompts[0]
    assert f"<Picture 2>: {encoder_nodes.VISION_BLOCK}" in encoded_prompts[1]


def test_advanced_visual_semantic_anchor_is_disabled_by_default(monkeypatch):
    encoded_prompts = []

    def encode(_clip, prompt, **_kwargs):
        encoded_prompts.append(prompt)
        return [[torch.ones(1, 1, 1), {}]]

    monkeypatch.setattr(encoder_nodes, "prepare_vlm_image", lambda image, _resolution: image)
    monkeypatch.setattr(encoder_nodes, "encode_embedding_classical_scaled_bias", encode)

    UC_AdvancedVisualConditioningEncode.execute(
        object(),
        prompt="describe",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={"image_1": torch.ones(1, 2, 2, 3)},
    )

    assert "<Picture 1>:" not in encoded_prompts[0]


def test_advanced_visual_semantic_anchor_preserves_inline_image_numbers(monkeypatch):

    class Clip:
        cond_stage_model = object()
        tokenized_text = None

        @classmethod
        def tokenize(cls, text, **_kwargs):
            cls.tokenized_text = text
            return {"fake": [[(1, 1.0)]]}

        @staticmethod
        def encode_from_tokens_scheduled(_tokens):
            return [[torch.ones(1, 1, 1), {}]]

    monkeypatch.setattr(encoder_nodes, "prepare_vlm_image", lambda image, _resolution: image)

    UC_AdvancedVisualConditioningEncode.execute(
        Clip(),
        prompt="image_input_2 then image_input_1",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={
            "image_1": torch.zeros(1, 2, 2, 3),
            "image_2": torch.ones(1, 2, 2, 3),
        },
        semantic_anchor=True,
    )

    picture_two = f"<Picture 2>: {encoder_nodes.VISION_BLOCK}"
    picture_one = f"<Picture 1>: {encoder_nodes.VISION_BLOCK}"
    assert picture_two in Clip.tokenized_text, Clip.tokenized_text
    assert picture_one in Clip.tokenized_text, Clip.tokenized_text
    assert Clip.tokenized_text.index(picture_two) < Clip.tokenized_text.index(picture_one)


def test_numbered_image_placeholders_preserve_prompt_order_and_strip_invalid(caplog):
    prompt, numbers = encoder_helpers.prepare_image_placeholder_prompt(
        "first image_input_2 then IMAGE_INPUT_1 repeat image_input_2 missing image_input_3 image_input_fusion",
        image_count=2,
        fusion_active=False,
        context="test",
    )

    assert numbers == (2, 1, 2)
    assert prompt.count(encoder_helpers.VISION_BLOCK) == 3
    assert "image_input_" not in prompt.lower()
    assert "stripped unavailable or fusion-only" in caplog.text


def test_fusion_placeholder_uses_one_slot_and_strips_the_rest(caplog):
    prompt, numbers = encoder_helpers.prepare_image_placeholder_prompt(
        "ignored image_input_1 chosen image_input_fusion removed image_input_2",
        image_count=2,
        fusion_active=True,
        context="test",
    )

    assert numbers == ()
    assert prompt.count(encoder_helpers.VISION_BLOCK) == 1
    assert "image_input_" not in prompt.lower()
    assert "stripped 2 additional" in caplog.text


def test_fusion_placeholder_accepts_image_one_alias_and_logs_fallback(caplog):
    prompt, _ = encoder_helpers.prepare_image_placeholder_prompt(
        "near image_input_1 subject",
        image_count=3,
        fusion_active=True,
        context="test",
    )

    assert prompt == f"near {encoder_helpers.VISION_BLOCK} subject"
    assert "treating image_input_1 as image_input_fusion" in caplog.text


def test_canonical_and_compatibility_schema_flags():
    assert UC_AttentionBiasTextEncode.define_schema().is_experimental
    for name in (
        "UC_AdvancedVisualConditioningEncode",
        "UC_AdvancedVisualConditioningEncodeTokenFusion",
        "UC_MiniMaxH3MediaConfig",
        "UC_AdvancedVisConEncoder",
        "UC_AdvancedVisConEncoderTokenFusion",
        "UC_VisualConsensusConfiguration",
        "UC_TextConsensusBlendConfig",
        "UC_ConditioningConsensusBlend",
    ):
        node = getattr(encoder_nodes, name)
        assert not node.GET_SCHEMA().is_experimental, name
        assert not node.EXPERIMENTAL, name
    assert encoder_nodes.UC_AdvancedConsensusConfiguration.GET_SCHEMA().is_experimental
    assert encoder_nodes.UC_AdvancedConsensusConfiguration.EXPERIMENTAL
    assert not UC_AdvancedVisualConditioningEncode.define_schema().is_deprecated
    assert TextEncodeKrea2SystemEditScaledAdv.define_schema().is_deprecated
    assert UC_Krea2TokenAttentionWeight.define_schema().is_experimental
    assert TextEncodeKrea2SysEditScaledAdvAttn.define_schema().is_deprecated
    assert UC_Qwen3VLInputEmbeds.define_schema().is_deprecated
    assert not UC_VLMInputEmbeds.define_schema().is_deprecated
    assert not UC_MiniMaxH3MediaConfig.define_schema().is_deprecated
    for dep_name in (
        "UC_AdvMiniMaxH3ImageToVideoTemporalFusion",
        "UC_AdvMiniMaxH3ImageToVideoTemporalTokenFusion",
        "UC_AdvMiniMaxH3RefMediaImageToVideoTemporalFusion",
    ):
        dep_node = getattr(encoder_nodes, dep_name)
        assert dep_node.GET_SCHEMA().is_deprecated, dep_name
        assert dep_node.DEPRECATED, dep_name
        assert not dep_node.GET_SCHEMA().is_experimental, dep_name
        assert not dep_node.EXPERIMENTAL, dep_name


def test_visual_fusion_encoder_formula_defaults_are_blank():
    for node in (
        encoder_nodes.UC_AdvancedVisualConditioningEncode,
        encoder_nodes.UC_Krea2TokenAttentionWeight,
    ):
        inputs = {value.id: value for value in node.define_schema().inputs}
        assert inputs["formula"].default == ""
        assert inspect.signature(node.execute).parameters["formula"].default == ""

    schema = encoder_nodes.UC_AdvancedVisualConditioningEncode.define_schema()
    assert [value.id for value in schema.inputs][-4:] == [
        "semantic_anchor",
        "image_inputs",
        "fusion_method",
        "moss_edit_format",
    ]
    assert {value.id: value for value in schema.inputs}["semantic_anchor"].default is False
    assert list(inspect.signature(encoder_nodes.UC_AdvancedVisualConditioningEncode.execute).parameters)[-2:] == ["fusion_method", "moss_edit_format"]


def test_temporal_fusion_encodes_multiple_references_with_ref_image_size_none_and_media_config():
    clip = _MiniMaxH3TestClip()
    ref1 = torch.zeros(1, 64, 64, 3)
    ref2 = torch.ones(1, 64, 64, 3)
    media_config = encoder_helpers.build_minimax_h3_media_config(None)
    out = encoder_nodes.UC_AdvMiniMaxH3ImageToVideoTemporalFusion.execute(
        clip=clip,
        vae=None,
        prompt="two references test",
        width=64,
        height=64,
        length=22,
        reference_images={
            "reference_image_1": ref1,
            "reference_image_2": ref2
        },
        ref_image_size="none",
        media_config=media_config,
        enable_caching="disabled",
    )
    conditioning, latent = out.args
    assert len(conditioning) == 1
    assert conditioning[0][0].shape[0] == 1
    images_tokenized = [call.get("images") for call in clip.tokenize_calls if call.get("images") is not None]
    assert any(len(imgs) == 2 for imgs in images_tokenized)


def test_build_context_attention_bias_raw_tokens_and_ranges():
    import math
    cond_tensor = torch.zeros((1, 10, 64))

    # 1. Neutral strength returns None
    assert encoder_helpers.build_context_attention_bias(None, cond_tensor, image_strength=1.0) is None

    # 2. Visual ranges fallback
    bias = encoder_helpers.build_context_attention_bias(None, cond_tensor, image_strength=2.0, visual_ranges={"a": (2, 6)})
    assert bias is not None
    assert bias.shape == (1, 10)
    expected_weight = math.log(2.0)
    assert torch.allclose(bias[:, :2], torch.zeros(1, 2))
    assert torch.allclose(bias[:, 2:6], torch.full((1, 4), expected_weight))
    assert torch.allclose(bias[:, 6:], torch.zeros(1, 4))

    # 3. Suppressed strength (0.5)
    bias_half = encoder_helpers.build_context_attention_bias(None, cond_tensor, image_strength=0.5, visual_ranges={"a": (2, 6)})
    assert torch.allclose(bias_half[:, 2:6], torch.full((1, 4), math.log(0.5)))

    # 4. Zero strength (-100.0)
    bias_zero = encoder_helpers.build_context_attention_bias(None, cond_tensor, image_strength=0.0, visual_ranges={"a": (2, 6)})
    assert torch.allclose(bias_zero[:, 2:6], torch.full((1, 4), -100.0))


def test_advanced_visual_conditioning_encode_image_strength_schema_and_metadata(monkeypatch):
    schema = encoder_nodes.UC_AdvancedVisualConditioningEncode.define_schema()
    inputs = {v.id: v for v in schema.inputs}
    assert "image_strength" in inputs
    assert inputs["image_strength"].default == 1.0
    assert inputs["image_strength"].min == 0.0
    assert inputs["image_strength"].max == 100.0

    consensus_schema = encoder_nodes.UC_AdvancedVisConEncoder.define_schema()
    consensus_inputs = {v.id: v for v in consensus_schema.inputs}
    assert "image_strength" in consensus_inputs
    assert consensus_inputs["image_strength"].default == 1.0

    # Test execution with image_strength attaching context_attention_bias
    monkeypatch.setattr(encoder_nodes, "find_visual_token_range", lambda *_args, **_kwargs: (1, 4))

    class _DummyClip:

        def tokenize(self, text, **kwargs):
            return {"qwen_vl": [[(1, None), (151655, None), (151655, None), (151655, None), (5, None)]]}

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros(1, 5, 16), {}]]

    clip = _DummyClip()
    image = torch.ones(1, 64, 64, 3)

    # image_strength=1.0: no context_attention_bias
    out_neutral = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=clip,
        prompt="photo <Picture 1>",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={"image1": image},
        image_strength=1.0,
    )
    assert "context_attention_bias" not in out_neutral.args[0][0][1]

    # image_strength=2.0: context_attention_bias present
    out_boost = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=clip,
        prompt="photo <Picture 1>",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={"image1": image},
        image_strength=2.0,
    )
    cond = out_boost.args[0]
    meta = cond[0][1]
    assert "context_attention_bias" in meta
    bias = meta["context_attention_bias"]
    assert torch.is_tensor(bias)
    assert bias.shape == (1, 5)


def test_advanced_visual_conditioning_outputs_latent():
    schema = encoder_nodes.UC_AdvancedVisualConditioningEncode.define_schema()
    assert len(schema.outputs) == 2
    assert schema.outputs[0].display_name == "conditioning"
    assert schema.outputs[1].display_name == "latent"

    class MockVae:

        @staticmethod
        def encode(samples):
            return {"samples": torch.zeros(1, 4, samples.shape[1] // 8, samples.shape[2] // 8)}

    class DummyClip:

        @staticmethod
        def tokenize(prompt, **_kwargs):
            return {"t5": [[(1, 1.0)]]}

        @staticmethod
        def encode_from_tokens_scheduled(_tokens):
            return [[torch.ones(1, 1, 64), {}]]

    # Without VAE, latent is None
    out_no_vae = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=DummyClip(),
        prompt="test",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={},
    )
    assert out_no_vae.args[1] is None

    # With VAE and image, latent is returned
    img = torch.zeros(1, 64, 64, 3)
    out_with_vae = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=DummyClip(),
        prompt="test",
        system_prompt="",
        vlm_resolution=384,
        image_inputs={"image_1": img},
        ref_latent_mode="single",
        vae=MockVae(),
    )
    latent = out_with_vae.args[1]
    assert isinstance(latent, dict)
    assert "samples" in latent
    assert torch.is_tensor(latent["samples"])


def test_minimax_h3_continuation_anchor_prefix_single_injection(monkeypatch):

    class MockVAE:

        @staticmethod
        def encode(frames):
            t_lat = 2 + max(0, (frames.shape[0] - 5) // 17) * 5
            return torch.zeros(1, 24, t_lat, frames.shape[1] // 16, frames.shape[2] // 16)

    tail = torch.zeros(5, 32, 64, 3)
    cont_media = {"format_version": 1, "frame_rate": 24, "frames": tail, "media_type": "video only", "video_merge_mode": "replace"}
    ref_img = torch.zeros(1, 32, 64, 3)
    fusion_img = torch.ones(1, 32, 64, 3)
    vf_cfg = {"visual_fusion_method": "spatial-checkerboard", "visual_block_size": 2, "dither_ratio": 0.5, "seed": 0, "visual_encoder_path": "grid-deepstack"}

    # conds_fusion end-to-end
    clip_cf = _MiniMaxH3TestClip()
    cond_cf, _ = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip_cf,
        MockVAE(),
        "walk",
        64,
        32,
        22,
        reference_images={
            "reference_image_1": ref_img
        },
        fusion_images={
            "fusion_image_1": fusion_img
        },
        visual_fusion_config=vf_cfg,
        fusion_method="conds_fusion",
        continuation_media=cont_media,
        ref_image_size="match",
        vlm_resolution=0,
        vlm_video_resolution=0,
        enable_caching="disabled",
    ).args
    entries_cf = clip_cf.encoded_tokens[0]["qwen3vl_32b"][0]
    anchor_cf = "".join(e[0] for e in entries_cf if isinstance(e[0], str))
    assert anchor_cf.count("For the target video, at 00.00s into the target video,") == 1
    assert "<Picture 2> is fully referenced." in anchor_cf
    expected_len = len(encoder_helpers._minimax_h3_text_entries(clip_cf, encoder_helpers.minimax_h3_continuation_anchor_prefix(0, 2) + "walk"))
    assert cond_cf[0][1]["uc_minimax_h3_vlm_layout"]["prompt_start"] == cond_cf[0][0].shape[1] - expected_len

    # token_fusion token-capture check
    captured = {}
    clip_tf = _MiniMaxH3TestClip()

    def _capture_slots(_clip, canonical_tokens, slot_sources, *_a, **_kw):
        captured["canonical"] = canonical_tokens
        captured["alternatives"] = slot_sources[0][1]
        return _clip.encode_from_tokens_scheduled(canonical_tokens)

    monkeypatch.setattr(encoder_helpers, "encode_token_fused_visual_slots", _capture_slots)
    cond_tf, _ = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip_tf,
        MockVAE(),
        "walk",
        64,
        32,
        22,
        reference_images={
            "reference_image_1": ref_img
        },
        fusion_images={
            "fusion_image_1": fusion_img
        },
        visual_fusion_config=vf_cfg,
        fusion_method="token_fusion",
        continuation_media=cont_media,
        ref_image_size="match",
        vlm_resolution=0,
        vlm_video_resolution=0,
        enable_caching="disabled",
    ).args
    for tok_dict in (captured["canonical"], *captured["alternatives"]):
        txt = "".join(e[0] for e in tok_dict["qwen3vl_32b"][0] if isinstance(e[0], str))
        assert txt.count("For the target video, at 00.00s into the target video,") == 1
        assert "<Picture 2> is fully referenced." in txt
    assert cond_tf[0][1]["uc_minimax_h3_vlm_layout"]["prompt_start"] == cond_tf[0][0].shape[1] - expected_len


def test_minimax_h3_continuation_audio_only_latent_trim_and_media_tag(monkeypatch):
    import comfy.nested_tensor

    class MockVAE:

        @staticmethod
        def encode(frames):
            t_lat = 2 + max(0, (frames.shape[0] - 5) // 17) * 5
            return torch.zeros(1, 24, t_lat, frames.shape[1] // 16, frames.shape[2] // 16)

    class MockAudioVAE:
        audio_sample_rate = 32000
        downscale_ratio = 800

        def __init__(self):
            self.recorded = []

        def encode(self, samples):
            self.recorded.append(int(samples.shape[1]))
            return torch.zeros(1, 32, 2, max(1, samples.shape[1] // 800))

    # 1. "audio only" continuation allows first_frame and scales raw cont_audio sample rate (48kHz -> 32kHz)
    cont_audio_48k = {"waveform": torch.ones(1, 2, 48000), "sample_rate": 48000}
    cont_audio_only = {"format_version": 1, "frame_rate": 24, "frames": torch.zeros(5, 32, 64, 3), "audio": cont_audio_48k, "media_type": "audio only", "tail_frames": 22}
    track_32k = {"waveform": torch.ones(1, 2, 64000), "sample_rate": 32000}
    audio_vae = MockAudioVAE()
    clip = _MiniMaxH3TestClip()
    cond, _ = UC_AdvancedMiniMaxH3ImageToVideo.execute(
        clip,
        MockVAE(),
        "speak",
        64,
        32,
        22,
        first_frame=torch.zeros(1, 32, 64, 3),
        audio=track_32k,
        audio_vae=audio_vae,
        continuation_media=cont_audio_only,
        audio_merge_mode="replace",
        ref_image_size="match",
        vlm_resolution=0,
        enable_caching="disabled",
    ).args
    assert any(kf["resolved_frame_index"] == 0 and "latent" in kf for kf in cond[0][1]["minimax_keyframes"])
    assert audio_vae.recorded[0] == 32000  # 64000 - round(48000 * 32000 / 48000)

    # 2. Latent-saved continuation trims overlap audio only when media_type != "video only"
    lat_v = torch.zeros(1, 24, 7, 2, 4)
    lat_a = torch.zeros(1, 32, 2, 40)
    latent_cont = {"samples": comfy.nested_tensor.NestedTensor((lat_v, lat_a))}
    item_base = {
        "clip": _MiniMaxH3TestClip(),
        "vae": MockVAE(),
        "audio_vae": MockAudioVAE(),
        "prompt": "",
        "width": 64,
        "height": 32,
        "length": 22,
        "audio": track_32k,
        "audio_merge_mode": "replace",
    }
    with encoder_helpers.H3EncoderCache("disabled") as cache:
        res_va = encoder_helpers._minimax_h3_stage0_prepare(dict(item_base, continuation_media={"latent": latent_cont, "media_type": "video+audio", "tail_frames": 22}), cache)
        res_vo = encoder_helpers._minimax_h3_stage0_prepare(dict(item_base, continuation_media={"latent": latent_cont, "media_type": "video only", "tail_frames": 22}), cache)
    assert res_va["active_audio_tracks"][0]["waveform"].shape[-1] < 64000
    assert res_vo["active_audio_tracks"][0]["waveform"].shape[-1] == 64000

    # 3. Empty prompt + media_config emits standard pad token instead of [[]]
    empty_tokens = encoder_helpers.tokenize_minimax_h3_media_prompt(_MiniMaxH3TestClip(), "", [], (), "0.0s", encoder_helpers.MINIMAX_H3_MEDIA_STRUCTURE)
    assert len(empty_tokens["qwen3vl_32b"][0]) == 1

    # 4. Pixel continuation tail passes media="video" to cache.encode_vae
    seen_media = []
    orig_encode_vae = encoder_helpers.H3EncoderCache.encode_vae

    def spy_encode_vae(self, vae, samples, media="image"):
        seen_media.append((samples.shape[0], media))
        return orig_encode_vae(self, vae, samples, media=media)

    monkeypatch.setattr(encoder_helpers.H3EncoderCache, "encode_vae", spy_encode_vae)
    tail_cont = {"format_version": 1, "frame_rate": 24, "frames": torch.zeros(5, 32, 64, 3), "media_type": "video only"}
    UC_AdvancedMiniMaxH3ImageToVideo.execute(_MiniMaxH3TestClip(), MockVAE(), "go", 64, 32, 22, continuation_media=tail_cont, vlm_resolution=0, enable_caching="disabled")
    assert (5, "video") in seen_media


def test_h3_encoder_cache_multi_clip_identity_and_scheduled_hooks(tmp_path, monkeypatch):
    from utils_collection_encoder_test.helpers import minimax_h3_cache_helpers as cache_helpers

    monkeypatch.setattr(cache_helpers.folder_paths, "get_temp_directory", lambda: str(tmp_path))

    class FakeKeyframe:

        def __init__(self, strength, start_percent, guarantee_steps=1):
            self.strength = strength
            self.start_percent = start_percent
            self.guarantee_steps = guarantee_steps

    class FakeHook:

        def __init__(self, ref, strength):
            self.hook_ref = ref
            self.hook_type = "weight"
            self.hook_scope = "all"
            self._strength_clip = strength
            self.strength = strength
            self.hook_keyframe = types.SimpleNamespace(keyframes=[FakeKeyframe(strength, 0.0)])

    class FakeHookGroup:

        def __init__(self, hooks):
            self.hooks = hooks

        def get_hooks_for_clip_schedule(self):
            return [((0.0, 1.0), [(hook, hook.hook_keyframe.keyframes[0]) for hook in self.hooks])]

    class SharedModelClip:

        def __init__(self, cond_stage_model, tag, forced_hooks=None):
            self.cond_stage_model = cond_stage_model
            self.tokenizer = cond_stage_model
            self.layer_idx = None
            self.tokenizer_options = {}
            self.use_clip_schedule = forced_hooks is not None
            self.apply_hooks_to_conds = True
            self.patcher = types.SimpleNamespace(
                patches_uuid=tag,
                forced_hooks=forced_hooks,
                object_patches={},
                additional_models={},
            )

        def add_hooks_to_dict(self, meta):
            return meta

    shared_model = types.SimpleNamespace(
        enable_attention_masks=False,
        layer="last",
        layer_idx=None,
        layer_norm_hidden_state=True,
        zero_out_masked=False,
        return_projected_pooled=False,
        return_attention_masks=False,
    )
    hook_a = FakeHook("lora_a", 0.5)
    clip_a = SharedModelClip(shared_model, "patch_a", forced_hooks=FakeHookGroup([hook_a]))
    clip_b = SharedModelClip(shared_model, "patch_b", forced_hooks=None)
    computed = []
    with cache_helpers.H3EncoderCache("all") as cache:
        clip_a = cache.prepare_clip(clip_a)
        clip_b = cache.prepare_clip(clip_b)
        out_a = cache.encode_scheduled(clip_a, {"q": [[(1, 1.0)]]}, "grid-deepstack", lambda: (computed.append("a"), [[torch.full((1, 2), 1.0), {}]])[1])
        out_b = cache.encode_scheduled(clip_b, {"q": [[(1, 1.0)]]}, "grid-deepstack", lambda: (computed.append("b"), [[torch.full((1, 2), 2.0), {}]])[1])
        assert computed == ["a", "b"]
        assert float(out_a[0][0].mean()) == 1.0
        assert float(out_b[0][0].mean()) == 2.0
        assert cache.misses["encoded_section"] == 2
        direct_calls = []
        cache.encode_preprocessed(shared_model, torch.zeros(1, 2, 2), None, 2, [], "grid-deepstack", None, lambda: (direct_calls.append(1), (torch.zeros(1, 2, 2), {}))[1])
        assert direct_calls == [1]


def test_advanced_visual_conditioning_moss_image_edit_formats_and_tooltips(monkeypatch):
    schema = encoder_nodes.UC_AdvancedVisualConditioningEncode.define_schema()
    assert isinstance(schema.description, str) and schema.description.strip()
    inputs = {inp.id: inp for inp in schema.inputs}
    assert "moss_edit_format" in inputs
    assert schema.inputs[-1].id == "moss_edit_format"
    assert inputs["moss_edit_format"].default == "auto"
    for inp in schema.inputs:
        assert isinstance(inp.tooltip, str) and inp.tooltip.strip(), f"missing tooltip on input {inp.id}"
    autogrow_child = inputs["image_inputs"].template.input
    assert isinstance(autogrow_child.tooltip, str) and autogrow_child.tooltip.strip()
    for out in schema.outputs:
        assert isinstance(out.tooltip, str) and out.tooltip.strip(), f"missing tooltip on output {out.id}"

    monkeypatch.setattr(encoder_nodes, "find_visual_token_range", lambda *_args, **_kwargs: (1, 4))

    MOSSImageTokenizer = type("MOSSImageTokenizer", (), {"__module__": "comfy.text_encoders.moss_image"})
    MOSSImageTEModel = type("MOSSImageTEModel", (), {"__module__": "comfy.text_encoders.moss_image"})

    class _MockMossClip:

        def __init__(self):
            self.tokenizer = MOSSImageTokenizer()
            self.cond_stage_model = MOSSImageTEModel()
            self.tokenize_calls = []

        def tokenize(self, text, **kwargs):
            self.tokenize_calls.append((text, kwargs.get("images")))
            return {"moss_image": [[(1, None), (151655, None), (151655, None), (151655, None), (5, None)]]}

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros(1, 5, 16), {}]]

    class _MockVae:

        def __init__(self):
            self.encode_calls = 0

        def encode(self, samples):
            self.encode_calls += 1
            return torch.full((samples.shape[0], 4, max(1, samples.shape[1] // 8), max(1, samples.shape[2] // 8)), float(self.encode_calls))

    image1 = torch.ones(1, 64, 64, 3)
    image2 = torch.full((1, 64, 64, 3), 0.5)
    images = {"image1": image1, "image2": image2}
    expected_prefix = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>Picture 2: <|vision_start|><|image_pad|><|vision_end|>"

    # 1. ai-toolkit with 2 images, vae, ref_latent_mode="off", image_strength=1.5
    clip = _MockMossClip()
    vae = _MockVae()
    out_aitk = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=clip,
        prompt="make the sky gold",
        system_prompt="",
        vlm_resolution=384,
        ref_latent_mode="off",
        vae=vae,
        image_strength=1.5,
        image_inputs=images,
        moss_edit_format="ai-toolkit",
    )
    prompt_aitk, vision_imgs_aitk = clip.tokenize_calls[-1]
    assert f"<|im_start|>user\n{expected_prefix}" in prompt_aitk
    assert "<Picture 1>" not in prompt_aitk
    assert vision_imgs_aitk is not None and len(vision_imgs_aitk) == 2
    meta_aitk = out_aitk.args[0][0][1]
    assert len(meta_aitk["reference_latents"]) == 2
    assert meta_aitk["reference_latents_method"] == "index_timestep_zero_isolated"
    assert "context_attention_bias" in meta_aitk and torch.is_tensor(meta_aitk["context_attention_bias"])
    assert out_aitk.args[1] is not None

    # 2. ai-toolkit (kv_cache off)
    clip = _MockMossClip()
    vae = _MockVae()
    out_kv_off = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=clip,
        prompt="make the sky gold",
        system_prompt="",
        vlm_resolution=384,
        ref_latent_mode="off",
        vae=vae,
        image_strength=1.0,
        image_inputs=images,
        moss_edit_format="ai-toolkit (kv_cache off)",
    )
    prompt_kv_off, vision_imgs_kv_off = clip.tokenize_calls[-1]
    assert f"<|im_start|>user\n{expected_prefix}" in prompt_kv_off
    assert vision_imgs_kv_off is not None and len(vision_imgs_kv_off) == 2
    meta_kv_off = out_kv_off.args[0][0][1]
    assert len(meta_kv_off["reference_latents"]) == 2
    assert meta_kv_off["reference_latents_method"] == "index_timestep_zero"

    # 3a. Moss-Image-Edit with vae skips vision tokens and sets text_start method
    clip = _MockMossClip()
    vae = _MockVae()
    out_moss_edit = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=clip,
        prompt="make the sky gold",
        system_prompt="",
        vlm_resolution=384,
        ref_latent_mode="off",
        vae=vae,
        image_strength=1.0,
        image_inputs=images,
        moss_edit_format="Moss-Image-Edit",
    )
    prompt_moss_edit, vision_imgs_moss_edit = clip.tokenize_calls[-1]
    assert vision_imgs_moss_edit is None
    assert "Picture 1:" not in prompt_moss_edit
    assert "<|image_pad|>" not in prompt_moss_edit
    meta_moss_edit = out_moss_edit.args[0][0][1]
    assert len(meta_moss_edit["reference_latents"]) == 2
    assert meta_moss_edit["reference_latents_method"] == "index_timestep_zero_text_start"
    assert "context_attention_bias" not in meta_moss_edit

    # 3b. Moss-Image-Edit with vae=None falls back to vision tokens
    clip = _MockMossClip()
    out_moss_no_vae = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=clip,
        prompt="make the sky gold",
        system_prompt="",
        vlm_resolution=384,
        ref_latent_mode="off",
        vae=None,
        image_strength=1.0,
        image_inputs=images,
        moss_edit_format="Moss-Image-Edit",
    )
    prompt_moss_no_vae, vision_imgs_moss_no_vae = clip.tokenize_calls[-1]
    assert f"<|im_start|>user\n{expected_prefix}" in prompt_moss_no_vae
    assert vision_imgs_moss_no_vae is not None and len(vision_imgs_moss_no_vae) == 2
    meta_moss_no_vae = out_moss_no_vae.args[0][0][1]
    assert "reference_latents" not in meta_moss_no_vae

    # 4. image_strength == 0.0 on ai-toolkit with vae skips vision cleanly with no bias
    clip = _MockMossClip()
    vae = _MockVae()
    out_zero = encoder_nodes.UC_AdvancedVisualConditioningEncode.execute(
        clip=clip,
        prompt="make the sky gold",
        system_prompt="",
        vlm_resolution=384,
        ref_latent_mode="off",
        vae=vae,
        image_strength=0.0,
        image_inputs=images,
        moss_edit_format="ai-toolkit",
    )
    prompt_zero, vision_imgs_zero = clip.tokenize_calls[-1]
    assert vision_imgs_zero is None
    assert "Picture 1:" not in prompt_zero
    assert "<|image_pad|>" not in prompt_zero
    meta_zero = out_zero.args[0][0][1]
    assert "context_attention_bias" not in meta_zero
    assert len(meta_zero["reference_latents"]) == 2
    assert meta_zero["reference_latents_method"] == "index_timestep_zero_isolated"

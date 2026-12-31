import ast
import inspect
import pathlib
import subprocess
import sys
import types

import pytest
import torch

CUSTOM_NODE_ROOT = pathlib.Path(__file__).parents[1]
PACKAGE_NAME = "utils_collection_textgen_test"
package = types.ModuleType(PACKAGE_NAME)
package.__path__ = [str(CUSTOM_NODE_ROOT)]
sys.modules.setdefault(PACKAGE_NAME, package)

import comfy.model_state  # noqa: E402
from comfy.cli_args import args as cli_args

prior_cpu = cli_args.cpu
cli_args.cpu = True
try:
    from utils_collection_textgen_test.helpers import textgen_helpers
    from utils_collection_textgen_test.nodes import textgen_nodes
finally:
    cli_args.cpu = prior_cpu


def _images():
    return {"a": torch.tensor([[[[0.2, 0.5, 0.8]]]], dtype=torch.float32), "b": torch.tensor([[[[0.6, 0.4, 0.1]]]], dtype=torch.float32), "image_input_1": torch.tensor([[[[0.2, 0.5, 0.8]]]], dtype=torch.float32)}


def test_textgen_formula_preserves_arithmetic_aliases_and_clamping():
    images = _images()
    arithmetic = textgen_nodes.evaluate_formula("-a + (b * 2) ** 1 / 2", images)
    named = textgen_nodes.evaluate_formula("(image_input_1 + b) / 2", images)

    assert arithmetic.dtype == images["a"].dtype
    assert arithmetic.shape == images["a"].shape
    assert torch.allclose(arithmetic, torch.clamp(-images["a"] + images["b"], 0.0, 1.0))
    assert torch.allclose(named, (images["a"] + images["b"]) / 2)
    assert textgen_nodes.evaluate_formula("a * 10", images).max().item() == 1.0


def test_textgen_formula_preserves_named_tensor_functions():
    images = _images()
    result = textgen_nodes.evaluate_formula("clamp(max(abs(a - b), min(a, b)), 0.1, 0.6)", images)
    expected = torch.clamp(torch.maximum(torch.abs(images["a"] - images["b"]), torch.minimum(images["a"], images["b"])), 0.1, 0.6)
    assert torch.allclose(result, expected)


@pytest.mark.parametrize("expression", ["unknown + a", "a.__class__", "a.mean()", "a[0]", "sum([a])", "clamp(a, min=0.0, max=1.0)", "a if True else b"])
def test_textgen_formula_rejects_unsupported_expression_elements(expression):
    with pytest.raises(RuntimeError, match="Error evaluating textgen visual math expression"):
        textgen_nodes.evaluate_formula(expression, _images())


@pytest.mark.parametrize("expression", ["a +", "a / 0"])
def test_textgen_formula_rejects_invalid_or_nonfinite_results(expression):
    with pytest.raises(RuntimeError, match="Error evaluating textgen visual math expression"):
        textgen_nodes.evaluate_formula(expression, _images())


def test_global_and_inline_formula_routes_evaluate_their_image_expressions(monkeypatch):

    class Clip:
        tokenizer = types.SimpleNamespace(clip_name="qwen3vl_4b")

        @staticmethod
        def tokenize(_prompt, **_kwargs):
            return {"qwen": [[(1, 1.0)]]}

        @staticmethod
        def generate(_tokens, **_kwargs):
            return [7]

        @staticmethod
        def decode(_tokens, **_kwargs):
            return "decoded"

    calls = []
    real_evaluate = textgen_nodes.evaluate_formula

    def record(expression, images):
        calls.append((expression, set(images)))
        return real_evaluate(expression, images)

    monkeypatch.setattr(textgen_nodes, "evaluate_formula", record)
    images = {"image_0": torch.full((1, 2, 2, 3), 0.2), "image_1": torch.full((1, 2, 2, 3), 0.3)}

    global_result = textgen_nodes.UC_TextGenerate.execute(Clip(), "describe", "", 0, 12, {"sampling_mode": "off"}, formula="a + b", image_inputs=images)
    inline_result = textgen_nodes.UC_TextGenerate.execute(Clip(), "compare |a + b|", "", 0, 12, {"sampling_mode": "off"}, image_inputs=images)

    assert global_result.args[:3] == inline_result.args[:3] == (["decoded"], [0], [""])
    assert calls == [("a + b", {"image_input_1", "image_input_2", "a", "b"}), ("a + b", {"image_input_1", "image_input_2", "a", "b"})]


def test_text_generate_schema_has_no_obsolete_blend_config():
    input_ids = [value.id for value in textgen_nodes.UC_TextGenerate.define_schema().inputs]
    assert "blend_config" not in input_ids
    assert "model_type" not in input_ids
    assert "image_inputs" in input_ids
    assert "blend_config" not in inspect.signature(textgen_nodes.UC_TextGenerate.execute).parameters
    assert "model_type" not in inspect.signature(textgen_nodes.UC_TextGenerate.execute).parameters
    assert not hasattr(textgen_nodes, "BlendConfig")
    assert not hasattr(textgen_nodes, "evaluate_image_consensus_blend")


def test_text_generate_schema_uses_shared_numeric_vlm_resolution_contract():
    inputs = {value.id: value for value in textgen_nodes.UC_TextGenerate.define_schema().inputs}
    resolution = inputs["vlm_resolution"]
    video_resolution = inputs["vlm_video_resolution"]

    assert resolution.io_type == "INT"
    assert resolution.default == 384
    assert resolution.min == 0
    assert resolution.max == 4096
    assert resolution.step == 32
    assert video_resolution.io_type == "INT"
    assert video_resolution.default == 384
    assert video_resolution.min == 0
    assert video_resolution.max == 4096
    assert video_resolution.step == 32


def test_text_generate_appends_optional_visual_fusion_config():
    inputs = textgen_nodes.UC_TextGenerate.define_schema().inputs
    assert "visual_fusion_config" in {value.id for value in inputs}
    assert "visual_fusion_config" in inspect.signature(textgen_nodes.UC_TextGenerate.execute).parameters


def test_text_generate_schema_exposes_token_fusion_capability():
    schema = textgen_nodes.UC_TextGenerate.define_schema()
    assert schema.display_name == "Text Generate (TokenFusion)"
    assert "visual_fusion_config" in [value.id for value in schema.inputs]
    assert [output.id for output in textgen_nodes.UC_TextGenerate.define_schema().outputs] == ["generated_text", "seed", "thinking", "model_state"]


def test_text_generate_schema_accepts_video_components_outputs():
    schema_inputs = textgen_nodes.UC_TextGenerate.define_schema().inputs
    inputs = {value.id: value for value in schema_inputs}

    assert inputs["video"].io_type == "IMAGE"
    assert inputs["video"].optional is True
    assert inputs["video_fps"].io_type == "FLOAT"
    assert inputs["video_fps"].default == 24.0
    assert inputs["sample_fps"].io_type == "FLOAT"
    assert inputs["sample_fps"].default == 2.0
    assert inputs["sample_fps"].max == 1000.0
    assert {"videos", "audios"} <= set(inputs)
    signature = inspect.signature(textgen_nodes.UC_TextGenerate.execute).parameters
    assert {"video", "video_fps", "sample_fps", "videos", "audios"} <= set(signature)
    assert [v.id for v in schema_inputs[-5:]] == ["max_thinking_tokens", "kv_cache_capacity", "videos", "audios", "image_inputs"]
    for group_id, prefix in (("videos", "video"), ("audios", "audio"), ("image_inputs", "image")):
        group = inputs[group_id]
        assert group.optional is True
        assert group.template.min == 0
        assert group.template.input.optional is False
        assert group.template.input.id == prefix
        assert group.template.names == [f"{prefix}_{i}" for i in range(1, 101)]


def test_qwen3vl_video_sampling_uses_source_fps_and_target_sample_fps(monkeypatch):
    video = torch.arange(24, dtype=torch.float32).view(24, 1, 1, 1).expand(24, 2, 2, 3)
    prepared = []

    def prepare(frame, resolution):
        prepared.append((int(frame[0, 0, 0, 0]), resolution))
        return frame

    monkeypatch.setattr(textgen_helpers, "prepare_vlm_image", prepare)
    frames, indices = textgen_helpers.prepare_qwen3vl_video_frames(video, 384, video_fps=24.0, sample_fps=2.0)

    assert indices == [0, 12]
    assert prepared == [(0, 384), (12, 384)]
    assert frames.shape == (2, 2, 2, 3)


def test_qwen3vl_video_sampling_repeat_pads_odd_sample_count(monkeypatch):
    video = torch.arange(24, dtype=torch.float32).view(24, 1, 1, 1).expand(24, 2, 2, 3)
    monkeypatch.setattr(textgen_helpers, "prepare_vlm_image", lambda frame, _resolution: frame)

    frames, indices = textgen_helpers.prepare_qwen3vl_video_frames(video, 0, video_fps=24.0, sample_fps=5.0)

    assert indices == [0, 5, 10, 14, 19, 19]
    assert frames.shape[0] == 6
    assert torch.equal(frames[-1], frames[-2])


def test_qwen3vl_video_sampling_repeat_pads_single_frame(monkeypatch):
    video = torch.ones((1, 2, 2, 3))
    monkeypatch.setattr(textgen_helpers, "prepare_vlm_image", lambda frame, _resolution: frame)

    frames, indices = textgen_helpers.prepare_qwen3vl_video_frames(video, 0, video_fps=24.0, sample_fps=2.0)

    assert indices == [0, 0]
    assert frames.shape[0] == 2
    assert torch.equal(frames[0], frames[1])


def test_qwen3vl_video_sampling_flattens_image_tensor_lists_in_order(monkeypatch):
    first = torch.tensor([0.0, 1.0]).view(2, 1, 1, 1).expand(2, 2, 2, 3)
    second = torch.tensor([2.0]).view(1, 1, 1, 1).expand(1, 2, 2, 3)
    monkeypatch.setattr(textgen_helpers, "prepare_vlm_image", lambda frame, _resolution: frame)

    frames, indices = textgen_helpers.prepare_qwen3vl_video_frames([first, second], 0, video_fps=3.0, sample_fps=3.0)

    assert indices == [0, 1, 2, 2]
    assert frames[:, 0, 0, 0].tolist() == [0.0, 1.0, 2.0, 2.0]


@pytest.mark.parametrize("video_fps,sample_fps", [(0.0, 2.0), (24.0, 0.0), (float("nan"), 2.0), (24.0, True)])
def test_qwen3vl_video_sampling_rejects_invalid_rates(video_fps, sample_fps):
    with pytest.raises(ValueError, match="finite value greater than zero"):
        textgen_helpers.prepare_qwen3vl_video_frames(torch.zeros((4, 2, 2, 3)), 0, video_fps=video_fps, sample_fps=sample_fps)


@pytest.mark.parametrize("video", [[], torch.zeros((0, 2, 2, 3)), torch.zeros((2, 2, 2, 4))])
def test_qwen3vl_video_sampling_rejects_invalid_frame_batches(video):
    with pytest.raises(ValueError, match="video requires"):
        textgen_helpers.prepare_qwen3vl_video_frames(video, 0, video_fps=24.0, sample_fps=2.0)


def test_qwen3vl_video_prompt_matches_timestamped_video_token_contract():
    prompt = textgen_helpers.qwen3vl_video_prompt([0, 12, 19, 19], video_fps=24.0)

    assert prompt == ("Video 1: <0.2 seconds><|vision_start|><|video_pad|><|vision_end|><0.8 seconds><|vision_start|><|video_pad|><|vision_end|>")
    assert "\n" not in prompt
    assert "<Video" not in prompt


def test_qwen3vl_video_preprocessing_bounds_vram_to_one_temporal_pair():
    calls = []

    class Transformer:

        @staticmethod
        def visual(_flatten, grid):
            calls.append(grid.clone())
            token_count = int(grid[0, 0] * grid[0, 1] * grid[0, 2] // 4)
            values = torch.arange(token_count, dtype=torch.float32).view(token_count, 1)
            return values, [values + 100]

    model = types.SimpleNamespace(transformer=Transformer())
    frames = torch.zeros((4, 32, 32, 3))
    blocks = [textgen_helpers._preprocess_qwen3vl_video_pair(model, torch.device("cpu"), frames[index:index + 2]) for index in range(0, frames.shape[0], 2)]

    assert len(calls) == 2
    assert [grid.tolist() for grid in calls] == [[[1, 4, 4]], [[1, 4, 4]]]
    assert len(blocks) == 2


def test_text_generate_routes_video_and_images_through_qwen3vl_video_generation(monkeypatch):
    captured = {}
    frames = torch.zeros((2, 4, 4, 3))
    image = torch.ones((1, 4, 4, 3))

    def prepare_video(video, resolution, video_fps, sample_fps):
        captured["video_resolution"] = resolution
        return frames, [0, 12]

    monkeypatch.setattr(textgen_nodes, "prepare_qwen3vl_video_frames", prepare_video)
    monkeypatch.setattr(textgen_nodes, "qwen3vl_video_prompt", lambda indices, fps: "VIDEO_BLOCK")

    def generate(clip, full_prompt, images, video_frames, fusion_config, generation_args, thinking=False, model_state=None, vlm_prune_config=None):
        captured.update(prompt=full_prompt, images=images, frames=video_frames, fusion=fusion_config, generation_args=generation_args)
        return [7]

    monkeypatch.setattr(textgen_nodes, "generate_qwen3vl_video", generate)
    result = textgen_nodes.UC_TextGenerate.execute(_GenerateClip("qwen3vl_8b"), "describe image_input_1", "", 384, 12, {"sampling_mode": "off"}, image_inputs={"image1": image}, video=torch.zeros((24, 4, 4, 3)), video_fps=24.0, sample_fps=2.0, vlm_video_resolution=256)

    assert result.args[:3] == (["decoded"], [0], [""])
    assert captured["prompt"].startswith("<|im_start|>user\nVIDEO_BLOCK")
    assert textgen_nodes.MODEL_TEMPLATES["qwen3vl"]["visual_token"] in captured["prompt"]
    assert len(captured["images"]) == 1
    assert torch.equal(captured["frames"], frames)
    assert captured["fusion"] is None
    assert captured["video_resolution"] == 256


def test_text_generate_labels_and_expands_batched_qwen_images_in_prompt_order():
    clip = _GenerateClip("qwen3vl_8b")
    batch = torch.stack([torch.zeros((2, 2, 3)), torch.ones((2, 2, 3))])

    textgen_nodes.UC_TextGenerate.execute(clip, "describe image_input_1", "", 0, 12, {"sampling_mode": "off"}, image_inputs={"image1": batch})

    prompt, kwargs = clip.tokenize_calls[0]
    visual_token = textgen_nodes.MODEL_TEMPLATES["qwen3vl"]["visual_token"]
    assert f"Picture 1: {visual_token}Picture 2: {visual_token}" in prompt
    assert len(kwargs["images"]) == 2
    assert torch.equal(kwargs["images"][0], batch[0:1])
    assert torch.equal(kwargs["images"][1], batch[1:2])


def test_text_generate_fuses_images_but_keeps_video_on_mixed_generation_path(monkeypatch):
    captured = {}
    image_a = torch.zeros((1, 4, 4, 3))
    image_b = torch.ones((1, 4, 4, 3))
    config = {"visual_fusion_method": "linear"}

    monkeypatch.setattr(textgen_nodes, "prepare_qwen3vl_video_frames", lambda video, resolution, video_fps, sample_fps: (video[:2], [0, 12]))
    monkeypatch.setattr(textgen_nodes, "qwen3vl_video_prompt", lambda indices, fps: "VIDEO_BLOCK")

    def generate(clip, full_prompt, images, video_frames, fusion_config, generation_args, thinking=False, model_state=None, vlm_prune_config=None):
        captured.update(prompt=full_prompt, images=images, fusion=fusion_config)
        return [7]

    monkeypatch.setattr(textgen_nodes, "generate_qwen3vl_video", generate)
    textgen_nodes.UC_TextGenerate.execute(_GenerateClip("qwen3vl_32b"), "describe", "", 384, 12, {"sampling_mode": "off"}, image_inputs={"image1": image_a, "image2": image_b}, visual_fusion_config=config, video=torch.zeros((24, 4, 4, 3)), video_fps=24.0, sample_fps=2.0)

    assert captured["fusion"] is config
    assert len(captured["images"]) == 2
    assert captured["prompt"].count(textgen_nodes.MODEL_TEMPLATES["qwen3vl"]["visual_token"]) == 1
    assert "VIDEO_BLOCK" in captured["prompt"]


def test_text_generate_rejects_video_for_non_video_model():
    with pytest.raises(ValueError, match="only by Core Qwen3-VL, Qwen3.5, and Gemma 4"):
        textgen_nodes.UC_TextGenerate.execute(_GenerateClip("gemma3_12b"), "describe", "", 384, 12, {"sampling_mode": "off"}, video=torch.zeros((4, 4, 4, 3)))


def test_qwen35_video_generation_supports_primary_visual_blocks_and_mrope():

    class Transformer:

        def __init__(self):
            self.generated = None

        @staticmethod
        def preprocess_embed(_entry, device):
            return (torch.full((1, 4, 3), 2.0, device=device), torch.tensor([[1, 4, 4]], device=device))

        @staticmethod
        def visual(_flatten, grid):
            size = int(grid[0, 0] * grid[0, 1] * grid[0, 2] // 4)
            return torch.full((size, 3), 3.0)

        def generate(self, embeds, **kwargs):
            self.generated = (embeds, kwargs)
            return [9]

    class Model:

        def __init__(self):
            self.transformer = Transformer()
            self.execution_device = torch.device("cpu")

        def reset_clip_options(self):
            pass

        def set_clip_options(self, options):
            if "execution_device" in options:
                self.execution_device = options["execution_device"]

        def process_tokens(self, rows, device):
            chunks = []
            info = []
            cursor = 0
            for value in rows[0]:
                if isinstance(value, dict):
                    block = value["data"].reshape(-1, value["data"].shape[-1]).to(device)
                    chunks.append(block)
                    info.append({"type": "embedding", "index": cursor, "size": block.shape[0], "extra": None})
                    cursor += block.shape[0]
                else:
                    chunks.append(torch.zeros((1, 3), device=device))
                    cursor += 1
            return torch.cat(chunks).unsqueeze(0), None, None, info

    model = Model()
    stage = types.SimpleNamespace(clip="qwen35_9b", qwen35_9b=model)

    class Patcher:
        load_device = torch.device("cpu")

    class Clip:
        cond_stage_model = stage
        tokenizer = types.SimpleNamespace(clip_name="qwen35_9b")
        patcher = Patcher()

        @staticmethod
        def load_model(_tokens=None):
            pass

        @staticmethod
        def tokenize(_prompt, **_kwargs):
            return {"qwen35_9b": [[(248053, 1.0), (textgen_helpers.QWEN35_VIDEO_PAD_ID, 1.0), (248054, 1.0), (248053, 1.0), (textgen_helpers.QWEN35_IMAGE_PAD_ID, 1.0), (248054, 1.0)]]}

        @staticmethod
        def decode(ids, **_kwargs):
            return f"decoded:{ids}"

    clip = Clip()
    output, seed, thinking_out, _state = textgen_nodes.UC_TextGenerate.execute(clip, "describe", "", 384, 12, {"sampling_mode": "off"}, image_inputs={"image_1": torch.ones((1, 32, 32, 3))}, video=torch.zeros((2, 32, 32, 3)), vlm_video_resolution=0).args

    assert output == ["decoded:[9]"]
    assert seed == [0]
    assert thinking_out == [""]
    embeds, forwarded = model.transformer.generated
    assert embeds.shape[1] == 12
    assert embeds[0, 1:5, 0].tolist() == [3.0, 3.0, 3.0, 3.0]
    assert embeds[0, 7:11, 0].tolist() == [2.0, 2.0, 2.0, 2.0]
    assert forwarded["position_ids"].shape == (3, 12)
    assert forwarded["mtp"] is True
    assert isinstance(forwarded["model_state"], comfy.model_state.ModelState)
    assert forwarded["model_state"].owner is clip.patcher
    assert "deepstack_embeds" not in forwarded


def test_qwen3vl_video_generation_inserts_temporal_and_image_blocks_in_prompt_order():

    class Transformer:

        def __init__(self):
            self.generated = None
            self.built_info = None

        @staticmethod
        def preprocess_embed(_entry, device):
            return (torch.full((1, 4, 3), 2.0, device=device), {"grid": torch.tensor([[1, 4, 4]], device=device), "deepstack": [torch.full((4, 3), 20.0, device=device)]})

        @staticmethod
        def visual(_flatten, grid):
            size = int(grid[0, 0] * grid[0, 1] * grid[0, 2] // 4)
            return torch.full((1, size, 3), 3.0), [torch.full((size, 3), 30.0)]

        def build_image_inputs(self, embeds, embeds_info):
            self.built_info = embeds_info
            visual_mask = torch.zeros((1, embeds.shape[1]), dtype=torch.bool)
            deepstack = [torch.cat([entry["extra"]["deepstack"][0] for entry in embeds_info])]
            return torch.zeros((3, embeds.shape[1])), visual_mask, deepstack

        def generate(self, embeds, **kwargs):
            self.generated = (embeds, kwargs)
            return [9]

    class Model:

        def __init__(self):
            self.transformer = Transformer()
            self.execution_device = torch.device("cpu")

        def reset_clip_options(self):
            pass

        def set_clip_options(self, options):
            if "execution_device" in options:
                self.execution_device = options["execution_device"]

        def process_tokens(self, rows, device):
            chunks = []
            info = []
            cursor = 0
            for value in rows[0]:
                if isinstance(value, dict):
                    block = value["data"].reshape(-1, value["data"].shape[-1]).to(device)
                    chunks.append(block)
                    info.append({"type": "embedding", "index": cursor, "size": block.shape[0], "extra": None})
                    cursor += block.shape[0]
                else:
                    chunks.append(torch.zeros((1, 3), device=device))
                    cursor += 1
            return torch.cat(chunks).unsqueeze(0), None, None, info

    model = Model()
    stage = types.SimpleNamespace(clip="qwen3vl_8b", qwen3vl_8b=model)

    class Clip:
        cond_stage_model = stage
        patcher = types.SimpleNamespace(load_device=torch.device("cpu"))

        @staticmethod
        def load_model(_tokens=None):
            pass

        @staticmethod
        def tokenize(_prompt, **_kwargs):
            return {"qwen3vl_8b": [[(151652, 1.0), (textgen_helpers.QWEN_VIDEO_PAD_ID, 1.0), (151653, 1.0), (151652, 1.0), (textgen_helpers.QWEN_IMAGE_PAD_ID, 1.0), (151653, 1.0)]]}

    result = textgen_helpers.generate_qwen3vl_video(Clip(), "prompt", [torch.ones((1, 32, 32, 3))], torch.zeros((2, 32, 32, 3)), None, {"do_sample": False, "max_length": 12, "temperature": 1.0, "top_k": 50, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "seed": None})

    assert result == [9]
    assert [entry["type"] for entry in model.transformer.built_info] == ["image", "image"]
    assert model.transformer.built_info[0]["extra"]["grid"].tolist() == [[1, 4, 4]]
    assert model.transformer.built_info[1]["extra"]["grid"].tolist() == [[1, 4, 4]]
    assert model.transformer.built_info[0]["extra"]["deepstack"][0][0, 0] == 30.0
    assert model.transformer.built_info[1]["extra"]["deepstack"][0][0, 0] == 20.0
    embeds, forwarded = model.transformer.generated
    assert embeds.shape[1] == 12
    assert forwarded["max_length"] == 12
    assert forwarded["deepstack_embeds"][0].shape[0] == 8


def test_text_generate_parenthesis_escaping_is_optional_and_final():
    clip = _GenerateClip()
    clip.decode = lambda *args, **kwargs: "plain (Overwatch), (banana)"
    common = (clip, "hello", "", 0, 12, {"sampling_mode": "off"})

    assert textgen_nodes.UC_TextGenerate.execute(*common).args[:3] == (["plain (Overwatch), (banana)"], [0], [""])
    assert textgen_nodes.UC_TextGenerate.execute(*common, escape_parentheses=True).args[:3] == ([r"plain \(Overwatch\), \(banana\)"], [0], [""])


class _GenerateClip:

    def __init__(self, family="qwen3vl_4b"):
        self.tokenizer = types.SimpleNamespace(clip_name=family)
        self.tokenize_calls = []
        self.generate_calls = []

    def tokenize(self, prompt, **kwargs):
        self.tokenize_calls.append((prompt, kwargs))
        return {"qwen": [[(1, 1.0)]]}

    def generate(self, tokens, **kwargs):
        self.generate_calls.append((tokens, kwargs))
        return [7]

    def decode(self, token_ids, skip_special_tokens=True):
        return "decoded"


@pytest.mark.parametrize("resolution", [384, 0])
def test_text_generate_delegates_image_sizing_to_shared_vlm_helper(monkeypatch, resolution):
    calls = []
    image = torch.zeros((1, 32, 64, 3))

    def prepare(source, selected_resolution):
        calls.append((source, selected_resolution))
        return source

    monkeypatch.setattr(textgen_nodes, "prepare_vlm_image", prepare)
    textgen_nodes.UC_TextGenerate.execute(_GenerateClip(), "describe image_input_1", "", resolution, 12, {"sampling_mode": "off"}, image_inputs={"image1": image})

    assert [source is image for source, _ in calls] == [True, True]
    assert [selected_resolution for _, selected_resolution in calls] == [resolution, resolution]


@pytest.mark.parametrize("config", [None, {"visual_fusion_method": "off"}])
def test_text_generate_disconnected_or_off_uses_original_generation_path(config):
    clip = _GenerateClip()
    result = textgen_nodes.UC_TextGenerate.execute(clip, "hello", "", 0, 12, {"sampling_mode": "off"}, image_inputs={}, visual_fusion_config=config)
    assert result.args[:3] == (["decoded"], [0], [""])
    assert len(clip.tokenize_calls) == len(clip.generate_calls) == 1
    assert clip.generate_calls[0][1]["max_length"] == 12


def test_text_generate_retries_blank_sampled_outputs_and_returns_successful_seed():
    clip = _GenerateClip()
    responses = iter(["", " \n", "caption"])
    clip.decode = lambda *args, **kwargs: next(responses)
    sampling = {"sampling_mode": "on", "seed": 41, "empty_response_retries": 4}

    result = textgen_nodes.UC_TextGenerate.execute(clip, "describe", "", 0, 12, sampling, image_inputs={}, visual_fusion_config=None)

    assert result.args[:3] == (["caption"], [43], [""])
    assert [call[1]["seed"] for call in clip.generate_calls] == [41, 42, 43]


def test_text_generate_retry_seed_wraps_at_unsigned_64_bit_limit():
    clip = _GenerateClip()
    responses = iter(["", "caption"])
    clip.decode = lambda *args, **kwargs: next(responses)
    sampling = {"sampling_mode": "on", "seed": 0xFFFFFFFFFFFFFFFF, "empty_response_retries": 1}

    result = textgen_nodes.UC_TextGenerate.execute(clip, "describe", "", 0, 12, sampling, image_inputs={}, visual_fusion_config=None)

    assert result.args[:3] == (["caption"], [0], [""])
    assert [call[1]["seed"] for call in clip.generate_calls] == [0xFFFFFFFFFFFFFFFF, 0]


def test_text_generate_does_not_retry_deterministic_blank_output():
    clip = _GenerateClip()
    clip.decode = lambda *args, **kwargs: ""

    result = textgen_nodes.UC_TextGenerate.execute(clip, "describe", "", 0, 12, {"sampling_mode": "off", "empty_response_retries": 4}, image_inputs={}, visual_fusion_config=None)

    assert result.args[:3] == ([""], [0], [""])
    assert len(clip.generate_calls) == 1


def test_qwen3vl_system_prompt_uses_official_assistant_generation_boundary():
    clip = _GenerateClip()
    textgen_nodes.UC_TextGenerate.execute(clip, "describe", "caption rules", 0, 12, {"sampling_mode": "off"}, image_inputs={}, visual_fusion_config=None)

    prompt = clip.tokenize_calls[0][0]
    assert prompt == ("<|im_start|>system\ncaption rules<|im_end|>\n<|im_start|>user\ndescribe<|im_end|>\n<|im_start|>assistant\n")
    assert "<think>" not in prompt


def test_qwen3vl_fused_system_prompt_uses_official_assistant_generation_boundary(monkeypatch):
    captured = {}

    def generate(clip, full_prompt, images, config, generation_args, thinking=False, model_state=None):
        captured["prompt"] = full_prompt
        captured["images"] = images
        return [7]

    monkeypatch.setattr(textgen_nodes, "generate_fused_qwen3vl", generate)
    clip = _GenerateClip()
    image_a = torch.zeros((1, 2, 2, 3))
    image_b = torch.ones((1, 2, 2, 3))
    textgen_nodes.UC_TextGenerate.execute(clip, "describe", "caption rules", 0, 12, {"sampling_mode": "off"}, formula="a", image_inputs={"image1": image_a, "image2": image_b}, visual_fusion_config={"visual_fusion_method": "linear"})

    assert captured["prompt"].endswith("<|im_start|>assistant\n")
    assert "<think>" not in captured["prompt"]
    assert len(captured["images"]) == 2
    assert torch.equal(captured["images"][0], image_a)
    assert torch.equal(captured["images"][1], image_b)


def test_active_visual_fusion_rejects_unsupported_model_without_tokenizing():
    clip = _GenerateClip("gemma3_12b")
    image = torch.zeros((1, 2, 3, 3))
    with pytest.raises(ValueError, match="only by Core Qwen3-VL and Qwen3.5"):
        textgen_nodes.UC_TextGenerate.execute(clip, "describe", "", 0, 12, {"sampling_mode": "off"}, image_inputs={"image1": image}, visual_fusion_config={"visual_fusion_method": "linear"})
    assert clip.tokenize_calls == []


def test_qwen35_fused_generation_uses_primary_visual_block_and_mrope():

    class Transformer:
        generated = None

        def generate(self, embeds, **kwargs):
            self.generated = (embeds, kwargs)
            return [9]

    class Model:

        def __init__(self):
            self.transformer = Transformer()
            self.execution_device = torch.device("cpu")

        def reset_clip_options(self):
            pass

        def set_clip_options(self, options):
            if "execution_device" in options:
                self.execution_device = options["execution_device"]

        def process_tokens(self, rows, device):
            image = next(value for value in rows[0] if isinstance(value, dict))
            source = float(image["data"].flatten()[0])
            embeds = torch.zeros((1, 6, 2), device=device)
            embeds[0, 1:5] = source
            info = [{"type": "image", "index": 1, "size": 4, "extra": torch.tensor([[1, 4, 4]])}]
            return embeds, None, None, info

    model = Model()
    stage = types.SimpleNamespace(clip="qwen35_2b", qwen35_2b=model)

    class Patcher:
        load_device = torch.device("cpu")

    class Clip:
        cond_stage_model = stage
        patcher = Patcher()

        @staticmethod
        def load_model(_tokens=None):
            pass

        @staticmethod
        def tokenize(prompt, images, **kwargs):
            return {"qwen35": [[(10, 1.0), ({"type": "image", "data": images[0]}, 1.0), (11, 1.0)]]}

    images = [torch.zeros((1, 2, 2, 3)), torch.ones((1, 2, 2, 3))]
    args = {"do_sample": False, "max_length": 4, "temperature": 1.0, "top_k": 50, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "seed": None}
    clip = Clip()
    result = textgen_nodes.generate_fused_qwen35(clip, "prompt", images, {"visual_fusion_method": "spatial-checkerboard"}, args)

    assert result == [9]
    embeds, forwarded = model.transformer.generated
    assert embeds[0, 1:5, 0].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert forwarded["position_ids"].shape == (3, 6)
    assert forwarded["max_length"] == 4
    assert isinstance(forwarded["model_state"], comfy.model_state.ModelState)
    assert forwarded["model_state"].owner is clip.patcher
    assert "deepstack_embeds" not in forwarded


@pytest.mark.parametrize("clip_name,expected", [("qwen35_2b", "qwen35"), ("qwen3vl_4b", "qwen3vl"), ("qwen3vl_8b", "qwen3vl"), ("qwen3vl_32b", "qwen3vl"), ("gemma3_12b", "gemma"), ("gemma4", "gemma4"), ("llama", "llama3")])
def test_textgen_template_detection_uses_clip_tokenizer_identity(clip_name, expected):
    tokenizer = types.SimpleNamespace(clip_name=clip_name)
    clip = types.SimpleNamespace(tokenizer=tokenizer)
    assert textgen_nodes.detect_textgen_template(clip) == expected


def test_textgen_template_detection_uses_inner_tokenizer_class_fallback():
    Qwen3VLTokenizer = type("Qwen3VLTokenizer", (), {})
    tokenizer = types.SimpleNamespace(clip="encoder", encoder=Qwen3VLTokenizer())
    clip = types.SimpleNamespace(tokenizer=tokenizer)
    assert textgen_nodes.detect_textgen_template(clip) == "qwen3vl"


@pytest.mark.parametrize("clip", [types.SimpleNamespace(), types.SimpleNamespace(tokenizer=types.SimpleNamespace())])
def test_textgen_template_detection_rejects_unknown_clip(clip):
    with pytest.raises(ValueError, match="tokenizer"):
        textgen_nodes.detect_textgen_template(clip)


def test_qwen_template_families_use_exact_thinking_suppression():
    assert textgen_nodes.MODEL_TEMPLATES["qwen35"]["suppress_thinking"] == "<think>\n\n</think>\n\n"
    assert textgen_nodes.MODEL_TEMPLATES["qwen3vl"]["suppress_thinking"] is None
    assert textgen_nodes.MODEL_TEMPLATES["qwen35"]["visual_token"] == textgen_nodes.MODEL_TEMPLATES["qwen3vl"]["visual_token"]


def test_text_generate_response_schema_conformance_and_node_execution():
    from utils_collection_textgen_test.helpers.text_helpers import get_vlm_preset_response_schema

    schema = get_vlm_preset_response_schema("moss_image_json_instruction_color")
    assert isinstance(schema, dict)

    raw_messy = '<think>\nLet me analyze the layout.\n</think>\n```json\n{"summary":{"caption":"Poster scene"},"items":[{"label":"TEXT","caption":"Title","text":"HELLO","bbox":[-10,20,1200,800],"palette":["#112233"]}]}\n```\nExtra trailing commentary.'
    conformed_str, is_valid = textgen_nodes.conform_and_validate_response_schema(raw_messy, schema)
    assert is_valid is False
    import json

    parsed = json.loads(conformed_str)
    assert parsed["summary"]["caption"] == "Poster scene"
    assert "bbox_coord_space" not in parsed
    assert parsed["items"][0]["label"] == "TEXT"
    assert parsed["items"][0]["bbox"] == [-10, 20, 1200, 800]
    assert parsed["items"][0]["palette"] == ["#112233"]

    strict_schema = {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "minLength": 1
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "integer"
                },
                "minItems": 2
            },
            "meta": {
                "type": "string"
            },
        },
        "required": ["summary", "items", "meta"],
    }
    bad_payload = '{"summary":"","items":[1]}'
    _, strict_valid = textgen_nodes.conform_and_validate_response_schema(bad_payload, strict_schema)
    assert strict_valid is False
    strict_errors = textgen_helpers.diagnose_response_schema_errors(bad_payload, strict_schema)
    assert any("$.summary:" in err and "minLength=1" in err for err in strict_errors)
    assert any("$.items:" in err and "minItems=2" in err for err in strict_errors)
    assert any("'meta'" in err for err in strict_errors)

    sentence_schema = {
        "type": "object",
        "properties": {
            "timeline": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "visual": {
                            "type": "array",
                            "description": "Ordered list of chronological visual sentences.",
                            "items": {
                                "type": "string",
                                "description": "One complete visual sentence."
                            },
                            "minItems": 2,
                        }
                    },
                    "required": ["visual"],
                },
            }
        },
        "required": ["timeline"],
    }
    packed_payload = json.dumps({"timeline": [{"visual": ["<Subject 1> runs past Dr. Smith at 2.5 mph... His coat snaps in the wind. The camera tracks alongside him."]}]})
    packed_str, packed_valid = textgen_nodes.conform_and_validate_response_schema(packed_payload, sentence_schema)
    assert packed_valid is True
    assert json.loads(packed_str)["timeline"][0]["visual"] == [
        "<Subject 1> runs past Dr. Smith at 2.5 mph... His coat snaps in the wind.",
        "The camera tracks alongside him.",
    ]
    assert textgen_helpers.diagnose_response_schema_errors(packed_payload, sentence_schema) == []
    too_short_payload = json.dumps({"timeline": [{"visual": ["Dr. Smith stands still."]}]})
    _, too_short_valid = textgen_nodes.conform_and_validate_response_schema(too_short_payload, sentence_schema)
    assert too_short_valid is False
    assert any("minItems=2" in err for err in textgen_helpers.diagnose_response_schema_errors(too_short_payload, sentence_schema))
    bounded_sentence_schema = json.loads(json.dumps(sentence_schema))
    bounded_sentence_schema["properties"]["timeline"]["items"]["properties"]["visual"]["maxItems"] = 2
    packed_capped_payload = json.dumps({"timeline": [{"visual": ["Sentence one. Sentence two. Sentence three."]}]})
    capped_str, capped_valid = textgen_nodes.conform_and_validate_response_schema(packed_capped_payload, bounded_sentence_schema)
    assert capped_valid is True
    assert json.loads(capped_str)["timeline"][0]["visual"] == ["Sentence one.", "Sentence two. Sentence three."]
    folded_payload = json.dumps({"timeline": [{"visual": ["Sentence one.", "Sentence two.", "Sentence three."]}]})
    folded_str, folded_valid = textgen_nodes.conform_and_validate_response_schema(folded_payload, bounded_sentence_schema)
    assert folded_valid is True
    assert json.loads(folded_str)["timeline"][0]["visual"] == ["Sentence one.", "Sentence two. Sentence three."]
    blank_tail_payload = json.dumps({"timeline": [{"visual": ["Sentence one.", "Sentence two.", "   "]}]})
    blank_str, blank_valid = textgen_nodes.conform_and_validate_response_schema(blank_tail_payload, bounded_sentence_schema)
    assert blank_valid is True
    assert json.loads(blank_str)["timeline"][0]["visual"] == ["Sentence one.", "Sentence two."]
    blank_short_payload = json.dumps({"timeline": [{"visual": ["Only one.", "   ", ""]}]})
    _, blank_short_valid = textgen_nodes.conform_and_validate_response_schema(blank_short_payload, bounded_sentence_schema)
    assert blank_short_valid is False
    long_entry = "A" * 400
    generic_max_schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "string"}, "maxItems": 2}}, "required": ["items"]}
    generic_over_payload = json.dumps({"items": [long_entry, long_entry, long_entry, long_entry, long_entry]})
    generic_errors = textgen_helpers.diagnose_response_schema_errors(generic_over_payload, generic_max_schema)
    assert len(generic_errors) == 1
    assert "got 5 items, maxItems=2" in generic_errors[0]
    assert long_entry not in generic_errors[0]
    assert len(generic_errors[0]) < 120

    lossless_schema = {
        "type": "object",
        "properties": {
            "bbox_format": {
                "type": "string",
                "enum": ["xyxy"]
            },
            "tags": {
                "type": "array",
                "items": {
                    "type": "string"
                }
            },
            "elements": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "integer"
                        },
                        "bbox": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            }
                        },
                    },
                    "required": ["id", "bbox"],
                },
            },
        },
        "required": ["bbox_format", "tags", "elements"],
    }
    lossless_payload = json.dumps({
        "tags": [" poster ", "   ", "", "neon"],
        "elements": [{
            "bbox": [10.4, 20.6, 300.2, 400.8]
        }, {
            "bbox": [5.0, 6.7, 70.1, 80.9]
        }],
    })
    lossless_str, lossless_valid = textgen_nodes.conform_and_validate_response_schema(lossless_payload, lossless_schema)
    assert lossless_valid is True
    lossless_obj = json.loads(lossless_str)
    assert lossless_obj["bbox_format"] == "xyxy"
    assert lossless_obj["tags"] == ["poster", "neon"]
    assert lossless_obj["elements"] == [
        {
            "id": 1,
            "bbox": [10, 21, 300, 401]
        },
        {
            "id": 2,
            "bbox": [5, 7, 70, 81]
        },
    ]
    assert textgen_helpers.diagnose_response_schema_errors(lossless_payload, lossless_schema) == []

    class FakeClip:
        tokenizer = types.SimpleNamespace(clip_name="qwen35_9b")

        @staticmethod
        def tokenize(prompt, **kwargs):
            return {"qwen35": [[(1, 1.0)]]}

        @staticmethod
        def generate(tokens, **kwargs):
            return [10, 11]

        @staticmethod
        def decode(ids, **kwargs):
            return '"summary":{"caption":"Auto prefill"},"items":[{"label":"object","caption":"Box","bbox":[100,200,300,400],"palette":["#abcdef"]}],"bbox_coord_space":"normalized_1000","bbox_format":"yxyx"} trailing'

    out_text, out_seed, out_thinking, _state = textgen_nodes.UC_TextGenerate.execute(FakeClip(), "analyze", "", 384, 128, {"sampling_mode": "off"}, thinking=False, response_schema=schema).args
    assert out_seed == [0]
    assert out_thinking == [""]
    out_obj = json.loads(out_text[0])
    assert out_obj["summary"]["caption"] == "Auto prefill"
    assert out_obj["items"][0]["bbox"] == [100, 200, 300, 400]


def test_schema_guided_context_skips_mtp_preserves_batch_shape_resolves_stop_tokens_and_guards_prefilled_thinking():
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}

    def make_clip(mtp_obj=None, stop_tokens=None):

        def orig_sample(logits, *args, **kwargs):
            return torch.full((logits.shape[0], 1), 10, dtype=torch.long)

        cfg = types.SimpleNamespace(stop_tokens=stop_tokens) if stop_tokens is not None else None
        transformer = types.SimpleNamespace(sample_token=orig_sample, mtp=mtp_obj, model=types.SimpleNamespace(config=cfg))
        inner_model = types.SimpleNamespace(process_tokens=lambda *a, **k: None, transformer=transformer)
        stage = types.SimpleNamespace(clip="qwen35_9b", qwen35_9b=inner_model)
        tok_map = {10: '{"a":', 11: "1}", 12: '{"draft":1}', 13: "</think>", 14: "{", 15: '"a":2}'}
        clip = types.SimpleNamespace(cond_stage_model=stage, tokenizer=types.SimpleNamespace(clip="qwen35_9b", qwen35_9b=types.SimpleNamespace(end_token=None)), decode=lambda ids, **kwargs: "".join(tok_map.get(int(i), "") for i in ids))
        return clip, transformer, orig_sample

    # Active MTP skips wrapping sample_token so _generate_mtp never sees desynced row-0 tracking
    mtp_clip, mtp_tr, mtp_orig = make_clip(mtp_obj=object(), stop_tokens=[248044, 248046])
    with textgen_helpers.schema_guided_generation_context(mtp_clip, schema, prefilled_open="{", mtp=True):
        assert mtp_tr.sample_token is mtp_orig

    # Non-MTP wraps sample_token, resolves Qwen3.5 stop_tokens (248046), and preserves (batch, 1) shape on finished
    seq_iter = iter([10, 11])
    seq_clip, seq_tr, seq_orig = make_clip(mtp_obj=None, stop_tokens=[248044, 248046])
    seq_tr.sample_token = lambda logits, *a, **kw: torch.full((logits.shape[0], 1), next(seq_iter, 10), dtype=torch.long)
    seq_wrapped_orig = seq_tr.sample_token
    with textgen_helpers.schema_guided_generation_context(seq_clip, schema, prefilled_open="", mtp=False):
        assert seq_tr.sample_token is not seq_wrapped_orig
        first = seq_tr.sample_token(torch.zeros((1, 8)))
        second = seq_tr.sample_token(torch.zeros((1, 8)))
        eos_batch = seq_tr.sample_token(torch.zeros((8, 8)))
        assert first.tolist() == [[10]]
        assert second.tolist() == [[11]]
        assert eos_batch.shape == (8, 1)
        assert torch.all(eos_batch == 248046)

    # Prefilled <think>\n must not trigger early stop on {...} inside thinking before </think>
    think_iter = iter([12, 13, 14, 15])
    think_clip, think_tr, _ = make_clip(mtp_obj=None, stop_tokens=[248044, 248046])
    think_tr.sample_token = lambda logits, *a, **kw: torch.full((logits.shape[0], 1), next(think_iter, 15), dtype=torch.long)
    with textgen_helpers.schema_guided_generation_context(think_clip, schema, prefilled_open="", thinking_prefilled=True, mtp=False):
        assert think_tr.sample_token(torch.zeros((1, 8))).item() == 12  # {"draft":1} inside <think>
        assert think_tr.sample_token(torch.zeros((1, 8))).item() == 13  # </think>
        assert think_tr.sample_token(torch.zeros((1, 8))).item() == 14  # {
        assert think_tr.sample_token(torch.zeros((1, 8))).item() == 15  # "a":2}
        assert think_tr.sample_token(torch.zeros((1, 8))).item() == 248046

    # Gemma 4 channel token IDs (<|channel> / <channel|>) guard thinking even when decode() strips them
    g4_iter = iter([12, 99, 14, 15])
    g4_clip, g4_tr, _ = make_clip(mtp_obj=None, stop_tokens=[1])
    g4_clip.tokenizer.qwen35_9b.tokenizer = types.SimpleNamespace(convert_tokens_to_ids=lambda tok: {"<|channel>": 98, "<channel|>": 99}.get(tok))
    g4_tr.sample_token = lambda logits, *a, **kw: torch.full((logits.shape[0], 1), next(g4_iter, 15), dtype=torch.long)
    with textgen_helpers.schema_guided_generation_context(g4_clip, schema, prefilled_open="", thinking_prefilled=True, mtp=False):
        assert g4_tr.sample_token(torch.zeros((1, 8))).item() == 12  # {"draft":1} inside Gemma4 thought channel
        assert g4_tr.sample_token(torch.zeros((1, 8))).item() == 99  # <channel|> closes thought (decode returns "")
        assert g4_tr.sample_token(torch.zeros((1, 8))).item() == 14  # {
        assert g4_tr.sample_token(torch.zeros((1, 8))).item() == 15  # "a":2}
        assert g4_tr.sample_token(torch.zeros((1, 8))).item() == 1

    assert textgen_helpers._strip_thinking_and_fences('reasoning {"x":1}</think>\n{"a":1}') == '{"a":1}'


def test_text_generate_supports_gemma4_media_thinking_and_tree_mtp():
    clip = _GenerateClip("gemma4")
    clip.decode = lambda *args, **kwargs: "<think>\nStep one.\n</think>\nFinal answer"
    img = torch.zeros((1, 16, 16, 3))
    vid1 = torch.zeros((4, 16, 16, 3))
    vid2 = torch.ones((4, 16, 16, 3))
    aud = {"waveform": torch.zeros((1, 1, 1600)), "sample_rate": 16000}

    text, seed, thinking, _state = textgen_nodes.UC_TextGenerate.execute(clip, "describe media", "Be brief.", 0, 64, {"sampling_mode": "off"}, thinking=True, mtp="tree4s1m8", video=vid1, video_fps=24.0, videos={"video1": vid2}, audios={"audio1": aud}, image_inputs={"image1": img}).args

    assert (text, seed, thinking) == (["Final answer"], [0], ["Step one."])
    tok_prompt, tok_kwargs = clip.tokenize_calls[0]
    assert tok_prompt == "describe media"
    assert tok_kwargs["skip_template"] is False
    assert tok_kwargs["thinking"] is True
    assert tok_kwargs["system_prompt"] == "Be brief."
    assert len(tok_kwargs["images"]) == 1
    assert len(tok_kwargs["videos"]) == 2
    assert len(tok_kwargs["audios"]) == 1
    assert tok_kwargs["fps"] == 24.0
    assert clip.generate_calls[0][1]["mtp"] == "tree4s1m8"


def test_text_generate_multi_image_picture_separators_gemma4_and_generic_labels():
    img1 = torch.zeros((1, 16, 16, 3))
    img2 = torch.ones((1, 16, 16, 3))

    qwen_v_token = textgen_nodes.MODEL_TEMPLATES["qwen35"]["visual_token"]
    qwen_clip = _GenerateClip("qwen35_9b")
    textgen_nodes.UC_TextGenerate.execute(qwen_clip, "Replace subject.", "", 0, 32, {"sampling_mode": "off"}, image_inputs={"image1": img1, "image2": img2})
    qwen_prompt, qwen_tok_kwargs = qwen_clip.tokenize_calls[0]
    assert f"Picture 1: {qwen_v_token}Picture 2: {qwen_v_token}Replace subject." in qwen_prompt
    assert len(qwen_tok_kwargs["images"]) == 2

    g4_kw_clip = _GenerateClip("gemma4")
    textgen_nodes.UC_TextGenerate.execute(g4_kw_clip, "Replace subject in image_input_1 using image_input_2.", "", 0, 32, {"sampling_mode": "off"}, image_inputs={"image1": img1, "image2": img2})
    g4_prompt, g4_tok_kwargs = g4_kw_clip.tokenize_calls[0]
    assert g4_prompt == "Replace subject in Image 1 using Image 2."
    assert len(g4_tok_kwargs["images"]) == 2
    assert "image" not in g4_tok_kwargs
    assert "max_soft_tokens" not in g4_tok_kwargs

    for height, width, expected_budget in [(480, 1344, None), (480, 1345, 560), (960, 1344, 560), (960, 1345, 1120)]:
        clip_res = _GenerateClip("gemma4")
        textgen_nodes.UC_TextGenerate.execute(clip_res, "Inspect.", "", 0, 32, {"sampling_mode": "off"}, image_inputs={"image1": torch.zeros((1, height, width, 3))})
        tok_kwargs = clip_res.tokenize_calls[0][1]
        assert tok_kwargs.get("max_soft_tokens") == expected_budget
        assert "image" not in tok_kwargs

    clip_vid = _GenerateClip("gemma4")
    textgen_nodes.UC_TextGenerate.execute(clip_vid, "Inspect.", "", 0, 32, {"sampling_mode": "off"}, video=torch.zeros((2, 16, 16, 3)), image_inputs={"image1": torch.zeros((1, 960, 1345, 3))})
    assert "max_soft_tokens" not in clip_vid.tokenize_calls[0][1]

    gemma_v_token = textgen_nodes.MODEL_TEMPLATES["gemma"]["visual_token"]
    g3_multi = _GenerateClip("gemma3_12b")
    textgen_nodes.UC_TextGenerate.execute(g3_multi, "Compare.", "", 0, 32, {"sampling_mode": "off"}, image_inputs={"image1": img1, "image2": img2})
    assert f"Image 1: {gemma_v_token}\nImage 2: {gemma_v_token}\nCompare." in g3_multi.tokenize_calls[0][0]

    g3_single = _GenerateClip("gemma3_12b")
    textgen_nodes.UC_TextGenerate.execute(g3_single, "Describe.", "", 0, 32, {"sampling_mode": "off"}, image_inputs={"image1": img1})
    assert f"{gemma_v_token}Describe." in g3_single.tokenize_calls[0][0]
    assert "Image 1:" not in g3_single.tokenize_calls[0][0]


def test_text_generate_max_thinking_tokens_cutoff_and_continuation():
    import json

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

    class _StatefulThinkingClip(_GenerateClip):

        def __init__(self, phases, vocab):
            super().__init__("qwen35_9b")
            self._phases = phases
            self._vocab = vocab
            self.phase_capacities = []
            self.phase_had_pending = []

        def tokenize(self, prompt, **kwargs):
            return super().tokenize(prompt, **kwargs)

        def generate(self, tokens, **kwargs):
            idx = len(self.generate_calls)
            self.generate_calls.append((tokens, kwargs))
            state = kwargs.get("state")
            self.phase_capacities.append(state.metadata.get("capacity") if state is not None else None)
            self.phase_had_pending.append(state is not None and "pending" in state.metadata)
            out_ids = self._phases[idx]
            if state is not None:
                state.metadata["pending"] = [151645]
                state.metadata["length"] = state.metadata.get("length", 0) + len(out_ids)
            return list(out_ids)

        def decode(self, ids, skip_special_tokens=True):
            return "".join(self._vocab.get(i, "") for i in ids)

    clip = _StatefulThinkingClip(
        phases=[[10, 11, 12, 13], [20, 21]],
        vocab={
            10: "first ",
            11: "draft ",
            12: "plan ",
            13: "still",
            20: '"ok": ',
            21: "true}"
        },
    )
    out = textgen_nodes.UC_TextGenerate.execute(clip, "check", "", 0, 64, {"sampling_mode": "off"}, thinking=True, max_thinking_tokens=4, response_schema=schema).args
    assert len(clip.generate_calls) == 2
    assert clip.generate_calls[0][1]["max_length"] == 4
    assert clip.phase_capacities[0] is not None and clip.phase_capacities[0] >= 4096
    assert clip.tokenize_calls[1][0] == "\n</think>\n{"
    assert clip.generate_calls[1][1]["max_length"] == 60
    assert clip.generate_calls[1][1]["state"] is clip.generate_calls[0][1]["state"]
    assert clip.phase_had_pending == [False, True]
    assert json.loads(out[0][0]) == {"ok": True}
    assert out[2] == ["first draft plan still"]

    early_clip = _StatefulThinkingClip(
        phases=[[30, 31, 32]],
        vocab={
            30: "quick check",
            31: "</think>\n",
            32: '{"ok": true}'
        },
    )
    early_out = textgen_nodes.UC_TextGenerate.execute(early_clip, "check", "", 0, 64, {"sampling_mode": "off"}, thinking=True, max_thinking_tokens=10, response_schema=schema).args
    assert len(early_clip.generate_calls) == 1
    assert json.loads(early_out[0][0]) == {"ok": True}
    assert early_out[2] == ["quick check"]

    assert textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="hi", thinking=True, max_thinking_tokens=0) != textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="hi", thinking=True, max_thinking_tokens=512)


def test_qwen3vl_video_caps_frames_supports_multi_video_and_rejects_audio(monkeypatch):
    long_video = torch.zeros((900, 16, 16, 3))
    monkeypatch.setattr(textgen_helpers, "prepare_vlm_image", lambda frame, _res: frame)
    frames, indices = textgen_helpers.prepare_qwen3vl_video_frames(long_video, 0, video_fps=24.0, sample_fps=24.0)
    assert len(indices) == textgen_helpers.QWEN_MAX_VIDEO_FRAMES
    assert frames.shape[0] == textgen_helpers.QWEN_MAX_VIDEO_FRAMES

    with pytest.raises(ValueError, match="Audio input is supported only by Gemma 4"):
        textgen_nodes.UC_TextGenerate.execute(_GenerateClip("qwen35_9b"), "listen", "", 384, 12, {"sampling_mode": "off"}, audios={"audio1": {"waveform": torch.zeros((1, 1, 1600)), "sample_rate": 16000}})

    captured = {}
    monkeypatch.setattr(textgen_nodes, "prepare_qwen3vl_video_frames", lambda vid, _r, _vf, _sf: (vid[:2], [0, 12]))
    monkeypatch.setattr(textgen_nodes, "generate_qwen3vl_video", lambda clip, full_prompt, images, video_frames, fusion_config, generation_args, thinking=False, model_state=None, vlm_prune_config=None: (captured.update(prompt=full_prompt, video_frames=video_frames), [7])[1])
    clip = _GenerateClip("qwen35_9b")
    clip.decode = lambda *args, **kwargs: "cut off reasoning"
    text, _, thinking, _state = textgen_nodes.UC_TextGenerate.execute(clip, "compare clips", "", 384, 12, {"sampling_mode": "off"}, thinking=True, video=torch.zeros((4, 16, 16, 3)), videos={"video1": torch.ones((4, 16, 16, 3))}).args
    assert "Video 1:" in captured["prompt"]
    assert "Video 2:" in captured["prompt"]
    assert captured["prompt"].rstrip().endswith("<think>")
    assert isinstance(captured["video_frames"], list) and len(captured["video_frames"]) == 2
    assert (text, thinking) == ([""], ["cut off reasoning"])


def test_text_generate_exposes_top_level_seed_with_control_after_generate():
    inputs = {value.id: value for value in textgen_nodes.UC_TextGenerate.define_schema().inputs}
    seed_input = inputs["seed"]
    assert seed_input.io_type == "INT"
    assert seed_input.default == 0
    assert seed_input.min == 0
    assert seed_input.max == 0xFFFFFFFFFFFFFFFF
    assert seed_input.control_after_generate is True
    assert seed_input.tooltip

    sampling_inputs = [value.id for option in inputs["sampling_mode"].options for value in option.inputs]
    assert "seed" not in sampling_inputs


def test_text_generate_seed_prefers_top_level_zero_over_sampling_fallback():
    clip = _GenerateClip()
    clip.decode = lambda *args, **kwargs: "ok"
    result = textgen_nodes.UC_TextGenerate.execute(clip, "describe", "", 0, 12, {"sampling_mode": "on", "seed": 99, "empty_response_retries": 0}, image_inputs={}, seed=0)
    assert result.args[:3] == (["ok"], [0], [""])
    assert isinstance(result.args[3][0], comfy.model_state.ModelState)
    assert clip.generate_calls[0][1]["seed"] == 0


def test_text_generate_fingerprint_inputs_is_deterministic_for_seed_zero_and_greedy_mode():
    fp_zero_a = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", system_prompt="s", sampling_mode={"sampling_mode": "on", "temperature": 0.7}, seed=0, clip=None, image_inputs=None, video=None, videos=None, audios=None)
    fp_zero_b = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", system_prompt="s", sampling_mode={"sampling_mode": "on", "temperature": 0.7}, seed=0, clip=None, image_inputs=None)
    fp_one = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", system_prompt="s", sampling_mode={"sampling_mode": "on", "temperature": 0.7}, seed=1)
    assert isinstance(fp_zero_a, str) and len(fp_zero_a) == 64
    assert fp_zero_a == fp_zero_b
    assert fp_zero_a != fp_one

    fp_off_0 = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", sampling_mode={"sampling_mode": "off"}, seed=0)
    fp_off_9 = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", sampling_mode={"sampling_mode": "off"}, seed=9)
    assert fp_off_0 == fp_off_9


def test_text_generate_model_state_continuation_contract(monkeypatch):
    prior = comfy.model_state.ModelState({}, {"pending": [99, 100], "position": 10, "length": 10})
    prior._values.version = 1

    qwen_clip = _GenerateClip("qwen35_9b")
    res = textgen_nodes.UC_TextGenerate.execute(qwen_clip, "follow up", "ignored system", 0, 12, {"sampling_mode": "off"}, model_state=prior)
    assert "<|im_start|>system" not in qwen_clip.tokenize_calls[0][0]
    assert isinstance(res.args[3][0], comfy.model_state.ModelState)
    assert res.args[3][0] is not prior
    assert qwen_clip.generate_calls[0][1]["state"] is res.args[3][0]

    gemma_clip = _GenerateClip("gemma4")
    textgen_nodes.UC_TextGenerate.execute(gemma_clip, "follow up", "ignored system", 0, 12, {"sampling_mode": "off"}, model_state=prior)
    assert gemma_clip.tokenize_calls[0][1]["system_prompt"] == ""

    captured = {}

    class _Transformer:
        visual = object()

        @staticmethod
        def preprocess_embed(_x):
            return None

        @staticmethod
        def generate(embeds, **kwargs):
            captured["position_ids"] = kwargs["position_ids"]
            captured["model_state"] = kwargs["model_state"]
            return [7]

    class _Model:
        transformer = _Transformer()
        execution_device = torch.device("cpu")

        @staticmethod
        def process_tokens(rows, device):
            captured["rows"] = [list(r) for r in rows]
            return torch.zeros((1, len(rows[0]), 4), device=device), None, None, [{"type": "image", "index": 2, "size": 1}]

    class _Patcher:
        pass

    video_model = _Model()

    class _VideoClip:
        cond_stage_model = types.SimpleNamespace(clip="qwen35_9b", qwen35_9b=video_model)
        patcher = _Patcher()

        @staticmethod
        def tokenize(_prompt, **_kwargs):
            return {"qwen35_9b": [[(textgen_helpers.QWEN35_VIDEO_PAD_ID, 1.0)]]}

    monkeypatch.setattr(textgen_helpers, "_load_qwen_generation_model", lambda _c, **_kwargs: (video_model, torch.device("cpu")))
    monkeypatch.setattr(textgen_helpers, "_preprocess_qwen3vl_video_pair", lambda _m, _d, _b: {"kind": "video", "embedding": torch.zeros((1, 4)), "extra": {"grid": (1, 1, 1)}})
    monkeypatch.setattr(textgen_helpers, "qwen2vl_mrope_position_ids", lambda _info, seq_len, dev: torch.zeros((3, seq_len), dtype=torch.long, device=dev))
    textgen_helpers.generate_qwen3vl_video(_VideoClip(), "p", [], torch.zeros((2, 4, 4, 3)), None, {"max_length": 4}, model_state=prior)
    assert captured["rows"][0][:2] == [99, 100]
    assert torch.equal(captured["position_ids"], torch.full((3, 3), 10, dtype=torch.long))
    assert captured["model_state"] is prior

    other = comfy.model_state.ModelState({}, {"pending": [99, 100], "position": 10, "length": 10})
    other._values.version = 1
    fp_a = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", model_state=prior)
    assert fp_a == textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", model_state=other)
    other._values.version = 2
    assert fp_a != textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", model_state=other)
    other._values.version = 1
    other.metadata["length"] = 11
    assert fp_a != textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", model_state=other)
    other.metadata["length"] = 10
    other.metadata["position"] = 11
    assert fp_a != textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", model_state=other)


def test_text_generate_schema_repair_retries():
    schema = {
        "type": "object",
        "properties": {
            "color": {
                "type": "string",
                "enum": ["red", "blue"]
            },
            "count": {
                "type": "integer",
                "minimum": 1
            },
            "label": {
                "type": "string",
                "minLength": 3
            }
        },
        "required": ["color", "count", "label"],
    }
    raw_errors = textgen_helpers.diagnose_response_schema_errors('{"color": "green"}', schema)
    assert any("$.color:" in err for err in raw_errors)
    assert any("'count'" in err for err in raw_errors)
    assert textgen_helpers.diagnose_response_schema_errors("", schema) == ["Output contained no valid JSON object."]
    bad_schema_errors = textgen_helpers.diagnose_response_schema_errors('{"color": "green"}', {"type": "invalid_type"})
    assert bad_schema_errors and bad_schema_errors[0].startswith("Invalid response_schema:")

    class _RepairClip:
        patcher = None

        def __init__(self, outputs, *, set_pending=True, clip_name="qwen35_9b"):
            self.outputs = list(outputs)
            self.set_pending = set_pending
            self.tokenizer = types.SimpleNamespace(clip_name=clip_name)
            self.tokenize_calls = []
            self.generate_calls = []

        def tokenize(self, prompt, **kwargs):
            self.tokenize_calls.append((prompt, kwargs))
            return {self.tokenizer.clip_name: [[(1, 1.0)]]}

        def generate(self, tokens, **kwargs):
            idx = len(self.generate_calls)
            self.generate_calls.append((tokens, kwargs))
            state = kwargs.get("state")
            if self.set_pending and state is not None:
                state.metadata["pending"] = [151645]
            return [idx]

        def decode(self, ids, skip_special_tokens=True):
            return self.outputs[ids[0]]

    clip_invalid = _RepairClip(['"color":"green","label":"x"}', '"color":"red","count":2,"label":"ok!"}'])
    res_invalid = textgen_nodes.UC_TextGenerate.execute(clip_invalid, "pick", "", 0, 16, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=1)
    assert len(clip_invalid.generate_calls) == 2
    assert "$.color:" in clip_invalid.tokenize_calls[1][0]
    assert not clip_invalid.tokenize_calls[1][0].startswith("<|im_end|>")
    assert res_invalid.args[0] == ['{"color":"red","count":2,"label":"ok!"}']

    clip_think = _RepairClip(["<think>still thinking", '"color":"red","count":2,"label":"ok!"}'])
    res_think = textgen_nodes.UC_TextGenerate.execute(clip_think, "pick", "", 0, 16, {"sampling_mode": "off"}, thinking=True, response_schema=schema, schema_repair_retries=1)
    assert len(clip_think.generate_calls) == 2
    repair_prompt, repair_tok_kwargs = clip_think.tokenize_calls[1]
    assert repair_tok_kwargs["skip_template"] is True
    assert repair_tok_kwargs["thinking"] is False
    assert repair_prompt.startswith("\n</think>")
    assert textgen_nodes.MODEL_TEMPLATES["qwen35"]["suppress_thinking"] in repair_prompt
    assert clip_think.generate_calls[1][1]["state"] is res_think.args[3][0]
    assert clip_think.generate_calls[1][1]["state"] is not clip_think.generate_calls[0][1]["state"]
    assert res_think.args[0] == ['{"color":"red","count":2,"label":"ok!"}']
    assert res_think.args[2] == ["still thinking"]

    clip_no_pending = _RepairClip(['"color":"green","label":"x"}', '"color":"red","count":2,"label":"ok!"}'], set_pending=False)
    res_no_pending = textgen_nodes.UC_TextGenerate.execute(clip_no_pending, "pick", "", 0, 16, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=1)
    assert len(clip_no_pending.generate_calls) == 2
    assert res_no_pending.args[0] == ['{"color":"red","count":2,"label":"ok!"}']

    clip_q35_think = _RepairClip(['draft reasoning\n</think>\n{"color":"green","label":"x"}', '"color":"red","count":2,"label":"ok!"}'], set_pending=False)
    res_q35_think = textgen_nodes.UC_TextGenerate.execute(clip_q35_think, "pick", "", 0, 16, {"sampling_mode": "off"}, thinking=True, response_schema=schema, schema_repair_retries=1)
    assert '<think>\ndraft reasoning</think>\n{"color":"green","label":"x"}' in clip_q35_think.tokenize_calls[1][0]
    assert res_q35_think.args[0] == ['{"color":"red","count":2,"label":"ok!"}']

    clip_q3vl_think = _RepairClip(["<think>still thinking", '"color":"red","count":2,"label":"ok!"}'], set_pending=False, clip_name="qwen3vl_8b")
    res_q3vl_think = textgen_nodes.UC_TextGenerate.execute(clip_q3vl_think, "pick", "", 0, 1, {"sampling_mode": "off"}, thinking=True, response_schema=schema, schema_repair_retries=1)
    q3vl_repair_prompt = clip_q3vl_think.tokenize_calls[1][0]
    assert q3vl_repair_prompt.count("<think>") == q3vl_repair_prompt.count("</think>")
    assert res_q3vl_think.args[0] == ['{"color":"red","count":2,"label":"ok!"}']

    clip_g4 = _RepairClip(['{"color":"green","label":"x"}', '{"color":"red","count":2,"label":"ok!"}'], set_pending=False, clip_name="gemma4")
    res_g4 = textgen_nodes.UC_TextGenerate.execute(clip_g4, "Describe.", "", 0, 16, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=1)
    g4_repair_prompt, g4_tok_kwargs = clip_g4.tokenize_calls[1]
    assert g4_tok_kwargs["skip_template"] is True
    assert g4_tok_kwargs["thinking"] is False
    assert g4_repair_prompt.startswith('<|turn>user\nDescribe.<turn|>\n<|turn>model\n{"color":"green","label":"x"}<turn|>\n<|turn>user\nYour previous JSON')
    assert g4_repair_prompt.endswith("<turn|>\n<|turn>model\n")
    assert not any(bad in g4_repair_prompt for bad in ("<start_of_turn>", "<end_of_turn>", "<think>"))
    assert res_g4.args[0] == ['{"color":"red","count":2,"label":"ok!"}']

    clip_g4_think_img = _RepairClip(['<think>\ndraft thought</think>\n{"color":"green","label":"x"}', '{"color":"red","count":2,"label":"ok!"}'], set_pending=False, clip_name="gemma4")
    res_g4_think_img = textgen_nodes.UC_TextGenerate.execute(clip_g4_think_img, "Describe.", "Be brief.", 0, 16, {"sampling_mode": "off"}, thinking=True, image_inputs={"image1": torch.zeros((1, 2, 2, 3))}, response_schema=schema, schema_repair_retries=1)
    g4_think_prompt, g4_think_kwargs = clip_g4_think_img.tokenize_calls[1]
    assert g4_think_kwargs["skip_template"] is True
    assert g4_think_kwargs["thinking"] is False
    assert g4_think_prompt.startswith('<|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nDescribe.\n\n<|image><|image|><image|>\n\n<turn|>\n<|turn>model\n<|channel>thought\ndraft thought<channel|>{"color":"green","label":"x"}<turn|>\n<|turn>user\nYour previous JSON')
    assert g4_think_prompt.endswith("<turn|>\n<|turn>model\n")
    assert not any(bad in g4_think_prompt for bad in ("<start_of_turn>", "<end_of_turn>", "<think>"))
    assert res_g4_think_img.args[0] == ['{"color":"red","count":2,"label":"ok!"}']

    clip_g4_video = _RepairClip(['{"color":"green","label":"x"}', '{"color":"red","count":2,"label":"ok!"}'], set_pending=False, clip_name="gemma4")
    res_g4_video = textgen_nodes.UC_TextGenerate.execute(clip_g4_video, "Describe.", "", 0, 16, {"sampling_mode": "off"}, video=torch.zeros((2, 2, 2, 3)), response_schema=schema, schema_repair_retries=1)
    assert len(clip_g4_video.generate_calls) == 1
    assert res_g4_video.args[0] == ['{"color":"green","label":"x"}']

    clip_repeat = _RepairClip(['"color":"green","label":"x"}', '"color":"green","label":"x"}', '"color":"green","label":"x"}'], set_pending=False)
    textgen_nodes.UC_TextGenerate.execute(clip_repeat, "pick", "", 0, 16, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=4)
    assert len(clip_repeat.generate_calls) == 2

    clip_replace = _RepairClip(['"color":"green","label":"first"}', '"color":"yellow","label":"second"}', '"color":"red","count":2,"label":"ok!"}'], set_pending=False)
    res_replace = textgen_nodes.UC_TextGenerate.execute(clip_replace, "pick", "", 0, 16, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=3)
    assert len(clip_replace.generate_calls) == 3
    assert '"label":"first"' not in clip_replace.tokenize_calls[2][0]
    assert '"label":"second"' in clip_replace.tokenize_calls[2][0]
    assert res_replace.args[0] == ['{"color":"red","count":2,"label":"ok!"}']

    from utils_collection_textgen_test.helpers import image_layout_schema_helpers, json_helpers, minimax_h3_response_schema_helpers

    clip_escape = _RepairClip([r'"color":"red","count":1,"label":"ok \(1\)"}'
                               '\n'])
    res_escape = textgen_nodes.UC_TextGenerate.execute(clip_escape, "pick", "", 0, 16, {"sampling_mode": "off"}, escape_parentheses=True, response_schema=schema, schema_repair_retries=1)
    assert res_escape.args[0] == ['{"color":"red","count":1,"label":"ok (1)"}']
    assert r"\(" not in res_escape.args[0][0]
    repaired_obj, repaired_ok = textgen_helpers._try_extract_balanced_json('{"a": "<Subject 1> \\(S1\\)"\n"b": "next",}')
    assert repaired_ok and repaired_obj == {"a": "<Subject 1> (S1)", "b": "next"}
    bad_json_err = textgen_helpers.diagnose_response_schema_errors('{"a": ]}', schema)
    assert bad_json_err and bad_json_err[0].startswith("Output contained invalid JSON:") and "line 1" in bad_json_err[0]
    assert json_helpers.parse_llm_json('{"path": "C:\\Users\\demo"}', allow_truncated=False)[1] is False
    assert json_helpers.parse_llm_json('{"a": "cut\\', allow_truncated=True)[:2] == ({"a": "cut"}, True)
    assert json_helpers.parse_llm_json('Result: [{"a": 1}, {"b": 2}]')[0] == [{"a": 1}, {"b": 2}]
    assert json_helpers.parse_llm_json("[1,,2]")[1] is False
    assert json_helpers.parse_llm_json('{"camera" "slow pan", "shot" 2, "items" ["a" "b"]}')[:2] == ({"camera": "slow pan", "shot": 2, "items": ["a", "b"]}, True)
    assert json_helpers.parse_llm_json('{"camera", "slow pan", "shot", 2}')[:2] == ({"camera": "slow pan", "shot": 2}, True)
    assert json_helpers.parse_llm_json('{"visual": ["A neon sign reading "OPEN" flickers."], "shot": 1}')[:2] == ({"visual": ['A neon sign reading "OPEN" flickers.'], "shot": 1}, True)
    assert json_helpers.parse_llm_json('{"spoken": ""Wait," she whispered.", "note": "She said "wait", then left."}')[:2] == ({"spoken": '"Wait," she whispered.', "note": 'She said "wait", then left.'}, True)
    assert json_helpers.parse_llm_json('{"end": "Sign says "EXIT"", "prose": "Use "key": value here"}')[:2] == ({"end": 'Sign says "EXIT"', "prose": 'Use "key": value here'}, True)
    assert json_helpers.parse_llm_json('{"height": "She is 5\'6" tall.", "ok": true}', allow_truncated=True)[:2] == ({"height": "She is 5'6\" tall.", "ok": True}, True)
    assert json_helpers.parse_llm_json('{"height": "She is 5\'6" tall.", "ok": true}', allow_truncated=False)[:2] == ({"height": "She is 5'6\" tall.", "ok": True}, True)
    assert json_helpers.parse_llm_json('{"a": "v1", "b" "v2"}')[:2] == ({"a": "v1", "b": "v2"}, True)
    assert json_helpers.parse_llm_json('{"a": "1" "b": "2"}')[:2] == ({"a": "1", "b": "2"}, True)
    assert json_helpers.parse_llm_json('{"a": "", "b": "foo\\\\"}')[:2] == ({"a": "", "b": "foo\\"}, True)
    assert image_layout_schema_helpers.extract_image_layout_json('{"a": 1')[0] is None
    with pytest.raises(ValueError, match="invalid JSON"):
        minimax_h3_response_schema_helpers._extract_h3_json_object('{"a": 1')
    h3_sample = '```json\n{"timeline": [{"speech_lines": [{"speaker_alias": "<Subject 1> \\(S1\\)", "spoken_content": "hi"\n"post_dialogue_note": "```note```"}]}]}\n```'
    h3_parsed = minimax_h3_response_schema_helpers._extract_h3_json_object(h3_sample)
    assert h3_parsed["timeline"][0]["speech_lines"][0] == {"speaker_alias": "<Subject 1> (S1)", "spoken_content": "hi", "post_dialogue_note": "```note```"}

    clip_disabled = _RepairClip(['"color":"green","label":"x"}', '"color":"red","count":2,"label":"ok!"}'])
    textgen_nodes.UC_TextGenerate.execute(clip_disabled, "pick", "", 0, 16, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=0)
    assert len(clip_disabled.generate_calls) == 1

    class _CapacityClip(_RepairClip):

        def __init__(self, outputs, *, capacity, length, raise_on_idx=None):
            super().__init__(outputs, set_pending=True)
            self._capacity = capacity
            self._length = length
            self._raise_on_idx = raise_on_idx
            self.call_had_pending = []

        def generate(self, tokens, **kwargs):
            idx = len(self.generate_calls)
            self.generate_calls.append((tokens, kwargs))
            state = kwargs.get("state")
            self.call_had_pending.append(state is not None and "pending" in state.metadata)
            if self._raise_on_idx is not None and idx == self._raise_on_idx and state is not None and "pending" in state.metadata:
                raise ValueError("The saved cache holds 40960 tokens but this generation needs 42618")
            if state is not None:
                state.metadata["pending"] = [151645]
                state.metadata["capacity"] = self._capacity
                state.metadata["length"] = self._length
            return [idx]

    # Clamp stateful repair max_length when saved cache headroom fits min_viable (40960 - 29500 - 1 - 1 - 32 = 11426 < 12888).
    clip_clamp = _CapacityClip(['"color":"green","label":"x"}', '"color":"red","count":2,"label":"ok!"}'], capacity=40960, length=29500)
    res_clamp = textgen_nodes.UC_TextGenerate.execute(clip_clamp, "pick", "", 0, 12888, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=2)
    assert res_clamp.args[0] == ['{"color":"red","count":2,"label":"ok!"}']
    assert len(clip_clamp.generate_calls) == 2
    assert clip_clamp.generate_calls[1][1]["max_length"] < 12888
    assert clip_clamp.generate_calls[1][1]["max_length"] > 10000
    assert clip_clamp.call_had_pending == [False, True]

    # Switch to fresh stateless cache when saved cache headroom is below min_viable.
    clip_tight = _CapacityClip(['"color":"green","label":"x"}', '"color":"red","count":2,"label":"ok!"}'], capacity=40960, length=40800)
    res_tight = textgen_nodes.UC_TextGenerate.execute(clip_tight, "pick", "", 0, 12888, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=2)
    assert res_tight.args[0] == ['{"color":"red","count":2,"label":"ok!"}']
    assert len(clip_tight.generate_calls) == 2
    assert clip_tight.generate_calls[1][1]["max_length"] == 12888
    assert clip_tight.call_had_pending == [False, False]

    # Defensive fallback if Core still raises saved-cache capacity ValueError at runtime.
    clip_exc = _CapacityClip(['"color":"green","label":"x"}', '"unused_raised"', '"color":"red","count":2,"label":"ok!"}'], capacity=65536, length=1000, raise_on_idx=1)
    res_exc = textgen_nodes.UC_TextGenerate.execute(clip_exc, "pick", "", 0, 12888, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=2)
    assert res_exc.args[0] == ['{"color":"red","count":2,"label":"ok!"}']
    assert len(clip_exc.generate_calls) == 3
    assert clip_exc.call_had_pending == [False, True, False]
    assert clip_exc.generate_calls[2][1]["max_length"] == 12888

    # Initial pass disables abort_on_json_close when schema_repair_retries > 0 so Core preserves pending state.
    abort_flags = []
    orig_ctx = textgen_nodes.schema_guided_generation_context

    def _spy_ctx(*args, **kwargs):
        abort_flags.append(kwargs.get("abort_on_json_close"))
        return orig_ctx(*args, **kwargs)

    monkeypatch_orig = textgen_nodes.schema_guided_generation_context
    textgen_nodes.schema_guided_generation_context = _spy_ctx
    try:
        textgen_nodes.UC_TextGenerate.execute(_RepairClip(['"color":"red","count":2,"label":"ok!"}']), "pick", "", 0, 16, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=2)
        textgen_nodes.UC_TextGenerate.execute(_RepairClip(['"color":"red","count":2,"label":"ok!"}']), "pick", "", 0, 16, {"sampling_mode": "off"}, response_schema=schema, schema_repair_retries=0)
    finally:
        textgen_nodes.schema_guided_generation_context = monkeypatch_orig
    assert abort_flags == [False, True]

    fp_0 = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", schema_repair_retries=0)
    fp_1 = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", schema_repair_retries=1)
    assert fp_0 != fp_1
    assert textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", schema_repair_retries=None) == fp_1


def test_text_generate_early_stop_guards(monkeypatch):
    from comfy import model_management
    from comfy.text_encoders.token_stream import report_generated_tokens

    assert textgen_helpers.detect_trailing_repetition_loop([1, 2, 3, 4, 3, 4, 3, 4], 6) == 4
    assert textgen_helpers.detect_trailing_repetition_loop([1, 2, 3, 4, 3, 4], 4) is None
    assert textgen_helpers.detect_trailing_repetition_loop([1, 2, 3, 3, 3], 6) is None
    assert textgen_helpers.detect_trailing_repetition_loop([3, 3, 3, 3], 0) is None

    class _StreamClip:
        patcher = None

        class tokenizer:
            clip_name = "qwen35_9b"

        def __init__(self, vocab, emitted_ids):
            self.vocab = vocab
            self.emitted_ids = list(emitted_ids)
            self.generate_calls = []
            self.decoded_calls = []

        def tokenize(self, prompt, **kwargs):
            return {"qwen35_9b": [[(1, 1.0)]]}

        def generate(self, tokens, **kwargs):
            self.generate_calls.append((tokens, kwargs))
            state = kwargs.get("state")
            if state is not None:
                state.metadata["pending"] = [151645]
            report_generated_tokens(self.emitted_ids)
            raise AssertionError("expected early stop before generate returned")

        def decode(self, ids, skip_special_tokens=True):
            self.decoded_calls.append(list(ids))
            return "".join(self.vocab.get(i, "") for i in ids)

    clip_json = _StreamClip({10: '"ok":true', 11: "}", 12: " trailing"}, [10, 11, 12])
    json_schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    res_json = textgen_nodes.UC_TextGenerate.execute(clip_json, "p", "", 0, 16, {"sampling_mode": "off"}, mtp="on", response_schema=json_schema, schema_repair_retries=0)
    assert res_json.args[0] == ['{"ok":true}']

    grace_vocab = {10: '{"ok":true', 11: "}", **{20 + i: " x" for i in range(16)}}
    grace_clip = _StreamClip(grace_vocab, [])
    grace_base = [10, 11]
    with textgen_helpers.schema_guided_generation_context(grace_clip, json_schema, abort_on_json_close=False):
        report_generated_tokens(grace_base + [20 + i for i in range(15)])
        with pytest.raises(textgen_helpers.GenerationEarlyStop) as grace_exc:
            report_generated_tokens(grace_base + [20 + i for i in range(16)])
    assert list(grace_exc.value.token_ids) == [10, 11]
    assert grace_exc.value.reason == "json_closed"

    clip_rep = _StreamClip({1: "a", 2: "b", 3: "c"}, [1, 2, 3, 2, 3, 2, 3])
    req_schema = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
    textgen_nodes.UC_TextGenerate.execute(clip_rep, "p", "", 0, 32, {"sampling_mode": "off"}, response_schema=req_schema, schema_repair_retries=2, repetition_stop_tokens=6)
    assert len(clip_rep.generate_calls) == 1
    assert clip_rep.decoded_calls[-1] == [1, 2, 3]

    def _raise_interrupt():
        raise model_management.InterruptProcessingException()

    monkeypatch.setattr(model_management, "throw_exception_if_processing_interrupted", _raise_interrupt)
    clip_int = _StreamClip({1: "hi"}, [1])
    with pytest.raises(model_management.InterruptProcessingException):
        textgen_nodes.UC_TextGenerate.execute(clip_int, "p", "", 0, 16, {"sampling_mode": "off"})

    fp_128 = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", repetition_stop_tokens=128)
    fp_64 = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", repetition_stop_tokens=64)
    fp_0 = textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", repetition_stop_tokens=0)
    assert len({fp_128, fp_64, fp_0}) == 3
    assert textgen_nodes.UC_TextGenerate.fingerprint_inputs(prompt="p", repetition_stop_tokens=None) == fp_128


def test_load_qwen_generation_model_options():
    calls = []

    class _FakeQwenModel:

        def __init__(self):
            self.transformer = object()
            self.execution_device = torch.device("cpu")

        def process_tokens(self, *args, **kwargs):
            return None

        def reset_clip_options(self):
            calls.append(("reset", None))

        def set_clip_options(self, options):
            calls.append(("set", dict(options)))

    class _FakeLoadPatcher:
        load_device = torch.device("cpu")

    class _FakeLoadClip:

        def __init__(self):
            self.cond_stage_model = _FakeQwenModel()
            self.patcher = _FakeLoadPatcher()

        def load_model(self, *args):
            calls.append(("load", args))

    dummy_tokens = {"qwen3vl": [[(1, 1.0)]]}
    dummy_state = object()
    loaded_model, loaded_device = textgen_helpers._load_qwen_generation_model(_FakeLoadClip(), tokens=dummy_tokens, mtp=True, model_state=dummy_state)
    assert loaded_model is not None and loaded_device == torch.device("cpu")
    assert calls == [
        ("reset", None),
        ("set", {
            "mtp": True
        }),
        ("load", (dummy_tokens, )),
        ("set", {
            "layer": None,
            "execution_device": torch.device("cpu"),
            "model_state": dummy_state
        }),
    ]


def test_project_source_has_no_builtin_eval_calls():
    offenders = []
    tracked = subprocess.run(["git", "ls-files", "--", "*.py"], cwd=CUSTOM_NODE_ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
    source_paths = (CUSTOM_NODE_ROOT / relative_path for relative_path in tracked if pathlib.PurePosixPath(relative_path).parent == pathlib.PurePosixPath("."))
    for source_path in source_paths:
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "eval":
                offenders.append(f"{source_path.name}:{node.lineno}")
    assert offenders == []


def test_truncated_response_schema_continuation_helpers_and_node_contract(monkeypatch):
    import contextlib

    schema = {
        "type": "object",
        "properties": {
            "timeline": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "start_seconds": {
                            "type": "number"
                        },
                        "end_seconds": {
                            "type": "number"
                        },
                        "visual": {
                            "type": "string"
                        },
                    },
                    "required": ["start_seconds", "end_seconds", "visual"],
                },
            },
            "audio_channels": {
                "type": "object"
            },
        },
        "required": ["timeline", "audio_channels"],
    }

    expected_json = '{"timeline":[{"start_seconds":0,"end_seconds":2,"visual":"walks"}],"audio_channels":{}}'
    partial_prefix = '{"timeline":[{"start_seconds":0'

    assert textgen_helpers.is_truncated_response_schema_json(expected_json, schema) is False
    assert textgen_helpers.is_truncated_response_schema_json('{"timeline":[{"start_seconds":0,"end_seconds":2,"visual":"walks"}]}', schema) is False
    assert textgen_helpers.is_truncated_response_schema_json("Here is the scene breakdown.", schema) is False
    assert textgen_helpers.is_truncated_response_schema_json(partial_prefix, schema) is True
    assert textgen_helpers.is_truncated_response_schema_json('{"timeline":[{"start_seconds":0,"end_seconds":', schema) is True
    assert textgen_helpers.is_truncated_response_schema_json('{"timeline":[{"start_seconds":0,"end_seconds":1,"visual":"cut mid', schema) is True

    class _BosClip:

        class tokenizer:
            clip_name = "qwen35"

        def tokenize(self, text, **kwargs):
            return {"qwen35": [[(151643, 1.0)]]}

    assert textgen_helpers.build_empty_continuation_tokens(_BosClip(), None) == {"qwen35": [[]]}
    assert textgen_helpers.build_empty_continuation_tokens(_BosClip(), {"qwen3_4b": [[(1, 1.0)]]}) == {"qwen3_4b": [[]]}

    cap_meta = {"capacity": 4096, "length": 3700, "pending": [42]}
    fitted_default, _avail_default, saved_default = textgen_helpers.fit_stateful_repair_max_length(cap_meta, {"qwen35": [[]]}, 2048, 2048)
    assert fitted_default is None
    assert saved_default == 4096
    fitted_cont, _avail_cont, saved_cont = textgen_helpers.fit_stateful_repair_max_length(cap_meta, {"qwen35": [[]]}, 2048, 0, min_viable_tokens=128)
    assert fitted_cont == 363
    assert saved_cont == 4096

    recorded_ctx = []

    @contextlib.contextmanager
    def _spy_schema_ctx(_clip, _schema, **kwargs):
        recorded_ctx.append(dict(kwargs))
        yield

    monkeypatch.setattr(textgen_nodes, "schema_guided_generation_context", _spy_schema_ctx)
    monkeypatch.setattr(textgen_nodes, "detect_textgen_template", lambda _clip: "qwen35")
    monkeypatch.setattr(textgen_nodes, "read_clip_attention_config", lambda _clip: (None, 0))
    monkeypatch.setattr(textgen_nodes, "scoped_textgen_attention_backend", lambda *_args, **_kwargs: contextlib.nullcontext())
    monkeypatch.setattr(textgen_nodes, "read_vlm_token_prune_config", lambda _clip: {"mode": "off"})

    class _ContinuationClip:
        patcher = None

        class tokenizer:
            clip_name = "qwen35"

        def __init__(self, chunks, save_pending=False):
            self.chunks = list(chunks)
            self.save_pending = save_pending
            self.tokenize_calls = []
            self.generate_calls = []
            self._call_idx = 0

        def tokenize(self, prompt, **kwargs):
            self.tokenize_calls.append((prompt, dict(kwargs)))
            if prompt == "":
                return {"qwen35": [[(151643, 1.0)]]}
            return {"qwen35": [[(1, 1.0)]]}

        def generate(self, tokens, **kwargs):
            idx = self._call_idx
            self._call_idx += 1
            self.generate_calls.append((tokens, dict(kwargs)))
            state = kwargs.get("state")
            if self.save_pending and idx == 0 and state is not None:
                state.metadata.update({"pending": [1], "length": 100, "capacity": 4096})
            return [10 + idx]

        def decode(self, ids, skip_special_tokens=True):
            return "".join(self.chunks[i - 10] for i in ids)

    stateful_clip = _ContinuationClip(
        [
            '"timeline":[{"start_seconds":0',
            ',"end_seconds":2,"visual":"walks"}],"audio_channels":{}}',
        ],
        save_pending=True,
    )
    stateful_res = textgen_nodes.UC_TextGenerate.execute(
        stateful_clip,
        "describe",
        "",
        0,
        1,
        {"sampling_mode": "off"},
        response_schema=schema,
        schema_repair_retries=3,
    )
    assert len(stateful_clip.generate_calls) == 2
    assert stateful_clip.generate_calls[1][0] == {"qwen35": [[]]}
    assert recorded_ctx[1]["prefilled_open"] == partial_prefix
    assert stateful_res.args[0] == [expected_json]

    recorded_ctx.clear()
    stateless_clip = _ContinuationClip(
        [
            '"timeline":[{"start_seconds":0',
            ',"end_seconds":2,"visual":"walks"}]}',
            '"timeline":[{"start_seconds":0,"end_seconds":2,"visual":"walks"}],"audio_channels":{}}',
        ],
        save_pending=False,
    )
    stateless_res = textgen_nodes.UC_TextGenerate.execute(
        stateless_clip,
        "describe",
        "",
        0,
        1,
        {"sampling_mode": "off"},
        response_schema=schema,
        schema_repair_retries=3,
    )
    non_empty_prompts = [prompt for prompt, _kwargs in stateless_clip.tokenize_calls if prompt]
    assert len(stateless_clip.generate_calls) == 3
    assert len(non_empty_prompts) == 3
    assert non_empty_prompts[1].endswith(partial_prefix)
    assert "Your previous JSON response did not match" not in non_empty_prompts[1]
    assert recorded_ctx[1]["prefilled_open"] == partial_prefix
    assert "Your previous JSON response did not match" in non_empty_prompts[2]
    assert recorded_ctx[2]["prefilled_open"] == "{"
    assert stateless_res.args[0] == [expected_json]

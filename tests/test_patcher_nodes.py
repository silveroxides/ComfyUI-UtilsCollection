import copy
import logging
import pathlib
import sys
import types

import comfy.ldm.modules.attention
import comfy.model_patcher
import pytest
import torch

CUSTOM_NODE_ROOT = pathlib.Path(__file__).parents[1]
PACKAGE_NAME = "utils_collection_patcher_test"
package = types.ModuleType(PACKAGE_NAME)
package.__path__ = [str(CUSTOM_NODE_ROOT)]
sys.modules.setdefault(PACKAGE_NAME, package)

from utils_collection_patcher_test.helpers import patcher_helpers
from utils_collection_patcher_test.helpers.minimax_h3_cache_helpers import H3EncoderCache, clip_description
from utils_collection_patcher_test.nodes import patcher_nodes


def test_unified_attention_schema_keeps_mode_settings_separate():
    schema = patcher_nodes.UC_UnifiedAttentionPatcher.define_schema()
    inputs = {value.id: value for value in schema.inputs}
    attention_mode = inputs["attention_mode"]
    options = {option.key: option for option in attention_mode.options}

    assert schema.node_id == "UC_UnifiedAttentionPatcher"
    assert [option.key for option in attention_mode.options] == ["disabled", "ComfyKitchen", "FlashAttention", "SageAttention", "Sparse / Spark-Attn", "Sparse / MiniMax H3 SLA", "Sparse / MiniMax H3 Sol"]
    assert options["ComfyKitchen"].inputs == []
    assert [value.id for value in options["FlashAttention"].inputs] == ["allow_compile"]
    assert [value.id for value in options["SageAttention"].inputs] == ["sage_mode", "allow_compile", "h3_memory_optimizations"]
    assert [value.id for value in options["Sparse / Spark-Attn"].inputs] == ["keep_percent", "start_percent", "end_percent", "min_tokens", "dense_blocks", "sink_conditioning", "dense_backend"]
    spark_inputs = {value.id: value for value in options["Sparse / Spark-Attn"].inputs}
    assert spark_inputs["min_tokens"].default == 0
    assert spark_inputs["dense_backend"].default == "pytorch"
    assert all(value.tooltip for value in options["Sparse / Spark-Attn"].inputs)
    assert [value.id for value in options["Sparse / MiniMax H3 SLA"].inputs] == ["sparsity", "block_size", "dense_tail_steps", "protect_reference_media", "dense_backend", "minimax_h3_sla_config"]
    assert [value.id for value in options["Sparse / MiniMax H3 Sol"].inputs] == ["tau", "block_size", "start_percent", "end_percent", "sink_conditioning", "dense_backend"]
    assert options["Sparse / MiniMax H3 SLA"].inputs[-1].optional
    sla_inputs = {value.id: value for value in options["Sparse / MiniMax H3 SLA"].inputs}
    assert sla_inputs["sparsity"].default == 0.9
    assert sla_inputs["block_size"].options == [32, 64, 128]
    assert sla_inputs["block_size"].default == 32
    assert sla_inputs["dense_tail_steps"].default == 1
    assert sla_inputs["protect_reference_media"].options == ["Off", "Light", "Heavy Enforcement"]
    assert sla_inputs["protect_reference_media"].default == "Light"
    assert sla_inputs["dense_backend"].options == list(patcher_helpers.SLA_DENSE_BACKENDS)
    assert sla_inputs["dense_backend"].default == "comfy_kitchen"
    assert "Sparse / MiniMax H3 Radial" not in options
    assert len(options["SageAttention"].inputs) + 1 == 4


def test_unified_attention_spark_attn_guard_and_routing(monkeypatch, caplog):

    class FakeSampling:

        def percent_to_sigma(self, percent):
            return 1.0 - float(percent)

    class FakeModel:

        def __init__(self):
            self.model_options = {"transformer_options": {}}
            self.callbacks = {}
            self.wrappers = {}

        def clone(self):
            cloned = FakeModel()
            cloned.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
            return cloned

        def get_model_object(self, name):
            if name == "model_sampling":
                return FakeSampling()
            return object()

        def add_callback_with_key(self, callback_type, key, callback):
            self.callbacks[(callback_type, key)] = callback

        def remove_wrappers_with_key(self, wrapper_type, key):
            self.wrappers.pop((wrapper_type, key), None)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers[(wrapper_type, key)] = wrapper

    mode_payload = {
        "attention_mode": "Sparse / Spark-Attn",
        "keep_percent": 25.0,
        "start_percent": 0.0,
        "end_percent": 1.0,
        "min_tokens": 128,
        "dense_blocks": "0, 2-3",
        "sink_conditioning": "exact_kv_and_rows",
        "dense_backend": "auto",
    }

    # Older comfy-kitchen wheel missing key_order_from fails fast with a clear message.
    old_ck = types.SimpleNamespace(sol_attn=lambda q, k, v, tau=1.0: q, sol_attn_is_available=lambda device=None: True)
    monkeypatch.setattr(patcher_helpers, "_load_comfy_kitchen", lambda: old_ck)
    monkeypatch.setattr(patcher_helpers, "_is_amd_gpu", lambda: False)
    monkeypatch.setattr(patcher_helpers.comfy.model_management, "get_torch_device", lambda: torch.device("cuda"))
    with pytest.raises(RuntimeError, match="comfy-kitchen"):
        patcher_nodes.UC_UnifiedAttentionPatcher.execute(FakeModel(), mode_payload)

    # AMD/ROCm with pre-PR-368 HIP backend (no sol_key_order) fails fast; PR-368+ HIP succeeds.
    calls = []

    def fake_sol_attn(q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None, topk_ratio=0.0, token_aug=0, key_order_from=None):
        calls.append({"head_dim": q.shape[-1], "topk_ratio": topk_ratio, "sink_blocks": sink_blocks, "sink_q": sink_q, "key_order_from": key_order_from, "token_aug": token_aug})
        return q + 1.0

    pre_hip_ck = types.SimpleNamespace(
        sol_attn=fake_sol_attn,
        sol_attn_is_available=lambda device=None: True,
        backends=types.SimpleNamespace(hip=types.SimpleNamespace()),
    )
    monkeypatch.setattr(patcher_helpers, "_load_comfy_kitchen", lambda: pre_hip_ck)
    monkeypatch.setattr(patcher_helpers, "_is_amd_gpu", lambda: True)
    with pytest.raises(RuntimeError, match="PR 368"):
        patcher_nodes.UC_UnifiedAttentionPatcher.execute(FakeModel(), mode_payload)

    hip_ck = types.SimpleNamespace(
        sol_attn=fake_sol_attn,
        sol_attn_is_available=lambda device=None, head_dim=128: head_dim in (64, 96, 128, 256),
        backends=types.SimpleNamespace(hip=types.SimpleNamespace(sol_key_order=object())),
    )
    monkeypatch.setattr(patcher_helpers, "_load_comfy_kitchen", lambda: hip_ck)
    assert patcher_helpers.check_spark_attn_available(ck=hip_ck) == (True, None)

    # Pre-#392 build (1-arg sol_attn_is_available) only accepts head_dim=128; #392+ accepts 64/96/128/256.
    assert patcher_helpers._spark_head_dim_available(pre_hip_ck, torch.device("cuda"), 128) is True
    assert patcher_helpers._spark_head_dim_available(pre_hip_ck, torch.device("cuda"), 64) is False
    assert patcher_helpers._spark_head_dim_available(hip_ck, torch.device("cuda"), 64) is True
    assert patcher_helpers._spark_head_dim_available(hip_ck, torch.device("cuda"), 96) is True
    assert patcher_helpers._spark_head_dim_available(hip_ck, torch.device("cuda"), 256) is True
    assert patcher_helpers._spark_head_dim_available(hip_ck, torch.device("cuda"), 80) is False

    # Chunked RoPE constraints: head_dim=96 rejects rope_split_half=False; head_dim=256 requires rot_dim % 16 == 0.
    pe_96 = torch.zeros((1, 1, 128, 48, 2, 2))
    assert patcher_helpers._spark_chunked_rope_ineligible_reason(pe_96, 96, rope_split_half=False) is not None
    assert patcher_helpers._spark_chunked_rope_ineligible_reason(pe_96, 96, rope_split_half=True) is None
    pe_256_bad = torch.zeros((1, 1, 128, 12, 2, 2))  # rot_dim=24, not multiple of 16
    pe_256_ok = torch.zeros((1, 1, 128, 64, 2, 2))  # rot_dim=128, multiple of 16
    assert patcher_helpers._spark_chunked_rope_ineligible_reason(pe_256_bad, 256, rope_split_half=False) is not None
    assert patcher_helpers._spark_chunked_rope_ineligible_reason(pe_256_ok, 256, rope_split_half=False) is None

    # Valid NVIDIA + updated wheel patches model and routes eligible calls.
    monkeypatch.setattr(patcher_helpers, "_is_amd_gpu", lambda: False)
    patched = patcher_nodes.UC_UnifiedAttentionPatcher.execute(FakeModel(), mode_payload).result[0]
    override = patched.model_options["transformer_options"]["optimized_attention_override"]
    assert hasattr(override, "container_function")

    dense_calls = []

    def fake_dense(q, k, v, heads, **kwargs):
        dense_calls.append(q.shape)
        return q

    monkeypatch.setattr(patcher_helpers, "_spark_ineligible_reason", lambda q, k, v, dim_head, ck: None)
    q = torch.zeros((1, 256, 128), dtype=torch.bfloat16)
    layout = types.SimpleNamespace(seq_len=256, segments=[(0, 100, "text"), (100, 256, "video")])

    # Eligible call with MiniMax H3 layout -> prefix 100 rounds to 2 blocks -> key_order_from=128.
    out = override(fake_dense, q, q, q, heads=1, transformer_options={"minimax_h3_layout": layout, "block_index": 1})
    assert out.shape == (1, 256, 128)
    assert len(calls) == 1
    assert calls[0] == {"head_dim": 128, "topk_ratio": 0.25, "sink_blocks": [0, 2], "sink_q": [0, 2], "key_order_from": 128, "token_aug": 0}

    # When rounded sink blocks cover the whole sequence (sink[1]*64 >= tokens), key_order_from becomes None.
    q_short = torch.zeros((1, 130, 64), dtype=torch.bfloat16)
    layout_short = types.SimpleNamespace(seq_len=130, segments=[(0, 129, "text"), (129, 130, "video")])
    out_short = override(fake_dense, q_short, q_short, q_short, heads=1, transformer_options={"minimax_h3_layout": layout_short, "block_index": 1})
    assert out_short.shape == (1, 130, 64)
    assert len(calls) == 2
    assert calls[1] == {"head_dim": 64, "topk_ratio": 0.25, "sink_blocks": [0, 3], "sink_q": [0, 3], "key_order_from": None, "token_aug": 0}

    # Block in dense_blocks ("0, 2-3") and masked call both fall back to dense and emit WARNING logs.
    with caplog.at_level(logging.WARNING):
        override(fake_dense, q, q, q, heads=1, transformer_options={"block_index": 3})
        override(fake_dense, q, q, q, heads=1, mask=torch.ones((1, 1, 256, 256)), transformer_options={"block_index": 1})
    assert len(calls) == 2
    assert len(dense_calls) == 2
    assert any("Spark-Attn falling back to dense" in record.message and "dense_blocks" in record.message for record in caplog.records)
    assert any("Spark-Attn falling back to dense" in record.message and "attention mask" in record.message for record in caplog.records)

    # A per-call ValueError falls back to dense for that call only without disabling subsequent eligible calls.
    reject_once = {"flag": True}

    def flaky_sol_attn(q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None, topk_ratio=0.0, token_aug=0, key_order_from=None):
        if reject_once["flag"]:
            reject_once["flag"] = False
            raise ValueError("simulated per-layer constraint")
        return fake_sol_attn(q, k, v, tau=tau, scale=scale, sink_blocks=sink_blocks, sink_q=sink_q, topk_ratio=topk_ratio, token_aug=token_aug, key_order_from=key_order_from)

    hip_ck.sol_attn = flaky_sol_attn
    override(fake_dense, q, q, q, heads=1, transformer_options={"block_index": 1})
    override(fake_dense, q, q, q, heads=1, transformer_options={"block_index": 1})
    assert len(dense_calls) == 3
    assert len(calls) == 3


def test_minimax_h3_projection_schema_exposes_clip_contract(monkeypatch):
    monkeypatch.setattr(patcher_nodes, "list_minimax_h3_projections", lambda: ["mmh3-4b.safetensors"])

    schema = patcher_nodes.UC_MiniMaxH3ClipProjectionPatcher.define_schema()

    assert schema.node_id == "UC_MiniMaxH3ClipProjectionPatcher"
    assert [value.id for value in schema.inputs] == ["clip", "projection"]
    assert schema.inputs[1].options == ["mmh3-4b.safetensors"]
    assert "ComfyUI/models/clip_projections" in schema.inputs[1].tooltip
    assert "README.md" in schema.inputs[1].tooltip
    assert len(schema.outputs) == 1


def test_minimax_h3_radial_config_returns_typed_runtime_value():
    result = patcher_nodes.UC_MiniMaxH3RadialAttentionConfig.execute(1, 2, 3, 128, 0.4, True)
    config = result.args[0]

    assert isinstance(config, patcher_helpers.MiniMaxH3RadialAttentionConfig)
    assert config == patcher_helpers.MiniMaxH3RadialAttentionConfig(1, 2, 3, 128, 0.4, True)


def test_minimax_h3_sla_config_returns_typed_runtime_value():
    config = patcher_nodes.UC_MiniMaxH3SlaAttentionConfig.execute(4096, "0,2-3", False, False, True).result[0]

    assert isinstance(config, patcher_helpers.MiniMaxH3SlaAttentionConfig)
    assert config == patcher_helpers.MiniMaxH3SlaAttentionConfig(minimum_sequence_length=4096, dense_steps="0,2-3", protect_audio=False, disable_fp16_accumulation=False, stabilize_routing=True)


def test_minimax_h3_sla_config_schema_owns_only_config_controls():
    schema = patcher_nodes.UC_MiniMaxH3SlaAttentionConfig.define_schema()
    inputs = {value.id: value for value in schema.inputs}

    assert list(inputs) == ["minimum_sequence_length", "dense_steps", "protect_audio", "disable_fp16_accumulation", "stabilize_routing"]
    assert inputs["minimum_sequence_length"].default == 8192
    assert inputs["dense_steps"].default == "0"
    assert inputs["protect_audio"].default is True
    assert inputs["disable_fp16_accumulation"].default is True
    assert inputs["stabilize_routing"].default is False


def test_unified_h3_sla_combines_main_and_typed_controls(monkeypatch):
    typed_config = patcher_nodes.UC_MiniMaxH3SlaAttentionConfig.execute(4096, "1-2", False, False, True).result[0]
    monkeypatch.setattr(patcher_helpers, "_patch_h3_sla_attention", lambda _model, config: config)

    config = patcher_helpers.patch_unified_attention_model(object(), {"attention_mode": "Sparse / MiniMax H3 SLA", "sparsity": 0.85, "block_size": 128, "dense_tail_steps": 2, "protect_reference_media": "Heavy Enforcement", "dense_backend": "pytorch", "minimax_h3_sla_config": typed_config})

    assert config == patcher_helpers.MiniMaxH3SlaAttentionConfig(sparsity=0.85, block_size=128, dense_tail_steps=2, protect_reference_media="Heavy Enforcement", dense_backend="pytorch", minimum_sequence_length=4096, dense_steps="1-2", protect_audio=False, disable_fp16_accumulation=False, stabilize_routing=True)


def test_h3_sla_parses_dense_steps_and_rejects_invalid_public_values(caplog):
    assert patcher_helpers._parse_h3_sla_dense_steps("0, 2-4, 7-6") == frozenset({0, 2, 3, 4, 6, 7})
    with caplog.at_level(logging.WARNING, logger=patcher_helpers.__name__):
        assert patcher_helpers._parse_h3_sla_dense_steps("bad,-1") == frozenset()
    assert "ignoring invalid dense step" in caplog.text

    with pytest.raises(ValueError, match="reference-media protection"):
        patcher_helpers.MiniMaxH3SlaAttentionConfig(protect_reference_media="invalid").validate()
    with pytest.raises(ValueError, match="dense backend"):
        patcher_helpers.MiniMaxH3SlaAttentionConfig(dense_backend="invalid").validate()


def test_h3_sla_dense_backend_selection_and_failure(monkeypatch):
    assert patcher_helpers._resolve_h3_sla_dense_backend("auto") is None
    assert callable(patcher_helpers._resolve_h3_sla_dense_backend("pytorch"))
    assert callable(patcher_helpers._resolve_h3_sla_dense_backend("comfy_kitchen"))

    for name in ("attention_comfy_kitchen_int8", "attention_ck", "attention_composable_kernel"):
        monkeypatch.setattr(patcher_helpers.comfy.ldm.modules.attention, name, None, raising=False)
    with pytest.raises(RuntimeError, match="comfy_kitchen is unavailable"):
        patcher_helpers._resolve_h3_sla_dense_backend("comfy_kitchen")


def test_unified_attention_disabled_returns_original_model(monkeypatch):
    model = object()

    assert patcher_helpers.patch_unified_attention_model(model, {"attention_mode": "disabled"}) is model

    class FakeModelPatcher:

        def __init__(self):
            self.model_options = {"transformer_options": {}}
            self.applied = None

        def clone(self):
            return FakeModelPatcher()

        def set_model_optimized_attention(self, fn):
            self.applied = fn

    ck_fn = lambda *a, **kw: "ck"
    pt_fn = lambda *a, **kw: "pt"
    base = FakeModelPatcher()
    monkeypatch.setattr(patcher_helpers.comfy.ldm.modules.attention, "get_attention_function", lambda name, default=None: ck_fn if name == "comfy_kitchen_int8" else pt_fn)
    patched = patcher_helpers.patch_unified_attention_model(base, {"attention_mode": "ComfyKitchen"})
    assert patched is not base and patched.applied is ck_fn
    assert patched.model_options["transformer_options"][patcher_helpers.UNIFIED_ATTENTION_OWNER_KEY] == "ComfyKitchen"

    monkeypatch.setattr(patcher_helpers.comfy.ldm.modules.attention, "get_attention_function", lambda name, default=None: None if name == "comfy_kitchen_int8" else pt_fn)
    fallback_patched = patcher_helpers.patch_unified_attention_model(base, {"attention_mode": "ComfyKitchen"})
    assert fallback_patched.applied is pt_fn


def test_unified_h3_radial_uses_clone_scoped_wrapper_and_block_patches(monkeypatch):

    class FakeAttention:
        head_dim = 128

        def forward(self, x, rope_freqs=None, transformer_options=None):
            return x

    class FakeBlock:

        def __init__(self):
            self.attn = FakeAttention()

    class FakeH3:
        head_dim = 128

        def __init__(self):
            self.blocks = [FakeBlock() for _ in range(3)]

    monkeypatch.setattr(patcher_helpers.minimax_model, "MiniMaxH3Model", FakeH3)

    class FakePatcher:

        def __init__(self, diffusion):
            self.model = types.SimpleNamespace(diffusion_model=diffusion)
            self.model_options = {"transformer_options": {}}
            self.object_patches = {}
            self.wrappers = {}

        def clone(self):
            return FakePatcher(self.model.diffusion_model)

        def get_model_object(self, _name):
            return self.model.diffusion_model

        def add_object_patch(self, path, value):
            self.object_patches[path] = value

        def remove_wrappers_with_key(self, wrapper_type, key):
            self.wrappers.get(wrapper_type, {}).pop(key, None)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers.setdefault(wrapper_type, {})[key] = [wrapper]

    original = FakePatcher(FakeH3())
    config = patcher_helpers.MiniMaxH3RadialAttentionConfig(dense_blocks=1)
    patched = patcher_helpers.patch_unified_attention_model(original, {"attention_mode": "Sparse / MiniMax H3 Radial", "minimax_h3_radial_config": config})

    assert original.object_patches == {}
    assert sorted(patched.object_patches) == ["diffusion_model.blocks.1.attn.forward", "diffusion_model.blocks.2.attn.forward"]
    wrappers = patched.wrappers[patcher_helpers.comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]
    assert patcher_helpers.MINIMAX_H3_RADIAL_WRAPPER_KEY in wrappers


def test_unified_h3_sla_uses_clone_scoped_override_and_wrapper(monkeypatch):

    class FakeAttention:
        head_dim = 128

    class FakeBlock:

        def __init__(self):
            self.attn = FakeAttention()

    class FakeH3:

        def __init__(self):
            self.blocks = [FakeBlock(), FakeBlock()]

    monkeypatch.setattr(patcher_helpers.minimax_model, "MiniMaxH3Model", FakeH3)

    class FakePatcher:

        def __init__(self, diffusion):
            self.model = types.SimpleNamespace(diffusion_model=diffusion)
            self.model_options = {"transformer_options": {}}
            self.wrappers = {}

        def clone(self):
            return FakePatcher(self.model.diffusion_model)

        def get_model_object(self, _name):
            return self.model.diffusion_model

        def remove_wrappers_with_key(self, wrapper_type, key):
            self.wrappers.get(wrapper_type, {}).pop(key, None)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers.setdefault(wrapper_type, {})[key] = [wrapper]

    original = FakePatcher(FakeH3())
    patched = patcher_helpers.patch_unified_attention_model(original, {"attention_mode": "Sparse / MiniMax H3 SLA", "dense_backend": "auto"})

    assert patched is not original
    assert "optimized_attention_override" not in original.model_options["transformer_options"]
    assert "optimized_attention_override" in patched.model_options["transformer_options"]
    wrappers = patched.wrappers[patcher_helpers.comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]
    assert patcher_helpers.MINIMAX_H3_SLA_WRAPPER_KEY in wrappers
    outer_wrappers = patched.wrappers[patcher_helpers.comfy.patcher_extension.WrappersMP.OUTER_SAMPLE]
    assert patcher_helpers.MINIMAX_H3_SLA_SAMPLING_SCOPE_KEY in outer_wrappers

    q = torch.zeros((1, 1, 8, 128))
    fallback = lambda q, _k, _v, _heads, **_kwargs: q
    override = patched.model_options["transformer_options"]["optimized_attention_override"]
    assert override(fallback, q, q, q, 1, skip_reshape=True, transformer_options={}) is q


def test_h3_sla_dense_fallback_and_protected_block_selection(caplog):
    config = patcher_helpers.MiniMaxH3SlaAttentionConfig(sparsity=0.5, block_size=64, minimum_sequence_length=0)
    q = torch.randn((1, 1, 128, 128))
    k = torch.randn((1, 1, 128, 128))
    selected, count, _history = patcher_helpers._sla_select_blocks(q, k, config, ((0, 64), ), (), None)

    assert count == 2
    assert torch.all((selected == 0).any(dim=-1))

    bf16_selected, bf16_count, _history = patcher_helpers._sla_select_blocks(q.to(torch.bfloat16), k.to(torch.bfloat16), config, ((0, 64), ), (), None)
    assert bf16_count == 2
    assert torch.all((bf16_selected == 0).any(dim=-1))

    state = {"history": {}}
    override = patcher_helpers._make_h3_sla_override(config, state)
    dense_state = {patcher_helpers.MINIMAX_H3_SLA_STATE_KEY: {"dense": True}}
    with caplog.at_level(logging.INFO, logger=patcher_helpers.__name__):
        result = override(lambda q, *_args, **_kwargs: q, q, k, k, 1, skip_reshape=True, transformer_options=dense_state)
    assert result.shape == (1, 1, 128, 128)
    assert "MiniMax H3 SLA using dense attention" in caplog.text


@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_h3_sla_selects_each_exposed_block_size(block_size):
    config = patcher_helpers.MiniMaxH3SlaAttentionConfig(block_size=block_size, sparsity=0.5, minimum_sequence_length=0)
    q = torch.randn((1, 1, 256, 128))
    k = torch.randn((1, 1, 256, 128))

    selected, count, _history = patcher_helpers._sla_select_blocks(q, k, config, (), (), None)

    expected_key_blocks = 4 if block_size == 128 else 256 // block_size
    assert selected.shape[-2:] == (256 // block_size, count)
    assert count == expected_key_blocks // 2


def test_h3_sla_reference_protection_modes_add_reference_quota():
    q = torch.randn((1, 1, 128, 128))
    k = torch.randn((1, 1, 128, 128))
    counts = {}
    for mode in patcher_helpers.SLA_REFERENCE_PROTECTION_MODES:
        _selected, counts[mode], _history = patcher_helpers._sla_select_blocks(q, k, patcher_helpers.MiniMaxH3SlaAttentionConfig(sparsity=0.5, block_size=32, minimum_sequence_length=0, protect_reference_media=mode), (), ((0, 128), ), None)

    assert counts == {"Off": 2, "Light": 3, "Heavy Enforcement": 4}


def test_h3_sla_triton_launch_ladder_retries_and_caches_success(monkeypatch):

    class OutOfResources(RuntimeError):
        pass

    calls = []

    class FakeKernel:

        def __getitem__(self, _grid):

            def launch(*_args, **kwargs):
                calls.append((kwargs["num_warps"], kwargs["num_stages"]))
                if len(calls) == 1:
                    raise OutOfResources("first launch cannot fit")

            return launch

    monkeypatch.setattr(patcher_helpers, "triton", types.SimpleNamespace(cdiv=lambda value, block: (value + block - 1) // block, runtime=types.SimpleNamespace(errors=types.SimpleNamespace(OutOfResources=OutOfResources))))
    monkeypatch.setattr(patcher_helpers, "_sla_attention_kernel", FakeKernel())
    patcher_helpers._SLA_TRITON_CHOSEN.clear()
    q = torch.zeros((1, 1, 32, 128))

    output = patcher_helpers._sla_sparse_attention(q, q, q, torch.zeros((1, 1, 1, 1), dtype=torch.int32), 1, patcher_helpers.MiniMaxH3SlaAttentionConfig(block_size=32))

    assert output.shape == (1, 32, 1, 128)
    assert calls == list(patcher_helpers.SLA_TRITON_LAUNCH_LADDER[(32, 32)][:2])
    assert patcher_helpers._SLA_TRITON_CHOSEN[(32, 32, 128)] == calls[-1]


def test_h3_sla_dense_step_selection_unions_explicit_and_tail_steps():
    config = patcher_helpers.MiniMaxH3SlaAttentionConfig(dense_steps="0,2-3", dense_tail_steps=1)
    sample_sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])

    def at(sigma):
        return {"sample_sigmas": sample_sigmas, "sigmas": torch.tensor([sigma])}

    assert patcher_helpers._sla_dense_step(at(1.0), config) == "sampling step 0 is configured dense"
    assert patcher_helpers._sla_dense_step(at(0.75), config) is None
    assert patcher_helpers._sla_dense_step(at(0.5), config) == "sampling step 2 is configured dense"
    assert patcher_helpers._sla_dense_step(at(0.25), config) == "sampling step 3 is configured dense"
    tail_config = patcher_helpers.MiniMaxH3SlaAttentionConfig(dense_steps="", dense_tail_steps=1)
    assert patcher_helpers._sla_dense_step(at(0.75), tail_config) is None
    assert patcher_helpers._sla_dense_step(at(0.25), tail_config) == "one of the final 1 sampler steps is configured dense"


@pytest.mark.skipif(not torch.cuda.is_available() or patcher_helpers.triton is None, reason="MiniMax H3 SLA runs on CUDA with Triton.")
@pytest.mark.parametrize("block_size", [32, 128])
def test_h3_sla_runs_sparse_on_core_attention_inputs_without_payload_layout(block_size):
    # Spatial tiles and keyframe context windows drop the payload layout; the model still publishes its own per forward.
    layout = patcher_helpers.minimax_model.PackedLayout(77, 3, 32, 40, 25)
    heads, sequence = 4, layout.seq_len
    config = patcher_helpers.MiniMaxH3SlaAttentionConfig(sparsity=0.5, block_size=block_size, minimum_sequence_length=0, dense_steps="", dense_tail_steps=0)

    def dense_backend(*_args, **_kwargs):
        raise AssertionError(f"SLA fell back to dense attention: {state['reported_fallbacks'] or state['sparse_disabled_reason']}")

    state = {"history": {}, "reported_fallbacks": set(), "sparse_disabled_reason": None, "dense_backend": dense_backend}
    qkv = torch.randn((sequence, 3 * heads * 128), device="cuda", dtype=torch.bfloat16)
    q, k, v = (part.view(sequence, heads, 128).transpose(0, 1).unsqueeze(0) for part in qkv.split(heads * 128, dim=-1))

    def executor(_x, _timestep, _context, options, **_kwargs):
        options["minimax_h3_layout"] = layout
        containers = (comfy.ldm.modules.attention.AttentionTensorContainer(value) for value in (q, k, v))
        return comfy.ldm.modules.attention.optimized_attention(*containers, heads, mask=None, skip_reshape=True, transformer_options=options)

    options = {"optimized_attention_override": patcher_helpers._make_h3_sla_override(config, state), "sample_sigmas": torch.tensor([1.0, 0.5, 0.0]), "sigmas": torch.tensor([0.5])}
    output = patcher_helpers._make_h3_sla_wrapper(config, state)(executor, None, torch.tensor([500.0]), None, options, minimax_payload={})

    # Reference: dense attention restricted to the key blocks routing selected for each query block.
    lookup, _count, _history = patcher_helpers._sla_select_blocks(q, k, config, *patcher_helpers._sla_layout_ranges(layout, config), None)
    key_block = 64 if block_size == 128 else block_size
    selected = torch.zeros((*lookup.shape[:3], -(-sequence // key_block)), dtype=torch.bool, device="cuda").scatter_(-1, lookup.long(), True)
    allowed = selected.repeat_interleave(block_size, dim=2)[:, :, :sequence].repeat_interleave(key_block, dim=3)[..., :sequence]
    expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=allowed).transpose(1, 2).reshape(1, sequence, heads * 128)
    assert output.shape == expected.shape
    torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=2e-2)


def test_h3_sla_sampling_scope_reports_each_run(caplog):
    state = {"history": {0: torch.ones((1, 1, 1, 1), dtype=torch.int32)}, "reported_fallbacks": {"stale reason"}, "sparse_disabled_reason": "stale failure"}
    scope = patcher_helpers.MiniMaxH3SlaSamplingScope(state, patcher_helpers.MiniMaxH3SlaAttentionConfig(disable_fp16_accumulation=False))

    def sample():
        assert state["history"] == {}
        assert state["reported_fallbacks"] == set()
        assert state["sparse_disabled_reason"] is None
        patcher_helpers._report_sla_fallback(state, "configured dense step")
        return "sampled"

    with caplog.at_level(logging.INFO, logger=patcher_helpers.__name__):
        assert scope(sample) == "sampled"
        assert scope(sample) == "sampled"

    assert state["history"] == {}
    assert caplog.text.count("configured dense step") == 2


def test_h3_sla_sampling_scope_restores_reduced_precision_accumulation():
    backend = torch.backends.cuda.matmul
    attributes = [name for name in ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction") if hasattr(backend, name)]
    if not attributes:
        pytest.skip("PyTorch build has no reduced-precision accumulation controls.")
    original = {name: getattr(backend, name) for name in attributes}
    state = {"history": {}, "reported_fallbacks": set(), "sparse_disabled_reason": None}
    scope = patcher_helpers.MiniMaxH3SlaSamplingScope(state, patcher_helpers.MiniMaxH3SlaAttentionConfig())

    def sample():
        assert all(getattr(backend, name) is False for name in attributes)

    scope(sample)

    assert {name: getattr(backend, name) for name in attributes} == original

    def failing_sample():
        raise RuntimeError("sampling failure")

    with pytest.raises(RuntimeError, match="sampling failure"):
        scope(failing_sample)
    assert {name: getattr(backend, name) for name in attributes} == original


def test_unified_h3_memory_optimizations_use_clone_scoped_block_patches(monkeypatch):

    class FakeAttention:

        def forward(self, x, rope_freqs=None, transformer_options=None):
            return x

    class FakeH3:

        def __init__(self):
            self.blocks = [types.SimpleNamespace(attn=FakeAttention()), types.SimpleNamespace(attn=FakeAttention())]

    monkeypatch.setattr(patcher_helpers.minimax_model, "MiniMaxH3Model", FakeH3)
    monkeypatch.setattr(patcher_helpers, "_make_sage_backend", lambda *_args: lambda *args, **_kwargs: args[2])

    class FakePatcher:

        def __init__(self, diffusion):
            self.model = types.SimpleNamespace(diffusion_model=diffusion)
            self.model_options = {"transformer_options": {}}
            self.object_patches = {}
            self.wrappers = {}

        def clone(self):
            return FakePatcher(self.model.diffusion_model)

        def get_model_object(self, _name):
            return self.model.diffusion_model

        def add_object_patch(self, path, value):
            self.object_patches[path] = value

        def remove_wrappers_with_key(self, wrapper_type, key):
            self.wrappers.get(wrapper_type, {}).pop(key, None)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers.setdefault(wrapper_type, {})[key] = wrapper

    patched = patcher_helpers.patch_unified_attention_model(FakePatcher(FakeH3()), {"attention_mode": "SageAttention", "sage_mode": "auto", "h3_memory_optimizations": True})

    assert sorted(patched.object_patches) == ["diffusion_model.blocks.0.attn.forward", "diffusion_model.blocks.1.attn.forward"]


def test_h3_radial_block_mask_keeps_cross_segment_blocks_dense():
    config = patcher_helpers.MiniMaxH3RadialAttentionConfig(block_size=64)
    state = {"config": config, "sequence_length": 256, "video_start": 128, "video_end": 256, "frame_count": 2, "tokens_per_frame": 64}
    mask = patcher_helpers._h3_radial_block_mask(state, torch.device("cpu"))

    assert mask.shape == (4, 4)
    assert mask[:2].all()
    assert mask[:, :2].all()
    assert mask[2:, 2:].all()


def test_h3_radial_maps_adjusted_sigma_to_its_schedule_step():
    config = patcher_helpers.MiniMaxH3RadialAttentionConfig(dense_start_steps=0)
    transformer_options = {"sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}

    assert patcher_helpers._h3_sparse_step(transformer_options, torch.tensor([0.9999]), config)
    assert patcher_helpers._h3_sparse_step(transformer_options, torch.tensor([0.75]), config)
    assert not patcher_helpers._h3_sparse_step(transformer_options, torch.tensor([0.0]), config)


def _cache(*, threshold=0.1, start=0.0, end=1.0, max_steps=2, device="auto", verbose=False):
    cache = patcher_helpers.MiniMaxH3Cache(reuse_threshold=threshold, start_percent=start, end_percent=end, max_steps=max_steps, device=device, verbose=verbose)
    cache.begin(10)
    return cache


def _cache_args(image, timestep, cache_ranges=((0, 4), )):
    return {"img": image, "timestep": torch.tensor([timestep]), "cache_ranges": cache_ranges, "block_count": 2}


def test_schema_exposes_stable_cache_controls():
    schema = patcher_nodes.UC_MiniMaxH3Cache.define_schema()
    inputs = {value.id: value for value in schema.inputs}

    assert schema.node_id == "UC_MiniMaxH3Cache"
    assert not schema.is_experimental
    assert [value.id for value in schema.inputs] == ["model", "reuse_threshold", "start_percent", "end_percent", "max_steps", "device", "verbose"]
    assert inputs["reuse_threshold"].default == 0.05
    assert inputs["start_percent"].default == 0.15
    assert inputs["end_percent"].default == 0.9
    assert inputs["max_steps"].default == 2
    assert inputs["device"].default == "auto"


def test_cache_reuses_residual_then_honors_maximum_skip_count():
    cache = _cache(max_steps=1)
    calls = []

    def original(args):
        calls.append(args["img"].clone())
        return {"img": args["img"] + 2.0}

    first = torch.ones((4, 8))
    assert torch.equal(cache(_cache_args(first, 1000.0), {"original_block": original})["img"], first + 2.0)

    second = first + 0.001
    skipped = cache(_cache_args(second, 900.0), {"original_block": original})["img"]
    assert torch.allclose(skipped, second + 2.0)
    assert len(calls) == 1

    third = first + 0.002
    cache(_cache_args(third, 800.0), {"original_block": original})
    assert len(calls) == 2


def test_cache_recomputes_for_threshold_range_and_layout_changes():
    calls = []

    def original(args):
        calls.append(args["img"].clone())
        return {"img": args["img"] + 1.0}

    cache = _cache(threshold=0.01)
    cache(_cache_args(torch.ones((4, 8)), 1000.0), {"original_block": original})
    cache(_cache_args(torch.full((4, 8), 2.0), 900.0), {"original_block": original})
    assert len(calls) == 2

    range_cache = _cache(start=0.5)
    range_cache(_cache_args(torch.ones((4, 8)), 1000.0), {"original_block": original})
    range_cache(_cache_args(torch.ones((4, 8)), 900.0), {"original_block": original})
    assert len(calls) == 4

    layout_cache = _cache()
    layout_cache(_cache_args(torch.ones((4, 8)), 1000.0), {"original_block": original})
    layout_cache(_cache_args(torch.ones((4, 8)), 900.0, ((1, 4), )), {"original_block": original})
    assert len(calls) == 6


def test_cpu_cache_preserves_output_shape_and_dtype():
    cache = _cache(device="cpu")

    def original(args):
        return {"img": args["img"] + 0.5}

    image = torch.ones((4, 8), dtype=torch.float32)
    cache(_cache_args(image, 1000.0), {"original_block": original})
    output = cache(_cache_args(image + 0.001, 900.0), {"original_block": original})["img"]

    assert cache.cached_residual.device.type == "cpu"
    assert output.shape == image.shape
    assert output.dtype == image.dtype


def test_cache_finish_releases_residual_buffer():
    cache = _cache(device="cpu")
    cache(_cache_args(torch.ones((4, 8)), 1000.0), {"original_block": lambda args: {"img": args["img"] + 1.0}})
    assert cache.cached_residual is not None
    assert cache._residual_buffer is not None

    cache.finish()

    assert cache.cached_residual is None
    assert cache._residual_buffer is None


def test_sampling_scope_always_clears_cache_state():
    cache = _cache()
    scope = patcher_helpers.MiniMaxH3SamplingScope(cache)

    def fail(*args, **kwargs):
        raise RuntimeError("sampling failed")

    sigmas = torch.tensor([1.0, 0.5, 0.0])
    with pytest.raises(RuntimeError, match="sampling failed"):
        scope(fail, None, None, None, sigmas)

    assert cache.cached_residual is None
    assert cache.step_counter == 0


def test_cache_isolates_and_skips_across_context_windows():
    cache = _cache(max_steps=2, start=0.0, end=1.0)
    calls = []

    def original(args):
        calls.append(args["img"].clone())
        win = patcher_helpers._extract_window_key(args)
        delta = 10.0 if (win and win[0] == (0, 36)) else 20.0
        return {"img": args["img"] + delta}

    win_a = types.SimpleNamespace(index_list=[0, 36])
    win_b = types.SimpleNamespace(index_list=[25, 61])

    # Step 0 (t = 1000): both windows run and cache their own delta
    img_a0 = torch.full((1, 8), 1.0)
    res_a0 = cache({"img": img_a0, "timestep": torch.tensor([1000.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {"context_window": win_a}}, {"original_block": original})["img"]
    assert torch.allclose(res_a0, torch.full((1, 8), 11.0))

    img_b0 = torch.full((1, 8), 2.0)
    res_b0 = cache({"img": img_b0, "timestep": torch.tensor([1000.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {"context_window": win_b}}, {"original_block": original})["img"]
    assert torch.allclose(res_b0, torch.full((1, 8), 22.0))
    assert len(calls) == 2

    # Step 1 (t = 900): both windows skip and reuse their own isolated residual
    img_a1 = img_a0 + 0.001
    res_a1 = cache({"img": img_a1, "timestep": torch.tensor([900.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {"context_window": win_a}}, {"original_block": original})["img"]
    assert torch.allclose(res_a1, torch.full((1, 8), 11.001), atol=1e-4)

    img_b1 = img_b0 + 0.001
    res_b1 = cache({"img": img_b1, "timestep": torch.tensor([900.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {"context_window": win_b}}, {"original_block": original})["img"]
    assert torch.allclose(res_b1, torch.full((1, 8), 22.001), atol=1e-4)

    # Zero additional calls to original block on step 1 (both skipped!)
    assert len(calls) == 2
    assert cache.skip_count == 2
    assert cache.run_count == 2

    # Transitioning from uc_h3_sequential_warmup=True -> False invalidates masked residual without resetting step_counter
    warm_cache = _cache(max_steps=4, start=0.0, end=1.0)
    warm_calls = []

    def warm_orig(args):
        warm_calls.append(bool(args["transformer_options"].get("uc_h3_sequential_warmup")))
        return {"img": args["img"] + (100.0 if warm_calls[-1] else 5.0)}

    warm_img = torch.ones((1, 8))
    warm_out = warm_cache({"img": warm_img, "timestep": torch.tensor([900.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {"context_window": win_a, "uc_h3_sequential_warmup": True}}, {"original_block": warm_orig})["img"]
    assert torch.allclose(warm_out, torch.full((1, 8), 101.0))
    joint_out = warm_cache({"img": warm_img + 0.0001, "timestep": torch.tensor([800.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {"context_window": win_a}}, {"original_block": warm_orig})["img"]
    assert warm_calls == [True, False]
    assert torch.allclose(joint_out, torch.full((1, 8), 6.0001), atol=1e-4)
    assert warm_cache.step_counter == 2

    # Non-monotonic timestep jump without context_window tag (Core sequential warmup moving to window 1) resets both caches
    core_seq_cache = _cache(max_steps=4, start=0.0, end=1.0)
    core_seq_calls = []

    def core_seq_orig(args):
        core_seq_calls.append(float(args["timestep"].item()))
        return {"img": args["img"] + (10.0 if len(core_seq_calls) == 1 else 50.0)}

    c_img = torch.ones((1, 8))
    assert torch.allclose(core_seq_cache({"img": c_img, "timestep": torch.tensor([1000.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {}}, {"original_block": core_seq_orig})["img"], torch.full((1, 8), 11.0))
    assert torch.allclose(core_seq_cache({"img": c_img + 0.0001, "timestep": torch.tensor([800.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {}}, {"original_block": core_seq_orig})["img"], torch.full((1, 8), 11.0001), atol=1e-4)
    # Timestep jumps back up to 1000.0 (next warmup window): must reset and RUN instead of leaking window 0 residual
    win1_out = core_seq_cache({"img": c_img + 0.0001, "timestep": torch.tensor([1000.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {}}, {"original_block": core_seq_orig})["img"]
    assert core_seq_calls == [1000.0, 1000.0]
    assert torch.allclose(win1_out, torch.full((1, 8), 51.0001), atol=1e-4)
    assert core_seq_cache.step_counter == 1

    diff_cache = patcher_helpers.MiniMaxH3DiffusionCache(preset="custom", composition_cutoff=1.0, detail_protection=0.0, drift_tolerance=2.0, max_noise_span=0.5, device="cpu", verbose=False)
    diff_cache.begin(torch.tensor([1.0, 0.8, 0.6, 0.0]))
    diff_calls = []

    def diff_orig(args):
        diff_calls.append(float(args["timestep"].item()))
        return {"img": args["img"] + (10.0 if len(diff_calls) == 1 else 70.0)}

    diff_cache({"img": c_img, "timestep": torch.tensor([1000.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {}}, {"original_block": diff_orig})
    diff_cache({"img": c_img + 0.0001, "timestep": torch.tensor([800.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {}}, {"original_block": diff_orig})
    diff_win1 = diff_cache({"img": c_img + 0.0001, "timestep": torch.tensor([1000.0]), "cache_ranges": ((0, 4), ), "block_count": 2, "transformer_options": {}}, {"original_block": diff_orig})["img"]
    assert diff_calls == [1000.0, 1000.0]
    assert torch.allclose(diff_win1, torch.full((1, 8), 71.0001), atol=1e-4)
    assert diff_cache.step_counter == 1


def test_diffusion_cache_schema_exposes_physical_controls():
    schema = patcher_nodes.UC_MiniMaxH3DiffusionCache.define_schema()
    inputs = {value.id: value for value in schema.inputs}

    assert schema.node_id == "UC_MiniMaxH3DiffusionCache"
    assert not schema.is_experimental
    assert [value.id for value in schema.inputs] == ["model", "preset", "composition_cutoff", "detail_protection", "drift_tolerance", "max_noise_span", "device", "verbose"]
    assert inputs["preset"].default == "balanced"
    assert inputs["preset"].options == ["balanced", "high_fidelity", "high_speed", "custom"]
    assert inputs["composition_cutoff"].default == 0.75
    assert inputs["detail_protection"].default == 0.15
    assert inputs["drift_tolerance"].default == 1.0
    assert inputs["max_noise_span"].default == 0.20
    assert inputs["device"].default == "auto"


def test_diffusion_cache_presets_and_custom_validation():
    balanced = patcher_helpers.MiniMaxH3DiffusionCache(preset="balanced")
    assert balanced.composition_cutoff == 0.75
    assert balanced.detail_protection == 0.15
    assert balanced.reuse_threshold == 0.05
    assert balanced.max_noise_span == 0.20

    high_fidelity = patcher_helpers.MiniMaxH3DiffusionCache(preset="high_fidelity", drift_tolerance=0.8)
    assert high_fidelity.composition_cutoff == 0.65
    assert high_fidelity.detail_protection == 0.25
    assert high_fidelity.reuse_threshold == pytest.approx(0.03 * 0.8)
    assert high_fidelity.max_noise_span == 0.12

    high_speed = patcher_helpers.MiniMaxH3DiffusionCache(preset="high_speed", drift_tolerance=1.5)
    assert high_speed.composition_cutoff == 0.85
    assert high_speed.detail_protection == 0.10
    assert high_speed.reuse_threshold == pytest.approx(0.08 * 1.5)
    assert high_speed.max_noise_span == 0.30

    custom = patcher_helpers.MiniMaxH3DiffusionCache(preset="custom", composition_cutoff=0.80, detail_protection=0.20, drift_tolerance=2.0, max_noise_span=0.25)
    assert custom.composition_cutoff == 0.80
    assert custom.detail_protection == 0.20
    assert custom.reuse_threshold == pytest.approx(0.10)
    assert custom.max_noise_span == 0.25

    with pytest.raises(ValueError, match="Composition cutoff noise level"):
        patcher_helpers.patch_minimax_h3_diffusion_cache_model(None, preset="custom", composition_cutoff=0.10, detail_protection=0.80)


def test_diffusion_cache_phase_gating_and_span_limits():
    cache = patcher_helpers.MiniMaxH3DiffusionCache(preset="balanced", drift_tolerance=1.0)
    sigmas = torch.linspace(1.0, 0.0, 11)
    cache.begin(sigmas)

    calls = []

    def original(args):
        calls.append(args["img"].clone())
        return {"img": args["img"] + 2.0}

    # Step 1: noise = 0.90 (in composition phase > 0.75) -> must RUN
    first = torch.ones((4, 8))
    out1 = cache(_cache_args(first, 900.0), {"original_block": original})
    assert len(calls) == 1
    assert torch.equal(out1["img"], first + 2.0)

    # Step 2: noise = 0.70 (in cache window [0.15, 0.75]) -> runs to establish first residual in window
    second = first + 0.001
    out2 = cache(_cache_args(second, 700.0), {"original_block": original})
    assert len(calls) == 2
    assert torch.equal(out2["img"], second + 2.0)

    # Step 3: noise = 0.65 (delta 0.70 - 0.65 = 0.05 <= 0.20 max span, low drift) -> must SKIP
    third = second + 0.0005
    out3 = cache(_cache_args(third, 650.0), {"original_block": original})
    assert len(calls) == 2  # No new call, skipped!
    assert torch.allclose(out3["img"], third + 2.0)

    # Step 4: noise = 0.45 (delta 0.70 - 0.45 = 0.25 > 0.20 max span!) -> must RUN to refresh
    fourth = third + 0.0005
    out4 = cache(_cache_args(fourth, 450.0), {"original_block": original})
    assert len(calls) == 3
    assert torch.equal(out4["img"], fourth + 2.0)

    # Step 5: noise = 0.10 (in micro detail phase < 0.15) -> must RUN
    fifth = fourth + 0.0005
    out5 = cache(_cache_args(fifth, 100.0), {"original_block": original})
    assert len(calls) == 4
    assert torch.equal(out5["img"], fifth + 2.0)


def test_diffusion_cache_sampling_scope_resets_on_error():
    cache = patcher_helpers.MiniMaxH3DiffusionCache(preset="balanced")
    scope = patcher_helpers.MiniMaxH3DiffusionSamplingScope(cache)

    def fail(*args, **kwargs):
        raise RuntimeError("diffusion sampling failed")

    sigmas = torch.tensor([1.0, 0.5, 0.0])
    with pytest.raises(RuntimeError, match="diffusion sampling failed"):
        scope(fail, None, None, None, sigmas)

    assert cache.cached_residual is None
    assert cache.step_counter == 0


def test_cache_wraps_core_run_blocks_and_caches_only_target_rows():
    # Core blocks add into their input in place; the residual must come from a baseline copied out first.
    delta = torch.arange(10, dtype=torch.float32)[:, None].expand(10, 8)
    calls = []

    class FakeH3:
        blocks = [None, None]

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            calls.append(transformer_options["sigmas"].item())
            return h.add_(delta)

    model = FakeH3()
    layout = types.SimpleNamespace(segments=[(0, 2, "text"), (2, 4, "cond"), (4, 6, "audio"), (6, 10, "video")])
    cache = _cache(max_steps=2)
    run_blocks = types.MethodType(patcher_helpers.minimax_h3_block_loop_run_blocks, model)

    def step(hidden, sigma):
        options = {"patches_replace": {"dit": {("block_loop", 0): cache}}, "sigmas": torch.tensor([sigma])}
        return run_blocks(hidden.clone(), None, [], layout, options)

    first = torch.ones((10, 8))
    assert torch.equal(step(first, 0.9), first + delta)
    assert tuple(cache.cached_residual.shape) == (6, 8)

    second = first + 0.001
    skipped = step(second, 0.8)
    assert calls == [pytest.approx(0.9)]
    assert torch.equal(skipped[:4], second[:4])
    assert torch.allclose(skipped[4:], second[4:] + delta[4:])


def test_model_helper_adds_only_reversible_instance_patch(monkeypatch):

    class FakeH3:

        def _run_blocks(self):
            return "original"

    monkeypatch.setattr(patcher_helpers.minimax_model, "MiniMaxH3Model", FakeH3)
    diffusion_model = FakeH3()

    class FakePatcher:

        def __init__(self, diffusion):
            self.model = types.SimpleNamespace(diffusion_model=diffusion)
            self.object_patches = {}
            self.replacements = []
            self.wrappers = []

        def clone(self):
            return FakePatcher(self.model.diffusion_model)

        def add_object_patch(self, path, value):
            self.object_patches[path] = value

        def set_model_patch_replace(self, *args):
            self.replacements.append(args)

        def add_wrapper(self, *args):
            self.wrappers.append(args)

    original = FakePatcher(diffusion_model)
    original_class_run_blocks = FakeH3.__dict__["_run_blocks"]
    patched = patcher_helpers.patch_minimax_h3_cache_model(original, 0.1, 0.15, 0.9, 2, "auto", False)

    assert original.object_patches == {}
    assert set(patched.object_patches) == {"diffusion_model._run_blocks"}
    assert patched.object_patches["diffusion_model._run_blocks"].__self__ is diffusion_model
    assert patched.replacements[0][1:] == ("dit", "block_loop", 0)
    assert patched.wrappers[0][0] == patcher_helpers.comfy.patcher_extension.WrappersMP.OUTER_SAMPLE
    assert FakeH3.__dict__["_run_blocks"] is original_class_run_blocks


def test_h3_sla_and_cache_preserve_both_model_patcher_contracts(monkeypatch):

    class FakeAttention:
        head_dim = 128

    class FakeBlock:

        def __init__(self):
            self.attn = FakeAttention()

    class FakeH3:

        def __init__(self):
            self.blocks = [FakeBlock(), FakeBlock()]

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            return h

    class FakePatcher:

        def __init__(self, diffusion, model_options=None, object_patches=None, replacements=None, wrappers=None):
            self.model = types.SimpleNamespace(diffusion_model=diffusion)
            self.model_options = dict(model_options or {})
            self.object_patches = dict(object_patches or {})
            self.replacements = dict(replacements or {})
            self.wrappers = {wrapper_type: dict(entries) for wrapper_type, entries in (wrappers or {}).items()}

        def clone(self):
            return FakePatcher(self.model.diffusion_model, self.model_options, self.object_patches, self.replacements, self.wrappers)

        def get_model_object(self, _name):
            return self.model.diffusion_model

        def add_object_patch(self, path, value):
            self.object_patches[path] = value

        def set_model_patch_replace(self, value, *key):
            self.replacements[key] = value

        def add_wrapper(self, wrapper_type, wrapper):
            self.wrappers.setdefault(wrapper_type, {})[f"plain-{len(self.wrappers.get(wrapper_type, {}))}"] = wrapper

        def remove_wrappers_with_key(self, wrapper_type, key):
            self.wrappers.get(wrapper_type, {}).pop(key, None)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers.setdefault(wrapper_type, {})[key] = wrapper

    monkeypatch.setattr(patcher_helpers.minimax_model, "MiniMaxH3Model", FakeH3)
    config = patcher_helpers.MiniMaxH3SlaAttentionConfig()

    def assert_combined(patched):
        assert "diffusion_model._run_blocks" in patched.object_patches
        assert ("dit", "block_loop", 0) in patched.replacements
        assert "optimized_attention_override" in patched.model_options["transformer_options"]
        assert patcher_helpers.MINIMAX_H3_SLA_WRAPPER_KEY in patched.wrappers[patcher_helpers.comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]
        outer = patched.wrappers[patcher_helpers.comfy.patcher_extension.WrappersMP.OUTER_SAMPLE]
        assert patcher_helpers.MINIMAX_H3_SLA_SAMPLING_SCOPE_KEY in outer
        assert any(key.startswith("plain-") for key in outer)

    original = FakePatcher(FakeH3())
    cached_then_sla = patcher_helpers.patch_unified_attention_model(patcher_helpers.patch_minimax_h3_cache_model(original, 0.1, 0.1, 0.9, 2, "auto", False), {"attention_mode": "Sparse / MiniMax H3 SLA", "minimax_h3_sla_config": config})
    assert_combined(cached_then_sla)

    sla_then_cached = patcher_helpers.patch_minimax_h3_cache_model(patcher_helpers.patch_unified_attention_model(original, {"attention_mode": "Sparse / MiniMax H3 SLA", "minimax_h3_sla_config": config}), 0.1, 0.1, 0.9, 2, "auto", False)
    assert_combined(sla_then_cached)


def test_model_helper_rejects_invalid_inputs(monkeypatch):

    class FakeH3:
        pass

    monkeypatch.setattr(patcher_helpers.minimax_model, "MiniMaxH3Model", FakeH3)

    class FakePatcher:

        def __init__(self):
            self.model = types.SimpleNamespace(diffusion_model=object())

        def clone(self):
            return self

    with pytest.raises(ValueError, match="start percent"):
        patcher_helpers.patch_minimax_h3_cache_model(FakePatcher(), 0.1, 0.9, 0.1, 2, "auto", False)
    with pytest.raises(ValueError, match="requires a MiniMax H3"):
        patcher_helpers.patch_minimax_h3_cache_model(FakePatcher(), 0.1, 0.1, 0.9, 2, "auto", False)


def test_core_object_patch_restores_original_bound_method():

    class Diffusion:

        def _forward(self):
            return "original"

    class TinyModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.diffusion_model = Diffusion()

    tiny_model = TinyModel()
    patcher = comfy.model_patcher.ModelPatcher(tiny_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"), size=1)

    def replacement(self):
        return "patched"

    patcher.add_object_patch("diffusion_model._forward", types.MethodType(replacement, tiny_model.diffusion_model))
    patcher.patch_model(load_weights=False)
    assert tiny_model.diffusion_model._forward() == "patched"

    patcher.unpatch_model(unpatch_weights=False)
    assert tiny_model.diffusion_model._forward() == "original"


def _projection_data(d_in=2, d_out=3):
    return {"W": torch.arange(d_in * d_out, dtype=torch.float32).reshape(d_in, d_out), "mean_in": torch.tensor([1.0, 2.0]), "std_in": torch.tensor([2.0, 4.0]), "mean_out": torch.tensor([0.5, 1.0, 1.5]), "std_out": torch.tensor([1.0, 2.0, 3.0]), "sink_out": torch.tensor([9.0, 8.0, 7.0])}


def test_minimax_h3_projection_model_matches_checkpoint_formula_and_sink():
    data = _projection_data()
    model = patcher_helpers.MiniMaxH3ProjectionModel(data, tap=7)
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 6.0]]])

    output = model(hidden)
    normalized = (hidden.float() - data["mean_in"]) / data["std_in"]
    expected = normalized @ data["W"] * data["std_out"] + data["mean_out"]
    expected[:, 0] = data["sink_out"]

    assert model.tap == 7
    assert torch.equal(output, expected)


def test_minimax_h3_projection_model_supports_residual_only():
    data = _projection_data()
    data.pop("W")
    data["mlp.0.weight"] = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    data["mlp.0.bias"] = torch.tensor([0.5, 1.0, 1.5])
    data.pop("sink_out")
    model = patcher_helpers.MiniMaxH3ProjectionModel(data, tap=-1)
    hidden = torch.tensor([[[3.0, 6.0]]])

    output = model(hidden)
    normalized = (hidden - data["mean_in"]) / data["std_in"]
    residual = normalized @ data["mlp.0.weight"].T + data["mlp.0.bias"]
    expected = residual * data["std_out"] + data["mean_out"]

    assert torch.equal(output, expected)


def test_minimax_h3_projected_tokenizer_uses_h3_key_and_video_blocks():

    class RawTokenizer:

        def tokenize_with_weights(self, text, **_kwargs):
            return [[(ord(character), 1.0) for character in text]]

    tokenizer = patcher_helpers._MiniMaxH3ProjectedTokenizer(types.SimpleNamespace(qwen3vl_4b=RawTokenizer()), "qwen3vl_4b")
    frames = torch.zeros((3, 2, 2, 3))

    tokens = tokenizer.tokenize_with_weights("go", minimax_ref_items=[{"type": "video", "data": frames}])
    entries = tokens["qwen3vl_32b"][0]
    video_entries = [entry[0] for entry in entries if isinstance(entry[0], dict)]

    assert list(tokens) == ["qwen3vl_32b"]
    assert len(video_entries) == 2
    assert all(entry["minimax_video_block"] for entry in video_entries)
    assert all(entry["data"].shape[0] == 2 for entry in video_entries)


def test_minimax_h3_projected_clip_is_clone_scoped_and_returns_tags(monkeypatch, tmp_path):

    class RawTokenizer:

        def tokenize_with_weights(self, text, **_kwargs):
            return [[(ord(character), 1.0) for character in text]]

    class Transformer:

        def preprocess_embed(self, embed, device):
            return embed["data"], None

        def forward(self, *args, **kwargs):
            return kwargs.get("embeds")

    class Stage:
        clip_name = "qwen3vl_4b"
        clip = "qwen3vl_4b"

        def __init__(self):
            source_type = type("GenericQwen3VL", (), {"__module__": "comfy.text_encoders.qwen3vl"})
            self.qwen3vl_4b = source_type()
            self.qwen3vl_4b.transformer = Transformer()

    class FakePatcher:

        def __init__(self, model):
            self.model = model
            self.load_device = torch.device("cpu")
            self.object_patches = {}

        def add_object_patch(self, name, value):
            self.object_patches[name] = value

        def get_model_object(self, name):
            return self.object_patches.get(name, getattr(self.model.qwen3vl_4b.transformer, name.rsplit(".", 1)[-1]))

        def clone(self):
            cloned = copy.copy(self)
            cloned.object_patches = self.object_patches.copy()
            return cloned

    class FakeProjectionPatcher:
        load_device = torch.device("cpu")

        def clone(self):
            return self

    class FakeClip:

        def __init__(self):
            self.cond_stage_model = Stage()
            self.tokenizer = type("Tokenizers", (), {"qwen3vl_4b": RawTokenizer()})()
            self.patcher = FakePatcher(self.cond_stage_model)
            self.layer_idx = None

        def clone(self):
            cloned = copy.copy(self)
            cloned.patcher = self.patcher.clone()
            return cloned

        def clip_layer(self, layer_idx):
            self.layer_idx = layer_idx

        def add_hooks_to_dict(self, metadata):
            pass

        def encode_from_tokens_scheduled(self, tokens, **kwargs):
            output = self.encode_from_tokens(tokens)
            return [[output["cond"], {key: value for key, value in output.items() if key != "cond"}]]

        def encode_from_tokens(self, tokens, **_kwargs):
            assert list(tokens) == ["qwen3vl_4b"]
            hidden = torch.tensor([[[1.0, 2.0], [3.0, 6.0], [1.0, 2.0]]])
            self.patcher.object_patches["qwen3vl_4b.transformer.forward"](embeds=hidden, embeds_info=[{"type": "image", "index": 1, "size": 1}])
            return {"cond": hidden, "pooled_output": None}

    original = FakeClip()
    cloned = FakeClip()
    projection = patcher_helpers.MiniMaxH3ProjectionModel(_projection_data(), tap=7)
    projected = patcher_helpers.MiniMaxH3ProjectedCLIP(cloned, "projection.safetensors", projection_model=projection, projection_patcher=FakeProjectionPatcher())
    monkeypatch.setattr(patcher_helpers.comfy.model_management, "load_models_gpu", lambda _models: None)
    monkeypatch.setattr(patcher_helpers.comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))

    output = projected.encode_from_tokens({"qwen3vl_32b": [[(1, 1.0)]]}, return_dict=True)

    assert original.patcher.object_patches == {}
    assert set(cloned.patcher.object_patches) == {"qwen3vl_4b.transformer.preprocess_embed", "qwen3vl_4b.transformer.forward"}
    assert cloned.layer_idx == 7
    assert output["cond"].shape == (1, 3, 3)
    assert torch.equal(output["minimax_token_tags"], torch.tensor([0, 0, 0]))
    identity = clip_description(projected)
    assert identity == clip_description(projected.clone())
    monkeypatch.setattr(patcher_helpers.folder_paths, "get_temp_directory", lambda: str(tmp_path))
    for iteration in range(2):
        with H3EncoderCache() as cache:
            cached_clip = cache.prepare_clip(projected)
            tokens = {"qwen3vl_32b": [[(1, 1.0)]]}
            cached = cache.encode_scheduled(cached_clip, tokens, "grid-deepstack", lambda: cached_clip.encode_from_tokens_scheduled(tokens))
            torch.testing.assert_close(cached[0][0], output["cond"], rtol=0, atol=0)
            assert torch.equal(cached[0][1]["minimax_token_tags"], output["minimax_token_tags"])
            assert cache.hits["encoded_section"] == iteration
    projected._projection_model.tap += 1
    assert identity != clip_description(projected)


def _ideogram4_directions():
    return {index: torch.full((1, 8, 8, 4608), 0.25) for index in range(25, 29)}


def _ideogram4_patcher(monkeypatch):

    class Block:

        def forward(self, x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
            return x

    class FakeIdeogram4:

        def __init__(self):
            self.layers = [Block() for _ in range(29)]

    class FakePatcher:

        def __init__(self, diffusion_model):
            self.diffusion_model = diffusion_model
            self.object_patches = {}
            self.wrappers = {}

        def clone(self):
            return FakePatcher(self.diffusion_model)

        def get_model_object(self, name):
            assert name == "diffusion_model"
            return self.diffusion_model

        def add_object_patch(self, path, value):
            self.object_patches[path] = value

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers[wrapper_type] = {key: wrapper}

    monkeypatch.setattr(patcher_helpers.ideogram4_model, "Ideogram4Transformer2DModel", FakeIdeogram4)
    return FakePatcher(FakeIdeogram4())


def test_ideogram4_debanner_schema_and_zero_strength_noop(monkeypatch):
    schema = patcher_nodes.UC_Ideogram4DebannerPatch.define_schema()
    inputs = {value.id: value for value in schema.inputs}
    model = object()

    assert schema.node_id == "UC_Ideogram4DebannerPatch"
    assert inputs["strength"].default == 0.6
    assert inputs["strength"].min == 0.0
    assert inputs["strength"].max == 2.0
    monkeypatch.setattr(patcher_nodes, "patch_ideogram4_debanner", lambda *_args: pytest.fail("zero strength must not patch"))
    assert patcher_nodes.UC_Ideogram4DebannerPatch.execute(model, 0.0).result == (model, )
    monkeypatch.setattr(patcher_nodes, "patch_ideogram4_debanner", lambda patched_model, strength: (patched_model, strength))
    assert patcher_nodes.UC_Ideogram4DebannerPatch.execute(model, 0.6).result == ((model, 0.6), )


def test_ideogram4_debanner_clone_wrapper_and_validation(monkeypatch):
    original = _ideogram4_patcher(monkeypatch)
    patched = patcher_helpers.patch_ideogram4_debanner_model(original, _ideogram4_directions(), 0.6)

    assert original.object_patches == {}
    assert original.wrappers == {}
    assert sorted(patched.object_patches) == [f"diffusion_model.layers.{index}.forward" for index in range(25, 29)]
    wrappers = patched.wrappers[patcher_helpers.comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]
    assert set(wrappers) == {patcher_helpers.IDEOGRAM4_DEBANNER_WRAPPER_KEY}

    with pytest.raises(ValueError, match="block 25"):
        patcher_helpers.patch_ideogram4_debanner_model(original, {26: _ideogram4_directions()[26]}, 0.6)
    with pytest.raises(ValueError, match="nonnegative"):
        patcher_helpers.patch_ideogram4_debanner_model(original, _ideogram4_directions(), -0.1)


def test_ideogram4_debanner_wrapper_and_block_forward_preserve_text_and_norm(monkeypatch):
    original = _ideogram4_patcher(monkeypatch)
    patched = patcher_helpers.patch_ideogram4_debanner_model(original, _ideogram4_directions(), 0.5)
    wrapper = patched.wrappers[patcher_helpers.comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL][patcher_helpers.IDEOGRAM4_DEBANNER_WRAPPER_KEY]
    options = {"unchanged": True}

    class Executor:
        class_obj = original.diffusion_model

        def __call__(self, x, timesteps, context, attention_mask, transformer_options, **_kwargs):
            return transformer_options

    state_options = wrapper(Executor(), torch.zeros(1, 128, 2, 2), torch.tensor([1.0]), torch.ones(1, 2, 3), None, options)
    assert options == {"unchanged": True}
    state = state_options[patcher_helpers.IDEOGRAM4_DEBANNER_STATE_KEY]
    assert state["grid_height"] == state["grid_width"] == 2
    assert state["image_token_count"] == 4
    assert state["is_conditional"] is True

    output = torch.ones(1, 6, 4608)
    corrected = patched.object_patches["diffusion_model.layers.25.forward"](output, None, None, None, state_options)
    assert torch.equal(corrected[:, :2], output[:, :2])
    assert torch.allclose(torch.linalg.vector_norm(corrected[:, 2:], dim=-1), torch.linalg.vector_norm(output[:, 2:], dim=-1))
    assert not torch.equal(corrected[:, 2:], output[:, 2:])

    unconditional_options = wrapper(Executor(), torch.zeros(1, 128, 3, 1), torch.tensor([1.0]), None, None, {})
    unchanged = patched.object_patches["diffusion_model.layers.25.forward"](output, None, None, None, unconditional_options)
    assert unchanged is output


def test_minimax_h3_pdd_schema_uses_existing_lora_category(monkeypatch):
    monkeypatch.setattr(patcher_nodes.folder_paths, "get_filename_list", lambda category: ["minimax_h3_pdd.safetensors"] if category == "loras" else [])

    schema = patcher_nodes.UC_MiniMaxH3PDDAcc.define_schema()

    assert schema.node_id == "UC_MiniMaxH3PDDAcc"
    assert schema.is_experimental
    assert [value.id for value in schema.inputs] == ["model", "pdd_lora", "nfe", "partition", "lora_strength", "head_strength", "on_off_grid"]
    assert schema.inputs[1].options == ["minimax_h3_pdd.safetensors"]
    assert schema.inputs[2].options == ["8", "7", "6", "5", "4"]
    assert [value.id for value in schema.outputs] == ["model", "sigmas"]


def test_minimax_h3_pdd_partition_and_sigmas_stay_on_trained_grid():
    assert patcher_helpers.resolve_pdd_partition(32, 8) == (4, ) * 8
    assert patcher_helpers.resolve_pdd_partition(32, 7) == (8, 4, 4, 4, 4, 4, 4)
    assert patcher_helpers.resolve_pdd_partition(32, 6) == (8, 8, 4, 4, 4, 4)
    assert patcher_helpers.resolve_pdd_partition(32, 5) == (8, 8, 8, 4, 4)
    assert patcher_helpers.resolve_pdd_partition(32, 4) == (8, ) * 4
    assert len(patcher_helpers.pdd_block_boundaries(32, patcher_helpers.resolve_pdd_partition(32, 7))) == 8
    assert len(patcher_helpers.pdd_block_boundaries(32, patcher_helpers.resolve_pdd_partition(32, 5))) == 6
    bounds = patcher_helpers.pdd_block_boundaries(32, (8, ) * 4)
    assert bounds[0] == 1.0
    assert bounds[-1] == 0.0
    assert len(bounds) == 5
    assert patcher_helpers.select_pdd_block(0.999992, bounds, "error") == 0
    with pytest.raises(ValueError, match="trained envelope"):
        patcher_helpers.resolve_pdd_partition(32, 32)


def test_minimax_h3_pdd_wrapper_resets_context_after_failure():
    state = patcher_helpers.MiniMaxH3PDDExecutionState()
    wrapper = patcher_helpers.make_pdd_diffusion_wrapper(state)

    class Executor:
        class_obj = types.SimpleNamespace(sigma_shift_video=12.0, sigma_shift_audio=3.0)

        def __call__(self, *_args, **_kwargs):
            assert state.sigma.get() == pytest.approx(0.5)
            raise RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        wrapper(Executor(), None, torch.tensor([500.0]), None, {})
    assert state.sigma.get() is None


def test_minimax_h3_pdd_head_bank_is_core_modelpatcher_managed():
    bank = patcher_helpers.MiniMaxH3PDDHeadBank(torch.ones(2, 3, 4), torch.zeros(2, 3), torch.ones(2, 2, 4), torch.zeros(2, 2))
    patcher = comfy.model_patcher.ModelPatcher(bank, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    video, audio = bank.project(torch.ones(1, 4), torch.ones(1, 4), 1)

    assert set(bank.state_dict()) == {"video_weight", "video_bias", "audio_weight", "audio_bias"}
    assert patcher.model_size() == sum(tensor.nbytes for tensor in bank.state_dict().values())
    assert video.shape == (1, 3)
    assert audio.shape == (1, 2)


def test_krea2_nag_schema_and_formula_contract(monkeypatch):
    schema = patcher_nodes.UC_Krea2NAG.define_schema()
    inputs = {value.id: value for value in schema.inputs}
    model = object()

    assert schema.node_id == "UC_Krea2NAG"
    assert inputs["nag_scale"].default == 5.0
    assert inputs["nag_tau"].default == 2.5
    assert inputs["nag_alpha"].default == 0.25
    assert inputs["start_percent"].default == 0.0
    assert inputs["end_percent"].default == 1.0
    assert inputs["nag_negative"].optional is True
    assert all(value.tooltip for value in schema.inputs)
    assert all(value.tooltip for value in schema.outputs)

    monkeypatch.setattr(patcher_nodes, "patch_krea2_nag_model", lambda **_kwargs: pytest.fail("noop must not patch"))
    assert patcher_nodes.UC_Krea2NAG.execute(model, nag_scale=5.0, nag_tau=2.5, nag_alpha=0.0).result == (model, )
    assert patcher_nodes.UC_Krea2NAG.execute(model, nag_scale=1.0, nag_tau=2.5, nag_alpha=0.25).result == (model, )
    assert patcher_nodes.UC_Krea2NAG.execute(model, nag_scale=5.0, nag_tau=2.5, nag_alpha=0.25, start_percent=0.5, end_percent=0.5).result == (model, )

    z_pos = torch.tensor([[[1.0, 2.0, -1.0, 2.0]]])
    z_neg = torch.tensor([[[-1.0, 0.0, 1.0, -2.0]]])
    # guided = 5*z_pos - 4*z_neg = [9, 10, -9, 18], L1(guided)=46, L1(z_pos)=6 -> ratio=46/6 > tau=2.5
    # guided_norm = guided * (2.5 / (46/6)) = guided * (15/46)
    # z_final = 0.25 * guided_norm + 0.75 * z_pos
    expected = 0.25 * (z_pos * 5.0 - z_neg * 4.0) * (15.0 / 46.0) + 0.75 * z_pos
    actual = patcher_helpers.apply_nag_guidance(z_pos, z_neg, nag_scale=5.0, nag_tau=2.5, nag_alpha=0.25)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.allclose(patcher_helpers.apply_nag_guidance(z_pos, z_pos, nag_scale=5.0, nag_tau=2.5, nag_alpha=0.25), z_pos, atol=1e-6)

    # Per-head L1 normalization preserves spatial RoPE heads (head 0: z_pos == z_neg)
    # when semantic text heads (head 1: z_neg == -z_pos) exceed nag_tau.
    two_head_pos = torch.cat((torch.ones(1, 4, 4), torch.ones(1, 4, 4)), dim=-1)
    two_head_neg = torch.cat((torch.ones(1, 4, 4), -torch.ones(1, 4, 4)), dim=-1)
    guided_two_head = patcher_helpers.apply_nag_guidance(two_head_pos, two_head_neg, nag_scale=5.0, nag_tau=2.5, nag_alpha=0.5, heads=2)
    assert torch.allclose(guided_two_head[..., :4], torch.ones(1, 4, 4), atol=1e-6)
    assert not torch.allclose(guided_two_head[..., 4:], torch.ones(1, 4, 4), atol=1e-6)


def test_krea2_nag_end_to_end_variable_length_and_ref_latents():
    import comfy.ops
    from comfy.ldm.krea2.model import SingleStreamDiT

    torch.manual_seed(42)
    dit = SingleStreamDiT(features=32, tdim=16, txtdim=16, heads=2, kvheads=1, multiplier=1, layers=2, patch=2, channels=4, txtlayers=2, txtheads=2, txtkvheads=1, default_ref_method="index_timestep_zero", device=torch.device("cpu"), dtype=torch.float32, operations=comfy.ops.manual_cast)
    with torch.no_grad():
        for name, param in dit.named_parameters():
            if "scale" in name or "lin" in name:
                param.normal_(0.0, 0.05)
            else:
                param.normal_(0.0, 0.1)

    class FakeModelSampling:

        def percent_to_sigma(self, percent: float) -> float:
            return 1.0 - float(percent)

    class FakeKrea2Patcher:

        def __init__(self, diffusion_model, model_sampling):
            self.diffusion_model = diffusion_model
            self.model_sampling = model_sampling
            self.model_options = {"transformer_options": {}}
            self.object_patches = {}

        def clone(self):
            cloned = FakeKrea2Patcher(self.diffusion_model, self.model_sampling)
            cloned.model_options = comfy.model_patcher.create_model_options_clone(self.model_options)
            cloned.object_patches = dict(self.object_patches)
            return cloned

        def get_model_object(self, name):
            if name == "diffusion_model":
                return self.diffusion_model
            if name == "model_sampling":
                return self.model_sampling
            raise KeyError(name)

        def set_model_patch(self, patch, name):
            patches = self.model_options.setdefault("transformer_options", {}).setdefault("patches", {})
            patches[name] = patches.get(name, []) + [patch]

        def set_model_post_input_patch(self, patch):
            self.set_model_patch(patch, "post_input")

        def set_model_attn1_patch(self, patch):
            self.set_model_patch(patch, "attn1_patch")

        def set_model_attn1_output_patch(self, patch):
            self.set_model_patch(patch, "attn1_output_patch")

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            wrappers = self.model_options.setdefault("wrappers", {}).setdefault(wrapper_type, {})
            wrappers[key] = [wrapper]

        def add_object_patch(self, path, value):
            self.object_patches[path] = value

        def disable_model_cfg1_optimization(self):
            self.model_options["disable_cfg1_optimization"] = True

    base_patcher = FakeKrea2Patcher(dit, FakeModelSampling())
    x = torch.randn(1, 4, 4, 8)
    timesteps = torch.tensor([0.5])
    pos_context = torch.randn(1, 7, 32)
    neg_context = torch.randn(1, 3, 32)
    ref_latent = torch.randn(1, 4, 4, 8)

    baseline_out = dit(x, timesteps, pos_context, ref_latents=[ref_latent], transformer_options={})

    patched = patcher_helpers.patch_krea2_nag_model(base_patcher, nag_scale=5.0, nag_tau=2.5, nag_alpha=0.25, start_percent=0.0, end_percent=0.8)
    assert patched.model_options.get("disable_cfg1_optimization") is True

    for index, block in enumerate(dit.blocks):
        block.forward = patched.object_patches[f"diffusion_model.blocks.{index}.forward"]

    # When positive and negative conditioning are identical, NAG output must equal baseline
    same_opts = comfy.model_patcher.create_model_options_clone(patched.model_options)["transformer_options"]
    same_opts["wrappers"] = patched.model_options["wrappers"]
    same_opts[patcher_helpers.KREA2_NAG_NEG_CONTEXT_KEY] = pos_context
    same_opts["sigmas"] = torch.tensor([0.5])
    same_out = dit(x, timesteps, pos_context, ref_latents=[ref_latent], transformer_options=same_opts)
    assert torch.allclose(same_out, baseline_out, atol=1e-5)

    # With variable-length negative prompt (L_pos=7 vs L_neg=3), NAG actively steers output
    nag_opts = comfy.model_patcher.create_model_options_clone(patched.model_options)["transformer_options"]
    nag_opts["wrappers"] = patched.model_options["wrappers"]
    nag_opts[patcher_helpers.KREA2_NAG_NEG_CONTEXT_KEY] = neg_context
    nag_opts["sigmas"] = torch.tensor([0.5])
    nag_out = dit(x, timesteps, pos_context, ref_latents=[ref_latent], transformer_options=nag_opts)
    assert nag_out.shape == baseline_out.shape
    assert not torch.allclose(nag_out, baseline_out, atol=1e-4)

    # Outside sigma window (sigma=0.1 < sigma_end=0.2 for end_percent=0.8), NAG is bypassed
    late_opts = comfy.model_patcher.create_model_options_clone(patched.model_options)["transformer_options"]
    late_opts["wrappers"] = patched.model_options["wrappers"]
    late_opts[patcher_helpers.KREA2_NAG_NEG_CONTEXT_KEY] = neg_context
    late_opts["sigmas"] = torch.tensor([0.1])
    late_out = dit(x, timesteps, pos_context, ref_latents=[ref_latent], transformer_options=late_opts)
    assert torch.allclose(late_out, baseline_out, atol=1e-5)

    # CALC_COND_BATCH wrapper at cfg=1.0 skips redundant uncond forward pass and injects neg_context
    calls = []

    def fake_calc_cond_batch(_model, conds, x_in, _timestep, model_options):
        calls.append((conds, model_options))
        return [torch.ones_like(x_in), torch.zeros_like(x_in)]

    calc_wrapper = patched.model_options["wrappers"][comfy.patcher_extension.WrappersMP.CALC_COND_BATCH][patcher_helpers.KREA2_NAG_CALC_COND_WRAPPER_KEY][0]
    predict_wrapper = patched.model_options["wrappers"][comfy.patcher_extension.WrappersMP.PREDICT_NOISE][patcher_helpers.KREA2_NAG_PREDICT_NOISE_WRAPPER_KEY][0]

    class FakeGuiderExec:
        class_obj = types.SimpleNamespace(cfg=1.0)

        def __call__(self, x_in, ts, opts, _seed):
            cond_pos = [{"model_conds": {"c_crossattn": types.SimpleNamespace(cond=pos_context)}}]
            cond_neg = [{"model_conds": {"c_crossattn": types.SimpleNamespace(cond=neg_context)}}]
            return calc_wrapper(fake_calc_cond_batch, None, [cond_pos, cond_neg], x_in, ts, opts)

    predict_wrapper(FakeGuiderExec(), x, torch.tensor([0.5]), dict(patched.model_options), None)
    assert len(calls) == 1
    recorded_conds, recorded_opts = calls[0]
    assert recorded_conds[1] is None
    assert recorded_opts["transformer_options"][patcher_helpers.KREA2_NAG_NEG_CONTEXT_KEY] is neg_context


def test_moss_image_edit_patcher_end_to_end():
    from comfy.ldm.moss_image import model as moss_model

    torch.manual_seed(7)
    raw_flux2 = torch.randn(2, 16, 4, 6)
    unpatched = patcher_helpers.unpatchify_flux2_latent(raw_flux2)
    assert unpatched.shape == (2, 4, 8, 12)
    repatched = patcher_helpers.patchify_flux2_latent(unpatched)
    assert torch.allclose(repatched, raw_flux2)

    resized = patcher_helpers.resize_moss_reference_latent(raw_flux2, 6, 8)
    assert resized.shape == (2, 16, 6, 8)
    lp = patcher_helpers.lowpass_moss_latent(raw_flux2, kernel_size=3)
    assert lp.shape == raw_flux2.shape
    assert float(lp.std()) <= float(raw_flux2.std())

    ids_aligned = patcher_helpers.build_moss_reference_rope_ids(target_h=4, target_w=6, ref_h=4, ref_w=6, text_len=5, ref_index=1, rope_mode="spatial_aligned")
    assert ids_aligned.shape == (24, 4)
    assert torch.all(ids_aligned[:, 0] == 0.0)
    assert torch.all(ids_aligned[:, 1] == 5.0)

    ids_ref_axis = patcher_helpers.build_moss_reference_rope_ids(target_h=4, target_w=6, ref_h=3, ref_w=3, text_len=5, ref_index=2, rope_mode="reference_axis")
    assert ids_ref_axis.shape == (9, 4)
    assert torch.all(ids_ref_axis[:, 0] == 2.0)
    assert torch.all(ids_ref_axis[:, 1] == 7.0)

    dit = moss_model.MOSSImage(dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=32, latent_channels=16, dtype=torch.float32, device="cpu", operations=torch.nn).train(False)

    class FakeModelSampling:

        def percent_to_sigma(self, percent: float) -> float:
            return 1.0 - float(percent)

    class FakeBaseModel:

        def process_latent_in(self, latent):
            return latent

        def extra_conds(self, **kwargs):
            return {}

    class FakeMOSSPatcher:

        def __init__(self, diffusion, sampling, base_model=None):
            self.diffusion = diffusion
            self.sampling = sampling
            self.model = base_model or FakeBaseModel()
            self.model_options = {"transformer_options": {}}
            self.object_patches = {}

        def clone(self):
            cloned = FakeMOSSPatcher(self.diffusion, self.sampling, FakeBaseModel())
            cloned.model_options = comfy.model_patcher.create_model_options_clone(self.model_options)
            cloned.object_patches = dict(self.object_patches)
            return cloned

        def add_object_patch(self, name: str, obj):
            self.object_patches[name] = obj
            if "." not in name:
                setattr(self.model, name, obj)

        def apply_layer_patches(self):
            for idx, layer in enumerate(self.diffusion.layers):
                key = f"diffusion_model.layers.{idx}.forward"
                if key in self.object_patches:
                    layer.forward = self.object_patches[key]

        def get_model_object(self, name: str):
            if name == "diffusion_model":
                return self.diffusion
            if name == "model_sampling":
                return self.sampling
            return None

        def remove_wrappers_with_key(self, wrapper_type, key):
            self.model_options.get("wrappers", {}).get(wrapper_type, {}).pop(key, None)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            wrappers = self.model_options.setdefault("wrappers", {}).setdefault(wrapper_type, {})
            wrappers[key] = [wrapper]

    base_patcher = FakeMOSSPatcher(dit, FakeModelSampling())
    ref_tensor = torch.randn(1, 16, 4, 4)
    mask_tensor = torch.zeros(1, 4, 4)
    mask_tensor[:, :2, :2] = 1.0  # Edit top-left 2x2, preserve rest

    (patched_edit, ) = patcher_nodes.UC_MOSSImageEditPatcher.execute(base_patcher, preset="balanced_edit", strength=0.75, structure_retention=0.60, uncond_skip_layer_22=False, reference_latent={"samples": ref_tensor}, mask=mask_tensor, uncond_skip_layer=1, start_percent=0.0, end_percent=0.85)
    (patched_zero, ) = patcher_nodes.UC_MOSSImageEditPatcher.execute(base_patcher, preset="balanced_edit", strength=0.0, structure_retention=0.0, uncond_skip_layer_22=False, uncond_skip_layer=-1)
    (patched_subject, ) = patcher_nodes.UC_MOSSImageEditPatcher.execute(base_patcher, preset="subject_reference", strength=0.80, structure_retention=0.0, uncond_skip_layer_22=False, uncond_skip_layer=-1)

    # Verify extra_conds patch extracts reference_latents from conditioning
    extra = patched_edit.model.extra_conds(reference_latents=[ref_tensor])
    assert "ref_latents" in extra
    assert patcher_helpers._embed_moss_rope_ids(dit, ids_aligned).ndim == 6
    for idx in range(len(dit.layers)):
        assert f"diffusion_model.layers.{idx}.forward" in patched_edit.object_patches

    old_training = comfy.model_management.in_training
    comfy.model_management.in_training = False
    try:
        x_inplace = torch.randn(2, 8, 64)
        ptr_before = x_inplace.data_ptr()
        res_inplace = patcher_helpers._moss_gated_residual(x_inplace, torch.ones_like(x_inplace), torch.full((2, 1, 64), 0.5))
        assert res_inplace.data_ptr() == ptr_before
    finally:
        comfy.model_management.in_training = old_training

    x = torch.randn(2, 16, 4, 4)
    timesteps = torch.tensor([0.5, 0.5])
    context = torch.randn(2, 5, 32)

    old_training = comfy.model_management.in_training
    comfy.model_management.in_training = True
    try:
        baseline_out = dit(x, timesteps, context, transformer_options={"cond_or_uncond": [0, 1]})

        # Zero strength & no mask matches baseline exactly
        patched_zero.apply_layer_patches()
        zero_opts = {"wrappers": patched_zero.model_options["wrappers"], "cond_or_uncond": [0, 1], "sigmas": torch.tensor([0.5])}
        zero_out = dit(x, timesteps, context, transformer_options=zero_opts)
        assert torch.allclose(zero_out, baseline_out, atol=1e-5)

        # OUTER_SAMPLE anchors noise and rescues non-empty sampler latent_image
        outer_wrapper = patched_edit.model_options["wrappers"][comfy.patcher_extension.WrappersMP.OUTER_SAMPLE][patcher_helpers.MOSS_IMAGE_EDIT_OUTER_SAMPLE_WRAPPER_KEY][0]
        captured_noise = []
        outer_wrapper(lambda n, *_a, **_kw: captured_noise.append(n), x.clone(), ref_tensor.expand_as(x), None, None)
        assert len(captured_noise) == 1
        assert captured_noise[0].shape == x.shape
        # Inside mask (top-left 2x2) noise is unanchored, outside mask it is anchored toward reference low-pass
        assert torch.allclose(captured_noise[0][:, :, :2, :2], x[:, :, :2, :2], atol=1e-5)
        assert not torch.allclose(captured_noise[0][:, :, 2:, 2:], x[:, :, 2:, 2:], atol=1e-4)

        # Diffusion wrapper applies 42-layer reference KV attention, structure guidance, and exact unmasked preservation
        patched_edit.apply_layer_patches()
        edit_opts = {"wrappers": patched_edit.model_options["wrappers"], "cond_or_uncond": [0, 1], "sigmas": torch.tensor([0.5])}
        edit_v = dit(x, timesteps, context, transformer_options=edit_opts)
        assert edit_v.shape == baseline_out.shape
        assert not torch.allclose(edit_v, baseline_out, atol=1e-4)

        # Verify unmasked region (bottom-right 2x2 where mask == 0) predicts exact reference x0 = x - sigma * v
        x0_edited = x - 0.5 * edit_v
        assert torch.allclose(x0_edited[:, :, 2:, 2:], ref_tensor.expand_as(x)[:, :, 2:, 2:], atol=1e-4)

        # Subject reference mode with conditioning ref_latents (even at different spatial size 3x3) runs cleanly
        patched_subject.apply_layer_patches()
        subject_opts = {"wrappers": patched_subject.model_options["wrappers"], "cond_or_uncond": [0, 1], "sigmas": torch.tensor([0.5])}
        small_ref = torch.randn(1, 16, 3, 3)
        subject_v = dit(x, timesteps, context, transformer_options=subject_opts, ref_latents=[small_ref])
        assert subject_v.shape == baseline_out.shape
        assert not torch.allclose(subject_v, baseline_out, atol=1e-4)

        # Outside sigma window (sigma=0.05 < 0.15 for end_percent=0.85), wrapper is bypassed
        late_opts = {"wrappers": patched_edit.model_options["wrappers"], "cond_or_uncond": [0, 1], "sigmas": torch.tensor([0.05])}
        late_out = dit(x, timesteps, context, transformer_options=late_opts)
        assert torch.allclose(late_out, baseline_out, atol=1e-5)
    finally:
        comfy.model_management.in_training = old_training


def test_krea2_edit_patcher_end_to_end():
    import comfy.ops
    from comfy.ldm.krea2.model import SingleStreamDiT

    schema = patcher_nodes.UC_Krea2EditPatcher.define_schema()
    inputs = {value.id: value for value in schema.inputs}
    assert schema.node_id == "UC_Krea2EditPatcher"
    assert inputs["ref_boost"].default == 1.0
    assert inputs["boost_mode"].default == "Fast / Key Scaling (FlashAttention)"
    assert inputs["ref_position"].default == "aligned (trained)"
    assert inputs["cache_text_fusion"].default is True

    torch.manual_seed(42)
    dit = SingleStreamDiT(features=32, tdim=16, txtdim=16, heads=2, kvheads=1, multiplier=1, layers=2, patch=2, channels=4, txtlayers=2, txtheads=2, txtkvheads=1, default_ref_method="index_timestep_zero", device=torch.device("cpu"), dtype=torch.float32, operations=comfy.ops.manual_cast)
    with torch.no_grad():
        for name, param in dit.named_parameters():
            if "scale" in name or "lin" in name:
                param.normal_(0.0, 0.05)
            else:
                param.normal_(0.0, 0.1)

    class FakeBaseModel:

        def __init__(self, diffusion_model):
            self.diffusion_model = diffusion_model

        def process_latent_in(self, latent):
            return latent * 0.5

        def extra_conds(self, **kwargs):
            return {}

    class FakeKrea2Patcher:

        def __init__(self, base_model):
            self.model = base_model
            self.model_options = {"transformer_options": {}}
            self.object_patches = {}

        def clone(self):
            cloned = FakeKrea2Patcher(self.model)
            cloned.model_options = comfy.model_patcher.create_model_options_clone(self.model_options)
            cloned.object_patches = dict(self.object_patches)
            return cloned

        def get_model_object(self, name):
            if name == "diffusion_model":
                return self.model.diffusion_model
            raise KeyError(name)

        def add_object_patch(self, path, value):
            self.object_patches[path] = value

        def remove_wrappers_with_key(self, wrapper_type, key):
            wrappers = self.model_options.get("wrappers", {}).get(wrapper_type, {})
            wrappers.pop(key, None)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            wrappers = self.model_options.setdefault("wrappers", {}).setdefault(wrapper_type, {})
            wrappers[key] = [wrapper]

        def apply_object_patches(self):
            for path, value in self.object_patches.items():
                comfy.utils.set_attr(self.model, path, value)

    class FakeVAE:

        def __init__(self):
            self.calls = []

        def encode(self, pixels):
            self.calls.append(tuple(pixels.shape))
            b, h, w, _ = pixels.shape
            return torch.ones(b, 4, h // 8, w // 8)

    base_model = FakeBaseModel(dit)
    base_patcher = FakeKrea2Patcher(base_model)
    vae = FakeVAE()
    src_img = torch.rand(1, 64, 64, 3)

    (patched, ) = patcher_nodes.UC_Krea2EditPatcher.execute(model=base_patcher, source_image=src_img, vae=vae, ref_boost=4.0, ref_boost_a=2.0, boost_mode="Fast / Key Scaling (FlashAttention)", ref_position="beside (right of target)", ref_position_a="aligned (trained)", fit_mode="fit", target_width=64, target_height=64, cache_text_fusion=True)

    # 1. Verify pre-sampling VAE encode happened during node execution
    assert len(vae.calls) == 1
    assert vae.calls[0] == (1, 64, 64, 3)

    # 2. Verify object patches installed cleanly
    assert "extra_conds" in patched.object_patches
    assert "diffusion_model.process_img" in patched.object_patches
    assert "diffusion_model.txtfusion" in patched.object_patches
    assert "diffusion_model.blocks.0.attn.forward" in patched.object_patches
    assert "diffusion_model.blocks.1.attn.forward" in patched.object_patches

    patched.apply_object_patches()

    # 3. Verify extra_conds injects scaled ref_latents and index_timestep_zero
    conds = base_model.extra_conds()
    assert "ref_latents" in conds
    assert "ref_latents_method" in conds

    # 4. Verify RoPE placement in process_img ("beside" shifts x by target_w)
    x = torch.randn(1, 4, 4, 8)
    ref = torch.randn(1, 4, 4, 8)
    _, tgt_ids, th, tw = dit.process_img(x, index=0)
    _, ref_ids, _, _ = dit.process_img(ref, index=1)
    assert tw == 4
    assert torch.allclose(ref_ids[..., 2], tgt_ids[..., 2] + float(tw))

    # 5. Verify TextFusion step-0 cache & fast key-scaling boost
    timesteps = torch.tensor([0.5])
    context = torch.randn(1, 5, 32)
    out_step0 = dit(x, timesteps, context, ref_latents=[ref], transformer_options={})
    assert patched.object_patches["diffusion_model.txtfusion"].cache is not None

    # Step 1 reuses cached txtfusion output
    out_step1 = dit(x, torch.tensor([0.25]), context, ref_latents=[ref], transformer_options={})
    assert out_step0.shape == x.shape
    assert out_step1.shape == x.shape

    # OUTER_SAMPLE scope clears cache on exit
    outer_wrapper = patched.model_options["wrappers"][comfy.patcher_extension.WrappersMP.OUTER_SAMPLE][patcher_helpers.KREA2_EDIT_OUTER_SAMPLE_WRAPPER_KEY][0]
    outer_wrapper(lambda: None)
    assert patched.object_patches["diffusion_model.txtfusion"].cache is None


def test_minimax_h3_context_patcher_schema():
    schema = patcher_nodes.UC_MiniMaxH3ContextPatcher.define_schema()
    assert schema.node_id == "UC_MiniMaxH3ContextPatcher"
    assert schema.display_name == "MiniMax H3 Context Patcher"
    assert schema.category == "advanced/model/patches"
    inputs = {inp.id: inp for inp in schema.inputs}
    assert "model" in inputs
    assert inputs["context_length"].default == 124
    assert inputs["context_length"].min == 22
    assert inputs["context_length"].step == 17
    assert inputs["context_length"].max == patcher_helpers.H3_CONTEXT_MAX_FRAMES
    assert inputs["context_overlap"].default == 5
    assert inputs["context_overlap"].min == 5
    assert inputs["context_overlap"].step == 17
    assert inputs["context_overlap"].max == patcher_helpers.H3_CONTEXT_MAX_FRAMES
    assert inputs["fuse_method"].default == "pyramid"
    assert set(["pyramid", "relative", "flat", "overlap-linear"]).issubset(set(inputs["fuse_method"].options))
    assert inputs["sequential_steps"].default == 0
    assert inputs["sequential_steps"].min == 0
    assert inputs["carry_frames"].default == 5
    assert inputs["carry_frames"].min == 5
    assert inputs["carry_frames"].step == 17
    assert inputs["freenoise"].default is True
    assert inputs["split_conds_to_windows"].default is False
    assert inputs["slice_ref_video"].default is True
    assert inputs["enabled"].default is True
    assert "context_config" in inputs and inputs["context_config"].optional is True
    assert all(inp.tooltip for inp in schema.inputs)
    assert len(schema.outputs) == 2
    assert [out.id for out in schema.outputs] == ["model", "context_config"]
    assert all(out.tooltip for out in schema.outputs)


def test_minimax_h3_context_patcher_option_parsing():
    assert patcher_helpers.parse_h3_context_frames("124 frames (~5.2s - Standard)", 124) == 124
    assert patcher_helpers.parse_h3_context_frames("73 frames (~3.0s - Low VRAM)", 124) == 73
    assert patcher_helpers.parse_h3_context_frames(192, 124) == 192
    assert patcher_helpers.parse_h3_context_frames(None, 124) == 124


def test_minimax_h3_context_patcher_execution_and_grid_snapping():
    import comfy.conds
    import comfy.context_windows
    import comfy.model_base
    import comfy.utils

    class FakePatcher:

        def __init__(self):
            self.model_options = {}
            self.wrappers = {}

        def clone(self):
            f = FakePatcher()
            f.model_options = copy.deepcopy(self.model_options)
            f.wrappers = copy.deepcopy(self.wrappers)
            return f

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

        def remove_wrappers_with_key(self, wrapper_type, key):
            if wrapper_type in self.wrappers:
                self.wrappers[wrapper_type].pop(key, None)

    base = FakePatcher()
    out = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, context_length=124, context_overlap=39, fuse_method="pyramid", freenoise=True, split_conds_to_windows=False, enabled=True)
    patched, ctx_cfg = out.args
    assert patched is not base
    assert ctx_cfg["enabled"] is True and ctx_cfg["context_length"] == 124 and ctx_cfg["context_overlap"] == 39
    assert ctx_cfg["context_length_latents"] == 37 and ctx_cfg["context_overlap_latents"] == 12
    handler = patched.model_options.get("context_handler")
    assert isinstance(handler, comfy.context_windows.IndexListContextHandler)
    # 124 frames -> 37 latents; 39 frames -> 12 latents
    assert handler.context_length == 37
    assert handler.context_overlap == 12
    assert handler.freenoise is True
    assert handler.split_conds_to_windows is False
    assert callable(handler.context_schedule.func)
    assert callable(handler.fuse_method.func)
    windows = handler.get_context_windows(None, torch.zeros(1, 24, 72, 16, 16), {})
    assert len(windows) == 3
    assert "prepare_sampling" in patched.wrappers
    assert "sampler_sample" in patched.wrappers

    # Arbitrary larger Core-compatible frame counts, non-grid snapping, overlap-linear, and split_conds_to_windows
    out_large = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, context_length=180, context_overlap=73, fuse_method="overlap-linear", freenoise=False, split_conds_to_windows=True, enabled=True)
    handler_large = out_large.args[0].model_options["context_handler"]
    # 180 snaps up to 192 frames -> 57 latents; 73 frames -> 22 latents
    assert handler_large.context_length == 57
    assert handler_large.context_overlap == 22
    assert handler_large.fuse_method.name == "overlap-linear"
    assert handler_large.freenoise is False
    assert handler_large.split_conds_to_windows is True
    assert not out_large.args[0].wrappers.get("sampler_sample")

    # Disabled toggle leaves model untouched
    out_disabled = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, context_length=124, enabled=False)
    assert out_disabled.args[0] is base

    # Incoming context_config from H3 Timeline Window Splitter overrides window size/overlap and forwards prompt-slicing flags
    splitter_cfg = {
        "enabled": True,
        "context_length": 158,
        "context_overlap": 22,
        "rezero_timestamps": False,
        "preserve_subject_anchors": False,
        "min_segment_overlap_seconds": 0.0,
        "prune_summary_prose": True,
    }
    out_forwarded = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, context_length=124, context_overlap=5, context_config=splitter_cfg)
    fwd_patched, fwd_cfg = out_forwarded.args
    fwd_handler = fwd_patched.model_options["context_handler"]
    assert fwd_handler.context_length == 47 and fwd_handler.context_overlap == 7
    assert fwd_cfg["context_length"] == 158 and fwd_cfg["context_overlap"] == 22
    assert fwd_cfg["rezero_timestamps"] is False and fwd_cfg["preserve_subject_anchors"] is False
    assert fwd_cfg["min_segment_overlap_seconds"] == 0.0 and fwd_cfg["prune_summary_prose"] is True

    # Segment-based context_config (e.g. 2 segments, tail_frames=0) drives get_context_windows directly
    seg_cfg = {"enabled": True, "context_length": 124, "context_overlap": 5, "segment_lengths": [192, 209], "tail_frames": 0}
    out_seg = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, fuse_method="overlap-linear", context_config=seg_cfg)
    seg_handler = out_seg.args[0].model_options["context_handler"]
    seg_wins = seg_handler.get_context_windows(None, torch.zeros(1, 24, 117, 16, 16), {})
    assert len(seg_wins) == 2
    assert seg_wins[0].index_list[0] == 0 and seg_wins[0].index_list[-1] == 56 and seg_wins[0].context_overlap == 0
    assert seg_wins[1].index_list[0] == 57 and seg_wins[1].index_list[-1] == 116 and seg_wins[1].context_overlap == 0
    assert seg_handler.fuse_method.func(5, context_overlap=0) == [1.0] * 5
    from types import SimpleNamespace

    short_seg_cfg = {"enabled": True, "context_length": 124, "context_overlap": 5, "segment_lengths": [39, 56], "tail_frames": 0}
    short_handler = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, context_config=short_seg_cfg).args[0].model_options["context_handler"]
    fake_base_model = SimpleNamespace(latent_format=SimpleNamespace(temporal_downscale_ratio=4))
    assert short_handler.should_use_context(fake_base_model, [[]], torch.zeros(1, 24, 29, 16, 16), torch.tensor([1.0]), {}) is True

    # Sequential carry-over warmup + joint finish + per-window cache isolation + ref video slicing
    out_seq = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, context_length=22, context_overlap=5, fuse_method="pyramid", sequential_steps=2, carry_frames=5, freenoise=False, slice_ref_video=True, enabled=True)
    seq_patched = out_seq.args[0]
    seq_handler = seq_patched.model_options["context_handler"]
    assert seq_handler.sequential_steps == 2
    assert seq_handler.sequential_carry == 2
    assert seq_patched.wrappers.get("sampler_sample")

    class FakeModelSampling:

        def __init__(self):
            self.inverse_calls = []

        def noise_scaling(self, sigma, noise, latent_image):
            return sigma * noise + (1.0 - sigma) * latent_image

        def inverse_noise_scaling(self, sigma, latent):
            self.inverse_calls.append(float(sigma))
            return latent * 0.5

    class FakeH3Model:

        def __init__(self, shapes):
            self.latent_shapes = shapes
            self.model_sampling = FakeModelSampling()
            self.latent_format = types.SimpleNamespace(temporal_downscale_ratio=1)

        def context_window_modality_dims(self, latent_shapes, dim):
            return [dim, len(latent_shapes[1]) - 1]

        def map_context_window_to_modalities(self, primary_indices, latent_shapes, dim):
            total_v = latent_shapes[0][dim]
            total_a = latent_shapes[1][-1]
            edges = [round(i * total_a / total_v) for i in range(total_v + 1)]
            return [primary_indices, [a for k in primary_indices for a in range(edges[k], edges[k + 1])]]

        def _cond_latents(self, keyframes, refs):
            keyframes, refs = keyframes or [], refs or []
            return {
                "cond_video_latents": [kf["latent"] for kf in keyframes if kf.get("latent") is not None] + [r["latent"] for r in refs if "latent" in r],
                "cond_audio_latents": [kf["audio_latent"] for kf in keyframes if kf.get("audio_latent") is not None] + [r["audio_latent"] for r in refs if r.get("audio_latent") is not None],
            }

        def _window_payload(self, payload, window):
            # Mirror Core 6905872e3: slices both keyframes and full-length video/video_audio refs
            audio_window = window.get_window_for_modality(1) if getattr(window, "modality_windows", None) else None
            a0, a1 = (audio_window.index_list[0], audio_window.index_list[-1] + 1) if audio_window is not None else (0, 0)
            keyframes = [dict(kf, resolved_frame_index=0) for kf in (payload.get("keyframes") or [])]
            refs = []
            for blk in payload.get("refs") or []:
                if blk["kind"] in ("video", "video_audio") and blk["latent_t"] == window.total_frames:
                    latent = patcher_helpers._slice_window_tensor(window, blk["latent"])
                    blk = dict(blk, latent=latent, latent_t=latent.shape[2])
                    if blk.get("ref_audio_t") and audio_window is not None:
                        audio = blk["audio_latent"][..., a0:a1]
                        blk.update(audio_latent=audio if audio.shape[-1] else None, ref_audio_t=audio.shape[-1])
                refs.append(blk)
            out = {k: v for k, v in payload.items() if k != "layout"}
            out["keyframes"] = keyframes
            out["refs"] = refs
            out.update(self._cond_latents(keyframes, refs))
            return out

        def resize_cond_for_context_window(self, cond_key, cond_value, window, x_in, device, retain_index_list=None):
            if cond_key == "minimax_payload" and (cond_value.cond.get("keyframes") or any(r["kind"] in ("video", "video_audio") and r["latent_t"] == window.total_frames for r in cond_value.cond.get("refs") or [])):
                return cond_value._copy_with(self._window_payload(cond_value.cond, window))
            return None

        def denoise_mask_conds(self, denoise_mask, latent_shapes):
            return {"denoise_mask": comfy.conds.CONDRegular(denoise_mask)}

    vid = torch.randn(1, 4, 12, 2, 2)  # 12 video latents -> 2 windows: [0..6], [5..11]
    aud = torch.randn(1, 2, 2, 24)  # 24 audio latents (2 per video latent)
    packed_noise, shapes = comfy.utils.pack_latents([vid, aud])
    packed_latent, _ = comfy.utils.pack_latents([torch.zeros_like(vid), torch.zeros_like(aud)])
    full_ref_vid = torch.randn(1, 4, 12, 2, 2)
    full_ref_aud = torch.randn(1, 2, 2, 24)
    short_ref_vid = torch.randn(1, 4, 2, 2, 2)
    payload = {
        "refs": [
            {
                "kind": "video_audio",
                "latent": full_ref_vid,
                "latent_t": 12,
                "audio_latent": full_ref_aud,
                "ref_audio_t": 24
            },
            {
                "kind": "image",
                "latent": short_ref_vid,
                "latent_t": 2
            },
        ]
    }
    payload_cls = getattr(comfy.model_base, "MiniMaxH3Payload", comfy.conds.CONDConstant)
    payload["layout"] = "stale_layout_sentinel"
    cond_item = {"model_conds": {"latent_shapes": comfy.conds.CONDConstant(shapes), "minimax_payload": payload_cls(payload)}}
    guider = types.SimpleNamespace(inner_model=FakeH3Model(shapes), conds={"positive": [cond_item]})
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])

    calls = []

    def fake_executor(g, s, ea, cb, n, lat, dm, dp):
        calls.append({
            "sigmas_len": len(s),
            "has_handler": "context_handler" in ea["model_options"],
            "ctx_win": (ea["model_options"].get("transformer_options") or {}).get("context_window"),
            "denoise_mask": dm.clone() if dm is not None else None,
            "shapes": list(g.inner_model.latent_shapes),
            "refs": g.conds["positive"][0]["model_conds"]["minimax_payload"].cond["refs"],
            "has_mask_cond": "denoise_mask" in g.conds["positive"][0]["model_conds"],
        })
        if cb is not None:
            cb(0, n, n, len(s) - 1)
        return n

    wrapper = seq_patched.wrappers["sampler_sample"]["ContextWindows_sampler_sample"][0]
    result = wrapper(fake_executor, guider, sigmas, {"model_options": {"context_handler": seq_handler}, "seed": 10}, None, packed_noise, packed_latent, None, True)
    assert result.shape == packed_noise.shape
    assert len(calls) == 3  # 2 sequential warmup windows + 1 joint finish
    assert calls[0]["has_handler"] is False and calls[0]["sigmas_len"] == 3 and calls[0]["denoise_mask"] is None
    assert calls[1]["has_handler"] is False and calls[1]["sigmas_len"] == 3 and calls[1]["denoise_mask"] is not None
    assert calls[1]["has_mask_cond"] is True
    # Distinct context_window objects attached on warmup windows for UC_MiniMaxH3Cache isolation
    assert calls[0]["ctx_win"].index_list == list(range(0, 7))
    assert calls[1]["ctx_win"].index_list == list(range(5, 12))
    # Window 1 holds carry_frames (2 video latents) + full audio overlap (4 audio latents) at 0.0
    w1_masks = comfy.utils.unpack_latents(calls[1]["denoise_mask"], calls[1]["shapes"])
    assert torch.all(w1_masks[0][:, :, :2] == 0.0) and torch.all(w1_masks[0][:, :, 2:] == 1.0)
    assert torch.all(w1_masks[1][..., :4] == 0.0) and torch.all(w1_masks[1][..., 4:] == 1.0)
    # Full-length ref video/audio sliced per window; short image ref left intact
    assert calls[0]["refs"][0]["latent_t"] == 7 and calls[0]["refs"][0]["ref_audio_t"] == 14
    assert calls[1]["refs"][0]["latent_t"] == 7 and calls[1]["refs"][0]["ref_audio_t"] == 14
    assert calls[0]["refs"][1]["latent_t"] == 2
    # Joint finish runs remaining sigmas[2:] with context_handler restored
    assert calls[2]["has_handler"] is True and calls[2]["sigmas_len"] == 3

    # slice_ref_video=False leaves full-length ref untouched even when Core unconditionally slices refs,
    # preserves MiniMaxH3Payload type, drops stale layout, and still windows keyframes when present
    out_noslice = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, context_length=22, context_overlap=5, slice_ref_video=False, enabled=True)
    noslice_handler = out_noslice.args[0].model_options["context_handler"]
    noslice_handler._model = FakeH3Model(shapes)
    win0 = comfy.context_windows.IndexListContextWindow(list(range(0, 7)), dim=2, total_frames=12, context_overlap=2)
    win1 = comfy.context_windows.IndexListContextWindow(list(range(5, 12)), dim=2, total_frames=12, context_overlap=2)
    resized_noslice = noslice_handler.get_resized_cond([cond_item], vid, win0)
    noslice_mp = resized_noslice[0]["model_conds"]["minimax_payload"]
    assert isinstance(noslice_mp, payload_cls)
    assert noslice_mp.cond["refs"][0]["latent_t"] == 12
    assert "layout" not in noslice_mp.cond

    payload_with_kf = dict(payload, keyframes=[{"resolved_frame_index": 5, "latent": torch.randn(1, 4, 2, 2, 2)}])
    cond_with_kf = {"model_conds": {"latent_shapes": comfy.conds.CONDConstant(shapes), "minimax_payload": payload_cls(payload_with_kf)}}
    resized_kf_noslice = noslice_handler.get_resized_cond([cond_with_kf], vid, win0)
    kf_mp = resized_kf_noslice[0]["model_conds"]["minimax_payload"]
    assert isinstance(kf_mp, payload_cls)
    assert kf_mp.cond["refs"][0]["latent_t"] == 12
    assert kf_mp.cond["keyframes"][0]["resolved_frame_index"] == 0
    assert len(kf_mp.cond["cond_video_latents"]) == 3

    # Tagged per-window conditionings preserve all multi-entry timestep ranges sharing a window plus global entries,
    # even when split_conds_to_windows=True (no double-splitting or dropping)
    tagged_conds = [
        {
            "minimax_context_window_bounds": (0, 6),
            "tag": "w0_early",
            "model_conds": {}
        },
        {
            "minimax_context_window_bounds": (0, 6),
            "tag": "w0_late",
            "model_conds": {}
        },
        {
            "minimax_context_window_bounds": (5, 11),
            "tag": "w1",
            "model_conds": {}
        },
        {
            "tag": "global",
            "model_conds": {}
        },
    ]
    assert [c["tag"] for c in noslice_handler.get_resized_cond(tagged_conds, vid, win0)] == ["w0_early", "w0_late", "global"]
    assert [c["tag"] for c in noslice_handler.get_resized_cond(tagged_conds, vid, win1)] == ["w1", "global"]
    noslice_handler.split_conds_to_windows = True
    assert [c["tag"] for c in noslice_handler.get_resized_cond(tagged_conds, vid, win0)] == ["w0_early", "w0_late", "global"]

    # When sequential_steps covers all sigmas (no joint finish), inverse_noise_scaling is invoked cleanly
    full_seq_out = patcher_nodes.UC_MiniMaxH3ContextPatcher.execute(base, context_length=22, context_overlap=5, fuse_method="pyramid", sequential_steps=4, carry_frames=5, freenoise=False, enabled=True)
    full_seq_handler = full_seq_out.args[0].model_options["context_handler"]
    full_seq_wrapper = full_seq_out.args[0].wrappers["sampler_sample"]["ContextWindows_sampler_sample"][0]
    full_seq_model = FakeH3Model(shapes)
    full_seq_guider = types.SimpleNamespace(inner_model=full_seq_model, conds={"positive": [cond_item]})
    full_seq_res = full_seq_wrapper(fake_executor, full_seq_guider, sigmas, {"model_options": {"context_handler": full_seq_handler}, "seed": 10}, None, packed_noise, packed_latent, None, True)
    assert full_seq_res.shape == packed_noise.shape
    assert len(full_seq_model.model_sampling.inverse_calls) == 1


def test_h3_sol_sparse_attention_matches_eager_sol_and_guards_missing_triton(monkeypatch):
    import comfy.ldm.modules.attention as comfy_attention
    from comfy_kitchen.backends.eager.sol_attn import sol_attn as eager_sol_attn

    # Verify missing Triton fails cleanly only when Sol mode is selected
    monkeypatch.setattr(patcher_helpers, "triton", None)
    with pytest.raises(RuntimeError, match="requires Triton"):
        patcher_helpers._patch_h3_sol_attention(object(), patcher_helpers.MiniMaxH3SolAttentionConfig())
    monkeypatch.undo()

    if not torch.cuda.is_available() or patcher_helpers.triton is None:
        pytest.skip("CUDA and Triton required for BF16 Sol-Attn kernel verification")

    torch.manual_seed(7)
    batch, heads, seq_len, head_dim = 1, 4, 350, 128  # ragged tail block (350 % 64 != 0)
    qkv = torch.randn((batch, seq_len, 3, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    q_hnd = qkv[:, :, 0].transpose(1, 2)  # strided [B, H, S, D] like Core H3
    k_hnd = qkv[:, :, 1].transpose(1, 2)
    v_hnd = qkv[:, :, 2].transpose(1, 2)
    layout = types.SimpleNamespace(seq_len=seq_len, segments=((0, 48, "text"), (48, 128, "audio"), (128, seq_len, "video")))
    config = patcher_helpers.MiniMaxH3SolAttentionConfig(tau=1.3, block_size=64, sink_conditioning="exact_kv_and_rows", minimum_sequence_length=0)

    state = {"reported_fallbacks": set(), "sparse_disabled_reason": None, "dense_backend": None}
    override = patcher_helpers._make_h3_sol_override(config, state)
    wrapper = patcher_helpers._make_h3_sol_wrapper(float("inf"), 0.0, state)
    options = {"optimized_attention_override": override, "minimax_h3_layout": layout, "sigmas": torch.tensor([0.8], device="cuda")}

    def executor(_x, _t, _c, opts):
        return comfy_attention.optimized_attention(
            comfy_attention.AttentionTensorContainer(q_hnd),
            comfy_attention.AttentionTensorContainer(k_hnd),
            comfy_attention.AttentionTensorContainer(v_hnd),
            heads,
            skip_reshape=True,
            skip_output_reshape=False,
            transformer_options=opts,
        )

    actual = wrapper(executor, None, None, None, options)
    assert not state["reported_fallbacks"], f"Sol fell back to dense: {state['reported_fallbacks']}"
    assert actual.shape == (batch, seq_len, heads * head_dim)
    assert actual.dtype == torch.bfloat16

    sink_kv, sink_q = patcher_helpers._sol_sink_ranges(layout, seq_len, 64, "exact_kv_and_rows")
    expected = eager_sol_attn(
        q_hnd.transpose(1, 2).contiguous(),
        k_hnd.transpose(1, 2).contiguous(),
        v_hnd.transpose(1, 2).contiguous(),
        tau=1.3,
        sink_blocks=list(sink_kv),
        sink_q=list(sink_q),
        tail=True,
    ).reshape(batch, seq_len, heads * head_dim)

    cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0).item()
    assert cos > 0.9999, f"Expected near-identical BF16 Sol-Attn output, got cosine={cos}"
    assert torch.allclose(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


def test_minimax_h3_ref_token_pruner_end_to_end(tmp_path, monkeypatch, caplog):
    import logging

    import comfy.conds
    import comfy.context_windows
    from comfy.ldm.minimax import model as minimax_model
    from utils_collection_patcher_test.helpers.helper_functions import atomic_uel_writer
    from utils_collection_patcher_test.helpers.minimax_h3_reference_media_helpers import compute_h3_reference_prune_masks, log_h3_encoder_token_pruning, qwen3vl_vision_token_prune_scope, retarget_h3_prune_masks_for_latent

    # 1. Schema & tooltips contract
    schema = patcher_nodes.UC_MiniMaxH3RefTokenPruner.define_schema()
    assert schema.node_id == "UC_MiniMaxH3RefTokenPruner"
    assert schema.description
    inputs = {inp.id: inp for inp in schema.inputs}
    assert list(inputs.keys()) == ["model", "enabled"]
    assert all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert all(getattr(out, "tooltip", None) for out in schema.outputs)
    assert inputs["enabled"].optional is True

    # 2. Codec pruning (PyAV in-memory backend) on moving video + picture
    vid = torch.zeros((22, 64, 64, 3), dtype=torch.float32)
    for fi in range(22):
        x0 = (fi * 2) % 32
        vid[fi, 8:28, x0:x0 + 20, :] = 0.85
    vid_masks = compute_h3_reference_prune_masks(vid, kind="video", mode="fixed_rate", drop_rate=0.50, prune_vlm=True)
    # 22 frames -> 7 MiniMax H3 temporal latents; 64x64 -> 2x2 tokens
    assert tuple(vid_masks.keep.shape) == (7, 2, 2)
    assert vid_masks.vlm_keep is not None and torch.equal(vid_masks.keep, vid_masks.vlm_keep)
    assert int(vid_masks.keep.sum().item()) == round(0.50 * 28)

    pic = torch.zeros((64, 64, 3), dtype=torch.float32)
    pic[0:32, 0:32, :] = torch.linspace(0.0, 1.0, 32).view(1, 32, 1)
    pic_masks = compute_h3_reference_prune_masks(pic, kind="image", mode="adaptive", drop_rate=0.70, prune_vlm=True)
    assert tuple(pic_masks.keep.shape) == (1, 2, 2)
    assert pic_masks.keep.any()
    assert pic_masks.vlm_keep is not None and bool((pic_masks.vlm_keep | ~pic_masks.keep).all())

    # 3. Scoped Qwen3-VL vision-token dropping without duplicating Core VLM code
    captured_llm = {}

    class FakeLLM(torch.nn.Module):

        def forward(self, input_ids, **kwargs):
            captured_llm.update(kwargs)
            return kwargs["embeds"], None

    fake_qwen = types.SimpleNamespace(model=FakeLLM(), last_token_tags=torch.tensor([1, 0, 0, 0, 0, 0, 0, 1], dtype=torch.long))
    fake_clip = types.SimpleNamespace(cond_stage_model=types.SimpleNamespace(clip="qwen3vl_32b", qwen3vl_32b=types.SimpleNamespace(transformer=fake_qwen)))
    vlm_state = {}
    img_keep = torch.tensor([[[True, False], [False, True]]], dtype=torch.bool)
    embeds = torch.arange(8 * 4, dtype=torch.float32).reshape(1, 8, 4)
    pos_ids = torch.arange(8).unsqueeze(0).repeat(3, 1)
    vis_mask = torch.tensor([[False, False, True, True, True, True, False, False]], dtype=torch.bool)
    deepstack = [torch.arange(4 * 4, dtype=torch.float32).reshape(4, 4)]
    embeds_info = [{"type": "image", "index": 2, "size": 4, "extra": {"grid": torch.tensor([[1, 4, 4]])}}]
    with qwen3vl_vision_token_prune_scope(fake_clip, [("image", 1, None)], [img_keep], vlm_state):
        fake_qwen.model(None, embeds=embeds, position_ids=pos_ids, attention_mask=torch.ones(1, 8, dtype=torch.long), visual_pos_masks=vis_mask, deepstack_embeds=deepstack, embeds_info=embeds_info)
    assert captured_llm["embeds"].shape == (1, 6, 4)
    assert captured_llm["position_ids"].tolist()[0] == [0, 1, 2, 5, 6, 7]
    assert captured_llm["deepstack_embeds"][0].shape == (2, 4)
    assert fake_qwen.last_token_tags.numel() == 6
    assert vlm_state["text_rows"].tolist() == [True, True, True, False, False, True, True, True]

    # 4. UEL streaming loader for Diffusers PEFT (including partial block 1 K/V-only + SwiGLU swap) and ComfyUI native
    diff_path = tmp_path / "ref_lora_diffusers.safetensors"
    fc1_b_val = torch.ones((4, 2), dtype=torch.float32)
    fc1_b_gate = torch.full((4, 2), 2.0, dtype=torch.float32)
    diff_tensors = {
        "transformer_blocks.0.attn.to_q.lora_A.weight": torch.randn(2, 8),
        "transformer_blocks.0.attn.to_q.lora_B.weight": torch.randn(8, 2),
        "transformer_blocks.0.attn.to_k.lora_A.weight": torch.randn(2, 8),
        "transformer_blocks.0.attn.to_k.lora_B.weight": torch.randn(8, 2),
        "transformer_blocks.0.attn.to_v.lora_A.weight": torch.randn(2, 8),
        "transformer_blocks.0.attn.to_v.lora_B.weight": torch.randn(8, 2),
        "transformer_blocks.0.attn.to_out.0.lora_A.weight": torch.randn(2, 8),
        "transformer_blocks.0.attn.to_out.0.lora_B.weight": torch.randn(8, 2),
        "transformer_blocks.0.ff.net.0.proj.lora_A.weight": torch.randn(2, 8),
        "transformer_blocks.0.ff.net.0.proj.lora_B.weight": torch.cat([fc1_b_val, fc1_b_gate], dim=0),
        "transformer_blocks.0.ff.net.2.lora_A.weight": torch.randn(2, 4),
        "transformer_blocks.0.ff.net.2.lora_B.weight": torch.randn(8, 2),
        "transformer_blocks.1.attn.to_k.lora_A.weight": torch.randn(2, 8),
        "transformer_blocks.1.attn.to_k.lora_B.weight": torch.randn(8, 2),
        "transformer_blocks.1.attn.to_v.lora_A.weight": torch.randn(2, 8),
        "transformer_blocks.1.attn.to_v.lora_B.weight": torch.randn(8, 2),
    }
    with atomic_uel_writer(str(diff_path), metadata={"lora_alpha": "4.0", "vlm_drop": "true"}) as writer:
        writer.write_batch(list(diff_tensors.items()))

    lora_mod, lora_patcher, file_meta = patcher_helpers.load_minimax_h3_ref_row_lora(str(diff_path), strength=0.5, num_blocks=2)
    assert file_meta["vlm_drop"] == "true"
    assert lora_mod.training is False
    assert [entry[0] for entry in lora_mod.meta[0]["qkv"]] == [0, 1, 2]
    assert [entry[0] for entry in lora_mod.meta[1]["qkv"]] == [1, 2]
    assert lora_mod.meta[0]["fc1_down"] == pytest.approx(1.0)  # (4.0 / 2) * 0.5
    # Verify SwiGLU [value; gate] -> [gate; value] swap
    assert torch.allclose(lora_mod.blocks[0]["fc1_up"].weight[:4].float(), fc1_b_gate)
    assert torch.allclose(lora_mod.blocks[0]["fc1_up"].weight[4:].float(), fc1_b_val)
    assert hasattr(lora_patcher, "model")

    comfy_path = tmp_path / "ref_lora_comfy.safetensors"
    comfy_tensors = {
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": torch.randn(6, 8),
        "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": torch.randn(24, 6),
        "diffusion_model.blocks.0.mlp.fc2.lora_A.weight": torch.randn(2, 4),
        "diffusion_model.blocks.0.mlp.fc2.lora_B.weight": torch.randn(8, 2),
    }
    with atomic_uel_writer(str(comfy_path), metadata={"lora_alpha": "2.0", "gazer": "codec", "vlm_drop": "true"}) as writer:
        writer.write_batch(list(comfy_tensors.items()))
    comfy_mod, _, _ = patcher_helpers.load_minimax_h3_ref_row_lora(str(comfy_path), strength=1.0, num_blocks=1)
    assert comfy_mod.meta[0]["qkv_full_down"] == pytest.approx(1.0)
    assert comfy_mod.meta[0]["fc2_down"] == pytest.approx(1.0)

    # 5. Pruned layout RoPE preservation + _MiniMaxH3RefPruneWrapper + context-window 3D mask slicing + node execution
    ref_vid_lat = torch.randn(1, 24, 7, 4, 4)
    refs = [{"kind": "video", "latent": ref_vid_lat, "latent_t": 7, "latent_h": 4, "latent_w": 4, "ref_audio_t": 0, "audio_latent": None, "uc_ref_prune": {"keep": vid_masks.keep, "text_rows": vlm_state["text_rows"], "vlm_stats": vlm_state["vlm_stats"]}}]
    pruned_lay = patcher_helpers.build_pruned_minimax_h3_layout(6, 7, 4, 4, 14, keyframes=None, refs=refs, text_rows=vlm_state["text_rows"], ref_keeps=[vid_masks.keep])
    full_lay = minimax_model.PackedLayout(8, 7, 4, 4, 14, keyframes=None, refs=refs)
    assert pruned_lay.seq_len == full_lay.seq_len - 2 - (28 - int(vid_masks.keep.sum().item()))
    assert pruned_lay.signature == (6, 7, 4, 4, 14)
    assert torch.equal(pruned_lay.position_ids[:6], full_lay.position_ids[:8][vlm_state["text_rows"]])
    vlm_only_lay = patcher_helpers.build_pruned_minimax_h3_layout(6, 7, 4, 4, 14, keyframes=None, refs=refs, text_rows=vlm_state["text_rows"], ref_keeps=[None])
    assert vlm_only_lay.seq_len == full_lay.seq_len - 2
    assert bool(vlm_only_lay.cond_keep.all())

    class FakeMiniMaxDM(minimax_model.MiniMaxH3Model):

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.blocks = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

        def _cond_video_rows(self, payload, device):
            if not payload.get("refs"):
                return None
            return torch.arange(28, device=device, dtype=torch.float32).unsqueeze(1)

    class FakeModel:

        def __init__(self, dm):
            self.diffusion_model = dm

        def extra_conds(self, **kwargs):
            return {"minimax_payload": comfy.conds.CONDRegular({"refs": list(kwargs.get("refs") or [])})}

    class FakeModelPatcher:

        def __init__(self, dm):
            self.model = FakeModel(dm)
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.model_options = {"transformer_options": {}}
            self.wrappers = {}
            self.replaces = {}
            self.object_patches = {}
            self.additional_models = {}
            self.callbacks = {}

        def clone(self):
            f = FakeModelPatcher(self.model.diffusion_model)
            f.load_device = self.load_device
            f.offload_device = self.offload_device
            f.model_options = copy.deepcopy(self.model_options)
            f.wrappers = copy.deepcopy(self.wrappers)
            f.replaces = copy.deepcopy(self.replaces)
            f.object_patches = dict(self.object_patches)
            f.additional_models = dict(self.additional_models)
            f.callbacks = copy.deepcopy(self.callbacks)
            return f

        def get_model_object(self, name):
            if name in self.object_patches:
                return self.object_patches[name]
            if name == "diffusion_model":
                return self.model.diffusion_model
            if name == "diffusion_model._cond_video_rows":
                return self.model.diffusion_model._cond_video_rows
            if name == "extra_conds":
                return self.model.extra_conds
            raise AssertionError(f"Unexpected get_model_object({name!r})")

        def add_object_patch(self, name, obj):
            self.object_patches[name] = obj

        def set_additional_models(self, key, models):
            self.additional_models[key] = list(models)

        def remove_additional_models(self, key):
            self.additional_models.pop(key, None)

        def add_wrapper_with_key(self, wt, key, w):
            self.wrappers.setdefault(wt, {}).setdefault(key, []).append(w)

        def remove_wrappers_with_key(self, wt, key):
            if wt in self.wrappers:
                self.wrappers[wt].pop(key, None)

        def add_callback_with_key(self, ct, key, cb):
            self.callbacks.setdefault(ct, {}).setdefault(key, []).append(cb)

        def set_model_patch_replace(self, patch_obj, *keys):
            self.replaces[keys] = patch_obj

    fake_dm = FakeMiniMaxDM()
    base_mp = FakeModelPatcher(fake_dm)
    schema = patcher_nodes.UC_MiniMaxH3RefTokenPruner.define_schema()
    assert [inp.id for inp in schema.inputs] == ["model", "enabled"]
    assert patcher_nodes.UC_MiniMaxH3RefTokenPruner.execute(base_mp, enabled=False).args[0] is base_mp

    # Ref-row LoRA loads natively through existing UC_LoraLoaderModelOnly / UC_LoraStackLoaderModelOnly helpers
    from utils_collection_patcher_test.helpers import loader_helpers

    assert patcher_helpers.is_minimax_h3_ref_row_lora(str(diff_path), num_blocks=2) is True
    monkeypatch.setattr(loader_helpers.folder_paths, "get_full_path_or_raise", lambda _cat, _name: str(diff_path))
    lora_mp, _ = loader_helpers.load_filtered_lora_for_model(base_mp, "ref_lora_diffusers.safetensors", strength_model=1.0)
    assert ("dit", "double_block", 0) in lora_mp.replaces and ("dit", "double_block", 1) in lora_mp.replaces
    assert len(lora_mp.replaces[("dit", "double_block", 0)].models()) == 1
    assert len(lora_mp.replaces[("dit", "double_block", 1)].models()) == 0
    assert "uc_h3_ref_row_lora" in lora_mp.additional_models
    stack_mp, _ = loader_helpers.apply_lora_stack_to_model(base_mp, [{"lora_name": "ref_lora_diffusers.safetensors", "strength_model": 0.8, "enabled": True}])
    assert "uc_h3_ref_row_lora" in stack_mp.additional_models

    # UC_MiniMaxH3RefTokenPruner performs token pruning only (no LoRA loader bloat)
    patched_mp = patcher_nodes.UC_MiniMaxH3RefTokenPruner.execute(lora_mp, enabled=True).args[0]
    assert "diffusion_model._cond_video_rows" in patched_mp.object_patches
    wrapper = patched_mp.wrappers["diffusion_model"][patcher_helpers.MINIMAX_H3_REF_PRUNE_WRAPPER_KEY][0]
    patched_cond_rows = patched_mp.object_patches["diffusion_model._cond_video_rows"]

    seen = {}

    def fake_exec(x, ts, ctx, opts, minimax_payload=None, **kw):
        seen["layout"] = minimax_payload["layout"]
        seen["rows"] = patched_cond_rows(minimax_payload, x[0].device)
        seen["prefetch"] = opts.get("prefetch_dynamic_vbars")
        return x

    class _Exec:
        class_obj = fake_dm

        def __call__(self, *a, **kw):
            return fake_exec(*a, **kw)

    caplog.set_level(logging.INFO)
    caplog.clear()
    log_h3_encoder_token_pruning(
        refs,
        [[torch.zeros(1, 6, 8), {
            "uc_ref_prune_text_rows": vlm_state["text_rows"],
            "uc_ref_prune_vlm_stats": vlm_state["vlm_stats"]
        }]],
    )
    wrapper(_Exec(), [torch.zeros(1, 24, 7, 4, 4), torch.zeros(1, 32, 2, 14)], torch.tensor([500.0]), torch.zeros(1, 6, 8), {"prefetch_dynamic_vbars": True}, minimax_payload={"refs": refs})
    # Second denoising step hits _layout_cache and must not duplicate sampler layout logs
    wrapper(_Exec(), [torch.zeros(1, 24, 7, 4, 4), torch.zeros(1, 32, 2, 14)], torch.tensor([250.0]), torch.zeros(1, 6, 8), {"prefetch_dynamic_vbars": True}, minimax_payload={"refs": refs})
    prune_logs = [rec.getMessage() for rec in caplog.records if "[UC MiniMax H3 Prune]" in rec.getMessage()]
    assert len(prune_logs) == 2
    assert "Encoder (target=VLM+latent, media=image+video):" in prune_logs[0]
    assert "VLM vision 4 -> 2 (-2, 50.0%" in prune_logs[0] and "image[1] 4->2" in prune_logs[0]
    assert "Latent masks 28 -> 14 (-14, 50.0%" in prune_logs[0] and "video[1] 28->14" in prune_logs[0]
    assert "Sampler layout (target=VLM+latent, media=image+video):" in prune_logs[1]
    assert "ref_latent 28 -> 14 (-14, 50.0%) (video[1] 28->14)" in prune_logs[1]
    assert "VLM text_seg 8 -> 6 (-2, 25.0%)" in prune_logs[1]
    assert seen["layout"].seq_len == pruned_lay.seq_len
    assert seen["rows"].shape[0] == int(vid_masks.keep.sum().item())
    assert seen["prefetch"] is True
    assert "_cond_video_rows" not in fake_dm.__dict__
    assert len(wrapper._layout_cache) == 1
    for cb in patched_mp.callbacks["on_cleanup"][patcher_helpers.MINIMAX_H3_REF_PRUNE_WRAPPER_KEY]:
        cb(patched_mp)
    assert len(wrapper._layout_cache) == 0

    # Verify 3D uc_ref_prune mask slices cleanly across context windows
    win = comfy.context_windows.IndexListContextWindow(list(range(2, 7)), dim=2, total_frames=7, context_overlap=2)
    blk_copy = dict(refs[0])
    assert patcher_helpers._slice_ref_prune_mask_for_window(blk_copy, win) is True
    assert tuple(blk_copy["uc_ref_prune"]["keep"].shape) == (5, 2, 2)

    # 6. Pooled reference latent retargeting preserves unpooled vlm_keep and matches pruned ref_img segment
    pooled_ref_lat = torch.randn(1, 24, 3, 2, 2)
    pooled_masks = retarget_h3_prune_masks_for_latent(vid_masks, pooled_ref_lat, mode="fixed_rate", drop_rate=0.50)
    assert tuple(pooled_masks.keep.shape) == (3, 1, 1)
    assert pooled_masks.vlm_keep is not None and torch.equal(pooled_masks.vlm_keep, vid_masks.vlm_keep)
    pooled_refs = [{"kind": "video", "latent": pooled_ref_lat, "latent_t": 3, "latent_h": 2, "latent_w": 2, "ref_audio_t": 0, "audio_latent": None, "uc_ref_prune": {"keep": pooled_masks.keep}}]
    pooled_lay = patcher_helpers.build_pruned_minimax_h3_layout(6, 7, 4, 4, 14, keyframes=None, refs=pooled_refs, text_rows=None, ref_keeps=[pooled_masks.keep])
    pooled_ref_segs = [(a, b) for a, b, kind in pooled_lay.segments if kind == "ref_img"]
    assert len(pooled_ref_segs) == 1 and pooled_ref_segs[0][1] - pooled_ref_segs[0][0] == int(pooled_masks.keep.sum().item())

    # 7. VLM-only ("off") mode with zero visual_refs forwards prune metadata via extra_conds
    assert "extra_conds" in patched_mp.object_patches
    vlm_only_stats = {"image": (0, 0, 0), "video": (4, 2, 1)}
    extra_out = patched_mp.object_patches["extra_conds"](
        refs=[],
        uc_ref_prune_text_rows=vlm_state["text_rows"],
        uc_ref_prune_vlm_stats=vlm_only_stats,
    )
    vlm_payload = extra_out["minimax_payload"].cond
    assert torch.equal(vlm_payload["uc_ref_prune_text_rows"], vlm_state["text_rows"])
    assert vlm_payload["uc_ref_prune_vlm_stats"] == vlm_only_stats
    caplog.clear()
    seen.clear()
    wrapper(_Exec(), [torch.zeros(1, 24, 7, 4, 4), torch.zeros(1, 32, 2, 14)], torch.tensor([500.0]), torch.zeros(1, 6, 8), {}, minimax_payload=vlm_payload)
    vlm_only_full_lay = minimax_model.PackedLayout(8, 7, 4, 4, 14, keyframes=None, refs=[])
    assert torch.equal(seen["layout"].position_ids[:6], vlm_only_full_lay.position_ids[:8][vlm_state["text_rows"]])
    vlm_only_logs = [rec.getMessage() for rec in caplog.records if "[UC MiniMax H3 Prune]" in rec.getMessage()]
    assert len(vlm_only_logs) == 1
    assert "Sampler layout (target=VLM, media=video):" in vlm_only_logs[0]


def test_minimax_h3_step_interval_lora_contract(tmp_path, monkeypatch, caplog):
    import comfy.ldm.minimax.model as core_minimax
    import comfy.ops
    from utils_collection_patcher_test.helpers import loader_helpers
    from utils_collection_patcher_test.helpers.helper_functions import atomic_uel_writer

    class _BaseModelWrap(torch.nn.Module):

        def __init__(self, dm: torch.nn.Module) -> None:
            super().__init__()
            self.diffusion_model = dm
            self.model_config = types.SimpleNamespace(unet_config={"pdd_steps": 1})

    torch.manual_seed(7)
    dm = core_minimax.MiniMaxH3Model(
        hidden_size=16,
        num_layers=1,
        token_refiner_num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        ffn_hidden_size=32,
        latents_dim=2,
        audio_latents_dim=4,
        patch_size=(1, 2, 2),
        text_dim=16,
        timestep_input_dim=8,
        time_embed_hidden_size=16,
        time_embed_dim=16,
        rope_inv_freq_len=16,
        dtype=torch.float32,
        device=torch.device("cpu"),
        operations=comfy.ops.manual_cast,
    )
    for param in dm.parameters():
        torch.nn.init.normal_(param, std=0.02)
    base_wrap = _BaseModelWrap(dm)
    base_wrap.train(False)
    base_mp = comfy.model_patcher.ModelPatcher(base_wrap, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    video_dim = dm.final_layer.video_out.weight.shape[0]  # 2 * 1 * 2 * 2 = 8
    audio_dim = dm.final_layer.audio_out.weight.shape[0]  # 4
    head_count = 8
    rank = 4

    fc2_a = torch.randn(rank, 32, dtype=torch.bfloat16)
    fc2_b = torch.randn(16, rank, dtype=torch.bfloat16)
    vid_a = torch.randn(rank, 16, dtype=torch.bfloat16)
    vid_b = torch.zeros(head_count * video_dim, rank, dtype=torch.bfloat16)
    vid_b[:video_dim] = 1.5
    vid_b[-video_dim:] = -2.0
    aud_a = torch.randn(rank, 16, dtype=torch.bfloat16)
    aud_b = torch.zeros(head_count * audio_dim, rank, dtype=torch.bfloat16)
    aud_b[:audio_dim] = -1.25
    aud_b[-audio_dim:] = 2.25

    lora_1 = tmp_path / "h3_step_interval_1.safetensors"
    with atomic_uel_writer(lora_1, metadata={"source": "unit_contract"}) as writer:
        writer.write_batch(list({
            "diffusion_model.blocks.0.mlp.fc2.lora_A.weight": fc2_a,
            "diffusion_model.blocks.0.mlp.fc2.lora_B.weight": fc2_b,
            "diffusion_model.final_layer.video_out.basis_proj.lora_A.weight": vid_a,
            "diffusion_model.final_layer.video_out.basis_proj.lora_B.weight": vid_b,
            "diffusion_model.final_layer.audio_out.basis_proj.lora_A.weight": aud_a,
            "diffusion_model.final_layer.audio_out.basis_proj.lora_B.weight": aud_b,
        }.items()))

    lora_2 = tmp_path / "h3_step_interval_2.safetensors"
    with atomic_uel_writer(lora_2) as writer:
        writer.write_batch(list({
            "diffusion_model.final_layer.video_out.basis_proj.lora_down.weight": vid_a,
            "diffusion_model.final_layer.video_out.basis_proj.lora_up.weight": vid_b,
            "diffusion_model.final_layer.video_out.basis_proj.alpha": torch.tensor(float(rank * 2)),
            "diffusion_model.final_layer.audio_out.basis_proj.lora_down.weight": aud_a,
            "diffusion_model.final_layer.audio_out.basis_proj.lora_up.weight": aud_b,
            "diffusion_model.final_layer.audio_out.basis_proj.alpha": torch.tensor(float(rank * 2)),
        }.items()))

    path_map = {lora_1.name: str(lora_1), lora_2.name: str(lora_2)}
    monkeypatch.setattr(loader_helpers.folder_paths, "get_full_path_or_raise", lambda _cat, name: path_map[name])

    read_calls = []
    orig_read = patcher_helpers.read_uel_safetensors_dict

    def _counted_read(path, *a, **kw):
        read_calls.append(str(path))
        return orig_read(path, *a, **kw)

    monkeypatch.setattr(patcher_helpers, "read_uel_safetensors_dict", _counted_read)

    caplog.set_level(logging.WARNING)
    caplog.clear()
    patched_mp, cache = loader_helpers.load_filtered_lora_for_model(base_mp, lora_1.name, strength_model=1.0, cache=None)
    patched_mp_cached, cache = loader_helpers.load_filtered_lora_for_model(base_mp, lora_1.name, strength_model=0.5, cache=cache)
    assert len(read_calls) == 1
    assert patched_mp_cached is not patched_mp
    assert not [rec.getMessage() for rec in caplog.records if "not loaded" in rec.getMessage().lower()]
    assert patched_mp.attachments.get("lora_metadata") == {"source": "unit_contract"}

    # Trunk exclusion of final_layer skips head-patcher installation with zero missing-key warnings
    caplog.clear()
    trunk_only_mp, _ = loader_helpers.load_filtered_lora_for_model(base_mp, lora_1.name, strength_model=1.0, layer_filter="final_layer", whitelist=False, cache=cache)
    assert not [rec.getMessage() for rec in caplog.records if "not loaded" in rec.getMessage().lower()]
    assert "diffusion_model.final_layer.forward" not in trunk_only_mp.object_patches
    assert "diffusion_model.blocks.0.mlp.fc2.weight" in trunk_only_mp.patches

    # Execute 7-arg FinalLayer.forward across step 0 and step 3 via positional args[3] transformer_options wrapper
    x_tokens = torch.randn(5, 16, dtype=torch.float32)
    t_emb = torch.randn(2, 16, dtype=torch.float32)
    # Include per-token row-index tensor on video_seg to verify masked modulation compatibility
    video_seg = (0, 3, torch.tensor([0, 1, 0], dtype=torch.long))
    audio_seg = (3, 5, 0)
    grids = (core_minimax.pdd_grid(1, 12.0), core_minimax.pdd_grid(1, 3.0))
    sigmas = torch.tensor([1.0, 0.9677419, 0.9, 0.6666667, 0.0], dtype=torch.float32)

    base_v, base_a = dm.final_layer(x_tokens, t_emb, video_seg, audio_seg, sigmas[0], sigmas, grids)
    orig_fc2 = dm.blocks[0].mlp.fc2.weight.detach().clone()

    wrapper = patched_mp.wrappers["diffusion_model"][patcher_helpers.MINIMAX_H3_STEP_INTERVAL_WRAPPER_KEY][0]

    class _Exec:
        class_obj = dm

        def __init__(self, sigma_val: torch.Tensor) -> None:
            self.sigma_val = sigma_val

        def __call__(self, _x, _ts, _ctx, _opts, **_kw):
            return dm.final_layer(x_tokens, t_emb, video_seg, audio_seg, self.sigma_val, sigmas, grids)

    patched_mp.patch_model()
    try:
        expected_fc2 = orig_fc2 + (fc2_b.float() @ fc2_a.float())
        assert torch.allclose(dm.blocks[0].mlp.fc2.weight, expected_fc2, atol=1e-2)

        opts = {"minimax_h3_sigma_shift_video": 12.0, "minimax_h3_sigma_shift_audio": 3.0}
        step0_v, step0_a = wrapper(_Exec(sigmas[0]), None, None, None, opts)
        step3_v, step3_a = wrapper(_Exec(sigmas[3]), None, None, None, opts)

        assert not torch.allclose(step0_v, base_v)
        assert not torch.allclose(step0_a, base_a)
        assert not torch.allclose(step0_v, step3_v)
        assert not torch.allclose(step0_a, step3_a)

        shift_mod, scale_mod = dm.final_layer.adaln_proj(t_emb)
        h_vid = dm.final_layer._modulate(x_tokens, shift_mod, scale_mod, video_seg)
        w0_v = patcher_helpers._minimax_h3_step_interval_weights(float(sigmas[0]), float(sigmas[1]), 12.0, head_count)
        b0_v = torch.einsum("n,nor->or", w0_v, vid_b.float().reshape(head_count, video_dim, rank))
        exp_step0_v = base_v + torch.nn.functional.linear(torch.nn.functional.linear(h_vid, vid_a.float()), b0_v)
        assert torch.allclose(step0_v, exp_step0_v, atol=1e-5)
    finally:
        patched_mp.unpatch_model()

    # Verify clean unpatch restores original FinalLayer.forward and trunk weights
    restored_v, restored_a = dm.final_layer(x_tokens, t_emb, video_seg, audio_seg, sigmas[0], sigmas, grids)
    assert torch.allclose(restored_v, base_v)
    assert torch.allclose(restored_a, base_a)
    assert torch.allclose(dm.blocks[0].mlp.fc2.weight, orig_fc2)

    # Stack 2 step-interval LoRAs (including lora_down/lora_up + alpha=2*rank -> scale=2.0) and verify clone rebinding
    stacked_mp, stack_cache = loader_helpers.apply_lora_stack_to_model(
        base_mp,
        [
            {
                "lora_name": lora_1.name,
                "strength_model": 1.0,
                "enabled": True
            },
            {
                "lora_name": lora_2.name,
                "strength_model": 0.5,
                "enabled": True
            },
        ],
    )
    assert len(stack_cache) == 2
    orig_children = stacked_mp.get_nested_additional_models()
    assert len(orig_children) == 2
    assert [id(m) for m in orig_children] == [id(m) for m in stacked_mp.model_patches_models()]

    cloned_mp = stacked_mp.clone()
    cloned_children = cloned_mp.get_nested_additional_models()
    assert len(cloned_children) == 2
    assert [id(m) for m in cloned_children] == [id(m) for m in cloned_mp.model_patches_models()]
    assert set(id(m) for m in cloned_children).isdisjoint(id(m) for m in orig_children)

    # lora_1 (strength=1.0, scale=1.0) + lora_2 (strength=0.5, alpha=2*rank -> scale=2.0 => eff=1.0) doubles head delta
    cloned_mp.patch_model()
    try:
        c_wrapper = cloned_mp.wrappers["diffusion_model"][patcher_helpers.MINIMAX_H3_STEP_INTERVAL_WRAPPER_KEY][0]
        stacked_v, _ = c_wrapper(_Exec(sigmas[0]), None, None, None, {"minimax_h3_sigma_shift_video": 12.0, "minimax_h3_sigma_shift_audio": 3.0})
        assert torch.allclose(stacked_v - base_v, 2.0 * (step0_v - base_v), atol=1e-5)
    finally:
        cloned_mp.unpatch_model()


def test_uc_clip_attention_patcher_contract(monkeypatch):
    import sys

    from utils_collection_patcher_test.helpers import textgen_helpers

    schema = patcher_nodes.UC_ClipAttentionPatcher.define_schema()
    assert schema.node_id == "UC_ClipAttentionPatcher"
    assert schema.inputs
    assert schema.outputs
    for item in schema.inputs:
        assert getattr(item, "tooltip", None), f"Missing tooltip on input {item.id}"
    for item in schema.outputs:
        assert getattr(item, "tooltip", None), f"Missing tooltip on output {item.id}"
    backend_input = next(i for i in schema.inputs if i.id == "attention_backend")
    assert "xformers" not in [opt.lower() for opt in backend_input.options]
    assert list(backend_input.options) == list(textgen_helpers.CLIP_ATTENTION_BACKENDS)

    class _FakePatcher:

        def __init__(self, model_options):
            self.model_options = model_options

    class _FakeClip:

        def __init__(self, model_options=None):
            self.patcher = _FakePatcher({} if model_options is None else model_options)

        def clone(self):
            return _FakeClip(dict(self.patcher.model_options))

    source_clip = _FakeClip({"existing": 1})
    patched_clip = patcher_nodes.UC_ClipAttentionPatcher.execute(source_clip, attention_backend="SageAttention", min_tokens=256).result[0]
    assert patched_clip is not source_clip
    assert source_clip.patcher.model_options == {"existing": 1}
    assert textgen_helpers.read_clip_attention_config(source_clip) == ("auto", textgen_helpers.DEFAULT_CLIP_ATTENTION_MIN_TOKENS)
    assert textgen_helpers.read_clip_attention_config(patched_clip) == ("SageAttention", 256)
    assert patched_clip.patcher.model_options["existing"] == 1

    reset_clip = textgen_helpers.patch_clip_attention(patched_clip, attention_backend="auto", min_tokens=128)
    assert textgen_attention_key_absent(reset_clip, textgen_helpers.CLIP_ATTENTION_CONFIG_KEY)

    # No-op for "auto" and restores module attribute on exception
    calls = []

    def _orig_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        calls.append(("orig", q.shape, mask is not None, kwargs))
        return q

    def _orig_getter(device, mask=False, small_input=False):
        return _orig_attn

    fake_mod = types.SimpleNamespace(optimized_attention_for_device=_orig_getter)
    monkeypatch.setitem(sys.modules, "comfy.text_encoders.llama", fake_mod)

    with textgen_helpers.scoped_textgen_attention_backend("auto", 128):
        assert fake_mod.optimized_attention_for_device is _orig_getter

    with pytest.raises(RuntimeError, match="boom"):
        with textgen_helpers.scoped_textgen_attention_backend("SageAttention", 128):
            assert fake_mod.optimized_attention_for_device is not _orig_getter
            raise RuntimeError("boom")
    assert fake_mod.optimized_attention_for_device is _orig_getter

    # Fallback conditions: mask is not None, q_len < min_tokens, enable_gqa=True, scale provided
    wrapped = textgen_helpers._wrap_textgen_attention_fn("SageAttention", 128, _orig_attn)
    q_short = torch.zeros(1, 4, 32, 64, dtype=torch.bfloat16)
    q_long = torch.zeros(1, 4, 128, 64, dtype=torch.bfloat16)
    mask = torch.zeros(1, 1, 128, 128, dtype=torch.bfloat16)
    wrapped(q_long, q_long, q_long, 4, mask=mask, skip_reshape=True)
    wrapped(q_short, q_short, q_short, 4, skip_reshape=True)
    wrapped(q_long, q_long, q_long, 4, skip_reshape=True, enable_gqa=True)
    wrapped(q_long, q_long, q_long, 4, skip_reshape=True, scale=0.125)
    assert len(calls) == 4


def textgen_attention_key_absent(clip, key):
    return key not in clip.patcher.model_options


def test_uc_vlm_token_pruner_contract():
    from utils_collection_patcher_test.helpers import vlm_token_prune_helpers as vtp

    schema = patcher_nodes.UC_VlmTokenPruner.define_schema()
    assert schema.node_id == "UC_VlmTokenPruner"
    assert schema.inputs
    assert schema.outputs
    for item in schema.inputs:
        assert getattr(item, "tooltip", None), f"Missing tooltip on input {item.id}"
    for item in schema.outputs:
        assert getattr(item, "tooltip", None), f"Missing tooltip on output {item.id}"
    mode_input = next(i for i in schema.inputs if i.id == "mode")
    assert mode_input.default == "adaptive"
    assert list(mode_input.options) == list(vtp.VLM_TOKEN_PRUNE_MODES)

    class _FakePatcher:

        def __init__(self, model_options):
            self.model_options = model_options

    class _FakeClip:

        def __init__(self, model_options=None):
            self.patcher = _FakePatcher({} if model_options is None else model_options)

        def clone(self):
            return _FakeClip(dict(self.patcher.model_options))

    source_clip = _FakeClip({"existing": 1})
    patched = patcher_nodes.UC_VlmTokenPruner.execute(source_clip, mode="keep_ratio", keep_ratio=0.5, min_keep_tokens=4).result[0]
    assert patched is not source_clip
    assert source_clip.patcher.model_options == {"existing": 1}
    assert vtp.read_vlm_token_prune_config(source_clip)["mode"] == "off"
    assert vtp.read_vlm_token_prune_config(patched)["mode"] == "keep_ratio"
    assert patched.patcher.model_options["existing"] == 1

    cleared = vtp.patch_vlm_token_pruner(patched, mode="off")
    assert vtp.VLM_TOKEN_PRUNE_CONFIG_KEY not in cleared.patcher.model_options

    # Scoring: flat frame scores lower than detailed/moving frame; H=1/W=1 safe; floor and keep_ratio hold.
    flat_img = torch.zeros((16, 16, 3), dtype=torch.float32)
    detailed_img = torch.zeros((16, 16, 3), dtype=torch.float32)
    detailed_img[:, ::2, :] = 1.0
    flat_scores = vtp.score_image_patch_importance(flat_img, 4, 4)
    detailed_scores = vtp.score_image_patch_importance(detailed_img, 4, 4)
    assert detailed_scores.mean() > flat_scores.mean()
    assert vtp.score_image_patch_importance(torch.zeros((1, 1, 3)), 1, 1).shape == (1, )

    static_pair = torch.zeros((2, 16, 16, 3), dtype=torch.float32)
    moving_pair = static_pair.clone()
    moving_pair[1, 8:, 8:, :] = 1.0
    static_vid_scores, static_motion = vtp.score_video_pair_importance(static_pair, 4, 4)
    moving_vid_scores, moving_motion = vtp.score_video_pair_importance(moving_pair, 4, 4)
    assert moving_motion.max() > static_motion.max()
    assert moving_vid_scores.mean() > static_vid_scores.mean()

    floor_mask = vtp.build_token_keep_mask(flat_scores, mode="threshold", keep_ratio=0.5, min_keep_tokens=4, detail_threshold=0.5)
    assert int(floor_mask.sum().item()) == 4
    ratio_mask = vtp.build_token_keep_mask(detailed_scores, mode="keep_ratio", keep_ratio=0.5, min_keep_tokens=2, detail_threshold=0.0)
    assert int(ratio_mask.sum().item()) == 8

    # Statistical scorers: 8 identical filler tokens + 2 distinct outlier tokens; all retain outliers first.
    filler = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    outlier_a = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    outlier_b = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    synth_embeds = torch.stack([filler] * 8 + [outlier_a, outlier_b], dim=0)
    novelty_scores = vtp.score_embedding_cosine_novelty(synth_embeds)
    assert {8, 9}.issubset(set(torch.topk(novelty_scores, k=2).indices.tolist()))
    leverage_scores = vtp.score_embedding_leverage(synth_embeds, rank=2)
    assert {8, 9}.issubset(set(torch.topk(leverage_scores, k=2).indices.tolist()))
    div_idx = vtp.select_divprune_indices(synth_embeds, keep_count=2)
    assert div_idx.tolist() == [8, 9]

    # Formatting filler compressor: strips Markdown noise while preserving prose, URLs, math, and code contents.
    noisy = ("# Heading Title   \n"
             "---\n"
             "1. First **bold** item with `inline_var` and a * b\t\n"
             "```python\n"
             "    x = 1\n"
             "```\n"
             "| Col A | Col B |\n"
             "| ----- | ----- |\n"
             "| Val 1 | Val 2 |\n\n\n\n"
             "See https://example.com\n")
    cleaned, saved = vtp.strip_excessive_formatting_filler(noisy)
    assert saved > 0
    assert "```" not in cleaned
    assert "`inline_var`" not in cleaned
    assert "inline_var" in cleaned
    assert "x = 1" in cleaned
    assert "# Heading Title" not in cleaned
    assert "Heading Title" in cleaned
    assert "**bold**" not in cleaned
    assert "bold" in cleaned
    assert "a * b" in cleaned
    assert "1. " not in cleaned
    assert "---" not in cleaned
    assert "Val 1 | Val 2" in cleaned
    assert "https://example.com" in cleaned
    assert "\n\n\n" not in cleaned

    # Splice: preserves text tokens, trims embeds/position_ids/visual_pos_masks/deepstack consistently, keeps original M-RoPE coords.
    seq_len, dim = 10, 4
    embeds = torch.arange(seq_len * dim, dtype=torch.float32).reshape(1, seq_len, dim)
    pos_ids = torch.arange(seq_len, dtype=torch.long).reshape(1, 1, seq_len).expand(3, 1, seq_len).clone()
    pos_ids[1] += 100
    pos_ids[2] += 200
    vis_mask = torch.tensor([[False, False, True, True, True, True, False, True, True, False]], dtype=torch.bool)
    ds0 = torch.arange(6 * dim, dtype=torch.float32).reshape(6, dim)
    ds1 = ds0 + 1000.0
    info = [
        {
            "type": "image",
            "index": 2,
            "size": 4,
            "textgen_source_kind": "image"
        },
        {
            "type": "image",
            "index": 7,
            "size": 2,
            "textgen_source_kind": "video"
        },
    ]
    keep_masks = [
        torch.tensor([True, False, True, False], dtype=torch.bool),
        torch.tensor([False, True], dtype=torch.bool),
    ]
    expected_seq = torch.tensor([True, True, True, False, True, False, True, False, True, True], dtype=torch.bool)
    expected_vis = torch.tensor([True, False, True, False, False, True], dtype=torch.bool)

    p_embeds, p_info, p_pos, p_vis, p_ds, stats = vtp.splice_pruned_visual_tokens(embeds, info, keep_masks, position_ids=pos_ids, visual_pos_masks=vis_mask, deepstack_embeds=[ds0, ds1])
    assert torch.equal(p_embeds, embeds[:, expected_seq, :])
    assert torch.equal(p_pos, pos_ids[..., expected_seq])
    assert torch.equal(p_vis, vis_mask[:, expected_seq])
    assert len(p_ds) == 2
    assert torch.equal(p_ds[0], ds0[expected_vis])
    assert torch.equal(p_ds[1], ds1[expected_vis])
    assert [(e["index"], e["size"]) for e in p_info] == [(2, 2), (5, 1)]
    assert stats == vtp.VlmTokenPruneStats(media_blocks=2, tokens_before=6, tokens_after=3, tokens_dropped=3, drop_percent=50.0, per_block=(("image", 4, 2), ("video", 2, 1)))

    # _load_qwen_generation_model forwards tokens to load_model and mtp/model_state via set_clip_options.
    from utils_collection_patcher_test.helpers import textgen_helpers as tgh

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
    loaded_model, loaded_device = tgh._load_qwen_generation_model(_FakeLoadClip(), tokens=dummy_tokens, mtp=True, model_state=dummy_state)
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


def test_uc_minimax_h3_keyframe_until_contract():
    import comfy.conds
    from comfy.ldm.minimax import model as minimax_model

    WrappersMP = patcher_helpers.comfy.patcher_extension.WrappersMP

    schema = patcher_nodes.UC_MiniMaxH3KeyframeUntil.define_schema()
    assert schema.node_id == "UC_MiniMaxH3KeyframeUntil"
    assert [inp.id for inp in schema.inputs] == ["model", "until"]
    assert next(inp for inp in schema.inputs if inp.id == "until").default == 0.9
    assert all(getattr(inp, "tooltip", None) for inp in schema.inputs)
    assert all(getattr(out, "tooltip", None) for out in schema.outputs)

    class _StubMiniMaxDM(minimax_model.MiniMaxH3Model):

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.blocks = torch.nn.ModuleList([torch.nn.Identity()])

        def _cond_video_rows(self, payload, device):
            n_kf = 4 * len(payload.get("keyframes") or ())
            return torch.arange(n_kf + 28, device=device, dtype=torch.float32).unsqueeze(1)

    class _StubModel(torch.nn.Module):

        def __init__(self, dm):
            super().__init__()
            self.diffusion_model = dm

        def extra_conds(self, **kwargs):
            return {"minimax_payload": comfy.conds.CONDRegular({"refs": list(kwargs.get("refs") or [])})}

    def _make_patcher(dm):
        model_wrap = _StubModel(dm)
        model_wrap.train(False)
        return comfy.model_patcher.ModelPatcher(model_wrap, load_device=torch.device("cpu"), offload_device=torch.device("cpu"), size=1)

    def _dispatch_diffusion_wrappers(mp, final_exec, x_in, ts, ctx_in, opts, minimax_payload=None, **kw):
        chain = final_exec
        for group in reversed(list(mp.wrappers.get(WrappersMP.DIFFUSION_MODEL, {}).values())):
            for wrapper in reversed(group):
                prev = chain

                def _step(_x, _ts, _ctx, _opts, _w=wrapper, _prev=prev, minimax_payload=None, **_kw):
                    return _w(_prev, _x, _ts, _ctx, _opts, minimax_payload=minimax_payload, **_kw)

                chain = _step
        return chain(x_in, ts, ctx_in, opts, minimax_payload=minimax_payload, **kw)

    base_mp = _make_patcher(_StubMiniMaxDM())
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        patcher_nodes.UC_MiniMaxH3KeyframeUntil.execute(base_mp, until=1.5)

    non_h3_mp = _make_patcher(torch.nn.Linear(2, 2))
    with pytest.raises(ValueError, match="MiniMax H3"):
        patcher_nodes.UC_MiniMaxH3KeyframeUntil.execute(non_h3_mp, until=0.9)

    pruned_mp = patcher_nodes.UC_MiniMaxH3RefTokenPruner.execute(base_mp, enabled=True).args[0]
    until_mp = patcher_nodes.UC_MiniMaxH3KeyframeUntil.execute(pruned_mp, until=0.9).args[0]
    patched_cond_rows = until_mp.get_model_object("diffusion_model._cond_video_rows")

    vid_keep = torch.zeros((7, 2, 2), dtype=torch.bool)
    vid_keep[:, 0, :] = True  # 14 of 28 tokens kept
    text_rows = torch.ones(6, dtype=torch.bool)
    ref_vid = torch.full((1, 24, 7, 4, 4), 1.0)
    ref_aud = torch.full((1, 32, 2, 14), 2.0)
    kf_vid = torch.full((1, 24, 1, 4, 4), 3.0)
    kf_aud = torch.full((1, 32, 2, 2), 4.0)
    refs = [{
        "kind": "video_audio",
        "latent": ref_vid,
        "audio_latent": ref_aud,
        "latent_t": 7,
        "latent_h": 4,
        "latent_w": 4,
        "ref_audio_t": 14,
        "uc_ref_prune": {
            "keep": vid_keep,
            "text_rows": text_rows
        },
    }]
    keyframes = [{"resolved_frame_index": 0, "latent": kf_vid, "audio_latent": kf_aud}]

    seen = {}

    def _final_exec(x_in, ts, ctx_in, opts, minimax_payload=None, **kw):
        seen["payload"] = minimax_payload
        seen["rows"] = patched_cond_rows(minimax_payload, x_in[0].device)
        return x_in

    x = [torch.zeros(1, 24, 7, 4, 4), torch.zeros(1, 32, 2, 14)]
    ctx = torch.zeros(1, 6, 8)
    payload = {
        "keyframes": keyframes,
        "refs": refs,
        "cond_video_latents": [kf_vid, ref_vid],
        "cond_audio_latents": [kf_aud, ref_aud],
    }

    # High-noise step (sigma = 0.95 >= 0.9): preserves keyframes and full cond latents
    _dispatch_diffusion_wrappers(until_mp, _final_exec, x, torch.tensor([950.0]), ctx, {}, minimax_payload=payload)
    assert seen["payload"]["keyframes"] == keyframes
    assert len(seen["payload"]["cond_video_latents"]) == 2
    assert len(seen["payload"]["cond_audio_latents"]) == 2
    high_seq_len = seen["payload"]["layout"].seq_len

    # Low-noise step (sigma = 0.5 < 0.9): drops keyframes, rebuilds latents from refs, keeps ref pruning intact
    _dispatch_diffusion_wrappers(until_mp, _final_exec, x, torch.tensor([500.0]), ctx, {}, minimax_payload=payload)
    assert seen["payload"]["keyframes"] is None
    assert len(seen["payload"]["cond_video_latents"]) == len(refs)
    assert len(seen["payload"]["cond_audio_latents"]) == len(refs)
    assert seen["payload"]["cond_video_latents"] == [ref_vid]
    assert seen["payload"]["cond_audio_latents"] == [ref_aud]
    assert seen["payload"]["layout"] is not None
    assert seen["payload"]["layout"].seq_len < high_seq_len
    assert seen["rows"].shape[0] == int(vid_keep.sum().item())

    # Boundary until=1.0 turns keyframes off immediately even at sigma=1.0 (timestep=1000.0)
    immediate_mp = patcher_nodes.UC_MiniMaxH3KeyframeUntil.execute(base_mp, until=1.0).args[0]
    _dispatch_diffusion_wrappers(immediate_mp, lambda x_in, ts, ctx_in, opts, minimax_payload=None, **kw: seen.update({"imm_payload": minimax_payload}) or x_in, x, torch.tensor([1000.0]), ctx, {}, minimax_payload=payload)
    assert seen["imm_payload"]["keyframes"] is None
    assert len(seen["imm_payload"]["cond_video_latents"]) == len(refs)
    assert len(seen["imm_payload"]["cond_audio_latents"]) == len(refs)

    # Boundary until=0.0 keeps keyframes active even at sigma=0.01 (timestep=10.0)
    always_mp = patcher_nodes.UC_MiniMaxH3KeyframeUntil.execute(base_mp, until=0.0).args[0]
    _dispatch_diffusion_wrappers(always_mp, lambda x_in, ts, ctx_in, opts, minimax_payload=None, **kw: seen.update({"always_payload": minimax_payload}) or x_in, x, torch.tensor([10.0]), ctx, {}, minimax_payload=payload)
    assert seen["always_payload"]["keyframes"] == keyframes
    assert len(seen["always_payload"]["cond_video_latents"]) == 2
    assert len(seen["always_payload"]["cond_audio_latents"]) == 2

    # Standalone UC_MiniMaxH3KeyframeUntil (without RefTokenPruner) with uc_ref_prune metadata on refs:
    # must set layout=None at sigma < until and match unpruned _cond_video_rows cleanly.
    standalone_mp = patcher_nodes.UC_MiniMaxH3KeyframeUntil.execute(base_mp, until=0.9).args[0]
    standalone_cond_rows = standalone_mp.get_model_object("diffusion_model._cond_video_rows")

    def _standalone_exec(x_in, ts, ctx_in, opts, minimax_payload=None, **kw):
        seen["standalone_payload"] = minimax_payload
        seen["standalone_rows"] = standalone_cond_rows(minimax_payload, x_in[0].device)
        return x_in

    _dispatch_diffusion_wrappers(standalone_mp, _standalone_exec, x, torch.tensor([500.0]), ctx, {}, minimax_payload=payload)
    assert seen["standalone_payload"]["keyframes"] is None
    assert seen["standalone_payload"]["layout"] is None
    assert seen["standalone_rows"].shape[0] == 28

    # Reverse node order: UC_MiniMaxH3KeyframeUntil -> UC_MiniMaxH3RefTokenPruner
    rev_until_mp = patcher_nodes.UC_MiniMaxH3KeyframeUntil.execute(base_mp, until=0.9).args[0]
    rev_mp = patcher_nodes.UC_MiniMaxH3RefTokenPruner.execute(rev_until_mp, enabled=True).args[0]
    rev_cond_rows = rev_mp.get_model_object("diffusion_model._cond_video_rows")

    def _rev_final(x_in, ts, ctx_in, opts, minimax_payload=None, **kw):
        seen["rev_payload"] = minimax_payload
        seen["rev_rows"] = rev_cond_rows(minimax_payload, x_in[0].device)
        return x_in

    _dispatch_diffusion_wrappers(rev_mp, _rev_final, x, torch.tensor([500.0]), ctx, {}, minimax_payload=payload)
    assert seen["rev_payload"]["keyframes"] is None
    assert len(seen["rev_payload"]["cond_video_latents"]) == len(refs)
    assert len(seen["rev_payload"]["cond_audio_latents"]) == len(refs)
    assert seen["rev_payload"]["layout"] is not None
    assert seen["rev_payload"]["layout"].seq_len < high_seq_len
    assert seen["rev_rows"].shape[0] == int(vid_keep.sum().item())

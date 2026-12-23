import json
import logging
import re

import pytest

from ..helpers.loader_helpers import apply_lora_stack_to_model, extract_lora_stack_entries, extract_transformer_block_index, filter_lora_patches, parse_block_ranges, parse_layer_patterns, parse_lora_stack_config
from ..nodes.loader_nodes import UC_LoraLoaderModelOnly, UC_LoraStack, UC_LoraStackLoaderModelOnly


def test_parse_block_ranges_valid():
    assert parse_block_ranges("") == set()
    assert parse_block_ranges("   ") == set()
    assert parse_block_ranges("1, 2, 3") == {1, 2, 3}
    assert parse_block_ranges("1,2,3") == {1, 2, 3}
    assert parse_block_ranges("1,2,4-5,7") == {1, 2, 4, 5, 7}
    assert parse_block_ranges(" 0 - 2 , 5 , 8 - 10 ") == {0, 1, 2, 5, 8, 9, 10}
    assert parse_block_ranges("5-3") == {3, 4, 5}


def test_parse_block_ranges_invalid():
    with pytest.raises(ValueError, match="expected integer"):
        parse_block_ranges("1, abc, 3")

    with pytest.raises(ValueError, match="expected integers"):
        parse_block_ranges("1, 2-xyz")

    with pytest.raises(ValueError, match="Invalid block range syntax"):
        parse_block_ranges("1, 2-3-4")


def test_parse_layer_patterns_valid():
    assert parse_layer_patterns("") == []
    assert parse_layer_patterns("   \n\n  ") == []

    patterns = parse_layer_patterns("img_attn\n  single_blocks.*linear  \n")
    assert len(patterns) == 2
    assert isinstance(patterns[0], re.Pattern)
    assert patterns[0].pattern == "img_attn"
    assert patterns[1].pattern == "single_blocks.*linear"


def test_parse_layer_patterns_invalid():
    with pytest.raises(ValueError, match="Invalid layer regex pattern"):
        parse_layer_patterns("img_attn\n[invalid_regex")


def test_extract_transformer_block_index():
    assert extract_transformer_block_index("diffusion_model.input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight") == 0
    assert extract_transformer_block_index("diffusion_model.output_blocks.4.1.transformer_blocks.2.attn1.to_q.weight") == 2
    assert extract_transformer_block_index("diffusion_model.double_blocks.3.img_attn.qkv.weight") == 3
    assert extract_transformer_block_index("diffusion_model.single_blocks.15.linear1.weight") == 15
    assert extract_transformer_block_index("diffusion_model.joint_blocks.5.x_block.attn.qkv.weight") == 5
    assert extract_transformer_block_index("diffusion_model.blocks.4.self_attn.q.weight") == 4
    assert extract_transformer_block_index("diffusion_model.layers.7.attention.qkv.weight") == 7
    assert extract_transformer_block_index("diffusion_model.transformer_blocks.9.attn1.to_q.weight") == 9

    assert extract_transformer_block_index("diffusion_model.time_in.in_layer.weight") is None
    assert extract_transformer_block_index("diffusion_model.final_layer.linear.weight") is None
    assert extract_transformer_block_index("diffusion_model.txtfusion.weight") is None


def test_filter_lora_patches_empty_filters():
    patches = {
        "diffusion_model.double_blocks.0.img_attn.qkv.weight": 1,
        "diffusion_model.double_blocks.1.img_attn.qkv.weight": 2,
        "diffusion_model.time_in.in_layer.weight": 3,
    }
    assert filter_lora_patches(patches, "", "", whitelist=True) == patches
    assert filter_lora_patches(patches, "", "", whitelist=False) == patches


def test_filter_lora_patches_layer_regex_only():
    patches = {
        "diffusion_model.double_blocks.0.img_attn.qkv.weight": 1,
        "diffusion_model.double_blocks.0.txt_attn.qkv.weight": 2,
        "diffusion_model.time_in.in_layer.weight": 3,
    }
    whitelisted = filter_lora_patches(patches, "img_attn\ntime_in", "", whitelist=True)
    assert set(whitelisted.keys()) == {
        "diffusion_model.double_blocks.0.img_attn.qkv.weight",
        "diffusion_model.time_in.in_layer.weight",
    }

    blacklisted = filter_lora_patches(patches, "img_attn\ntime_in", "", whitelist=False)
    assert set(blacklisted.keys()) == {
        "diffusion_model.double_blocks.0.txt_attn.qkv.weight",
    }


def test_filter_lora_patches_block_ranges_only():
    patches = {
        "diffusion_model.double_blocks.0.img_attn.qkv.weight": 1,
        "diffusion_model.double_blocks.1.img_attn.qkv.weight": 2,
        "diffusion_model.double_blocks.2.img_attn.qkv.weight": 3,
        "diffusion_model.time_in.in_layer.weight": 4,
    }
    whitelisted = filter_lora_patches(patches, "", "0, 2", whitelist=True)
    assert set(whitelisted.keys()) == {
        "diffusion_model.double_blocks.0.img_attn.qkv.weight",
        "diffusion_model.double_blocks.2.img_attn.qkv.weight",
    }

    blacklisted = filter_lora_patches(patches, "", "0, 2", whitelist=False)
    assert set(blacklisted.keys()) == {
        "diffusion_model.double_blocks.1.img_attn.qkv.weight",
        "diffusion_model.time_in.in_layer.weight",
    }


def test_filter_lora_patches_combined_and():
    patches = {
        "diffusion_model.double_blocks.0.img_attn.qkv.weight": 1,
        "diffusion_model.double_blocks.0.txt_attn.qkv.weight": 2,
        "diffusion_model.double_blocks.1.img_attn.qkv.weight": 3,
        "diffusion_model.double_blocks.1.txt_attn.qkv.weight": 4,
        "diffusion_model.time_in.in_layer.weight": 5,
        "diffusion_model.final_layer.linear.weight": 6,
    }

    # Whitelist: block 0 only AND img_attn; plus time_in explicitly specified in regex
    whitelisted = filter_lora_patches(patches, "img_attn\ntime_in", "0", whitelist=True)
    assert set(whitelisted.keys()) == {
        "diffusion_model.double_blocks.0.img_attn.qkv.weight",
        "diffusion_model.time_in.in_layer.weight",
    }

    # Blacklist: block 0 img_attn and time_in excluded; rest retained
    blacklisted = filter_lora_patches(patches, "img_attn\ntime_in", "0", whitelist=False)
    assert set(blacklisted.keys()) == {
        "diffusion_model.double_blocks.0.txt_attn.qkv.weight",
        "diffusion_model.double_blocks.1.img_attn.qkv.weight",
        "diffusion_model.double_blocks.1.txt_attn.qkv.weight",
        "diffusion_model.final_layer.linear.weight",
    }


def test_uc_lora_loader_model_only_schema():
    schema = UC_LoraLoaderModelOnly.define_schema()
    assert schema.node_id == "UC_LoraLoaderModelOnly"
    assert schema.display_name == "Load LoRA for Model Only (Filtered)"
    assert schema.category == "advanced/model"
    input_names = [inp.id for inp in schema.inputs]
    assert input_names == [
        "model",
        "lora_name",
        "strength_model",
        "layer_filter",
        "block_filter",
        "whitelist",
        "bypass",
    ]
    bypass_input = next(inp for inp in schema.inputs if inp.id == "bypass")
    assert bypass_input.optional is True
    assert bypass_input.advanced is True
    assert bypass_input.default is False
    output_names = [out.id for out in schema.outputs]
    assert output_names == ["model"]


def test_uc_lora_stack_loader_model_only_schema():
    schema = UC_LoraStackLoaderModelOnly.define_schema()
    assert schema.node_id == "UC_LoraStackLoaderModelOnly"
    assert schema.display_name == "Load LoRA Stack (Model Only)"
    assert schema.category == "advanced/model"
    assert "lora stack" in schema.search_aliases

    input_names = [inp.id for inp in schema.inputs]
    assert input_names == ["model", "lora_stack_state", "stack_config"]
    output_names = [out.id for out in schema.outputs]
    assert output_names == ["model", "stack_config"]

    # Flat JSON state widget: hidden by the DOM table, serialized as a string.
    # socketless keeps it widget-only so the frontend never creates a phantom
    # input slot for it that would compete with stack_config in hit-testing.
    state = schema.inputs[1]
    assert state.default == "[]"
    assert state.multiline is False
    assert state.socketless is True
    assert state.advanced is True

    # stack_config: optional advanced input plus a serialized output.
    config_in = schema.inputs[2]
    assert config_in.optional is True
    assert config_in.advanced is True
    assert schema.outputs[1].display_name == "stack_config"


def test_parse_lora_stack_config():
    from ..helpers.loader_helpers import LORA_STACK_CONFIG_TEMPLATE

    # Empty and invalid input degrade to no entries with the fillable template.
    entries, serialized = parse_lora_stack_config()
    assert entries == []
    assert serialized == LORA_STACK_CONFIG_TEMPLATE
    entries, _ = parse_lora_stack_config(lora_stack_state="not json")
    assert entries == []

    # Flat JSON state parses; strength clamps; rows without a name drop.
    state = json.dumps([
        {
            "lora_name": "a.safetensors",
            "strength": 0.7,
            "enabled": True
        },
        {
            "lora_name": "b.safetensors",
            "strength": 999,
            "enabled": "false"
        },
        {
            "lora_name": "   ",
            "strength": 1.0
        },
    ])
    entries, serialized = parse_lora_stack_config(lora_stack_state=state)
    assert len(entries) == 2
    assert entries[0] == {"lora_name": "a.safetensors", "strength": 0.7, "strength_model": 0.7, "enabled": True}
    assert entries[1]["strength"] == 100.0
    assert entries[1]["enabled"] is False
    assert json.loads(serialized)[1]["lora_name"] == "b.safetensors"

    # A non-empty stack_config overrides the table state; whitespace does not.
    override = json.dumps([{"lora_name": "c.safetensors", "strength": 0.25}])
    entries, _ = parse_lora_stack_config(lora_stack_state="[]", stack_config=override)
    assert [e["lora_name"] for e in entries] == ["c.safetensors"]
    entries, _ = parse_lora_stack_config(lora_stack_state=state, stack_config="   ")
    assert len(entries) == 2


def test_extract_lora_stack_entries():
    # 1. Disabled/empty
    assert extract_lora_stack_entries(None) == []
    assert extract_lora_stack_entries("False") == []
    assert extract_lora_stack_entries({"add_lora": "False"}) == []

    # 2. Single active LoRA
    single = {
        "add_lora": "True",
        "lora_name": "style_alpha.safetensors",
        "strength_model": 0.85,
        "enabled": True,
    }
    entries = extract_lora_stack_entries(single)
    assert len(entries) == 1
    assert entries[0]["lora_name"] == "style_alpha.safetensors"
    assert entries[0]["strength_model"] == 0.85
    assert entries[0]["strength"] == 0.85
    assert entries[0]["enabled"] is True

    # 3. Multi-level nested LoRAs with disabled item
    nested = {
        "add_lora": "True",
        "lora_name": "first.safetensors",
        "strength_model": 1.0,
        "enabled": True,
        "add_lora_2": {
            "add_lora_2": "True",
            "lora_name": "second.safetensors",
            "strength_model": 0.5,
            "enabled": False,
            "add_lora_3": {
                "add_lora_3": "True",
                "lora_name": "third.safetensors",
                "strength_model": -0.3,
                "enabled": True,
                "add_lora_4": {
                    "add_lora_4": "False",
                },
            },
        },
    }
    entries3 = extract_lora_stack_entries(nested)
    assert len(entries3) == 3
    assert entries3[0]["lora_name"] == "first.safetensors"
    assert entries3[0]["enabled"] is True
    assert entries3[1]["lora_name"] == "second.safetensors"
    assert entries3[1]["enabled"] is False
    assert entries3[2]["lora_name"] == "third.safetensors"
    assert entries3[2]["strength_model"] == -0.3

    # 4. Fallback flat kwargs
    kw_entries = extract_lora_stack_entries(
        add_lora="True",
        lora_name="flat.safetensors",
        strength_model=0.75,
        enabled=True,
    )
    assert len(kw_entries) == 1
    assert kw_entries[0]["lora_name"] == "flat.safetensors"
    assert kw_entries[0]["strength_model"] == 0.75


def test_apply_lora_stack_to_model(monkeypatch, caplog):
    load_calls = []
    patch_calls = []
    caplog.set_level(logging.INFO)

    def mock_get_full_path_or_raise(folder, name):
        return f"/mock/path/{name}"

    def mock_load_torch_file(path, safe_load=True, return_metadata=True):
        load_calls.append(path)
        return ({"weight": path}, {"meta": path})

    def mock_load_lora_for_models(model, clip, lora, strength_model, strength_clip, lora_metadata=None):
        patch_calls.append((lora, strength_model, lora_metadata))
        return (f"patched({model}+{lora['weight']})", None)

    import comfy.sd
    import comfy.utils
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", mock_get_full_path_or_raise)
    monkeypatch.setattr(comfy.utils, "load_torch_file", mock_load_torch_file)
    monkeypatch.setattr(comfy.sd, "load_lora_for_models", mock_load_lora_for_models)

    entries = [
        {
            "lora_name": "lora_a.safetensors",
            "strength_model": 0.8,
            "enabled": True
        },
        {
            "lora_name": "lora_b.safetensors",
            "strength_model": 0.5,
            "enabled": False
        },  # skipped
        {
            "lora_name": "lora_c.safetensors",
            "strength_model": 0.0,
            "enabled": True
        },  # skipped
        {
            "lora_name": "lora_d.safetensors",
            "strength_model": 0.4,
            "enabled": True
        },
    ]

    model = "base_model"
    res_model, cache = apply_lora_stack_to_model(model, entries)

    # Only lora_a and lora_d should have been loaded and patched
    assert len(load_calls) == 2
    assert "/mock/path/lora_a.safetensors" in load_calls
    assert "/mock/path/lora_d.safetensors" in load_calls
    assert len(patch_calls) == 2
    assert patch_calls[0][1] == 0.8
    assert patch_calls[1][1] == 0.4
    assert res_model == "patched(patched(base_model+/mock/path/lora_a.safetensors)+/mock/path/lora_d.safetensors)"

    # Each applied LoRA is logged for run confirmation; skipped rows are not.
    assert "[UtilsCollection LoraStack] Applying 'lora_a.safetensors' @ 0.80" in caplog.text
    assert "[UtilsCollection LoraStack] Applying 'lora_d.safetensors' @ 0.40" in caplog.text
    assert "lora_b.safetensors" not in caplog.text
    assert "lora_c.safetensors" not in caplog.text

    # Second pass should reuse cache without reloading files
    load_calls.clear()
    res_model2, cache2 = apply_lora_stack_to_model(model, [entries[0]], cache=cache)
    assert len(load_calls) == 0  # Reused from cache!
    assert "lora_a.safetensors" in res_model2


def test_uc_lora_stack_loader_model_only_execution(monkeypatch):
    import comfy.sd
    import comfy.utils
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda f, n: f"/mock/{n}")
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda p, safe_load=True, return_metadata=True: ({"p": p}, None))
    monkeypatch.setattr(
        comfy.sd,
        "load_lora_for_models",
        lambda m, c, lora, sm, sc, lora_metadata=None: (f"{m}+lora({sm})", None),
    )

    # 1. Default empty state: base model untouched, fillable template out.
    out = UC_LoraStackLoaderModelOnly.execute("my_model")
    assert out.args[0] == "my_model"
    assert json.loads(out.args[1]) == [{"lora_name": "", "strength": 1.0, "enabled": True}]

    # 2. Flat JSON stack state applies each enabled LoRA.
    state = json.dumps([
        {
            "lora_name": "lora_1.safetensors",
            "strength": 1.0,
            "enabled": True
        },
        {
            "lora_name": "lora_2.safetensors",
            "strength": 0.5,
            "enabled": True
        },
    ])
    out = UC_LoraStackLoaderModelOnly.execute("my_model", lora_stack_state=state)
    assert out.args[0] == "my_model+lora(1.0)+lora(0.5)"
    assert json.loads(out.args[1])[0]["lora_name"] == "lora_1.safetensors"

    # 3. Disabled rows are skipped but kept in the serialized output.
    state = json.dumps([
        {
            "lora_name": "lora_1.safetensors",
            "strength": 1.0,
            "enabled": True
        },
        {
            "lora_name": "lora_2.safetensors",
            "strength": 0.5,
            "enabled": False
        },
    ])
    out = UC_LoraStackLoaderModelOnly.execute("my_model", lora_stack_state=state)
    assert out.args[0] == "my_model+lora(1.0)"
    assert len(json.loads(out.args[1])) == 2

    # 4. A non-empty stack_config overrides the table state.
    override = json.dumps([{"lora_name": "override.safetensors", "strength": 0.25, "enabled": True}])
    out = UC_LoraStackLoaderModelOnly.execute("my_model", lora_stack_state="[]", stack_config=override)
    assert out.args[0] == "my_model+lora(0.25)"


def test_uc_lora_stack_with_comfy_v3_pipeline(monkeypatch):
    import comfy.sd
    import comfy.utils
    import folder_paths
    from comfy_api.latest._io import build_nested_inputs, create_input_dict_v1, get_finalized_class_inputs

    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda f, n: f"/mock/{n}")
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda p, safe_load=True, return_metadata=True: ({"p": p}, None))
    monkeypatch.setattr(
        comfy.sd,
        "load_lora_for_models",
        lambda m, c, lora, sm, sc, lora_metadata=None: (f"{m}+{lora['p']}({sm})", None),
    )

    schema = UC_LoraStackLoaderModelOnly.define_schema()
    schema_dict = create_input_dict_v1(schema.inputs)

    # Simulate live inputs from ComfyUI frontend
    live_inputs = {
        "model": "base_diffusion_model",
        "lora_stack_state": json.dumps([
            {
                "lora_name": "comic_style.safetensors",
                "strength": 0.8,
                "enabled": True
            },
            {
                "lora_name": "detail_enhancer.safetensors",
                "strength": 0.4,
                "enabled": True
            },
        ]),
    }

    finalized, _, v3_data = get_finalized_class_inputs(schema_dict, live_inputs)
    nested_inputs = build_nested_inputs(live_inputs, v3_data)

    out = UC_LoraStackLoaderModelOnly.execute(**nested_inputs)
    assert out.args[0] == "base_diffusion_model+/mock/comic_style.safetensors(0.8)+/mock/detail_enhancer.safetensors(0.4)"


def test_uc_lora_stack_schema():
    schema = UC_LoraStack.define_schema()
    assert schema.node_id == "UC_LoraStack"
    assert schema.display_name == "LoRA Stack"
    assert schema.category == "advanced/model"

    # Only add_lora input (no Model socket)
    input_names = [inp.id for inp in schema.inputs]
    assert input_names == ["add_lora"]

    # Output matches COMFY_DYNAMICGROUP_V3
    assert len(schema.outputs) == 1
    assert schema.outputs[0].id == "loras"
    assert schema.outputs[0].get_io_type() == "COMFY_DYNAMICGROUP_V3"

    # Verify template uses 'strength' matching _lora_template()
    combo = schema.inputs[0]
    true_opt = next(o for o in combo.options if o.key == "True")
    field_ids = [inp.id for inp in true_opt.inputs]
    assert "lora_name" in field_ids
    assert "strength" in field_ids
    assert "enabled" in field_ids
    assert "add_lora_2" in field_ids


def test_uc_lora_stack_execution():
    from comfy_extras.nodes_lora_stack import LoadLoraModel

    # 1. Disabled returns empty list
    out_empty = UC_LoraStack.execute(add_lora="False")
    assert out_empty.args[0] == []

    # 2. Active stack
    stack_data = {
        "add_lora": "True",
        "lora_name": "first.safetensors",
        "strength": 0.8,
        "enabled": True,
        "add_lora_2": {
            "add_lora_2": "True",
            "lora_name": "second.safetensors",
            "strength": -0.5,
            "enabled": False,
            "add_lora_3": {
                "add_lora_3": "False",
            },
        },
    }
    out = UC_LoraStack.execute(add_lora=stack_data)
    loras = out.args[0]
    assert len(loras) == 2
    assert loras[0] == {
        "lora_name": "first.safetensors",
        "strength": 0.8,
        "strength_model": 0.8,
        "enabled": True,
    }
    assert loras[1] == {
        "lora_name": "second.safetensors",
        "strength": -0.5,
        "strength_model": -0.5,
        "enabled": False,
    }

    # 3. Verify the output list directly feeds into LoadLoraModel.execute
    applied_calls = []

    def mock_load_file(name):
        return ("mock_lora", {"meta": "data"})

    def mock_apply(model, clip, lora, strength_model, strength_clip, lora_metadata=None):
        applied_calls.append((lora, strength_model))
        return (f"{model}+patched({strength_model})", None)

    import comfy_extras.nodes_lora_stack as nls
    orig_load = nls._load_lora_file
    orig_apply = nls.comfy.sd.load_lora_for_models
    try:
        nls._load_lora_file = mock_load_file
        nls.comfy.sd.load_lora_for_models = mock_apply

        res = LoadLoraModel.execute("base_model", loras)
        assert res.result == ("base_model+patched(0.8)", )
        assert len(applied_calls) == 1  # second was disabled so not applied
    finally:
        nls._load_lora_file = orig_load
        nls.comfy.sd.load_lora_for_models = orig_apply


def test_load_lora_model_link_validation_and_execution(monkeypatch):
    import asyncio

    import execution
    import folder_paths
    from comfy_extras.nodes_lora_stack import LoadLoraModel

    import nodes

    from ..helpers.loader_helpers import enable_dynamic_group_link_support

    enable_dynamic_group_link_support()
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda _: ["test_lora.safetensors"])

    class DummyLoader:

        @classmethod
        def INPUT_TYPES(s):
            return {"required": {}}

        RETURN_TYPES = ("MODEL", )
        FUNCTION = "exec"

    class DummyOutput:

        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"model": ("MODEL", )}}

        RETURN_TYPES = ()
        OUTPUT_NODE = True
        FUNCTION = "exec"

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "DummyLoader", DummyLoader)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "DummyOutput", DummyOutput)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "LoadLoraModel", LoadLoraModel)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UC_LoraStack", UC_LoraStack)

    prompt = {
        "1": {
            "class_type": "UC_LoraStack",
            "inputs": {
                "add_lora": "True",
                "add_lora.lora_name": "test_lora.safetensors",
                "add_lora.strength": 0.8,
                "add_lora.enabled": True,
            },
        },
        "2": {
            "class_type": "DummyLoader",
            "inputs": {}
        },
        "3": {
            "class_type": "LoadLoraModel",
            "inputs": {
                "model": ["2", 0],
                "loras": ["1", 0]
            },
        },
        "4": {
            "class_type": "DummyOutput",
            "inputs": {
                "model": ["3", 0]
            }
        },
    }

    # Verify that validate_prompt passes without DynamicGroup '0 rows' error
    valid, errors, outputs, node_errors = asyncio.run(execution.validate_prompt("test_prompt", prompt, None))
    assert valid is True
    assert errors is None
    assert node_errors == {}


def test_uc_lora_bypass_mode_routes_weight_adapters_and_chains(monkeypatch):
    import comfy.lora
    import comfy.lora_convert
    import comfy.model_management
    import comfy.model_patcher
    import comfy.utils
    import comfy.weight_adapter
    import folder_paths
    import torch

    class _TinyDiffusion(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False)
            self.regular = torch.nn.Linear(4, 4, bias=False)

    class _TinyModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.diffusion_model = _TinyDiffusion()

    adapter = comfy.weight_adapter.LoRAAdapter(
        {"diffusion_model.linear.weight"},
        (torch.ones((4, 2)), torch.ones((2, 4)), 2.0, None, None, None),
    )
    regular_patch = ("diff", (torch.zeros((4, 4)), ))

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda _folder, name: f"/mock/{name}")
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda p, safe_load=True, return_metadata=True: ({p: 1}, {"name": p}))
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet", lambda _m, d: dict(d))
    monkeypatch.setattr(comfy.lora_convert, "convert_lora", lambda lora: lora)

    def _fake_load_lora(lora, _km):
        if "/mock/lora_a.safetensors" in lora:
            return {
                "diffusion_model.linear.weight": adapter,
                "diffusion_model.regular.weight": regular_patch,
            }
        return {"diffusion_model.linear.weight": adapter}

    monkeypatch.setattr(comfy.lora, "load_lora", _fake_load_lora)

    tiny = _TinyModel()
    x = torch.ones((1, 4))
    base_out = tiny.diffusion_model.linear(x).detach()
    base_mp = comfy.model_patcher.ModelPatcher(tiny, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    first_mp = UC_LoraLoaderModelOnly.execute(base_mp, "lora_a.safetensors", strength_model=0.7, bypass=True).args[0]
    assert base_mp.get_injections("bypass_lora") is None
    assert len(first_mp.get_injections("bypass_lora")) == 1
    assert first_mp.get_attachment("uc_bypass_lora_0") is not None
    assert first_mp.get_attachment("uc_bypass_lora_1") is None
    assert first_mp.get_attachment("lora_metadata") == {"name": "/mock/lora_a.safetensors"}
    assert "diffusion_model.linear.weight" not in first_mp.patches
    assert "diffusion_model.regular.weight" in first_mp.patches

    first_mp.patch_model(load_weights=False)
    first_out = first_mp.model.diffusion_model.linear(x).detach()
    assert not torch.allclose(first_out, base_out)
    first_mp.unpatch_model(unpatch_weights=False)
    assert torch.allclose(first_mp.model.diffusion_model.linear(x).detach(), base_out)

    second_mp = UC_LoraLoaderModelOnly.execute(first_mp, "lora_b.safetensors", strength_model=0.5, bypass=True).args[0]
    assert len(second_mp.get_injections("bypass_lora")) == 1
    assert second_mp.get_attachment("uc_bypass_lora_0") is not None
    assert second_mp.get_attachment("uc_bypass_lora_1") is not None
    assert second_mp.get_attachment("lora_metadata") == [{"name": "/mock/lora_a.safetensors"}, {"name": "/mock/lora_b.safetensors"}]
    assert first_mp.get_attachment("lora_metadata") == {"name": "/mock/lora_a.safetensors"}
    assert not first_mp.clone_has_same_weights(second_mp)
    assert "diffusion_model.linear.weight" not in second_mp.patches

    second_mp.patch_model(load_weights=False)
    patched_out = second_mp.model.diffusion_model.linear(x).detach()
    assert not torch.allclose(patched_out, base_out)
    assert not torch.allclose(patched_out, first_out)
    second_mp.unpatch_model(unpatch_weights=False)
    assert torch.allclose(second_mp.model.diffusion_model.linear(x).detach(), base_out)
    second_mp.patch_model(load_weights=False)
    assert torch.allclose(second_mp.model.diffusion_model.linear(x).detach(), patched_out)
    second_mp.unpatch_model(unpatch_weights=False)

    stack_state = json.dumps([{"lora_name": "lora_c.safetensors", "strength": 0.4, "enabled": True, "bypass": True}])
    stack_mp = UC_LoraStackLoaderModelOnly.execute(first_mp, lora_stack_state=stack_state).args[0]
    assert len(stack_mp.get_injections("bypass_lora")) == 1
    assert stack_mp.get_attachment("uc_bypass_lora_0") is not None
    assert stack_mp.get_attachment("uc_bypass_lora_1") is not None
    assert stack_mp.get_attachment("lora_metadata") == [{"name": "/mock/lora_a.safetensors"}, {"name": "/mock/lora_c.safetensors"}]
    assert first_mp.get_attachment("lora_metadata") == {"name": "/mock/lora_a.safetensors"}
    assert not first_mp.clone_has_same_weights(stack_mp)
    assert "diffusion_model.linear.weight" not in stack_mp.patches

    stack_mp.patch_model(load_weights=False)
    stack_out = stack_mp.model.diffusion_model.linear(x).detach()
    assert not torch.allclose(stack_out, base_out)
    assert not torch.allclose(stack_out, first_out)
    stack_mp.unpatch_model(unpatch_weights=False)
    assert torch.allclose(stack_mp.model.diffusion_model.linear(x).detach(), base_out)


def test_list_input_files_recursive_filters_escaping_symlinks(tmp_path, monkeypatch):
    import os

    from ..helpers.helper_functions import _INPUT_FILES_LIST_CACHE, list_input_files_recursive

    input_dir = tmp_path / "input"
    outside_dir = tmp_path / "outside"
    input_dir.mkdir()
    outside_dir.mkdir()
    safe_file = input_dir / "safe.wav"
    safe_file.write_bytes(b"ok")
    outside_file = outside_dir / "secret.wav"
    outside_file.write_bytes(b"nope")
    escape_link = input_dir / "escape.wav"
    try:
        os.symlink(outside_file, escape_link)
    except OSError:
        escape_link.write_bytes(b"stub")
        real_realpath = os.path.realpath

        def _fake_realpath(p):
            if os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(escape_link)):
                return real_realpath(str(outside_file))
            return real_realpath(p)

        monkeypatch.setattr(os.path, "realpath", _fake_realpath)

    _INPUT_FILES_LIST_CACHE.clear()
    listed = list_input_files_recursive(str(input_dir), content_types=["audio"])
    assert "safe.wav" in listed
    assert "escape.wav" not in listed

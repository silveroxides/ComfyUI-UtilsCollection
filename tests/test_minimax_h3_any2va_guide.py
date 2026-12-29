import importlib
import pathlib
import sys
import types

CUSTOM_NODE_ROOT = pathlib.Path(__file__).parents[1]
PACKAGE_NAME = "utils_collection_minimax_h3_any2va_guide_test"


def _load_guide_and_specs():
    from comfy.cli_args import args as cli_args

    cli_args.cpu = True
    if PACKAGE_NAME not in sys.modules:
        package = types.ModuleType(PACKAGE_NAME)
        package.__path__ = [str(CUSTOM_NODE_ROOT)]
        sys.modules[PACKAGE_NAME] = package
    utils_mod = importlib.import_module(f"{PACKAGE_NAME}.nodes.utils_nodes")
    h3_helpers = importlib.import_module(f"{PACKAGE_NAME}.helpers.minimax_h3_response_schema_helpers")
    return utils_mod.UC_MiniMaxH3ANY2VAGuide, h3_helpers.MINIMAX_H3_PRESET_SPECS


def test_minimax_h3_any2va_guide_contract():
    guide_cls, preset_specs = _load_guide_and_specs()
    schema = guide_cls.define_schema()

    assert schema.node_id == "UC_MiniMaxH3ANY2VAGuide"
    assert schema.display_name == "MiniMax H3 ANY2VA Guide"
    assert schema.category == "utils/documentation"
    assert schema.description and schema.description.strip()

    topic_input = schema.inputs[0]
    markdown_output = schema.outputs[0]
    assert topic_input.id == "topic"
    assert topic_input.default == "overview"
    assert topic_input.tooltip and topic_input.tooltip.strip()
    assert markdown_output.display_name == "markdown"
    assert markdown_output.tooltip and markdown_output.tooltip.strip()

    rendered = {}
    for topic in topic_input.options:
        out = guide_cls.execute(topic=topic).args[0]
        assert out.startswith("## "), f"Topic {topic!r} must start with a level-2 Markdown heading"
        rendered[topic] = out

    assert guide_cls.execute(topic="nonexistent_topic").args[0] == "Unknown topic selected."

    combined = "\n".join(rendered.values())
    for key in (
        "video_timeline_minimax_h3_scene_image_any2va_system_instruction",
        "video_timeline_minimax_h3_scene_image_any2va_system_instruction [motion]",
        "video_timeline_minimax_h3_storyboard_any2va_system_instruction",
        "video_timeline_minimax_h3_storyboard_any2va_system_instruction [motion]",
        "h3_scene_image_any2va_prefix",
        "h3_scene_image_any2va_suffix",
        "h3_scene_image_any2va",
        "h3_storyboard_any2va_prefix",
        "h3_storyboard_any2va_suffix",
        "h3_storyboard_any2va",
    ):
        assert key in combined, f"Missing ANY2VA key {key!r} in guide output"

    for preset_key in preset_specs:
        assert preset_key in rendered["specialist_h3_presets"], (f"Missing H3 preset key {preset_key!r} in specialist_h3_presets topic")

    assert "local_llm" in rendered["overview"]
    assert "local_llm" in rendered["motion_and_troubleshooting"]

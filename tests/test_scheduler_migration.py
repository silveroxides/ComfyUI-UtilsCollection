import types

import comfy.model_sampling
import comfy.samplers
import pytest
import torch

from ..helpers import scheduler_helpers
from ..nodes import scheduler_nodes

EXPECTED_HANDLER_NAMES = {
    "dmad",
    "sigmoid_offset",
    "power_shift",
    "radiance_shift",
    "sigma_curve_from_points",
    "sigma_curve_pchip",
}


class _Model:

    def __init__(self):
        self.model_sampling = types.SimpleNamespace(
            sigmas=torch.linspace(0.0, 1.0, 101),
            sigma_min=torch.tensor(0.0),
        )

    def get_model_object(self, name):
        assert name == "model_sampling"
        return self.model_sampling


def test_sigma_rescale_behavior():
    sigmas = torch.tensor([14.0, 10.5, 7.0, 3.5, 0.0], dtype=torch.float64)
    result = scheduler_nodes.UC_SigmaRescale.execute(sigmas, start_sigma=1.0, end_sigma=0.0).args[0]
    assert torch.equal(result, torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float64))
    assert result.dtype == sigmas.dtype and result.device == sigmas.device

    reversed_sigmas = scheduler_helpers.rescale_sigmas(torch.tensor([2.0, 1.0, 0.0]), start=0.0, end=2.0)
    assert torch.equal(reversed_sigmas, torch.tensor([0.0, 1.0, 2.0]))

    empty = torch.empty(0)
    empty_out = scheduler_helpers.rescale_sigmas(empty, start=1.0, end=0.0)
    assert empty_out.numel() == 0 and empty_out is not empty

    with pytest.raises(ValueError, match="constant sigma schedule"):
        scheduler_helpers.rescale_sigmas(torch.ones(4), start=1.0, end=0.0)


def test_discard_penultimate_sigma_preserves_terminal():
    sigmas = torch.tensor([1.0, 0.6, 0.2, 0.0])
    result = scheduler_nodes.UC_DiscardPenultimateSigma.execute(sigmas).args[0]
    assert torch.equal(result, torch.tensor([1.0, 0.6, 0.0]))
    assert result.dtype == sigmas.dtype and result.device == sigmas.device


def test_scheduler_helpers_match_expected_outputs():
    model_sampling = _Model().model_sampling
    expected = {
        scheduler_helpers.sigmoid_offset_scheduler: [1.0, 0.97, 0.90, 0.74, 0.50, 0.26, 0.10, 0.03, 0.0],
        scheduler_helpers.power_shift_scheduler: [1.0, 0.97, 0.88, 0.74, 0.56, 0.37, 0.19, 0.05, 0.0],
        scheduler_helpers.radiance_shift_scheduler: [1.0, 0.99, 0.93, 0.83, 0.68, 0.50, 0.31, 0.14, 0.0],
    }
    for function, values in expected.items():
        sigmas = function(model_sampling, 8)
        assert sigmas.device.type == "cpu" and sigmas.dtype == torch.float32
        assert torch.allclose(sigmas, torch.tensor(values), atol=1e-6)

    assert torch.allclose(scheduler_helpers.sigma_curve_scheduler(5), torch.tensor([1.0, 0.9890625, 0.978125, 0.86328125, 0.421875, 0.0]), atol=1e-6)
    assert torch.allclose(scheduler_helpers.sigma_curve_pchip_scheduler(5), torch.tensor([1.0, 0.9890625, 0.9787704, 0.8777022, 0.421875, 0.0]), atol=1e-6)


def test_custom_sigma_points_and_discard():
    result = scheduler_nodes.UC_SigmaCurveFromPointsScheduler.execute(steps=3, custom_points="1.0, 0.5, 0.25").args[0]
    assert torch.equal(result, torch.tensor([1.0, 0.5, 0.25, 0.0]))
    assert torch.equal(scheduler_helpers.discard_penultimate_sigma(result), torch.tensor([1.0, 0.5, 0.0]))


def test_scheduler_registration_is_idempotent(monkeypatch):
    handlers = {}
    names = []
    monkeypatch.setattr(comfy.samplers, "SCHEDULER_HANDLERS", handlers)
    monkeypatch.setattr(comfy.samplers, "SCHEDULER_NAMES", names)

    scheduler_helpers.register_scheduler_handlers()
    scheduler_helpers.register_scheduler_handlers()

    assert set(handlers) == EXPECTED_HANDLER_NAMES
    assert set(names) == EXPECTED_HANDLER_NAMES
    assert len(names) == len(EXPECTED_HANDLER_NAMES)


def test_sigmas_preview_executes_and_returns_valid_image_and_ui():
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float32)
    output = scheduler_nodes.UC_SigmasPreview.execute(sigmas, print_as_list=True, line_color="red")
    image_tensor = output.args[0]
    assert image_tensor.ndim == 4 and image_tensor.shape[0] == 1 and image_tensor.shape[3] == 3
    assert image_tensor.dtype == torch.float32
    assert output.ui["images"][0]["type"] == "temp"


def test_piflow_scheduler_pi_h3_values():
    schema = scheduler_nodes.UC_PiFlowScheduler.define_schema()
    preset_input = {item.id: item for item in schema.inputs}["preset"]
    options = {opt.key: opt for opt in preset_input.options}
    assert list(options.keys()) == ["pi-H3 v1.5 (4-step)", "pi-H3 v1.5 (2-step)", "pi-H3 v1 (4-step)", "pi-H3 v1 (2-step)", "custom"]
    assert all(options[name].inputs == [] for name in ("pi-H3 v1.5 (4-step)", "pi-H3 v1.5 (2-step)", "pi-H3 v1 (4-step)", "pi-H3 v1 (2-step)"))
    assert [inp.id for inp in options["custom"].inputs] == ["steps", "min_raw_t", "max_raw_t", "final_step_size_scale"]

    ms = comfy.model_sampling.ModelSamplingAV()
    ms.set_parameters(shift=12.0, audio_shift=3.0)
    model = types.SimpleNamespace(get_model_object=lambda name: ms)

    sigmas_4 = scheduler_nodes.UC_PiFlowScheduler.execute(model, {"preset": "pi-H3 v1 (4-step)"}).args[0]
    assert sigmas_4.device.type == "cpu" and sigmas_4.dtype == torch.float32
    assert torch.allclose(sigmas_4, torch.tensor([288.0 / 289.0, 624.0 / 647.0, 384.0 / 427.0, 16.0 / 23.0, 0.0]), atol=1e-6)

    sigmas_2 = scheduler_nodes.UC_PiFlowScheduler.execute(model, {"preset": "pi-H3 v1 (2-step)"}).args[0]
    assert torch.allclose(sigmas_2, torch.tensor([11.16 / 11.23, 33.48 / 38.69, 0.0]), atol=1e-6)

    sigmas_v15_2 = scheduler_nodes.UC_PiFlowScheduler.execute(model, {"preset": "pi-H3 v1.5 (2-step)"}).args[0]
    sigmas_v15_2_custom = scheduler_nodes.UC_PiFlowScheduler.execute(model, {"preset": "custom", "steps": 2, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5}).args[0]
    assert torch.allclose(sigmas_v15_2, sigmas_v15_2_custom, atol=1e-6)

    with pytest.raises(ValueError, match="max_raw_t must be greater than min_raw_t"):
        scheduler_nodes.UC_PiFlowScheduler.execute(model, {"preset": "custom", "steps": 2, "min_raw_t": 0.93, "max_raw_t": 0.93, "final_step_size_scale": 0.6})

from enum import Enum

from comfy_api.latest import io
from comfy_extras.nodes_ideogram4 import Ideogram4Scheduler

from ..helpers.scheduler_helpers import BASE_SIGMA_POINTS, PIFLOW_PRESETS, discard_penultimate_sigma, dmad_scheduler, parse_float_list, piflow_scheduler, power_shift_scheduler, preview_sigmas, radiance_shift_scheduler, rescale_sigmas, sigma_curve_pchip_scheduler, sigma_curve_scheduler, sigmoid_offset_scheduler

SIGMA_RESCALE_I2I_RECOMMENDATION = "For image-to-image edits, rescale the starting noise level so you keep more of the original image."
SIGMA_DISCARD_RECOMMENDATION = "If the final image looks overcooked or unstable, drop the second-to-last step with Discard Penultimate Sigma."
DEFAULT_SIGMA_POINTS_TEXT = ", ".join(str(value) for value in BASE_SIGMA_POINTS)


class Ideogram4Enum(Enum):
    QUALITY = "Quality"
    HIGH = "High"
    DEFAULT = "Default"
    FAST = "Fast"
    TURBO = "Turbo"


IDEOGRAM4_PRESET_CONFIGS = {
    Ideogram4Enum.QUALITY.value: {
        "num_steps": 48,
        "mu": 0.0,
        "std": 1.5,
        "preset_id": "V4_QUALITY_48"
    },
    Ideogram4Enum.HIGH.value: {
        "num_steps": 34,
        "mu": 0.0,
        "std": 1.6875,
        "preset_id": "V4_HIGH_34"
    },
    Ideogram4Enum.DEFAULT.value: {
        "num_steps": 20,
        "mu": 0.0,
        "std": 1.75,
        "preset_id": "V4_DEFAULT_20"
    },
    Ideogram4Enum.FAST.value: {
        "num_steps": 16,
        "mu": 0.25,
        "std": 1.8375,
        "preset_id": "V4_FAST_16"
    },
    Ideogram4Enum.TURBO.value: {
        "num_steps": 12,
        "mu": 0.5,
        "std": 1.75,
        "preset_id": "V4_TURBO_12"
    },
}


class Ideogram4SchedulerPreset(Ideogram4Scheduler):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Ideogram4SchedulerPreset",
            display_name="Ideogram 4 Scheduler (Presets)",
            category="sampling/custom_sampling/schedulers",
            description="Ready-made step presets for Ideogram 4: Quality (48 steps), High (34), Default (20), Fast (16), and Turbo (12).",
            inputs=[
                io.Combo.Input("preset", display_name="ideogram4_scheduler_preset", options=[e.value for e in Ideogram4Enum], default=Ideogram4Enum.DEFAULT.value, tooltip="Speed versus quality preset. Higher presets use more steps for better detail."),
                io.Int.Input("width", default=1024, min=256, max=8192, step=16, tooltip="Target image width in pixels."),
                io.Int.Input("height", default=1024, min=256, max=8192, step=16, tooltip="Target image height in pixels."),
            ],
            outputs=[io.Sigmas.Output(tooltip="Noise schedule ready to connect to a custom sampler.")],
        )

    @classmethod
    def execute(cls, preset, width, height) -> io.NodeOutput:
        config = IDEOGRAM4_PRESET_CONFIGS.get(preset)
        if not config:
            raise ValueError(f"Invalid preset: {preset}")

        return super().execute(steps=config["num_steps"], width=width, height=height, mu=config["mu"], std=config["std"])


class UC_SigmaRescale(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_SigmaRescale",
            display_name="Sigma Rescale",
            category="sampling/custom_sampling/schedulers",
            description=("Stretches a noise schedule to match exact start and end noise levels while keeping the same curve shape and number of steps."),
            inputs=[
                io.Sigmas.Input("sigmas", tooltip="Input noise schedule to rescale."),
                io.Float.Input("start_sigma", default=1.0, min=0.0, max=5000.0, step=0.01, round=False, tooltip="Target starting noise level for the first step."),
                io.Float.Input("end_sigma", default=0.0, min=0.0, max=5000.0, step=0.01, round=False, tooltip="Target ending noise level for the last step."),
            ],
            outputs=[io.Sigmas.Output("sigmas", display_name="sigmas", tooltip="Rescaled noise schedule with the same step count.")],
        )

    @classmethod
    def execute(cls, sigmas, start_sigma, end_sigma):
        return io.NodeOutput(rescale_sigmas(sigmas, start=start_sigma, end=end_sigma))


class UC_DiscardPenultimateSigma(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_DiscardPenultimateSigma",
            display_name="Discard Penultimate Sigma",
            category="sampling/custom_sampling/schedulers",
            description=("Drops the second-to-last noise step while keeping the final end step. This often sharpens fine detail at the end of generation."),
            inputs=[io.Sigmas.Input("sigmas", tooltip="Input noise schedule to shorten by one step.")],
            outputs=[io.Sigmas.Output("sigmas", display_name="sigmas", tooltip="Noise schedule with the second-to-last step removed.")],
        )

    @classmethod
    def execute(cls, sigmas):
        return io.NodeOutput(discard_penultimate_sigma(sigmas))


class UC_SigmoidOffsetScheduler(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_SigmoidOffsetScheduler",
            display_name="Sigmoid Offset Scheduler",
            category="sampling/custom_sampling/schedulers",
            description="Builds a smooth S-curve noise schedule that lets you control how fast generation moves from layout to fine detail.",
            inputs=[
                io.Model.Input("model", tooltip="Model used to determine the valid noise range for this schedule."),
                io.Int.Input("steps", default=30, min=1, max=10000, tooltip="Number of sampling steps to generate. More steps usually give cleaner detail but take longer."),
                io.Float.Input("square_k", default=1.0, min=0.0, max=10.0, step=0.01, tooltip="Controls how sharply the schedule shifts from big layout changes to fine details. Higher values make that switch faster."),
                io.Float.Input("base_c", default=0.5, min=-5.0, max=5.0, step=0.01, tooltip="Shifts where most of the image cleanup happens. Move it one way to spend more steps on early layout, or the other way for late details."),
                io.Float.Input("start_sigma", default=1.0, min=0.0, max=1.0, step=0.001, tooltip="Sets how strong the starting noise is. 1 keeps full starting strength; lower values keep more of the input image."),
            ],
            outputs=[io.Sigmas.Output(tooltip="Noise schedule ready to connect to a custom sampler.")],
        )

    @classmethod
    def execute(cls, model, steps, square_k, base_c, start_sigma):
        sigmas = sigmoid_offset_scheduler(model.get_model_object("model_sampling"), steps, square_k=square_k, base_c=base_c)
        if start_sigma != 1.0:
            sigma_min = sigmas.min()
            sigma_max = sigmas.max()
            sigmas = (sigmas - sigma_min) * start_sigma / (sigma_max - sigma_min)
        return io.NodeOutput(sigmas)

    get_sigmas = execute


class UC_PowerShiftScheduler(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_PowerShiftScheduler",
            display_name="Power Shift Scheduler",
            category="sampling/custom_sampling/schedulers",
            description=(f"Builds a curved noise schedule where you can control how fast noise drops from start to finish. {SIGMA_RESCALE_I2I_RECOMMENDATION} {SIGMA_DISCARD_RECOMMENDATION}"),
            inputs=[
                io.Model.Input("model", tooltip="Model used to determine the valid noise range for this schedule."),
                io.Int.Input("steps", default=20, min=3, max=1000, tooltip="Number of sampling steps to generate. More steps usually give cleaner detail but take longer."),
                io.Float.Input("power", default=2.0, min=0.0, max=5.0, step=0.001, tooltip="Controls how steeply steps are bunched toward the start or end. Higher values make the curve stronger."),
                io.Float.Input("midpoint_shift", default=1.0, min=0.0, max=5.0, step=0.001, tooltip="Shifts the middle of the noise curve so more steps focus on early layout or on late fine detail."),
            ],
            outputs=[io.Sigmas.Output(tooltip=(f"{SIGMA_RESCALE_I2I_RECOMMENDATION} {SIGMA_DISCARD_RECOMMENDATION}"))],
        )

    @classmethod
    def execute(cls, model, steps, power, midpoint_shift):
        sigmas = power_shift_scheduler(model.get_model_object("model_sampling"), steps, power, midpoint_shift, discard_penultimate=False).cpu()
        return io.NodeOutput(sigmas)

    get_sigmas = execute


class UC_RadianceShiftScheduler(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_RadianceShiftScheduler",
            display_name="Radiance Shift Scheduler",
            category="sampling/custom_sampling/schedulers",
            description=("Builds the Radiance step schedule with adjusted step spacing and the second-to-last step removed. For image-to-image edits, connect Sigma Rescale to lower the starting noise level."),
            inputs=[
                io.Model.Input("model", tooltip="Model used to match the step schedule to its noise behavior."),
                io.Int.Input("steps", default=20, min=3, max=1000, tooltip="Total number of generation steps. More steps take longer and can add detail."),
                io.Float.Input("power", default=2.4, min=0.0, max=5.0, step=0.001, tooltip="Controls how sharply step sizes change from start to finish. Higher values concentrate more work into fewer steps."),
                io.Float.Input("midpoint_shift", default=0.98, min=0.0, max=5.0, step=0.001, tooltip="Shifts where most of the change happens. Raise or lower to spend more steps on early layout or late fine detail."),
            ],
            outputs=[io.Sigmas.Output(tooltip="Radiance step schedule for your sampler. For image-to-image edits, pass it through Sigma Rescale to lower the starting noise.")],
        )

    @classmethod
    def execute(cls, model, steps, power, midpoint_shift):
        sigmas = radiance_shift_scheduler(model.get_model_object("model_sampling"), steps, power, midpoint_shift, discard_penultimate=True).cpu()
        return io.NodeOutput(sigmas)

    get_sigmas = execute


class UC_SigmaCurveFromPointsScheduler(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_SigmaCurveFromPointsScheduler",
            display_name="From Points Scheduler",
            category="sampling/custom_sampling/schedulers",
            description=("Builds a custom step schedule by connecting the points you type in. For image-to-image, lower the start noise with Sigma Rescale; if results look harsh, try Discard Penultimate Sigma."),
            inputs=[
                io.Int.Input("steps", default=8, min=1, max=1000, tooltip="Total number of generation steps to build along your curve."),
                io.String.Input("custom_points", default=DEFAULT_SIGMA_POINTS_TEXT, multiline=False, optional=True, tooltip="Comma-separated noise levels from start to finish that define the shape of your step schedule."),
            ],
            outputs=[io.Sigmas.Output(tooltip="Custom step schedule for your sampler. For image-to-image, pass through Sigma Rescale; drop the second-to-last step with Discard Penultimate Sigma if needed.")],
        )

    @classmethod
    def execute(cls, steps, custom_points=None):
        sigma_points = parse_float_list(custom_points) if custom_points is not None else BASE_SIGMA_POINTS
        if len(sigma_points) < 2:
            sigma_points = BASE_SIGMA_POINTS
        sigmas = sigma_curve_scheduler(steps, discard_penultimate=False, sigma_points=sigma_points).cpu()
        return io.NodeOutput(sigmas[-(steps + 1):])

    get_sigmas = execute


class UC_SigmaCurvePchipScheduler(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_SigmaCurvePchipScheduler",
            display_name="PCHIP Scheduler",
            category="sampling/custom_sampling/schedulers",
            description=("Builds a smooth, steadily dropping step schedule from the points you type in without overshooting. For image-to-image, connect Sigma Rescale; try Discard Penultimate Sigma if needed."),
            inputs=[
                io.Int.Input("steps", default=8, min=1, max=2000, tooltip="Total number of generation steps to build along your curve."),
                io.String.Input("custom_points", default=DEFAULT_SIGMA_POINTS_TEXT, multiline=False, optional=True, tooltip="Comma-separated noise levels from start to finish. Values are joined with a smooth curve that never bumps upward."),
            ],
            outputs=[io.Sigmas.Output(tooltip="Smooth custom step schedule for your sampler. For image-to-image, pass through Sigma Rescale; drop the second-to-last step with Discard Penultimate Sigma if needed.")],
        )

    @classmethod
    def execute(cls, steps, custom_points=None):
        sigma_points = parse_float_list(custom_points) if custom_points is not None else BASE_SIGMA_POINTS
        if len(sigma_points) < 2:
            sigma_points = BASE_SIGMA_POINTS
        sigmas = sigma_curve_pchip_scheduler(steps, discard_penultimate=False, sigma_points=sigma_points).cpu()
        return io.NodeOutput(sigmas[-(steps + 1):])

    get_sigmas = execute


class UC_DMADSchedule(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_DMADSchedule",
            display_name="DMAD Schedule",
            category="sampling/custom_sampling/schedulers",
            description="Creates a fast, few-step noise schedule for DMAD and DMD2 models (such as 4-step MiniMax H3).",
            inputs=[
                io.Int.Input("steps", default=4, min=1, max=1000, tooltip="Number of generation steps to run. Use 4 for the standard DMAD model."),
                io.Float.Input("shift", default=12.0, min=0.0, max=100.0, step=0.1, tooltip="Shifts how steps are spaced between early layout and late detail. Use 12.0 for MiniMax H3 video."),
            ],
            outputs=[io.Sigmas.Output("sigmas", display_name="sigmas", tooltip="Step schedule ready to connect to your sampler.")],
        )

    @classmethod
    def execute(cls, steps: int = 4, shift: float = 12.0) -> io.NodeOutput:
        sigmas = dmad_scheduler(None, steps=steps, shift=shift).cpu()
        return io.NodeOutput(sigmas)

    get_sigmas = execute


class UC_PiFlowScheduler(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        preset_options = [io.DynamicCombo.Option(key=name, inputs=[]) for name in PIFLOW_PRESETS]
        preset_options.append(io.DynamicCombo.Option(
            key="custom",
            inputs=[
                io.Int.Input("steps", default=4, min=1, max=4096, tooltip="Number of generation steps. Typically 2 or 4 for pi-H3 adapters."),
                io.Float.Input("min_raw_t", default=0.0, min=0.0, max=1.0, step=0.001, tooltip="Lowest noise level before the final step finishes the output. Leave at 0.0 for pi-H3."),
                io.Float.Input("max_raw_t", default=1.0, min=0.0, max=1.0, step=0.001, tooltip="Starting noise level before the model shift is applied. 1.0 matches pi-H3 v1.5; 0.96/0.93 match pi-H3 v1 4-step/2-step."),
                io.Float.Input("final_step_size_scale", default=0.5, min=0.01, max=10.0, step=0.01, tooltip="Size of the final step to the clean output compared to earlier steps. 0.5 matches pi-H3 v1.5; 0.6 matches pi-H3 v1. Smaller makes the last step gentler."),
            ],
        ))
        return io.Schema(
            node_id="UC_PiFlowScheduler",
            display_name="pi-Flow Scheduler",
            category="sampling/custom_sampling/schedulers",
            description="Creates a few-step noise schedule for pi-H3 and pi-Flow models with a shorter final step matched to the connected model.",
            inputs=[
                io.Model.Input("model", tooltip="Model used to match step spacing to its timing shift. Connect this after MiniMaxH3SigmaShift if you changed the default shift."),
                io.DynamicCombo.Input(
                    "preset",
                    options=preset_options,
                    display_name="preset",
                    tooltip="Pick the pi-H3 adapter preset matching your model (v1.5 or v1, 2-step or 4-step), or choose custom to set steps, raw range, and final step scale manually.",
                ),
            ],
            outputs=[io.Sigmas.Output("sigmas", display_name="sigmas", tooltip="Noise schedule to connect to SamplerCustomAdvanced.")],
        )

    @classmethod
    def execute(cls, model, preset: dict) -> io.NodeOutput:
        selected = preset.get("preset", "pi-H3 v1.5 (4-step)")
        sigmas = piflow_scheduler(
            model.get_model_object("model_sampling"),
            steps=preset.get("steps", 4),
            min_raw_t=preset.get("min_raw_t", 0.0),
            max_raw_t=preset.get("max_raw_t", 1.0),
            final_step_size_scale=preset.get("final_step_size_scale", 0.5),
            preset=selected,
        ).cpu()
        return io.NodeOutput(sigmas)

    get_sigmas = execute


class UC_SigmasPreview(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_SigmasPreview",
            display_name="Sigmas Preview",
            category="sampling/custom_sampling/schedulers",
            description=("Draws a chart of a step schedule so you can inspect how steps are spaced, and can optionally print the numbers as a table."),
            is_output_node=True,
            inputs=[
                io.Sigmas.Input("sigmas", tooltip="Step schedule to draw on the chart."),
                io.Boolean.Input("print_as_list", default=False, tooltip="When enabled, prints each step number, noise level, overall progress, and step size in the terminal log."),
                io.String.Input("line_color", default="blue", tooltip="Color of plotted curve and step points on graph (e.g. 'blue', 'red', '#1f77b4')."),
            ],
            outputs=[io.Image.Output("image", display_name="image", tooltip="Preview chart image showing the step schedule curve and step points.")],
        )

    @classmethod
    def execute(cls, sigmas, print_as_list: bool = False, line_color: str = "blue") -> io.NodeOutput:
        images_tensor, ui_images = preview_sigmas(sigmas, print_as_list=print_as_list, line_color=line_color)
        return io.NodeOutput(images_tensor, ui={"images": ui_images})


MIGRATED_SCHEDULER_NODES = [UC_SigmoidOffsetScheduler, UC_PowerShiftScheduler, UC_RadianceShiftScheduler, UC_SigmaCurveFromPointsScheduler, UC_SigmaCurvePchipScheduler]

SCHEDULER_NODES = [Ideogram4SchedulerPreset, UC_SigmaRescale, UC_DiscardPenultimateSigma, UC_DMADSchedule, UC_PiFlowScheduler, UC_SigmasPreview, *MIGRATED_SCHEDULER_NODES]

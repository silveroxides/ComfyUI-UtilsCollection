import math
from typing import Any, Callable

from comfy_api.latest import io

MATH_CATEGORY = "utils/math"
LOGIC_CATEGORY = "utils/logic"


def _math_template():
    return io.MatchType.Template("math", allowed_types=[io.Int, io.Float])


def _math_autogrow(id: str, prefix: str):
    return io.Autogrow.Input(id, template=io.Autogrow.TemplatePrefix(io.MatchType.Input(prefix, template=_math_template()), prefix=prefix, min=2, max=10))


def _boolean_autogrow():
    return io.Autogrow.Input("inputs", template=io.Autogrow.TemplatePrefix(io.Boolean.Input("input"), prefix="input", min=2, max=10))


class UC_LogicIF(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_LogicIF",
            display_name="IF",
            category=LOGIC_CATEGORY,
            description="Pick between two values based on a true/false check.",
            inputs=[
                io.Boolean.Input("if_condition", tooltip="When true, outputs when_true; when false, outputs when_false."),
                io.AnyType.Input("when_true", tooltip="Value to output when the check is true."),
                io.AnyType.Input("when_false", optional=True, tooltip="Optional value to output when the check is false."),
            ],
            outputs=[io.AnyType.Output(display_name="result", tooltip="The chosen value.")],
        )

    @classmethod
    def execute(cls, if_condition: bool, when_true: Any, when_false: Any = None):
        return io.NodeOutput(when_true if if_condition else when_false)


class _BooleanAutogrowNode(io.ComfyNode):
    node_id = ""
    display_name = ""
    operation: Callable[[list[bool]], bool]

    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.node_id, display_name=cls.display_name, category=LOGIC_CATEGORY, inputs=[_boolean_autogrow()], outputs=[io.Boolean.Output(tooltip="True or false result from combining all connected checks.")])

    @classmethod
    def execute(cls, inputs: io.Autogrow.Type):
        return io.NodeOutput(cls.operation(list(inputs.values())))


class UC_LogicAND(_BooleanAutogrowNode):
    node_id = "UC_LogicAND"
    display_name = "AND"
    operation = staticmethod(all)


class UC_LogicOR(_BooleanAutogrowNode):
    node_id = "UC_LogicOR"
    display_name = "OR"
    operation = staticmethod(any)


class UC_LogicXOR(_BooleanAutogrowNode):
    node_id = "UC_LogicXOR"
    display_name = "XOR"
    operation = staticmethod(lambda values: sum(bool(value) for value in values) % 2 == 1)


class UC_LogicNOT(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_LogicNOT",
            display_name="NOT",
            category=LOGIC_CATEGORY,
            description="Flips a true/false value to its opposite.",
            inputs=[io.Boolean.Input("input", tooltip="True/false value to flip.")],
            outputs=[io.Boolean.Output(tooltip="Opposite value (true becomes false, false becomes true).")],
        )

    @classmethod
    def execute(cls, input: bool):
        return io.NodeOutput(not input)


class _VariadicMathNode(io.ComfyNode):
    node_id = ""
    display_name = ""
    operation: Callable[[Any, Any], Any]

    @staticmethod
    def _unwrap_list_values(values):
        return list(values[0]) if len(values) == 1 and isinstance(values[0], (list, tuple)) else values

    @classmethod
    def _reduce_values(cls, values):
        items = iter(values)
        try:
            result = next(items)
        except StopIteration as exc:
            raise ValueError(f"{cls.display_name} requires at least one value.") from exc
        for value in items:
            result = cls.operation(result, value)
        return result

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(node_id=cls.node_id, display_name=cls.display_name, category=MATH_CATEGORY, inputs=[_math_autogrow("operands", "operand")], outputs=[io.MatchType.Output(template=template, tooltip="Calculated number result.")])

    @classmethod
    def execute(cls, operands: io.Autogrow.Type):
        return io.NodeOutput(cls._reduce_values(operands.values()))


class _VariadicMathListNode(_VariadicMathNode):
    input_tooltip = ""
    output_tooltip = ""

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id=cls.node_id,
            display_name=cls.display_name,
            category=MATH_CATEGORY,
            is_input_list=True,
            inputs=[io.MatchType.Input("values", template=template, tooltip=cls.input_tooltip)],
            outputs=[io.MatchType.Output(template=template, display_name="result", tooltip=cls.output_tooltip)],
        )

    @classmethod
    def execute(cls, values: list[Any]):
        return io.NodeOutput(cls._reduce_values(cls._unwrap_list_values(values)))


class UC_MathAdd(_VariadicMathNode):
    node_id = "UC_MathAdd"
    display_name = "Add"
    operation = staticmethod(lambda left, right: left + right)


class UC_MathAddList(_VariadicMathListNode):
    node_id = "UC_MathAddList"
    display_name = "Add (List)"
    operation = UC_MathAdd.operation
    input_tooltip = "List of numbers to add together from left to right."
    output_tooltip = "Sum of all numbers in the connected list."


class UC_MathSubtract(_VariadicMathNode):
    node_id = "UC_MathSubtract"
    display_name = "Subtract"
    operation = staticmethod(lambda left, right: left - right)


class UC_MathSubtractList(_VariadicMathListNode):
    node_id = "UC_MathSubtractList"
    display_name = "Subtract (List)"
    operation = UC_MathSubtract.operation
    input_tooltip = "List of numbers to subtract from left to right, starting from the first entry."
    output_tooltip = "Result after subtracting each following entry from the first."


class UC_MathMultiply(_VariadicMathNode):
    node_id = "UC_MathMultiply"
    display_name = "Multiply"
    operation = staticmethod(lambda left, right: left * right)


class UC_MathMultiplyList(_VariadicMathListNode):
    node_id = "UC_MathMultiplyList"
    display_name = "Multiply (List)"
    operation = UC_MathMultiply.operation
    input_tooltip = "List of numbers to multiply together from left to right."
    output_tooltip = "Product of all numbers in the connected list."


class UC_MathDivide(io.ComfyNode):

    @classmethod
    def _divide_values(cls, values, handle_zero: bool, node_label: str = "Divide"):
        items = iter(values)
        try:
            result = next(items)
        except StopIteration as exc:
            raise ValueError(f"{node_label} requires at least one value.") from exc
        for value in items:
            if value == 0:
                if handle_zero:
                    return io.NodeOutput(0)
                raise ValueError("Division by zero is not allowed")
            result /= value
        return io.NodeOutput(result)

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_MathDivide",
            display_name="Divide",
            category=MATH_CATEGORY,
            description="Starts with the first number and divides by each following number.",
            inputs=[_math_autogrow("operands", "operand"), io.Boolean.Input("handle_zero", default=True, tooltip="When on (default), outputs 0 if you try to divide by zero instead of stopping with an error.")],
            outputs=[io.MatchType.Output(template=template, tooltip="Result after dividing in order.")],
        )

    @classmethod
    def validate_inputs(cls, operands: io.Autogrow.Type, handle_zero: bool):
        if not handle_zero and any(value == 0 for value in list(operands.values())[1:]):
            return "Division by zero is not allowed"
        return True

    @classmethod
    def execute(cls, operands: io.Autogrow.Type, handle_zero: bool):
        return cls._divide_values(operands.values(), handle_zero)


class UC_MathDivideList(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_MathDivideList",
            display_name="Divide (List)",
            category=MATH_CATEGORY,
            description="Divides a list of numbers in order, starting with the first number.",
            is_input_list=True,
            inputs=[
                io.MatchType.Input("values", template=template, tooltip="List of numbers to divide in order, starting with the first number and dividing by each one after it."),
                io.Boolean.Input("handle_zero", default=True, tooltip="When on (default), outputs 0 if you try to divide by zero instead of stopping with an error. Turn off if you want dividing by zero to stop with an error."),
            ],
            outputs=[io.MatchType.Output(template=template, display_name="result", tooltip="Final result after dividing through all numbers in the list from first to last.")],
        )

    @classmethod
    def execute(cls, values: list[Any], handle_zero: bool | list[bool] = True):
        allow_zero = bool(handle_zero[0] if isinstance(handle_zero, list) else handle_zero)
        return UC_MathDivide._divide_values(_VariadicMathNode._unwrap_list_values(values), allow_zero, "Divide (List)")


class UC_MathPower(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_MathPower",
            display_name="Power",
            category=MATH_CATEGORY,
            description="Raises a number to a power (for example, 2 to the power of 3 equals 8).",
            inputs=[
                io.MatchType.Input("base", template=template, tooltip="The starting number to multiply by itself."),
                io.MatchType.Input("exponent", template=template, tooltip="How many times to multiply the base number by itself."),
            ],
            outputs=[io.MatchType.Output(template=template, tooltip="Calculated result.")],
        )

    @classmethod
    def execute(cls, base: Any, exponent: Any):
        return io.NodeOutput(base**exponent)


class _UnaryIntegerNode(io.ComfyNode):
    node_id = ""
    display_name = ""
    operation: Callable[[Any], int]

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.node_id,
            display_name=cls.display_name,
            category=MATH_CATEGORY,
            inputs=[io.MatchType.Input("value", template=_math_template(), tooltip="Number to round.")],
            outputs=[io.Int.Output(display_name="result", tooltip="Whole number result.")],
        )

    @classmethod
    def execute(cls, value: Any):
        return io.NodeOutput(cls.operation(value))


class UC_MathFloor(_UnaryIntegerNode):
    node_id = "UC_MathFloor"
    display_name = "Floor"
    operation = staticmethod(math.floor)


class UC_MathCeil(_UnaryIntegerNode):
    node_id = "UC_MathCeil"
    display_name = "Ceil"
    operation = staticmethod(math.ceil)


class UC_MathRound(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_MathRound",
            display_name="Round",
            category=MATH_CATEGORY,
            description="Rounds a number to a chosen number of decimal places.",
            inputs=[
                io.MatchType.Input("value", template=template, tooltip="Number to round."),
                io.Int.Input("decimals", default=0, min=0, max=10, tooltip="How many digits to keep after the decimal point. 0 rounds to a whole number."),
            ],
            outputs=[io.MatchType.Output(template=template, tooltip="Rounded number.")],
        )

    @classmethod
    def execute(cls, value: Any, decimals: int):
        return io.NodeOutput(round(value, decimals))


class UC_MathModulo(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_MathModulo",
            display_name="Modulo",
            category=MATH_CATEGORY,
            description="Outputs the remainder left over after dividing one number by another.",
            inputs=[
                io.MatchType.Input("value_a", template=template, tooltip="Number being divided."),
                io.MatchType.Input("value_b", template=template, tooltip="Number to divide by."),
            ],
            outputs=[io.MatchType.Output(template=template, tooltip="Remainder left over after division.")],
        )

    @classmethod
    def execute(cls, value_a: Any, value_b: Any):
        return io.NodeOutput(0 if value_b == 0 else value_a % value_b)


class UC_MathAbs(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_MathAbs",
            display_name="Absolute",
            category=MATH_CATEGORY,
            description="Turns negative numbers positive and leaves positive numbers unchanged.",
            inputs=[io.MatchType.Input("value", template=template, tooltip="Input number.")],
            outputs=[io.MatchType.Output(template=template, tooltip="Non-negative number.")],
        )

    @classmethod
    def execute(cls, value: Any):
        return io.NodeOutput(abs(value))


class UC_MathSqrt(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MathSqrt",
            display_name="Square Root",
            category=MATH_CATEGORY,
            description="Outputs the square root of a number (for example, 9 becomes 3).",
            inputs=[io.MatchType.Input("value", template=_math_template(), tooltip="Number to take the square root of.")],
            outputs=[io.Float.Output(display_name="result", tooltip="Square root result.")],
        )

    @classmethod
    def execute(cls, value: Any):
        return io.NodeOutput(0.0 if value < 0 else math.sqrt(value))


class _TrigonometryNode(io.ComfyNode):
    node_id = ""
    display_name = ""
    operation: Callable[[float], float]

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.node_id,
            display_name=cls.display_name,
            category=f"{MATH_CATEGORY}/trigonometry",
            inputs=[
                io.MatchType.Input("angle", template=_math_template(), tooltip="Angle value to calculate from."),
                io.Combo.Input("unit", options=["Radians", "Degrees"], default="Radians", tooltip="Whether the angle is measured in Radians or Degrees."),
            ],
            outputs=[io.Float.Output(display_name="result", tooltip="Calculated wave value for that angle.")],
        )

    @classmethod
    def execute(cls, angle: Any, unit: str):
        if unit == "Degrees":
            angle = math.radians(angle)
        return io.NodeOutput(cls.operation(angle))


class UC_MathSin(_TrigonometryNode):
    node_id = "UC_MathSin"
    display_name = "Sine"
    operation = staticmethod(math.sin)


class UC_MathCos(_TrigonometryNode):
    node_id = "UC_MathCos"
    display_name = "Cosine"
    operation = staticmethod(math.cos)


class UC_MathTan(_TrigonometryNode):
    node_id = "UC_MathTan"
    display_name = "Tangent"
    operation = staticmethod(math.tan)


class _MinMaxNode(io.ComfyNode):
    node_id = ""
    display_name = ""
    operation: Callable

    @classmethod
    def _select_extreme(cls, values):
        items = list(values)
        if not items:
            raise ValueError(f"{cls.display_name} requires at least one value.")
        return cls.operation(items)

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(node_id=cls.node_id, display_name=cls.display_name, category=MATH_CATEGORY, inputs=[_math_autogrow("values", "value")], outputs=[io.MatchType.Output(template=template, tooltip="Smallest or largest number from the connected values.")])

    @classmethod
    def execute(cls, values: io.Autogrow.Type):
        return io.NodeOutput(cls._select_extreme(values.values()))


class _MinMaxListNode(_MinMaxNode):
    input_tooltip = ""
    output_tooltip = ""

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id=cls.node_id,
            display_name=cls.display_name,
            category=MATH_CATEGORY,
            is_input_list=True,
            inputs=[io.MatchType.Input("values", template=template, tooltip=cls.input_tooltip)],
            outputs=[io.MatchType.Output(template=template, display_name="result", tooltip=cls.output_tooltip)],
        )

    @classmethod
    def execute(cls, values: list[Any]):
        return io.NodeOutput(cls._select_extreme(_VariadicMathNode._unwrap_list_values(values)))


class UC_MathMin(_MinMaxNode):
    node_id = "UC_MathMin"
    display_name = "Minimum"
    operation = staticmethod(min)


class UC_MathMinList(_MinMaxListNode):
    node_id = "UC_MathMinList"
    display_name = "Minimum (List)"
    operation = staticmethod(min)
    input_tooltip = "List of numbers to compare."
    output_tooltip = "Smallest number found in the connected list."


class UC_MathMax(_MinMaxNode):
    node_id = "UC_MathMax"
    display_name = "Maximum"
    operation = staticmethod(max)


class UC_MathMaxList(_MinMaxListNode):
    node_id = "UC_MathMaxList"
    display_name = "Maximum (List)"
    operation = staticmethod(max)
    input_tooltip = "List of numbers to compare."
    output_tooltip = "Largest number found in the connected list."


class UC_MathClamp(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_MathClamp",
            display_name="Clamp",
            category=MATH_CATEGORY,
            description="Keeps a number inside a minimum and maximum range.",
            inputs=[
                io.MatchType.Input("value", template=template, tooltip="Number to limit."),
                io.MatchType.Input("min_value", template=template, tooltip="Lowest allowed number."),
                io.MatchType.Input("max_value", template=template, tooltip="Highest allowed number."),
            ],
            outputs=[io.MatchType.Output(template=template, tooltip="The number limited to the chosen range.")],
        )

    @classmethod
    def execute(cls, value: Any, min_value: Any, max_value: Any):
        return io.NodeOutput(max(min(value, max_value), min_value))


class UC_MathNumberConvert(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MathNumberConvert",
            display_name="Number Convert",
            category=MATH_CATEGORY,
            description="Outputs a number as both a whole number and a decimal number.",
            inputs=[io.MatchType.Input("number_value", template=_math_template(), tooltip="Number to convert.")],
            outputs=[
                io.Int.Output("result_int", display_name="result_int", tooltip="Whole-number version."),
                io.Float.Output("result_float", display_name="result_float", tooltip="Decimal-number version."),
            ],
        )

    @classmethod
    def execute(cls, number_value: Any):
        return io.NodeOutput(int(number_value), float(number_value))


class UC_StringToNumber(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_StringToNumber",
            display_name="String To Number",
            category=MATH_CATEGORY,
            description="Turns text containing a number into a real number value.",
            inputs=[
                io.String.Input("string", multiline=False, tooltip="Text to read as a number."),
                io.MatchType.Input("default_value", template=template, optional=True, tooltip="Optional fallback number used if the text is not a valid number."),
            ],
            outputs=[io.MatchType.Output(template=template, display_name="result", tooltip="The parsed number (or default value).")],
        )

    @classmethod
    def execute(cls, string: str, default_value: Any = 0):
        try:
            return io.NodeOutput(float(string) if "." in string else int(string))
        except (ValueError, TypeError):
            return io.NodeOutput(default_value)


class UC_NumberToString(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_NumberToString",
            display_name="Number To String",
            category=MATH_CATEGORY,
            description="Turns a number into text.",
            inputs=[io.MatchType.Input("number", template=_math_template(), tooltip="Number to turn into text.")],
            outputs=[io.String.Output(display_name="result", tooltip="The number formatted as text.")],
        )

    @classmethod
    def execute(cls, number: Any):
        return io.NodeOutput(str(number))


class UC_MathCompare(io.ComfyNode):
    OPERATIONS = {
        "Equal": lambda left, right: left == right,
        "Not Equal": lambda left, right: left != right,
        "Greater Than": lambda left, right: left > right,
        "Less Than": lambda left, right: left < right,
        "Greater Than or Equal": lambda left, right: left >= right,
        "Less Than or Equal": lambda left, right: left <= right,
    }

    @classmethod
    def define_schema(cls):
        template = _math_template()
        return io.Schema(
            node_id="UC_MathCompare",
            display_name="Compare",
            category=MATH_CATEGORY,
            description="Compares two values and outputs true or false.",
            inputs=[
                io.MatchType.Input("value_a", template=template, tooltip="First value."),
                io.MatchType.Input("value_b", template=template, tooltip="Second value."),
                io.Combo.Input("comparison", options=list(cls.OPERATIONS), default="Equal", tooltip="How to compare the two values."),
            ],
            outputs=[io.Boolean.Output(display_name="result", tooltip="True if the comparison matches, otherwise false.")],
        )

    @classmethod
    def execute(cls, value_a: Any, value_b: Any, comparison: str):
        operation = cls.OPERATIONS.get(comparison)
        return io.NodeOutput(False if operation is None else operation(value_a, value_b))


class UC_MathOperation(io.ComfyNode):
    OPERATIONS = {"Add": lambda left, right: left + right, "Subtract": lambda left, right: left - right, "Multiply": lambda left, right: left * right, "Divide": lambda left, right: left / right}

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MathOperation",
            display_name="Math Operation (Example)",
            category=MATH_CATEGORY,
            description="Applies a simple math operation to two values.",
            inputs=[
                io.AnyType.Input("value_a", tooltip="First value."),
                io.AnyType.Input("value_b", tooltip="Second value."),
                io.Combo.Input("operation", options=list(cls.OPERATIONS), default="Add", tooltip="Math operation to run on the two values."),
            ],
            outputs=[io.AnyType.Output(display_name="result", tooltip="Result of the math operation.")],
        )

    @classmethod
    def execute(cls, value_a: Any, value_b: Any, operation: str):
        function = cls.OPERATIONS.get(operation)
        return io.NodeOutput(0 if function is None else function(value_a, value_b))


class UC_MathAspectRatio(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UC_MathAspectRatio",
            display_name="Aspect Ratio",
            category=MATH_CATEGORY,
            description="Reduces a pixel width and height to its simplest aspect ratio.",
            inputs=[
                io.Int.Input("width", default=1920, min=1, tooltip="Width in pixels."),
                io.Int.Input("height", default=1080, min=1, tooltip="Height in pixels."),
            ],
            outputs=[
                io.Int.Output("ratio_width", display_name="ratio_width", tooltip="Simplified width part of the aspect ratio (for example, 16 for 1920×1080)."),
                io.Int.Output("ratio_height", display_name="ratio_height", tooltip="Simplified height part of the aspect ratio (for example, 9 for 1920×1080)."),
            ],
        )

    @classmethod
    def execute(cls, width: int, height: int):
        divisor = math.gcd(width, height)
        return io.NodeOutput(width // divisor, height // divisor)


LOGIC_MATH_NODES = [
    UC_MathAdd,
    UC_MathAddList,
    UC_MathSubtract,
    UC_MathSubtractList,
    UC_MathMultiply,
    UC_MathMultiplyList,
    UC_MathDivide,
    UC_MathDivideList,
    UC_MathPower,
    UC_MathFloor,
    UC_MathCeil,
    UC_MathRound,
    UC_MathModulo,
    UC_MathAbs,
    UC_MathSqrt,
    UC_MathSin,
    UC_MathCos,
    UC_MathTan,
    UC_MathMin,
    UC_MathMinList,
    UC_MathMax,
    UC_MathMaxList,
    UC_MathClamp,
    UC_MathNumberConvert,
    UC_StringToNumber,
    UC_NumberToString,
    UC_MathCompare,
    UC_MathOperation,
    UC_MathAspectRatio,
    UC_LogicIF,
    UC_LogicAND,
    UC_LogicOR,
    UC_LogicNOT,
    UC_LogicXOR,
]

"""Stage 3: Semantic Type Definitions.

Defines semantic IR types with typed input/output containers.
All ONNX data is resolved to PyTorch tensors.
"""

__docformat__ = "restructuredtext"
__all__ = [
    "AbsentInputInfo",
    "ArgumentInfo",
    "ConstantInfo",
    "OperatorClass",
    "ParameterInfo",
    "SemanticLayerIR",
    "SemanticModelIR",
    "VariableInfo",
]

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NoReturn

import torch
from torch import Tensor


@dataclass(frozen=True)
class AbsentInputInfo:
    """An explicitly unprovided ONNX optional input slot.

    ONNX encodes a skipped optional input as an empty string while retaining
    its position in ``NodeProto.input``.  Keeping that position in semantic IR
    prevents a later input from being reinterpreted as the skipped argument.

    :param position: Zero-based position in the original ONNX input list.

    """

    position: int

    @property
    def code_name(self) -> NoReturn:
        """Reject accidental rendering of an absent input as executable code."""
        raise ValueError(f"ONNX input slot {self.position} is absent")

    @property
    def shape(self) -> None:
        """Absent inputs have no tensor shape."""
        return None


@dataclass(frozen=True)
class VariableInfo:
    """Runtime variable tensor (depends on inputs or previous operations).

    Appears in forward() as a runtime tensor variable.

    :param onnx_name: Original ONNX tensor name (for reference/tracing).
    :param code_name: Generated variable name in code (e.g., "x1", "x2").
    :param shape: Inferred shape (None if unknown/dynamic, may contain symbolic str dims).

    """

    onnx_name: str
    code_name: str
    shape: tuple[int | str, ...] | None


@dataclass(frozen=True)
class ParameterInfo:
    """Trainable parameter tensor -> nn.Parameter in __init__.

    Loaded from state_dict (large tensor data).

    :param onnx_name: Original ONNX initializer name (for reference/tracing).
    :param pytorch_name: PyTorch parameter name ("weight", "bias", "running_mean", etc.).
    :param code_name: Generated parameter name in code (e.g., "p1", "p2").
    :param shape: Parameter shape.
    :param dtype: PyTorch dtype.
    :param data: Resolved tensor data as PyTorch tensor.

    """

    onnx_name: str
    pytorch_name: str
    code_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    data: Tensor


@dataclass(frozen=True)
class ConstantInfo:
    """Static constant tensor -> register_buffer() in __init__.

    Loaded from state_dict (large tensor data).

    :param onnx_name: Original ONNX initializer name (for reference/tracing).
    :param code_name: Generated constant name in code (e.g., "c1", "c2").
    :param shape: Constant shape.
    :param dtype: PyTorch dtype.
    :param data: Resolved tensor data as PyTorch tensor.

    """

    onnx_name: str
    code_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    data: Tensor


@dataclass(frozen=True)
class ArgumentInfo:
    """Literal argument value (for __init__ or forward()).

    Appears as Python literal in generated code.
    NOT loaded from state_dict - embedded as literal.

    :param onnx_name: Original ONNX attribute name (None if synthetic/derived).
    :param pytorch_name: PyTorch argument name (e.g., "padding", "stride", "axes").
    :param value: Actual value (int, float, tuple, list, bool, str, etc.).
    :param default_value: PyTorch default value (None if no default exists).

    """

    onnx_name: str | None
    pytorch_name: str
    value: Any
    default_value: Any | None = None

    def is_default(self) -> bool:
        """Check if value matches PyTorch default.

        :return: True if argument can be omitted in code generation
        """
        return self.default_value is not None and self.value == self.default_value


class OperatorClass(StrEnum):
    """Classification of ONNX operators for PyTorch code generation."""

    LAYER = "layer"
    """Trainable module (Conv2d, Linear, BatchNorm2d)."""
    OPERATION = "operation"
    """Stateless function (reshape, transpose, pad)."""
    OPERATOR = "operator"
    """Stateless math operator (+, -, ``*``, @)."""


@dataclass(frozen=True)
class SemanticLayerIR:
    """Semantic IR for a single layer/operation.

    Combines structural info from Stage 2 with semantic classifications from Stage 3.

    :param name: Node name (for layer instance or variable naming).
    :param onnx_op_type: ONNX operator type (e.g., "Conv", "Add", "Reshape").
    :param pytorch_type: PyTorch type (e.g., "Conv2d", "Linear", "+", "reshape").
    :param operator_class: Layer, Operation, or Operator.
    :param inputs: Ordered list of typed inputs, including explicit absent
        optional slots.
    :param outputs: Ordered list of typed outputs (all VariableInfo).
    :param arguments: Literal arguments (for __init__ or forward()).
    :param spatial_padding: Explicit PyTorch padding pairs or a post-convolution crop.

    """

    # Structural (from Stage 2)
    name: str
    onnx_op_type: str

    # Semantic (added by Stage 3)
    pytorch_type: str
    operator_class: OperatorClass

    # Classified Inputs/Outputs (single ordered list - preserves input order)
    inputs: list[AbsentInputInfo | VariableInfo | ParameterInfo | ConstantInfo]
    outputs: list[VariableInfo]

    # Arguments (unified - for both __init__ and forward())
    arguments: list[ArgumentInfo]
    spatial_padding: tuple[int, ...] = ()


@dataclass(frozen=True)
class SemanticModelIR:
    """Semantic IR for complete ONNX model.

    Fully resolved - no ONNX dependencies (TensorProto, ModelProto).
    All tensor data converted to PyTorch tensors.

    :param layers: Semantically annotated layers.
    :param parameters: All trainable parameters (with resolved PyTorch tensors).
    :param constants: All constant tensors (with resolved PyTorch tensors).
    :param variables: All runtime variables.
    :param input_names: Model input tensor names (ONNX names).
    :param output_names: Model output tensor names (ONNX names).
    :param shapes: All tensor shapes (ONNX names as keys).

    """

    layers: list[SemanticLayerIR]
    parameters: list[ParameterInfo]
    constants: list[ConstantInfo]
    variables: list[VariableInfo]
    input_names: list[str]
    output_names: list[str]
    shapes: dict[str, tuple[int | str, ...] | None]

"""ONNX to PyTorch mapping facade."""

__docformat__ = "restructuredtext"
__all__ = [
    "convert_to_operation",
    "convert_to_operator",
    "convert_to_pytorch_type",
    "extract_layer_args",
    "extract_operation_args",
    "is_layer_with_args",
    "is_operation",
    "is_operator",
]

from torchonnx._analyze.type_mapping._mapping import (
    convert_to_operation,
    convert_to_operator,
    convert_to_pytorch_type,
    extract_layer_args,
    extract_operation_args,
    is_layer_with_args,
    is_operation,
    is_operator,
)

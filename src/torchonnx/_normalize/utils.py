"""Utility functions for ONNX model normalization and inspection."""

__docformat__ = "restructuredtext"
__all__ = [
    "extract_onnx_opset_version",
    "get_onnx_initializers",
    "get_onnx_model_input_names",
    "get_onnx_model_output_names",
    "get_onnx_model_shapes",
    "get_onnx_nodes",
]

import onnx
from onnx import ModelProto, NodeProto, TensorProto


def get_onnx_model_input_names(model: ModelProto) -> list[str]:
    """Get model input tensor names.

    :param model: ONNX model.

    :return: List of input tensor names
    """
    initializers = get_onnx_initializers(model)
    # Exclude inputs that are actually initializers (weights/biases)
    return [inp.name for inp in model.graph.input if inp.name not in initializers]


def get_onnx_model_output_names(model: ModelProto) -> list[str]:
    """Get model output tensor names.

    :param model: ONNX model.

    :return: List of output tensor names
    """
    return [output_info.name for output_info in model.graph.output]


def get_onnx_nodes(model: ModelProto) -> list[NodeProto]:
    """Get all nodes in the model graph.

    :param model: ONNX model.

    :return: List of ONNX nodes
    """
    return list(model.graph.node)


def get_onnx_initializers(model: ModelProto) -> dict[str, TensorProto]:
    """Get all initializer tensors.

    :param model: ONNX model.

    :return: Dictionary mapping initializer tensor names to TensorProto
    """
    return {init.name: init for init in model.graph.initializer}


def get_onnx_model_shapes(
    model: ModelProto, set_batch_to_one: bool = True
) -> dict[str, tuple[int | str, ...] | None]:
    """Get shapes of all input and output tensors in the ONNX model."""
    shapes: dict[str, tuple[int | str, ...] | None] = {}

    def _get_shape_from_type(tensor_type, set_batch: bool) -> tuple[int | str, ...] | None:
        """Extract shape from tensor type, handling symbolic dimensions consistently."""
        dims = []
        for d in tensor_type.shape.dim:
            dimension_kind = d.WhichOneof("value")
            if dimension_kind == "dim_value":  # static dimension, including zero
                dims.append(d.dim_value)
            elif dimension_kind == "dim_param":  # dynamic/symbolic dimension
                if set_batch:
                    dims.append(1)
                else:
                    dims.append(d.dim_param)
            else:  # truly unknown dimension (neither dim_value nor dim_param)
                if set_batch:
                    dims.append(1)
                else:
                    return None
        return tuple(dims)

    for input_info in model.graph.input:
        shapes[input_info.name] = _get_shape_from_type(
            input_info.type.tensor_type, set_batch_to_one
        )

    for output_info in model.graph.output:
        shapes[output_info.name] = _get_shape_from_type(
            output_info.type.tensor_type, set_batch_to_one
        )

    for value_info in model.graph.value_info:
        shapes[value_info.name] = _get_shape_from_type(
            value_info.type.tensor_type, set_batch_to_one
        )

    return shapes


def extract_onnx_opset_version(model: ModelProto) -> int:
    """Extract ONNX opset version from model.

    :param model: ONNX model.

    :return: Opset version
    """
    if not model.opset_import:
        raise ValueError("Model has no opset_import")

    for opset in model.opset_import:
        if opset.domain == onnx.defs.ONNX_DOMAIN:
            return opset.version  # type: ignore[no-any-return]

    raise ValueError("Model has no primary opset (domain='')")

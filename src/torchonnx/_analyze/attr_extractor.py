"""ONNX node attribute extraction and validation."""

__docformat__ = "restructuredtext"
__all__ = ["extract_onnx_attrs"]

from collections.abc import Callable
from typing import Any

import numpy as np
import onnx
from onnx import NodeProto, TensorProto

# Attribute type extractors
EXTRACT_ATTR_MAP: dict[int, Any] = {
    0: lambda x: None,  # UNDEFINED
    1: lambda x: x.f,  # FLOAT
    2: lambda x: x.i,  # INT
    3: lambda x: x.s.decode("utf-8"),  # STRING
    4: lambda x: onnx.numpy_helper.to_array(x.t),  # TENSOR
    5: lambda x: x.g,  # GRAPH
    6: lambda x: tuple(x.floats),  # FLOATS
    7: lambda x: tuple(x.ints),  # INTS
    8: lambda x: None,  # STRINGS
    9: lambda x: None,  # TENSORS
    10: lambda x: None,  # GRAPHS
    11: lambda x: None,  # SPARSE_TENSOR
}


def _scan_attrs(default_attrs: dict[str, Any], attrs) -> dict[str, Any]:
    """
    Scan and extract ONNX node attributes.

    :param default_attrs: Default attribute values.
    :param attrs: ONNX node attributes.

    :return: Extracted attributes merged with defaults
    """
    result = default_attrs.copy()
    for attr in attrs:
        extract = EXTRACT_ATTR_MAP.get(attr.type)
        if extract is None:
            raise NotImplementedError(
                f"Attribute {attr.name} with type {attr.type} is not supported"
            )
        result[attr.name] = extract(attr)
    return result


def split_spatial_padding(
    node: NodeProto, initializers: dict[str, TensorProto]
) -> tuple[NodeProto, tuple[int, ...]]:
    """Separate a module's asymmetric border from its symmetric kernel.

    :param node: Original ONNX node. The returned node may be a copy.
    :param initializers: Weights used to resolve the convolution rank.
    :return: Kernel node and explicit padding pairs in PyTorch order.
    :raises ValueError: For malformed or unsupported asymmetric windows.
    """
    op = node.op_type
    if op not in {"Conv", "ConvTranspose", "AveragePool", "MaxPool"}:
        return node, ()
    attrs = _scan_attrs({}, node.attribute)
    pads = attrs.get("pads", ())
    if not pads:
        return node, ()
    if op in {"Conv", "ConvTranspose"}:
        if len(node.input) < 2 or node.input[1] not in initializers:
            # Functional convolutions have no static module to wrap.
            return node, ()
        rank = len(initializers[node.input[1]].dims) - 2
    else:
        rank = len(attrs.get("kernel_shape", ()))
    if len(pads) != 2 * rank or any(p < 0 for p in pads):
        raise ValueError(f"Invalid {op} pads: {pads}")
    if pads[:rank] == pads[rank:]:
        return node, ()
    if attrs.get("ceil_mode") or (op == "AveragePool" and attrs.get("count_include_pad", 0) != 1):
        raise ValueError(f"Asymmetric {op} requires floor mode and a fixed divisor")
    if op == "MaxPool" and (
        any(d != 1 for d in attrs.get("dilations", ()))
        or any(max(pads[i], pads[i + rank]) >= k for i, k in enumerate(attrs["kernel_shape"]))
    ):
        raise ValueError("Asymmetric MaxPool needs undilated windows intersecting the input")

    kernel = NodeProto()
    kernel.CopyFrom(node)
    next(a for a in kernel.attribute if a.name == "pads").ints[:] = [0] * len(pads)
    # Negative F.pad entries crop the output of ConvTranspose.
    sign = -1 if op == "ConvTranspose" else 1
    return kernel, tuple(sign * pads[j] for i in reversed(range(rank)) for j in (i, i + rank))


def _check_pads_symmetric(pads: tuple[int, ...]) -> None:
    """
    Verify that padding is symmetric.

    :param pads: Padding tuple.

    """
    dims = len(pads) // 2
    for i in range(dims):
        if pads[i] != pads[i + dims]:
            raise ValueError(
                f"Asymmetric padding {pads} is not supported; start and end padding must be equal"
            )


def _infer_kernel_defaults(attrs: dict[str, Any], kernel_shape: tuple[int, ...]) -> dict[str, Any]:
    """
    Infer default values for dilations, strides, and pads.

    :param attrs: Attribute dictionary.
    :param kernel_shape: Kernel dimensions.

    :return: Updated attributes with inferred defaults
    """
    kernel_dims = len(kernel_shape)
    if attrs.get("dilations") is None:
        attrs["dilations"] = tuple([1] * kernel_dims)
    if attrs.get("strides") is None:
        attrs["strides"] = tuple([1] * kernel_dims)
    if attrs.get("pads") is None:
        attrs["pads"] = tuple([0] * kernel_dims * 2)
    return attrs


def _constant_weight(
    node: NodeProto, initializers: dict[str, TensorProto], op_name: str
) -> TensorProto:
    """Return the constant weight initializer or raise a conversion error."""
    if len(node.input) < 2 or node.input[1] not in initializers:
        raise ValueError(
            f"{op_name} with a runtime weight needs an explicit kernel_shape attribute"
        )
    return initializers[node.input[1]]


def _validate_auto_pad(auto_pad: str, op_name: str) -> None:
    """
    Validate auto_pad attribute is NOTSET.

    :param auto_pad: auto_pad value.
    :param op_name: Operator name for error message.

    """
    if auto_pad != "NOTSET":
        raise ValueError(f"{op_name} with auto_pad={auto_pad} is not supported")


def _get_attrs_argmax(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract ArgMax operator attributes."""
    attrs = _scan_attrs({"axis": 0, "keepdims": 1, "select_last_index": 0}, node.attribute)
    if attrs["select_last_index"] != 0:
        raise ValueError(
            f"ArgMax with select_last_index={attrs['select_last_index']} is not supported"
        )
    return attrs


def _get_attrs_avgpool(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract AveragePool operator attributes."""
    attrs = _scan_attrs(
        {
            "auto_pad": "NOTSET",
            "ceil_mode": 0,
            "count_include_pad": 0,
            "dilations": None,
            "kernel_shape": None,
            "pads": None,
            "strides": None,
        },
        node.attribute,
    )
    if attrs["kernel_shape"] is None:
        raise ValueError("AveragePool kernel_shape is required")
    _validate_auto_pad(attrs["auto_pad"], "AveragePool")
    _infer_kernel_defaults(attrs, attrs["kernel_shape"])
    _check_pads_symmetric(attrs["pads"])
    if any(dilation != 1 for dilation in attrs["dilations"]):
        raise ValueError(
            f"AveragePool with dilations={attrs['dilations']} is not supported by PyTorch"
        )
    return attrs


def _get_attrs_batchnorm(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract BatchNormalization operator attributes."""
    attrs = _scan_attrs({"epsilon": 1e-5, "momentum": 0.9, "training_mode": 0}, node.attribute)
    if attrs["training_mode"] != 0:
        raise ValueError(
            f"BatchNormalization with training_mode={attrs['training_mode']} is not supported"
        )
    if len(node.output) > 1:
        raise ValueError(f"BatchNormalization with {len(node.output)} outputs is not supported")
    return attrs


def _get_attrs_cast(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract Cast operator attributes."""
    attrs = _scan_attrs({"saturate": 1, "to": None}, node.attribute)
    if attrs["to"] is None:
        raise ValueError("Cast 'to' attribute is required")
    if attrs["saturate"] != 1:
        raise ValueError(f"Cast with saturate={attrs['saturate']} is not supported")
    return attrs


def _get_attrs_concat(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract Concat operator attributes."""
    attrs = _scan_attrs({"axis": None}, node.attribute)
    if attrs["axis"] is None:
        raise ValueError("Concat axis is required")
    return attrs


def _get_attrs_conv(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract Conv operator attributes."""
    attrs = _scan_attrs(
        {
            "auto_pad": "NOTSET",
            "dilations": None,
            "group": 1,
            "kernel_shape": None,
            "pads": None,
            "strides": None,
        },
        node.attribute,
    )
    _validate_auto_pad(attrs["auto_pad"], "Conv")

    if attrs["kernel_shape"] is None:
        weight = _constant_weight(node, initializers, "Conv")
        attrs["kernel_shape"] = tuple(weight.dims[2:])

    _infer_kernel_defaults(attrs, attrs["kernel_shape"])
    _check_pads_symmetric(attrs["pads"])
    return attrs


def _get_attrs_constant(*args, **kwargs) -> dict[str, Any]:
    """Extract Constant operator attributes."""
    raise RuntimeError("Constant nodes are not supported; convert them to initializers first")


def _get_attrs_convtranspose(
    node: NodeProto, initializers: dict[str, TensorProto]
) -> dict[str, Any]:
    """Extract ConvTranspose operator attributes."""
    attrs = _scan_attrs(
        {
            "auto_pad": "NOTSET",
            "dilations": None,
            "group": 1,
            "kernel_shape": None,
            "output_padding": None,
            "output_shape": None,
            "pads": None,
            "strides": None,
        },
        node.attribute,
    )
    if not isinstance(attrs["group"], int) or attrs["group"] <= 0:
        raise ValueError(f"ConvTranspose group must be a positive integer, got {attrs['group']!r}")
    _validate_auto_pad(attrs["auto_pad"], "ConvTranspose")
    if attrs["output_shape"] is not None:
        # ONNX derives the padding from output_shape and the runtime input
        # extent, which attribute extraction cannot see.
        raise ValueError("ConvTranspose output_shape is not supported; use pads/output_padding")

    if len(node.input) < 2 or node.input[1] not in initializers:
        raise ValueError("ConvTranspose with a runtime weight is not supported")
    weight = initializers[node.input[1]]
    weight_kernel = tuple(weight.dims[2:])
    if attrs["kernel_shape"] is None:
        attrs["kernel_shape"] = weight_kernel
    elif tuple(attrs["kernel_shape"]) != weight_kernel:
        raise ValueError(
            f"ConvTranspose kernel_shape {attrs['kernel_shape']} does not match "
            f"weight kernel {weight_kernel}"
        )

    _infer_kernel_defaults(attrs, attrs["kernel_shape"])
    if attrs["output_padding"] is None:
        attrs["output_padding"] = tuple([0] * len(attrs["kernel_shape"]))
    _check_pads_symmetric(attrs["pads"])
    return attrs


def _get_attrs_constantofshape(
    node: NodeProto, initializers: dict[str, TensorProto]
) -> dict[str, Any]:
    """Extract ConstantOfShape operator attributes."""
    attrs = _scan_attrs({"value": np.zeros(1, dtype=np.float32)}, node.attribute)
    if not isinstance(attrs["value"], np.ndarray) or attrs["value"].size != 1:
        raise ValueError("ConstantOfShape value must be a tensor with one element")
    return attrs


def _get_attrs_simple(defaults: dict[str, Any]) -> Callable:
    """
    Create a simple attribute extractor for operators with only defaults.

    :param defaults: Default attribute values.

    :return: Attribute extraction function
    """

    def extractor(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
        return _scan_attrs(defaults, node.attribute)

    return extractor


def _get_attrs_maxpool(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract MaxPool operator attributes."""
    attrs = _scan_attrs(
        {
            "auto_pad": "NOTSET",
            "ceil_mode": 0,
            "dilations": None,
            "kernel_shape": None,
            "pads": None,
            "storage_order": 0,
            "strides": None,
        },
        node.attribute,
    )
    if attrs["kernel_shape"] is None:
        raise ValueError("MaxPool kernel_shape is required")
    if attrs["storage_order"] != 0:
        raise ValueError(f"MaxPool with storage_order={attrs['storage_order']} is not supported")
    _validate_auto_pad(attrs["auto_pad"], "MaxPool")
    _infer_kernel_defaults(attrs, attrs["kernel_shape"])
    _check_pads_symmetric(attrs["pads"])

    named_outputs = [output for output in node.output if output]
    if len(named_outputs) > 1:
        raise ValueError(f"MaxPool with {len(named_outputs)} named outputs is not supported")
    return attrs


def _get_attrs_reduce(op_name: str) -> Callable:
    """
    Create attribute extractor for reduce operators.

    :param op_name: Operator name for error messages.

    :return: Attribute extraction function
    """

    def extractor(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
        attrs = _scan_attrs({"keepdims": 1, "noop_with_empty_axes": 0}, node.attribute)
        if attrs["noop_with_empty_axes"] != 0:
            raise ValueError(
                f"{op_name} with noop_with_empty_axes={attrs['noop_with_empty_axes']} "
                "is not supported"
            )
        return attrs

    return extractor


def _get_attrs_reshape(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract Reshape operator attributes."""
    attrs = _scan_attrs({"allowzero": 0}, node.attribute)
    if attrs["allowzero"] not in (0, 1):
        raise ValueError(f"Reshape allowzero must be 0 or 1, got {attrs['allowzero']}")
    return attrs


def _get_attrs_resize(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract Resize operator attributes."""
    return _scan_attrs(
        {
            "antialias": 0,
            "axes": None,
            "coordinate_transformation_mode": "half_pixel",
            "cubic_coeff_a": -0.75,
            "exclude_outside": 0,
            "extrapolation_value": 0.0,
            "keep_aspect_ratio_policy": "stretch",
            "mode": "nearest",
            "nearest_mode": "round_prefer_floor",
        },
        node.attribute,
    )


def _get_attrs_scatterelement(
    node: NodeProto, initializers: dict[str, TensorProto]
) -> dict[str, Any]:
    """Extract ScatterElements operator attributes."""
    attrs = _scan_attrs({"axis": 0, "reduction": "none"}, node.attribute)
    if attrs["reduction"] != "none":
        raise ValueError(f"ScatterElements with reduction={attrs['reduction']} is not supported")
    return attrs


def _get_attrs_scatternd(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract ScatterND operator attributes."""
    attrs = _scan_attrs({"reduction": "none"}, node.attribute)
    if attrs["reduction"] != "none":
        raise ValueError(f"ScatterND with reduction={attrs['reduction']} is not supported")
    return attrs


def _get_attrs_shape(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract Shape operator attributes.

    ``end`` defaults to ``None`` (absent, through the last axis); an explicit
    ``end=-1`` drops the last dimension.
    """
    return _scan_attrs({"end": None, "start": 0}, node.attribute)


def _get_attrs_transpose(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """Extract Transpose operator attributes."""
    return _scan_attrs({"perm": None}, node.attribute)


EXTRACT_ATTRS_MAP: dict[str, Callable[[NodeProto, dict[str, TensorProto]], dict[str, Any]]] = {
    "Abs": _get_attrs_simple({}),
    "ArgMax": _get_attrs_argmax,
    "AveragePool": _get_attrs_avgpool,
    "BatchNormalization": _get_attrs_batchnorm,
    "BiasGelu": _get_attrs_simple({}),
    "Cast": _get_attrs_cast,
    "Clip": _get_attrs_simple({"min": None, "max": None}),
    "Concat": _get_attrs_concat,
    "Conv": _get_attrs_conv,
    "Constant": _get_attrs_constant,
    "ConvTranspose": _get_attrs_convtranspose,
    "ConstantOfShape": _get_attrs_constantofshape,
    "Cos": _get_attrs_simple({}),
    "DequantizeLinear": _get_attrs_simple({"axis": 1}),
    "Dropout": _get_attrs_simple({"ratio": 0.5}),
    "Elu": _get_attrs_simple({"alpha": 1.0}),
    "Erf": _get_attrs_simple({}),
    "Exp": _get_attrs_simple({}),
    "Expand": _get_attrs_simple({}),
    "Floor": _get_attrs_simple({}),
    "Flatten": _get_attrs_simple({"axis": 1}),
    "Gather": _get_attrs_simple({"axis": 0}),
    "Gelu": _get_attrs_simple({"approximate": "none"}),
    "Gemm": _get_attrs_simple({"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 0}),
    "GlobalAveragePool": _get_attrs_simple({}),
    "LeakyRelu": _get_attrs_simple({"alpha": 0.01}),
    "LayerNormalization": _get_attrs_simple({"axis": -1, "epsilon": 1e-5, "stash_type": 1}),
    "Log": _get_attrs_simple({}),
    "Max": _get_attrs_simple({}),
    "MaxPool": _get_attrs_maxpool,
    "Min": _get_attrs_simple({}),
    "Neg": _get_attrs_simple({}),
    "Pad": _get_attrs_simple({"mode": "constant"}),
    "QuantizeLinear": _get_attrs_simple({"axis": 1}),
    "Range": _get_attrs_simple({}),
    "Reciprocal": _get_attrs_simple({}),
    "ReduceMean": _get_attrs_reduce("ReduceMean"),
    "ReduceSum": _get_attrs_reduce("ReduceSum"),
    "Relu": _get_attrs_simple({}),
    "Reshape": _get_attrs_reshape,
    "Resize": _get_attrs_resize,
    "Shape": _get_attrs_shape,
    "Scatter": _get_attrs_scatterelement,
    "ScatterElements": _get_attrs_scatterelement,
    "ScatterND": _get_attrs_scatternd,
    "Sigmoid": _get_attrs_simple({}),
    "SimplifiedLayerNormalization": _get_attrs_simple(
        {"axis": -1, "epsilon": 1e-5, "stash_type": 1}
    ),
    "Sign": _get_attrs_simple({}),
    "Sin": _get_attrs_simple({}),
    "Slice": _get_attrs_simple({"starts": None, "ends": None, "axes": None, "steps": None}),
    "Softmax": _get_attrs_simple({"axis": -1}),
    "SkipLayerNormalization": _get_attrs_simple({"axis": -1, "epsilon": 1e-5}),
    "Split": _get_attrs_simple({"axis": 0, "num_outputs": None}),
    "Sqrt": _get_attrs_simple({}),
    "Squeeze": _get_attrs_simple({"axes": None}),
    "Tanh": _get_attrs_simple({}),
    "Transpose": _get_attrs_transpose,
    "Unsqueeze": _get_attrs_simple({"axes": None}),
    "Upsample": _get_attrs_simple({"mode": "nearest", "scales": None}),
    "Where": _get_attrs_simple({}),
}


def extract_onnx_attrs(node: NodeProto, initializers: dict[str, TensorProto]) -> dict[str, Any]:
    """
    Extract attributes from an ONNX node.

    :param node: ONNX node.
    :param initializers: Model initializers.

    :return: Dictionary of extracted attributes
    """
    extractor = EXTRACT_ATTRS_MAP.get(node.op_type)
    if extractor is None:
        raise NotImplementedError(f"Unsupported operator: {node.op_type}")
    return extractor(node, initializers)

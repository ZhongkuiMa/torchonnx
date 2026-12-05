"""ONNX to PyTorch operator type mapping.

This module provides utilities for inferring PyTorch layer types from ONNX operators.
Reference: torchonnx/_torch_args.py _TORCH_ATTRS_MAP
"""

__docformat__ = "restructuredtext"
__all__ = ["ONNX_TO_PYTORCH_LAYERS", "extract_layer_args", "is_layer_with_args"]

from typing import Any

from onnx import NodeProto, TensorProto

from torchonnx._analyze.attr_extractor import _check_pads_symmetric, extract_onnx_attrs

ONNX_TO_PYTORCH_LAYERS: dict[str, str] = {
    # Convolution - Note: Conv/ConvTranspose require weight shape inspection
    # "Conv": "Conv2d",  # Determined dynamically based on weight shape
    # "ConvTranspose": "ConvTranspose2d",  # Determined dynamically based on weight
    # shape
    # Pooling
    "MaxPool": "MaxPool2d",
    "AveragePool": "AvgPool2d",
    # Linear and matrix operations
    "Gemm": "Linear",
    # Normalization
    "BatchNormalization": "BatchNorm2d",
    # Activation functions
    "Relu": "ReLU",
    "LeakyRelu": "LeakyReLU",
    "Sigmoid": "Sigmoid",
    "Tanh": "Tanh",
    "Softmax": "Softmax",
    "Elu": "ELU",
    "Gelu": "GELU",
    # Dropout and regularization
    "Dropout": "Dropout",
    # Upsampling
    "Resize": "Upsample",
    "Upsample": "Upsample",
}


LAYERS_WITH_ARGS: set[str] = {
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "Linear",
    "BatchNorm2d",
    "MaxPool1d",
    "MaxPool2d",
    "MaxPool3d",
    "AvgPool1d",
    "AvgPool2d",
    "AvgPool3d",
    "AdaptiveAvgPool2d",
    "Dropout",
    "ReLU",
    "LeakyReLU",
    "ELU",
    "GELU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "Upsample",
}


def is_layer_with_args(layer_type: str) -> bool:
    """Check if layer type has learnable parameters.

    :param layer_type: PyTorch layer type (e.g., "nn.Conv2d" or "Conv2d").



    :return: True if layer has learnable parameters
    """
    # Strip nn. prefix if present
    layer_type = layer_type.removeprefix("nn.")
    return layer_type in LAYERS_WITH_ARGS


def _simplify_tuple(arg: tuple[int, ...] | int) -> tuple[int, ...] | int:
    """Simplify tuple argument if all elements are equal.

    :param arg: Tuple or int argument.

    :return: Simplified argument (int if all elements equal, otherwise tuple)
    """
    if isinstance(arg, tuple):
        if len(arg) == 0:
            return arg
        if len(arg) == 1 or all(x == arg[0] for x in arg):
            return arg[0]
    return arg


def _extract_conv_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX Conv attributes to PyTorch Conv2d constructor arguments.

    :param node: ONNX Conv node.
    :param initializers: All ONNX initializers.

    :return: PyTorch Conv2d constructor arguments (empty dict for dynamic Conv)
    """
    if len(node.input) < 2 or node.input[1] not in initializers:
        return {}

    attrs = extract_onnx_attrs(node, initializers)

    weight_shape = tuple(initializers[node.input[1]].dims)
    has_bias = len(node.input) >= 3 and node.input[2] in initializers

    kernel_shape = attrs.get("kernel_shape")
    if kernel_shape is None:
        kernel_shape = weight_shape[2:]

    strides = attrs.get("strides")
    if strides is None:
        strides = tuple([1] * len(kernel_shape))

    pads = attrs.get("pads")
    if pads is None:
        pads = tuple([0] * len(kernel_shape) * 2)
    _check_pads_symmetric(pads)

    dilations = attrs.get("dilations")
    if dilations is None:
        dilations = tuple([1] * len(kernel_shape))

    groups = attrs.get("group", 1)

    torch_args = {
        "in_channels": weight_shape[1] * groups,
        "out_channels": weight_shape[0],
        "kernel_size": _simplify_tuple(kernel_shape),
        "stride": _simplify_tuple(strides),
        "padding": _simplify_tuple(pads[: len(kernel_shape)]),
        "dilation": _simplify_tuple(dilations),
        "groups": groups,
        "bias": has_bias,
    }

    return torch_args


def _extract_batchnorm_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX BatchNormalization attributes to PyTorch BatchNorm2d arguments.

    :param node: ONNX BatchNormalization node.
    :param initializers: All ONNX initializers.

    :return: PyTorch BatchNorm2d constructor arguments
    """
    attrs = extract_onnx_attrs(node, initializers)

    bias_tensor = initializers[node.input[2]]
    num_features = bias_tensor.dims[0]

    eps = attrs.get("epsilon", 1e-5)

    onnx_momentum = attrs.get("momentum", 0.9)
    pytorch_momentum = 1.0 - onnx_momentum

    torch_args = {
        "num_features": num_features,
        "eps": eps,
        "momentum": pytorch_momentum,
        "track_running_stats": True,
    }

    return torch_args


def _extract_gemm_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX Gemm attributes to PyTorch Linear constructor arguments.

    :param node: ONNX Gemm node.
    :param initializers: All ONNX initializers.

    :return: PyTorch Linear constructor arguments (empty dict for dynamic Gemm)
    """
    if any(inp not in initializers for inp in node.input[1:]):
        return {}

    attrs = extract_onnx_attrs(node, initializers)
    if attrs.get("transA", 0):
        raise ValueError("Gemm transA is not representable by nn.Linear")

    weight_shape = tuple(initializers[node.input[1]].dims)

    trans_b = attrs.get("transB", 0)
    if trans_b == 1:
        in_features = weight_shape[1]
        out_features = weight_shape[0]
    else:
        in_features = weight_shape[0]
        out_features = weight_shape[1]

    has_bias = len(node.input) >= 3 and node.input[2] in initializers

    torch_args = {
        "in_features": in_features,
        "out_features": out_features,
        "bias": has_bias,
    }

    return torch_args


def _extract_convtranspose_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX ConvTranspose attributes to PyTorch ConvTranspose2d arguments.

    :param node: ONNX ConvTranspose node.
    :param initializers: All ONNX initializers.

    :return: PyTorch ConvTranspose2d constructor arguments
    """
    if any(inp not in initializers for inp in node.input[1:]):
        return {}

    attrs = extract_onnx_attrs(node, initializers)

    weight_shape = tuple(initializers[node.input[1]].dims)
    has_bias = len(node.input) >= 3 and node.input[2] in initializers

    kernel_shape = attrs.get("kernel_shape")
    if kernel_shape is None:
        kernel_shape = weight_shape[2:]

    strides = attrs.get("strides")
    if strides is None:
        strides = tuple([1] * len(kernel_shape))

    pads = attrs.get("pads")
    if pads is None:
        pads = tuple([0] * len(kernel_shape) * 2)
    _check_pads_symmetric(pads)

    dilations = attrs.get("dilations")
    if dilations is None:
        dilations = tuple([1] * len(kernel_shape))

    groups = attrs.get("group", 1)

    output_padding = attrs.get("output_padding")
    if output_padding is None:
        output_padding = tuple([0] * len(kernel_shape))

    torch_args = {
        "in_channels": weight_shape[0],
        "out_channels": weight_shape[1] * groups,
        "kernel_size": _simplify_tuple(kernel_shape),
        "stride": _simplify_tuple(strides),
        "padding": _simplify_tuple(pads[: len(kernel_shape)]),
        "output_padding": _simplify_tuple(output_padding),
        "dilation": _simplify_tuple(dilations),
        "groups": groups,
        "bias": has_bias,
    }

    return torch_args


def _extract_averagepool_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX AveragePool attributes to PyTorch AvgPool arguments.

    :param node: ONNX AveragePool node.
    :param initializers: All ONNX initializers.

    :return: PyTorch AvgPool constructor arguments
    """
    attrs = extract_onnx_attrs(node, initializers)

    kernel_shape = attrs.get("kernel_shape")
    if kernel_shape is None:
        raise ValueError("AveragePool requires kernel_shape attribute")

    strides = attrs.get("strides")
    if strides is None:
        strides = kernel_shape

    pads = attrs.get("pads")
    if pads is None:
        pads = tuple([0] * len(kernel_shape) * 2)
    _check_pads_symmetric(pads)

    ceil_mode = attrs.get("ceil_mode", 0)
    count_include_pad = attrs.get("count_include_pad", 1)

    torch_args = {
        "kernel_size": kernel_shape,
    }

    # Only add non-default arguments
    # PyTorch defaults: stride=None (defaults to kernel_size), padding=0,
    # ceil_mode=False, count_include_pad=True
    simplified_strides = _simplify_tuple(strides)
    simplified_kernel = (
        kernel_shape if isinstance(kernel_shape, int) else _simplify_tuple(kernel_shape)
    )
    if simplified_strides != simplified_kernel:
        torch_args["stride"] = simplified_strides

    simplified_pads = _simplify_tuple(pads[: len(kernel_shape)])  # pyright: ignore[reportArgumentType]
    if simplified_pads != 0:
        torch_args["padding"] = simplified_pads

    if bool(ceil_mode):
        torch_args["ceil_mode"] = True

    if not bool(count_include_pad):
        torch_args["count_include_pad"] = False

    return torch_args


def _extract_maxpool_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX MaxPool attributes to PyTorch MaxPool arguments.

    :param node: ONNX MaxPool node.
    :param initializers: All ONNX initializers.

    :return: PyTorch MaxPool constructor arguments
    """
    attrs = extract_onnx_attrs(node, initializers)

    kernel_shape = attrs.get("kernel_shape")
    if kernel_shape is None:
        raise ValueError("MaxPool requires kernel_shape attribute")

    strides = attrs.get("strides")
    pads = attrs.get("pads")
    if pads is None:
        pads = tuple([0] * len(kernel_shape) * 2)
    _check_pads_symmetric(pads)

    dilations = attrs.get("dilations")
    if dilations is None:
        dilations = tuple([1] * len(kernel_shape))

    ceil_mode = attrs.get("ceil_mode", 0)

    torch_args = {
        "kernel_size": kernel_shape,
        "stride": _simplify_tuple(strides) if strides else kernel_shape,
        "padding": _simplify_tuple(pads[: len(kernel_shape)]),
        "dilation": _simplify_tuple(dilations),
        "ceil_mode": bool(ceil_mode),
    }

    return torch_args


def _extract_dropout_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX Dropout attributes to PyTorch Dropout arguments.

    Handles both opset < 12 (ratio as attribute) and opset >= 12 (ratio as input).

    :param node: ONNX Dropout node.
    :param initializers: All ONNX initializers.

    :return: PyTorch Dropout constructor arguments
    """
    from onnx import numpy_helper

    if len(node.input) > 1 and node.input[1] in initializers:
        ratio = float(numpy_helper.to_array(initializers[node.input[1]]))
        return {"p": ratio}

    attrs = extract_onnx_attrs(node, initializers)
    ratio = attrs.get("ratio", 0.5)
    return {"p": ratio}


def _extract_elu_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX Elu attributes to PyTorch ELU arguments.

    :param node: ONNX Elu node.
    :param initializers: All ONNX initializers.

    :return: PyTorch ELU constructor arguments
    """
    attrs = extract_onnx_attrs(node, initializers)
    alpha = attrs.get("alpha", 1.0)
    return {"alpha": alpha}


def _extract_leakyrelu_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX LeakyRelu attributes to PyTorch LeakyReLU arguments.

    :param node: ONNX LeakyRelu node.
    :param initializers: All ONNX initializers.

    :return: PyTorch LeakyReLU constructor arguments
    """
    attrs = extract_onnx_attrs(node, initializers)
    alpha = attrs.get("alpha", 0.01)
    return {"negative_slope": alpha}


def _extract_softmax_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX Softmax attributes to PyTorch Softmax arguments.

    :param node: ONNX Softmax node.
    :param initializers: All ONNX initializers.

    :return: PyTorch Softmax constructor arguments
    """
    attrs = extract_onnx_attrs(node, initializers)
    axis = attrs.get("axis")
    return {"dim": axis} if axis is not None else {}


def _extract_gelu_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX Gelu attributes to PyTorch GELU arguments.

    :param node: ONNX Gelu node.
    :param initializers: All ONNX initializers.

    :return: PyTorch GELU constructor arguments
    """
    attrs = extract_onnx_attrs(node, initializers)
    approximate = attrs.get("approximate", "none")
    return {"approximate": approximate} if approximate != "none" else {}


_TORCH_INTERP_MODES = {3: "linear", 4: "bilinear", 5: "trilinear"}
_HALF_PIXEL_MODES = ("half_pixel", "pytorch_half_pixel")


def _resize_factors(
    node: NodeProto, initializers: dict[str, TensorProto], attrs: dict[str, Any]
) -> tuple[str, list] | None:
    """Return ``("scale_factor" | "size", full-rank values)`` or ``None``.

    ONNX Resize has inputs ``[X, roi, scales, sizes]`` (exactly one of scales
    and sizes populated; roi is never a scale). Legacy Upsample used its
    second input for scales.
    """
    from onnx import numpy_helper

    candidates = [(2, "scale_factor"), (3, "size")]
    if node.op_type == "Upsample":
        if attrs.get("scales"):  # Upsample-7 carries scales as an attribute.
            return "scale_factor", list(attrs["scales"])
        candidates = [(1, "scale_factor")]
    for index, key in candidates:
        if len(node.input) > index and node.input[index] in initializers:
            values = numpy_helper.to_array(initializers[node.input[index]]).tolist()
            if len(values) > 0:
                return key, values
    return None


def _half_pixel_nearest_is_floor(scales: list, nearest_mode: str) -> bool:
    """Whether half-pixel nearest equals torch's ``floor(dst / scale)`` source.

    With ``x = dst / s`` and ``s = p / q`` in lowest terms, half-pixel reads
    ``round(x + 1 / (2 s) - 1 / 2)``. Ties-down rounding gives
    ``ceil(x + q / (2 p)) - 1``, which equals ``floor(x)`` iff
    ``frac(x) + q / (2 p) <= 1`` for every reachable ``frac(x)`` (at most
    ``1 - 1 / p``), i.e. ``q <= 2``. Ties-up rounding needs the strict
    inequality, i.e. ``q == 1``.
    """
    from fractions import Fraction

    limit = {"round_prefer_floor": 2, "round_prefer_ceil": 1}.get(nearest_mode)
    if limit is None:
        return False
    for value in scales:
        ratio = Fraction(float(value)).limit_denominator(64)
        if ratio <= 0 or float(ratio) != float(value) or ratio.denominator > limit:
            return False
    return True


def _check_upsample_reproducible(
    node: NodeProto, attrs: dict[str, Any], key: str, values: list
) -> tuple[str, dict[str, Any]]:
    """Validate that ``nn.Upsample`` reproduces the ONNX resize exactly.

    :return: ``(torch_mode, extra_kwargs)``.
    :raises ValueError: For attribute combinations Upsample cannot express.
    """
    op = node.op_type
    if op == "Upsample":
        # Upsample-7/9 is Resize with asymmetric coordinates and floor rounding.
        attrs = {**attrs, "coordinate_transformation_mode": "asymmetric", "nearest_mode": "floor"}
    for name, default in (
        ("axes", None),
        ("antialias", 0),
        ("exclude_outside", 0),
        ("keep_aspect_ratio_policy", "stretch"),
    ):
        if attrs.get(name, default) not in (default, [], ()):
            raise ValueError(f"{op} {name}={attrs[name]!r} is not representable by nn.Upsample")
    rank = len(values)
    if rank < 3:
        raise ValueError(f"{op} on a rank-{rank} input is not representable by nn.Upsample")
    if key == "scale_factor" and any(float(v) != 1.0 for v in values[:2]):
        raise ValueError(f"{op} scales {values[:2]} on batch/channel axes are not supported")

    mode = attrs.get("mode", "nearest")
    transform = attrs.get("coordinate_transformation_mode", "half_pixel")
    if mode == "nearest":
        nearest = attrs.get("nearest_mode", "round_prefer_floor")
        if (transform, nearest) == ("asymmetric", "floor"):
            return "nearest", {}
        if (
            transform in _HALF_PIXEL_MODES
            and key == "scale_factor"
            and _half_pixel_nearest_is_floor(values[2:], nearest)
        ):
            return "nearest", {}
        raise ValueError(
            f"{op} nearest with coordinate_transformation_mode={transform!r}, "
            f"nearest_mode={nearest!r} and {key}={values} is not representable by nn.Upsample"
        )
    if mode in ("linear", "cubic"):
        if mode == "cubic" and (rank != 4 or float(attrs.get("cubic_coeff_a", -0.75)) != -0.75):
            raise ValueError(f"{op} cubic is only representable as 2-D bicubic with a=-0.75")
        if transform in _HALF_PIXEL_MODES:
            align_corners = False
        elif transform == "align_corners":
            align_corners = True
        else:
            raise ValueError(
                f"{op} {mode} with coordinate_transformation_mode={transform!r} "
                "is not representable by nn.Upsample"
            )
        torch_mode = "bicubic" if mode == "cubic" else _TORCH_INTERP_MODES[rank]
        return torch_mode, {"align_corners": align_corners}
    raise ValueError(f"{op} mode={mode!r} is not supported")


def _extract_upsample_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX Resize/Upsample attributes to PyTorch Upsample arguments.

    Only attribute combinations that ``nn.Upsample`` reproduces exactly are
    accepted; anything else raises instead of silently resampling differently.

    :param node: ONNX Resize or Upsample node.
    :param initializers: All ONNX initializers.

    :return: PyTorch Upsample constructor arguments
    :raises ValueError: For combinations ``nn.Upsample`` cannot express.
    """
    attrs = extract_onnx_attrs(node, initializers)
    factors = _resize_factors(node, initializers, attrs)
    if factors is None:
        raise ValueError(f"{node.op_type} needs constant scales or sizes to map to nn.Upsample")
    key, values = factors
    mode, extra = _check_upsample_reproducible(node, attrs, key, values)
    spatial = values[2:]
    if key == "size":
        return {"size": tuple(int(v) for v in spatial), "mode": mode, **extra}
    return {"scale_factor": tuple(float(v) for v in spatial), "mode": mode, **extra}


_ONNX_TO_PYTORCH_ARGS: dict[str, Any] = {
    "Conv": _extract_conv_args,
    "ConvTranspose": _extract_convtranspose_args,
    "Gemm": _extract_gemm_args,
    "BatchNormalization": _extract_batchnorm_args,
    "MaxPool": _extract_maxpool_args,
    "AveragePool": _extract_averagepool_args,
    "Dropout": _extract_dropout_args,
    "Relu": lambda node, init: {},  # ONNX uses "Relu" (lowercase u)
    "ReLU": lambda node, init: {},  # Some models use "ReLU" (uppercase U)
    "LeakyRelu": _extract_leakyrelu_args,
    "Elu": _extract_elu_args,
    "Gelu": _extract_gelu_args,
    "Sigmoid": lambda node, init: {},
    "Tanh": lambda node, init: {},
    "Softmax": _extract_softmax_args,
    "Upsample": _extract_upsample_args,
    "Resize": _extract_upsample_args,  # Resize also maps to nn.Upsample
}


def extract_layer_args(
    node: NodeProto,
    initializers: dict[str, TensorProto],
) -> dict[str, Any]:
    """Map ONNX node attributes to PyTorch constructor arguments.

    :param node: ONNX node.
    :param initializers: All ONNX initializers.

    :return: PyTorch layer constructor arguments
    """
    mapping_func = _ONNX_TO_PYTORCH_ARGS.get(node.op_type)

    if mapping_func is None:
        raise ValueError(
            f"Unsupported ONNX operator: {node.op_type}. "
            f"Phase 1 supports: {sorted(_ONNX_TO_PYTORCH_ARGS.keys())}"
        )

    return mapping_func(node, initializers)  # type: ignore[no-any-return]

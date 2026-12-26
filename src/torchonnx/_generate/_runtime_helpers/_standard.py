"""Standard (non-vmap) runtime helpers.

Inlined by the code generator into modules emitted with ``vmap_mode=False``.
These are the simplest correct implementations; they may use ``.item()``
or ``index_put_`` (legal in eager mode, forbidden under ``torch.vmap``).
"""

__docformat__ = "restructuredtext"
__all__ = [
    "bias_gelu",
    "dequantize_linear",
    "dynamic_expand",
    "dynamic_slice",
    "layer_normalization",
    "onnx_arange",
    "quantize_linear",
    "scatter_nd",
]

import numpy as np
import torch


def onnx_arange(start, limit, delta, *, dtype, device):
    """Match ONNX Range length and per-step rounding for scalar inputs."""
    if not dtype.is_floating_point:
        if (delta > 0 and start >= limit) or (delta < 0 and start <= limit):
            return torch.empty(0, dtype=dtype, device=device)
        return torch.arange(start, limit, delta, dtype=dtype, device=device)

    # Range is non-differentiable. The CPU oracle computes the count in
    # double precision, then rounds every addition to the input precision.
    start, limit, delta = (
        float(x.detach()) if isinstance(x, torch.Tensor) else float(x)
        for x in (start, limit, delta)
    )
    if delta == 0:
        raise RuntimeError("Range step must be nonzero")
    count = max(0, int(np.ceil((limit - start) / delta)))
    values = np.full(count, delta, dtype=np.dtype(str(dtype).removeprefix("torch.")))
    values[:1] = start
    np.add.accumulate(values, out=values)
    return torch.from_numpy(values).to(device=device)


def bias_gelu(data, bias):
    """Apply the Microsoft BiasGelu fusion with exact GELU semantics."""
    return torch.nn.functional.gelu(data + bias)


def layer_normalization(data, weight, bias=None, axis=-1, epsilon=1e-5, simplified=False):
    """Apply LayerNormalization or its RMS-only simplified form."""
    normalized_axis = axis if axis >= 0 else axis + data.ndim
    if normalized_axis < 0 or normalized_axis >= data.ndim:
        raise ValueError(f"LayerNormalization axis {axis} is invalid for rank {data.ndim}")
    normalized_shape = tuple(data.shape[normalized_axis:])
    if tuple(weight.shape) != normalized_shape:
        raise ValueError(
            "LayerNormalization weight shape must match the normalized data dimensions"
        )
    if bias is not None and tuple(bias.shape) != normalized_shape:
        raise ValueError("LayerNormalization bias shape must match the normalized data dimensions")

    dimensions = tuple(range(normalized_axis, data.ndim))
    centered = data if simplified else data - data.mean(dim=dimensions, keepdim=True)
    variance = (centered * centered).mean(dim=dimensions, keepdim=True)
    result = centered * torch.rsqrt(variance + epsilon) * weight
    return result if bias is None else result + bias


def quantize_linear(data, scale, zero_point=None, axis=1):
    """Apply ONNX QuantizeLinear with scalar or per-axis parameters."""

    def reshape_parameter(parameter):
        if parameter.numel() == 1:
            return parameter.reshape(())
        if parameter.ndim != 1:
            raise ValueError("QuantizeLinear scale and zero_point must be scalar or 1-D")
        normalized_axis = axis if axis >= 0 else axis + data.ndim
        if normalized_axis < 0 or normalized_axis >= data.ndim:
            raise ValueError(f"QuantizeLinear axis {axis} is invalid for rank {data.ndim}")
        if parameter.shape[0] != data.shape[normalized_axis]:
            raise ValueError(
                "QuantizeLinear per-axis parameter length does not match the data dimension"
            )
        shape = [1] * data.ndim
        shape[normalized_axis] = parameter.shape[0]
        return parameter.reshape(shape)

    scale = reshape_parameter(scale).to(device=data.device)
    if zero_point is None:
        output_dtype = torch.uint8
        zero = torch.zeros((), device=data.device, dtype=scale.dtype)
    else:
        if zero_point.dtype.is_floating_point:
            raise ValueError("QuantizeLinear zero_point must have an integer dtype")
        output_dtype = zero_point.dtype
        zero = reshape_parameter(zero_point).to(device=data.device, dtype=scale.dtype)
    qinfo = torch.iinfo(output_dtype)
    quantized = torch.clamp(torch.round(data / scale) + zero, min=qinfo.min, max=qinfo.max)
    return quantized.to(dtype=output_dtype)


def dequantize_linear(data, scale, zero_point=None, axis=1):
    """Apply ONNX DequantizeLinear with scalar or per-axis parameters."""

    def reshape_parameter(parameter):
        if parameter.numel() == 1:
            return parameter.reshape(())
        if parameter.ndim != 1:
            raise ValueError("DequantizeLinear scale and zero_point must be scalar or 1-D")
        normalized_axis = axis if axis >= 0 else axis + data.ndim
        if normalized_axis < 0 or normalized_axis >= data.ndim:
            raise ValueError(f"DequantizeLinear axis {axis} is invalid for rank {data.ndim}")
        if parameter.shape[0] != data.shape[normalized_axis]:
            raise ValueError(
                "DequantizeLinear per-axis parameter length does not match the data dimension"
            )
        shape = [1] * data.ndim
        shape[normalized_axis] = parameter.shape[0]
        return parameter.reshape(shape)

    scale = reshape_parameter(scale).to(device=data.device)
    data = data.to(dtype=scale.dtype)
    if zero_point is None:
        zero = torch.zeros((), device=data.device, dtype=scale.dtype)
    else:
        zero = reshape_parameter(zero_point).to(device=data.device, dtype=scale.dtype)
    return (data - zero) * scale


def dynamic_slice(data, starts, ends, axes=None, steps=None):
    """Dynamic slice helper for ONNX Slice operation (Slice-13 clamping)."""

    def _ints(values):
        return [int(v) for v in torch.as_tensor(values).reshape(-1).tolist()]

    starts, ends = _ints(starts), _ints(ends)
    axes = list(range(len(starts))) if axes is None else _ints(axes)
    steps = [1] * len(starts) if steps is None else _ints(steps)

    result = data
    for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
        axis = axis + data.ndim if axis < 0 else axis
        dim = result.shape[axis]
        if step == 0:
            raise ValueError("Slice step must be non-zero")
        start = start + dim if start < 0 else start
        end = end + dim if end < 0 else end
        if step > 0:
            start, end = min(max(start, 0), dim), min(max(end, 0), dim)
        else:
            start, end = min(max(start, 0), dim - 1), min(max(end, -1), dim - 1)
        index = torch.arange(start, end, step, device=data.device)
        result = result.index_select(axis, index)
    return result


def scatter_nd(data, indices, updates, reduction="none"):
    """Apply ONNX ScatterND using tensor-based indexing."""
    result = data.clone()
    indices = indices.to(torch.long)
    dim_sizes = torch.as_tensor(data.shape[: indices.shape[-1]], device=data.device)
    indices = torch.where(indices < 0, indices + dim_sizes, indices)
    updates = updates.to(result.dtype)
    idx_tuple = tuple(indices[..., i] for i in range(indices.shape[-1]))

    if reduction == "none":
        result.index_put_(idx_tuple, updates)
    elif reduction == "add":
        result.index_put_(idx_tuple, updates, accumulate=True)
    else:
        raise NotImplementedError(f"Unsupported reduction: {reduction}")

    return result


def dynamic_expand(data, target_shape):
    """Apply ONNX Expand while accepting a runtime target shape."""
    if isinstance(target_shape, torch.Tensor):
        target_shape = target_shape.to(torch.int64).tolist()
    target_shape = [int(x) for x in target_shape]

    if data.ndim > len(target_shape):
        new_shape = tuple(int(s) for s in data.shape[data.ndim - len(target_shape) :])
        data = data.reshape(new_shape)

    converted_shape = []
    for i in range(len(target_shape)):
        if i < len(target_shape) - data.ndim:
            converted_shape.append(int(target_shape[i]))
        else:
            data_idx = i - (len(target_shape) - data.ndim)
            if target_shape[i] == 1 and data.shape[data_idx] != 1:
                converted_shape.append(-1)
            else:
                converted_shape.append(int(target_shape[i]))

    return data.expand(converted_shape)

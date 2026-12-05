"""OPERATION handlers for code generation.

Handlers for functional operations (OPERATION class).
Generate code like: x2 = x0.reshape(...), x3 = F.pad(x1, ...), etc.

Shared utilities (``_get_input_code_names``, ``_format_args_with_inputs``,
``INT64_MAX``, ...) live in ``_operations_utils.py``; this module
re-imports them so existing call sites and test imports keep working
unchanged.
"""

__docformat__ = "restructuredtext"
__all__ = ["register_operation_handlers"]

from torchonnx._analyze import (
    AbsentInputInfo,
    ConstantInfo,
    ParameterInfo,
    SemanticLayerIR,
    VariableInfo,
)
from torchonnx._generate._context import _get_ctx
from torchonnx._generate._handlers._operations_utils import (
    INT64_MAX,
    _can_infer_reshape_statically,
    _compute_inferred_dim,
    _format_args_with_inputs,
    _format_unsqueeze_expression,
    _get_input_code_name_selective,
    _get_input_code_names,
    _require_min_inputs,
)
from torchonnx._generate._handlers._registry import register_handler
from torchonnx._generate._utils import format_argument


def _prepare_concat_inputs(
    layer: SemanticLayerIR,
) -> tuple[list[str], int]:
    """Prepare inputs for concat operation, handling constant batch expansion.

    Processes all layer inputs (constants, parameters, variables) and:
    - Marks parameters and constants as used in code generation context
    - Expands constants with batch dim = 1 when concatenating on non-batch axes
    - Returns list of input code strings and the concat axis

    :param layer: Semantic layer IR.

    :return: Tuple of (input_codes: list[str], concat_axis: int)
    """
    ctx = _get_ctx()

    # Get axis argument
    axis_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "axis"), None)
    axis_value = int(axis_arg.value) if axis_arg else 0

    # Find a variable input to get batch size from (for expanding constants)
    # Only needed when concatenating on non-batch dimension
    batch_size_source = None
    if axis_value != 0:
        for inp in layer.inputs:
            if isinstance(inp, VariableInfo):
                batch_size_source = inp.code_name
                break

    inputs = []
    for inp in layer.inputs:
        if isinstance(inp, ConstantInfo):
            # Always use buffer reference for constants
            ctx.mark_constant_used(inp.code_name)
            const_code = f"self.{inp.code_name}"

            # Check if constant needs batch expansion
            # Conditions: axis != 0, constant has shape[0] == 1, and we have a variable input
            if (
                axis_value != 0
                and batch_size_source
                and inp.shape
                and len(inp.shape) > 0
                and inp.shape[0] == 1
            ):
                # Expand constant to match batch size
                # Use -1 for all dimensions except batch (dim 0)
                expand_dims = [-1] * len(inp.shape)
                expand_dims_str = ", ".join(str(d) for d in expand_dims)
                # Skip first "-1, " to start from dim 1
                dims_part = expand_dims_str[4:]
                const_code = f"{const_code}.expand({batch_size_source}.shape[0], {dims_part})"
            inputs.append(const_code)
        elif isinstance(inp, ParameterInfo):
            # Parameters always use buffer reference
            ctx.mark_parameter_used(inp.code_name)
            inputs.append(f"self.{inp.code_name}")
        else:
            # Variables use code name directly
            inputs.append(inp.code_name)

    return inputs, axis_value


def _is_absent_input(input_info) -> bool:
    """Return whether a semantic input represents an omitted optional slot."""
    return input_info is None or isinstance(input_info, AbsentInputInfo)


def _convert_onnx_pads_to_torch(
    pads: list[int], axes: list[int] | None, input_rank: int | None
) -> list[int]:
    """Convert ONNX Pad ordering, expanding an optional axes subset."""
    if len(pads) % 2:
        raise ValueError(f"Pad expects an even pads length, got {len(pads)}")

    half = len(pads) // 2
    begins = pads[:half]
    ends = pads[half:]
    if axes is None:
        return [
            value for pair in zip(reversed(begins), reversed(ends), strict=True) for value in pair
        ]

    if input_rank is None:
        raise ValueError("Pad with axes requires a statically known input rank")
    if len(axes) != half:
        raise ValueError(
            f"Pad expects one begin/end pair per axis, got {half} pair(s) for {len(axes)} axis/axes"
        )

    normalized_axes = [axis + input_rank if axis < 0 else axis for axis in axes]
    if any(axis < 0 or axis >= input_rank for axis in normalized_axes):
        raise ValueError(f"Pad axes {axes} are invalid for input rank {input_rank}")
    if len(set(normalized_axes)) != len(normalized_axes):
        raise ValueError(f"Pad axes must be unique, got {axes}")

    full_begins = [0] * input_rank
    full_ends = [0] * input_rank
    for axis, begin, end in zip(normalized_axes, begins, ends, strict=True):
        full_begins[axis] = begin
        full_ends[axis] = end
    return [
        value
        for pair in zip(reversed(full_begins), reversed(full_ends), strict=True)
        for value in pair
    ]


def _handle_concat(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle concat operation.

        All constants use buffer references (cached in __init__) for performance
        and proper device management.
        Generates: output = torch.cat([x0, x1, ...], dim=...)

        When concatenating on a non-batch dimension (axis != 0), constants with
        batch dimension = 1 need to be expanded to match the dynamic batch size
        of variable inputs.

    :param layer: Semantic layer IR.
    :param layer_name_mapping: Mapping from ONNX layer name to clean Python name (unused).

    :return: Generated code line
    """
    output = layer.outputs[0].code_name
    input_codes, axis_value = _prepare_concat_inputs(layer)
    axis = format_argument(axis_value)

    inputs_list = f"[{', '.join(input_codes)}]"
    return f"{output} = torch.cat({inputs_list}, dim={axis})"


def _handle_pad(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle F.pad operation.

    ONNX Pad inputs: data, pads, [constant_value], [axes]
    PyTorch F.pad: input, pad, mode='constant', value=0

    ONNX pads format: [x1_begin, x2_begin, ..., x1_end, x2_end, ...]
    PyTorch pad format: [last_dim_start, last_dim_end, ..., first_dim_start, first_dim_end]
    Conversion: split into begins/ends, reverse, interleave

    When pads is a constant, preprocess to Python literal for cleaner code.
    When pads or value is runtime AND ``vmap_mode=True``, we raise at codegen
    time. The runtime path needs ``.tolist()`` / ``.item()`` which silently
    break ``torch.vmap`` and ``torch.compile``; the caller asked for a
    vmap-safe module, so pretending the runtime branch is safe would land a
    silent regression on the verification sweep.

    :param layer: Semantic layer IR.

    :return: Generated code line.
    :raises ValueError: If ``vmap_mode=True`` and pads or value is runtime.
    """
    output = layer.outputs[0].code_name

    _require_min_inputs(layer, 2, "Pad")

    data_input = layer.inputs[0]
    if _is_absent_input(data_input):
        raise ValueError("Pad data input cannot be absent")
    data = _get_input_code_name_selective(data_input)
    pads_input = layer.inputs[1]
    if _is_absent_input(pads_input):
        raise ValueError("Pad pads input cannot be absent")
    pads_code = (
        None if isinstance(pads_input, ConstantInfo) else _get_input_code_name_selective(pads_input)
    )
    value_input = layer.inputs[2] if len(layer.inputs) >= 3 else None
    axes_input = layer.inputs[3] if len(layer.inputs) >= 4 else None

    value_present = not _is_absent_input(value_input)
    axes_present = not _is_absent_input(axes_input)
    if axes_present and not isinstance(axes_input, ConstantInfo):
        raise ValueError("Pad with runtime axes is not supported")

    axes: list[int] | None = None
    if isinstance(axes_input, ConstantInfo):
        raw_axes = axes_input.data.tolist()
        axes = raw_axes if isinstance(raw_axes, list) else [raw_axes]
        axes = [int(axis) for axis in axes]

    input_rank = len(data_input.shape) if data_input.shape is not None else None
    value_code = None
    if value_present and not isinstance(value_input, ConstantInfo):
        assert value_input is not None
        value_code = _get_input_code_name_selective(value_input)

    # Get mode from arguments
    mode_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "mode"), None)
    mode = format_argument(mode_arg.value) if mode_arg and mode_arg.value else "'constant'"

    runtime_pads = not isinstance(pads_input, ConstantInfo)
    runtime_value = bool(
        value_present
        and not (isinstance(value_input, ConstantInfo) and value_input.data.numel() == 1)
    )
    ctx = _get_ctx()
    if ctx.vmap_mode and (runtime_pads or runtime_value):
        problem = "pads" if runtime_pads else "value"
        raise ValueError(
            f"Pad layer {layer.name!r}: vmap_mode=True but {problem} is runtime, "
            "which forces .tolist() / .item() and silently breaks torch.vmap "
            "and torch.compile. Provide a constant pads/value or call "
            "convert(vmap_mode=False) for this model."
        )

    # Check if pads is a constant - if so, convert to Python literal
    if isinstance(pads_input, ConstantInfo):
        raw_pads = pads_input.data.tolist()
        pads_data = raw_pads if isinstance(raw_pads, list) else [raw_pads]
        pytorch_pads = _convert_onnx_pads_to_torch(
            [int(pad) for pad in pads_data], axes, input_rank
        )
        if mode != "'constant'":
            pytorch_pads = _trim_non_constant_pads(pytorch_pads, input_rank, mode)
        pads_str = str(pytorch_pads)
    else:
        # Runtime pads - need dynamic conversion
        assert pads_code is not None
        if mode != "'constant'":
            raise ValueError(f"Pad mode {mode} needs constant pads")
        if axes is None:
            pads_str = (
                f"(lambda p: [v for pair in zip(p[:len(p)//2][::-1], "
                f"p[len(p)//2:][::-1]) for v in pair])({pads_code}.tolist())"
            )
        else:
            if input_rank is None:
                raise ValueError("Pad with axes requires a statically known input rank")
            normalized_axes = [axis + input_rank if axis < 0 else axis for axis in axes]
            index_by_axis = {axis: index for index, axis in enumerate(normalized_axes)}
            entries = []
            for axis in reversed(range(input_rank)):
                if axis in index_by_axis:
                    index = index_by_axis[axis]
                    entries.extend([f"p[{index}]", f"p[{len(axes) + index}]"])
                else:
                    entries.extend(["0", "0"])
            pads_str = f"(lambda p: [{', '.join(entries)}])({pads_code}.tolist())"

    # Build argument list
    args_parts = [data, pads_str]
    args_parts.append(f"mode={mode}")

    # Handle value - check if it's a constant scalar
    if value_present:
        if isinstance(value_input, ConstantInfo) and value_input.data.numel() == 1:
            # Constant scalar - use Python literal
            value_literal = format_argument(value_input.data.item())
            args_parts.append(f"value={value_literal}")
        else:
            # Runtime value
            assert value_code is not None
            args_parts.append(f"value={value_code}.item()")

    args_str = ", ".join(args_parts)
    return f"{output} = F.pad({args_str})"


def _trim_non_constant_pads(pads: list[int], input_rank: int | None, mode: str) -> list[int]:
    """Drop leading-axis zero pairs that torch's non-constant F.pad rejects.

    ``pads`` is in torch order (last axis first). Reflect / replicate /
    circular padding pads the trailing ``rank - 2`` axes (or ``rank - 1``
    for an unbatched input), at most three, and never crops; torch reads
    the padded rank from ``len(pads)``.
    """
    pads = list(pads)
    while len(pads) >= 2 and pads[-2:] == [0, 0]:
        pads = pads[:-2]
    if any(pad < 0 for pad in pads):
        raise ValueError(f"Pad mode {mode} with negative pads is not supported")
    if input_rank is None:
        return pads
    if len(pads) // 2 > min(input_rank - 1, 3):
        raise ValueError(f"Pad mode {mode} cannot pad {len(pads) // 2} of {input_rank} axes")
    # torch infers the padded rank from len(pads): pad up to the batched form.
    batched_pairs = input_rank - 2
    if len(pads) // 2 < batched_pairs:
        if batched_pairs > 3:
            raise ValueError(f"Pad mode {mode} is not supported on a rank-{input_rank} input")
        pads += [0, 0] * (batched_pairs - len(pads) // 2)
    return pads


def _format_bound_arg(bound_name: str, bound_input, both_bounds_constant: bool) -> str | None:
    """Format a clamp bound argument (min or max).

    :param bound_name: Name of bound ('min' or 'max').
    :param bound_input: Input tensor info.
    :param both_bounds_constant: Whether both min and max are constant.

    :return: Formatted argument string or None
    """
    if _is_absent_input(bound_input):
        return None

    if both_bounds_constant and isinstance(bound_input, ConstantInfo):
        value = bound_input.data.item()
        if isinstance(value, (int, bool)) or (isinstance(value, float) and value.is_integer()):
            return f"{bound_name}={int(value)}"
        return f"{bound_name}={value}"

    code = _get_input_code_name_selective(bound_input)
    return f"{bound_name}={code}"


def _handle_clip(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle torch.clamp operation.

        Uses literals for constant min/max values when BOTH are constants.
        This ensures type consistency (PyTorch doesn't allow mixing scalar and tensor bounds).

    :param layer: Semantic layer IR.
    :param layer_name_mapping: Mapping from ONNX layer name to clean Python name.

    :return: Generated code line
    """
    output = layer.outputs[0].code_name

    # Process data input
    data_input = layer.inputs[0]
    if _is_absent_input(data_input):
        raise ValueError("Clip data input cannot be absent")
    if isinstance(data_input, (ParameterInfo, ConstantInfo)):
        ctx = _get_ctx()
        if isinstance(data_input, ConstantInfo):
            ctx.mark_constant_used(data_input.code_name)
        else:
            ctx.mark_parameter_used(data_input.code_name)
        data_code = f"self.{data_input.code_name}"
    else:
        data_code = data_input.code_name

    args_parts = [data_code]

    # Get min/max inputs
    min_input = layer.inputs[1] if len(layer.inputs) > 1 else None
    max_input = layer.inputs[2] if len(layer.inputs) > 2 else None

    # Check if both bounds are constant
    both_bounds_constant = (
        _is_absent_input(min_input) or isinstance(min_input, ConstantInfo)
    ) and (_is_absent_input(max_input) or isinstance(max_input, ConstantInfo))

    # Add formatted bound arguments
    min_arg = _format_bound_arg("min", min_input, both_bounds_constant)
    if min_arg:
        args_parts.append(min_arg)

    max_arg = _format_bound_arg("max", max_input, both_bounds_constant)
    if max_arg:
        args_parts.append(max_arg)

    # Add any additional keyword arguments from layer.arguments
    for arg in layer.arguments:
        if arg.pytorch_name and arg.value is not None:
            formatted_value = format_argument(arg.value)
            args_parts.append(f"{arg.pytorch_name}={formatted_value}")

    args_str = ", ".join(args_parts)
    return f"{output} = torch.clamp({args_str})"


def _handle_gather(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle gather operation.

        ONNX Gather: data[indices] along axis
        Uses ``torch.select`` for scalar constant indices, otherwise index_select.

    :param layer: Semantic layer IR.
    :param layer_name_mapping: Mapping from ONNX layer name to clean Python name.

    :return: Generated code line
    """
    output = layer.outputs[0].code_name

    _require_min_inputs(layer, 2, "Gather")

    # Process data input (always use buffer reference if needed)
    data = _get_input_code_name_selective(layer.inputs[0])
    indices_input = layer.inputs[1]

    # Get axis argument
    axis_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "axis"), None)
    axis_value = int(axis_arg.value) if axis_arg else 0
    data_info = layer.inputs[0]
    data_shape = data_info.shape if isinstance(data_info, VariableInfo) else None
    if axis_value >= 0:
        axis = str(axis_value)
    elif data_shape is not None:
        axis = str(axis_value + len(data_shape))
    else:
        # Unknown rank: normalize at runtime so shape slicing stays correct.
        axis = f"({axis_value} % {data}.dim())"

    # Check if indices is a constant - use literals only for small indices (<=10 elements)
    if isinstance(indices_input, ConstantInfo):
        indices_data = indices_input.data

        if indices_data.ndim == 0:
            # A rank-zero ONNX index removes the selected data axis. A length-one
            # vector must instead preserve that axis, even though both contain one
            # element. ``torch.select`` handles negative indices and raises on an
            # out-of-range one, like ONNX Runtime.
            return f"{output} = torch.select({data}, {axis_value}, {int(indices_data.item())})"
        # All indices use buffer reference for device control and performance
        # (avoid creating tensors on every forward pass). Multi-dim ONNX
        # Gather requires the post-index_select tensor to be reshaped from
        # ``data.shape[:axis] + (indices.numel(),) + data.shape[axis+1:]`` to
        # ``data.shape[:axis] + indices.shape + data.shape[axis+1:]``.
        # For scalar / 1-D constant indices ``index_select`` already returns
        # the right shape; for K>=2 constant indices we emit the reshape
        # explicitly because the indices shape is known at codegen time.
        indices_code = _get_input_code_name_selective(indices_input)
        indices_shape = tuple(indices_data.shape)
        flat = f"{indices_code}.reshape(-1).long()"
        if bool((indices_data < 0).any()):
            flat = _wrap_negative_indices(flat, data, axis)
        select_expr = f"{data}.index_select({axis_value}, {flat})"
        if len(indices_shape) >= 2:
            reshape_expr = f"*{data}.shape[:{axis}], *{indices_shape}, *{data}.shape[{axis} + 1:]"
            return f"{output} = {select_expr}.reshape({reshape_expr})"
        return f"{output} = {select_expr}"

    # Runtime indices - need dynamic handling (mark as used). The unified
    # ``.reshape(*data.shape[:axis], *indices.shape, *data.shape[axis+1:])``
    # form correctly covers all three ONNX Gather index ranks at runtime:
    #   - scalar indices (.dim() == 0): indices.shape == (), so the reshape
    #     drops axis from the output -- equivalent to ``.squeeze(axis)``;
    #   - 1-D indices: indices.shape == (n,), so the reshape is a no-op;
    #   - K-D indices (K >= 2): the reshape restores the indices.shape
    #     dimensions that index_select otherwise flattened away.
    # Negative runtime indices count from the end, as in ONNX.
    indices_code = _get_input_code_name_selective(indices_input)
    flat = _wrap_negative_indices(f"{indices_code}.reshape(-1).long()", data, axis)
    return (
        f"{output} = {data}.index_select({axis_value}, {flat})"
        f".reshape("
        f"*{data}.shape[:{axis}], *{indices_code}.shape, *{data}.shape[{axis} + 1:]"
        f")"
    )


def _wrap_negative_indices(flat: str, data: str, axis: str) -> str:
    """Return an expression adding the axis extent to negative indices.

    Out-of-range indices are left as they are so ``index_select`` raises,
    matching ONNX Runtime instead of silently wrapping them.
    """
    return f"(lambda i: torch.where(i < 0, i + {data}.shape[{axis}], i))({flat})"


def _handle_constant_of_shape(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle ConstantOfShape operation.

        Creates a tensor of given shape filled with a constant value.

    :param layer: Semantic layer IR.
    :param layer_name_mapping: Mapping from ONNX layer name to clean Python name.

    :return: Generated code line
    """
    output = layer.outputs[0].code_name

    # Get value argument and determine dtype
    value_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "value"), None)
    dtype_str = ""
    if value_arg:
        val = value_arg.value
        # Extract dtype from numpy array if available
        if hasattr(val, "dtype"):
            # Use string comparison for dtype mapping
            dtype_name = str(val.dtype)
            dtype_map = {
                "float16": "torch.float16",
                "float32": "torch.float32",
                "float64": "torch.float64",
                "int8": "torch.int8",
                "int16": "torch.int16",
                "int32": "torch.int32",
                "int64": "torch.int64",
                "uint8": "torch.uint8",
                "bool": "torch.bool",
                "bfloat16": "torch.bfloat16",
            }
            if dtype_name in dtype_map:
                dtype_str = f", dtype={dtype_map[dtype_name]}"
            # Extract scalar value from array
            value = format_argument(float(val.flatten()[0]))
        else:
            value = format_argument(val)
    else:
        value = "0.0"

    # Process shape input
    shape_input = layer.inputs[0]

    # Get device from first forward input
    ctx = _get_ctx()
    device_expr = f"{ctx.first_input_name}.device" if ctx.first_input_name else "'cpu'"

    if isinstance(shape_input, ConstantInfo):
        # Use literal shape (don't mark as used)
        shape_data = shape_input.data.tolist()
        if isinstance(shape_data, list):
            shape_literal = tuple(shape_data)
        else:
            shape_literal = (shape_data,)
        return f"{output} = torch.full({shape_literal}, {value}{dtype_str}, device={device_expr})"
    # Dynamic shape (mark as used)
    shape_code = _get_input_code_name_selective(shape_input)
    return f"{output} = torch.full({shape_code}.tolist(), {value}{dtype_str}, device={device_expr})"


def _handle_arange(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle Range/arange operation.

        Uses literals for constant arguments to avoid buffer initialization.
        Creates arange on the same device as the model.

    :param layer: Semantic layer IR.
    :param layer_name_mapping: Mapping from ONNX layer name to clean Python name.

    :return: Generated code line
    """
    output = layer.outputs[0].code_name

    # Extract literal values for constants (don't mark as used)
    args = []
    has_runtime_value = False
    runtime_arg = None

    for inp in layer.inputs:
        if isinstance(inp, ConstantInfo):
            # Use literal value directly (don't mark as used)
            value = inp.data.item()
            # Format as int or float appropriately
            if isinstance(value, (int, bool)) or (isinstance(value, float) and value.is_integer()):
                args.append(str(int(value)))
            else:
                args.append(str(value))
        else:
            # Runtime value (mark as used if parameter)
            runtime_arg = _get_input_code_name_selective(inp)
            assert runtime_arg is not None
            args.append(runtime_arg)
            has_runtime_value = True

    # Add device parameter: use runtime value's device if available, else first input's device
    if has_runtime_value and runtime_arg:
        device_expr = f", device={runtime_arg}.device"
    else:
        ctx = _get_ctx()
        device_name = f"{ctx.first_input_name}.device" if ctx.first_input_name else "'cpu'"
        device_expr = f", device={device_name}"

    if len(args) >= 3:
        return f"{output} = torch.arange({args[0]}, {args[1]}, {args[2]}{device_expr})"
    if len(args) == 2:
        return f"{output} = torch.arange({args[0]}, {args[1]}{device_expr})"
    return f"{output} = torch.arange({args[0]}{device_expr})"


def _as_list(values) -> list:
    """Return ``values`` (a scalar or list from ``Tensor.tolist``) as a list."""
    return values if isinstance(values, list) else [values]


def _onnx_slice_indices(dim: int, start: int, end: int, step: int) -> range:
    """Return the indices ONNX Slice selects on one axis of extent ``dim``.

    Negative starts/ends count from the end; positive steps clamp both into
    ``[0, dim]``, negative steps clamp ``start`` into ``[0, dim - 1]`` and
    ``end`` into ``[-1, dim - 1]`` (ONNX Slice-13).
    """
    if step == 0:
        raise ValueError("Slice step must be non-zero")
    start = start + dim if start < 0 else start
    end = end + dim if end < 0 else end
    if step > 0:
        start, end = min(max(start, 0), dim), min(max(end, 0), dim)
    else:
        start, end = min(max(start, 0), dim - 1), min(max(end, -1), dim - 1)
    return range(start, end, step)


def _generate_literal_slice(
    data: str,
    starts: list,
    ends: list,
    axes: list,
    steps: list,
    output: str,
    data_shape: tuple | None = None,
) -> str:
    """Generate Python literal slicing code.

    Positive steps map to Python slices, whose clamping matches ONNX. A
    negative step needs the static axis extent: the selected indices are
    sliced in increasing order and the axis is flipped afterwards.

    :param data: Data variable name.
    :param starts: Start indices.
    :param ends: End indices.
    :param axes: Axes to slice (negative axes count from the last).
    :param steps: Step sizes.
    :param output: Output variable name.
    :param data_shape: Static data shape, if known.

    :return: Generated code
    :raises ValueError: When the slice needs a rank or extent that is unknown.
    """
    rank = len(data_shape) if data_shape is not None else None
    if rank is not None:
        axes = [axis + rank if axis < 0 else axis for axis in axes]
    elif any(axis < 0 for axis in axes) and not all(axis < 0 for axis in axes):
        raise ValueError("Slice with mixed-sign axes needs a static input rank")

    slice_parts: dict[int, str] = {}
    flips: list[int] = []
    for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
        if step > 0:
            if end != INT64_MAX:
                text = f"{start}:{end}"
            else:
                text = ("" if start == 0 else f"{start}") + ":"
            slice_parts[axis] = text if step == 1 else f"{text}:{step}"
            continue
        dim = data_shape[axis] if data_shape is not None else None
        if not isinstance(dim, int) or dim < 0:
            raise ValueError("Slice with a negative step needs a static axis extent")
        picked = _onnx_slice_indices(dim, start, end, step)
        if len(picked) == 0:
            slice_parts[axis] = "0:0"
            continue
        low, high = picked[-1], picked[0]
        slice_parts[axis] = f"{low}:{high + 1}" + ("" if step == -1 else f":{-step}")
        flips.append(axis)

    if all(axis < 0 for axis in slice_parts):
        # Unknown rank, negative axes only: index from the end.
        width = -min(slice_parts) if slice_parts else 0
        parts = ["..."] + [slice_parts.get(-width + k, ":") for k in range(width)]
    else:
        parts = [slice_parts.get(axis, ":") for axis in range(max(slice_parts) + 1)]
    expression = f"{data}[{', '.join(parts)}]"
    if flips:
        expression = f"{expression}.flip({tuple(sorted(flips))})"
    return f"{output} = {expression}"


def _encode_slice_input(input_val, default: str) -> str:
    """Encode a slice input (constant or variable) as code.

    :param input_val: Input value (ConstantInfo, VariableInfo, or None).
    :param default: Default value if input is None.

    :return: Code representation
    """
    if _is_absent_input(input_val):
        return default
    if isinstance(input_val, ConstantInfo):
        return str(input_val.data.tolist())

    code_val = _get_input_code_name_selective(input_val)
    assert code_val is not None
    return code_val


def _handle_slice(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle Slice operation.

        ONNX Slice: data[starts:ends:steps] along axes
        When all slice parameters are constants, generates Python literal slicing.
        When axes/steps are constant but starts/ends are dynamic, uses torch.narrow.
        Otherwise uses dynamic_slice helper for runtime slicing.

    :param layer: Semantic layer IR.
    :param layer_name_mapping: Mapping from ONNX layer name to clean Python name.

    :return: Generated code line
    """
    output = layer.outputs[0].code_name

    # ONNX Slice inputs: data, starts, ends, [axes], [steps]
    if len(layer.inputs) < 3:
        data = _get_input_code_name_selective(layer.inputs[0])
        return f"{output} = {data}"

    data_val = _get_input_code_name_selective(layer.inputs[0])
    assert data_val is not None
    data = data_val
    starts_input = layer.inputs[1]
    ends_input = layer.inputs[2]
    axes_input = layer.inputs[3] if len(layer.inputs) > 3 else None
    steps_input = layer.inputs[4] if len(layer.inputs) > 4 else None

    # Check if all parameters are constants
    all_constants = (
        isinstance(starts_input, ConstantInfo)
        and isinstance(ends_input, ConstantInfo)
        and (_is_absent_input(axes_input) or isinstance(axes_input, ConstantInfo))
        and (_is_absent_input(steps_input) or isinstance(steps_input, ConstantInfo))
    )

    if all_constants:
        assert isinstance(starts_input, ConstantInfo)
        assert isinstance(ends_input, ConstantInfo)
        starts = starts_input.data.tolist()
        ends = ends_input.data.tolist()
        axes = (
            axes_input.data.tolist()
            if axes_input and isinstance(axes_input, ConstantInfo)
            else list(range(len(starts)))
        )
        steps = (
            steps_input.data.tolist()
            if steps_input and isinstance(steps_input, ConstantInfo)
            else [1] * len(starts)
        )
        data_info = layer.inputs[0]
        data_shape = data_info.shape if isinstance(data_info, VariableInfo) else None
        return _generate_literal_slice(
            data,
            _as_list(starts),
            _as_list(ends),
            _as_list(axes),
            _as_list(steps),
            output,
            data_shape,
        )

    # Fall back to dynamic_slice helper
    ctx = _get_ctx()
    ctx.needs_dynamic_slice = True

    starts_code = _encode_slice_input(starts_input, "None")
    ends_code = _encode_slice_input(ends_input, "None")
    axes_code = _encode_slice_input(axes_input, "None")
    steps_code = _encode_slice_input(steps_input, "None")

    # In vmap mode, dynamic_slice returns (result, valid_flag) tuple. The valid
    # flag is recorded per-output on the ctx so a directly downstream ScatterND
    # can consume the matching producer's flag (see _handle_scatter_nd). The
    # earlier design multiplied every slice's validity into a single
    # _slice_valid global, which corrupted every later scatter as soon as any
    # one slice went out of bounds.
    if ctx.vmap_mode:
        slice_lengths = ctx.get_slice_lengths(layer.name)
        slice_lengths_code = str(slice_lengths) if slice_lengths else "None"
        valid_var = f"{output}_valid"
        ctx.slice_valid_var_by_output[output] = valid_var
        fn_args = (
            f"{data}, {starts_code}, {ends_code}, {axes_code}, {steps_code}, {slice_lengths_code}"
        )
        return f"{output}, {valid_var} = dynamic_slice({fn_args})"

    slice_args = f"{data}, {starts_code}, {ends_code}, {axes_code}, {steps_code}"
    return f"{output} = dynamic_slice({slice_args})"


def _handle_cast(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle Cast operation.

    :param layer: Semantic layer IR.

    :return: Generated code line
    """
    inputs = _get_input_code_names(layer)
    output = layer.outputs[0].code_name

    # Get to argument (ONNX data type)
    to_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "to"), None)

    # Map ONNX types to PyTorch dtypes
    onnx_to_torch_dtype = {
        1: "torch.float32",
        2: "torch.uint8",
        3: "torch.int8",
        5: "torch.int16",
        6: "torch.int32",
        7: "torch.int64",
        9: "torch.bool",
        10: "torch.float16",
        11: "torch.float64",
        16: "torch.bfloat16",
    }

    if to_arg:
        dtype = onnx_to_torch_dtype.get(to_arg.value)
        if dtype is None:
            raise ValueError(
                f"Cast to ONNX dtype {to_arg.value} is not supported; "
                f"no PyTorch equivalent available (type 4=uint16, 8=string, "
                f"12=uint32, 13=uint64, 14=complex64, 15=complex128)"
            )
        return f"{output} = {inputs[0]}.to({dtype})"
    return f"{output} = {inputs[0]}"


def _handle_shape(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle Shape operation.

    ONNX Shape returns int64 tensor on the same device as the input.

    :param layer: Semantic layer IR.

    :return: Generated code line
    """
    inputs = _get_input_code_names(layer)
    output = layer.outputs[0].code_name
    args = {arg.pytorch_name: arg.value for arg in layer.arguments}
    # ONNX clamps start/end into [0, rank] after adding rank to negatives,
    # exactly like Python tuple slicing.
    bounds = ""
    if "start" in args or "end" in args:
        bounds = f"[{args.get('start', '')}:{args.get('end', '')}]"
    return (
        f"{output} = torch.tensor({inputs[0]}.shape{bounds}, dtype=torch.int64, "
        f"device={inputs[0]}.device)"
    )


def _convert_expand_semantics(data_shape: tuple[int, ...], target_shape: list[int]) -> list[int]:
    """Convert ONNX expand semantics to PyTorch expand format.

        In ONNX: if target[i]==1 and data[i]!=1, expand keeps original dimension.
        This function converts to PyTorch format using -1 to indicate "keep original".

    :param data_shape: Input data shape.
    :param target_shape: Target shape from constant.



    :return: Converted shape with -1 for dimensions to keep
    """
    converted = []
    data_ndim = len(data_shape)
    target_ndim = len(target_shape)

    for i, t in enumerate(target_shape):
        if i < target_ndim - data_ndim:
            # New dimension from target
            converted.append(int(t))
        else:
            # Existing dimension: check if we should keep original (use -1)
            data_idx = i - (target_ndim - data_ndim)
            if t == 1 and data_shape[data_idx] != 1:
                converted.append(-1)  # Keep original dimension
            else:
                converted.append(int(t))

    return converted


def _handle_expand_constant_shape(
    data: str,
    shape_input: ConstantInfo,
    data_shape: tuple[int | str, ...] | None,
    output: str,
) -> str:
    """Handle expand with constant shape input.

    :param data: Code name for data input.
    :param shape_input: Constant shape input.
    :param data_shape: Data input shape if known, including symbolic dimensions.
    :param output: Output variable name.
    :return: Generated inline expand or dynamic-helper call.
    """
    target_shape: list[int] = shape_input.data.tolist()  # pyright: ignore[reportAssignmentType]
    if not isinstance(target_shape, list):
        target_shape = [target_shape]

    # If we know both shapes with all concrete (integer) dimensions, convert semantics
    if data_shape and all(isinstance(d, int) for d in data_shape):
        # Extract all int elements (we've verified all are int above)
        int_dims = [d for d in data_shape if isinstance(d, int)]
        concrete_shape: tuple[int, ...] = tuple(int_dims)
        converted = _convert_expand_semantics(concrete_shape, target_shape)
        # A static leading batch of 1 is dynamic in the generated module.
        if (
            len(concrete_shape) == len(target_shape)
            and concrete_shape[0] == 1
            and target_shape[0] == 1
        ):
            converted[0] = -1
        return f"{output} = {data}.expand({converted})"

    # Data shape unknown or contains symbolic dims - use dynamic helper
    ctx = _get_ctx()
    ctx.needs_dynamic_expand = True
    return f"{output} = dynamic_expand({data}, {target_shape})"


def _handle_expand_runtime_shape(
    data: str,
    shape_input: AbsentInputInfo | VariableInfo | ParameterInfo | ConstantInfo,
    output: str,
) -> str:
    """Handle expand with runtime shape input.

    :param data: Code name for data input.
    :param shape_input: Runtime shape input.
    :param output: Output variable name.

    :return: Generated code
    """
    ctx = _get_ctx()
    ctx.needs_dynamic_expand = True
    shape_code = _get_input_code_name_selective(shape_input)
    return f"{output} = dynamic_expand({data}, {shape_code})"


def _handle_expand(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle expand operation.

    For constant shapes, use inline ``expand`` with ONNX-to-PyTorch
    semantics conversion. Otherwise, use ``dynamic_expand`` for runtime shapes.

    :param layer: Semantic layer IR.
    :param layer_name_mapping: Mapping from ONNX layer name to clean Python name.
    :return: Generated code line.
    """
    output = layer.outputs[0].code_name

    _require_min_inputs(layer, 2, "Expand")

    # Process data input
    data = _get_input_code_name_selective(layer.inputs[0])
    assert data is not None, "Expand data input must have a code name"
    shape_input = layer.inputs[1]

    # For constant shapes, use optimized constant shape handler
    if isinstance(shape_input, ConstantInfo):
        # Get data shape info if available
        data_input = layer.inputs[0]
        data_shape = None
        if hasattr(data_input, "shape") and data_input.shape:
            data_shape = data_input.shape
        return _handle_expand_constant_shape(data, shape_input, data_shape, output)

    # Runtime shape - use helper
    return _handle_expand_runtime_shape(data, shape_input, output)


def _handle_split(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle split operation.

    ONNX Split uses 'axis', PyTorch uses 'dim'.
    ONNX Split can have multiple outputs that need to be unpacked.
    Uses literals for constant split sizes.

    :param layer: Semantic layer IR.

    :return: Generated code line
    """
    # Process data input (first input)
    data = _get_input_code_name_selective(layer.inputs[0])

    # Get axis argument and convert to dim
    axis_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "axis"), None)
    dim = format_argument(axis_arg.value) if axis_arg else "0"

    # Process split sizes (second input if present)
    split_sizes_code = None
    if len(layer.inputs) >= 2:
        split_input = layer.inputs[1]
        if isinstance(split_input, ConstantInfo):
            # Use literal (don't mark as used)
            split_sizes_code = str(split_input.data.tolist())
        else:
            # Use buffer reference (mark as used)
            split_code = _get_input_code_name_selective(split_input)
            split_sizes_code = f"{split_code}.tolist()"

    # Handle multiple outputs - ONNX Split produces multiple tensors
    if len(layer.outputs) > 1:
        output_names = ", ".join(out.code_name for out in layer.outputs)
        if split_sizes_code:
            return f"{output_names} = {data}.split({split_sizes_code}, dim={dim})"
        return f"{output_names} = {data}.chunk({len(layer.outputs)}, dim={dim})"
    # Single output - return as tuple (rare but possible)
    output = layer.outputs[0].code_name
    if split_sizes_code:
        return f"{output} = {data}.split({split_sizes_code}, dim={dim})"
    # Try num_outputs from attributes; fall back to identity (split into 1).
    num_outputs = next(
        (a.value for a in layer.arguments if a.pytorch_name == "num_outputs"),
        None,
    )
    if num_outputs and num_outputs > 1:
        return f"{output}, = {data}.chunk({num_outputs}, dim={dim})"
    return f"{output} = {data}"


def _handle_scatter_nd(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle ScatterND operation.

    ScatterND requires a helper because PyTorch has no direct equivalent;
    the helper wraps functional ``torch.scatter`` with proper index conversion.

    In vmap mode we only suppress the scatter when the *specific* Slice that
    produced this scatter's data input went out of bounds; we look up that
    producer's validity flag in the forward-gen context. If the data tensor
    didn't come straight from a Slice op, we omit ``valid`` entirely and the
    scatter always runs. This replaces the earlier global accumulator, which
    zeroed every scatter in the model as soon as any one slice was empty.

    :param layer: Semantic layer IR.

    :return: Generated code line
    """
    inputs = _get_input_code_names(layer)
    output = layer.outputs[0].code_name

    ctx = _get_ctx()
    ctx.needs_scatter_nd = True

    if len(inputs) < 3:
        return f"{output} = {inputs[0]}"

    if ctx.vmap_mode:
        valid_var = ctx.slice_valid_var_by_output.get(inputs[0])
        if valid_var is not None:
            return (
                f"{output} = scatter_nd({inputs[0]}, {inputs[1]}, {inputs[2]}, valid={valid_var})"
            )

    return f"{output} = scatter_nd({inputs[0]}, {inputs[1]}, {inputs[2]})"


def _handle_scatter_elements(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Generate replacement-mode ONNX Scatter/ScatterElements.

    ONNX orders inputs as ``data, indices, updates`` while ``torch.scatter``
    takes ``input, dim, index, src``. ONNX also permits valid negative
    indices; normalize only those values so positive and too-negative
    out-of-range indices retain PyTorch's runtime error.

    :param layer: Semantic layer IR.
    :return: Generated code line.
    """
    _require_min_inputs(layer, 3, layer.onnx_op_type)
    inputs = _get_input_code_names(layer)
    output = layer.outputs[0].code_name
    dim_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "dim"), None)
    dim = int(dim_arg.value) if dim_arg is not None else 0
    index = f"torch.where({inputs[1]} < 0, {inputs[1]} + {inputs[0]}.shape[{dim}], {inputs[1]})"
    return f"{output} = torch.scatter({inputs[0]}, {dim}, {index}, {inputs[2]})"


def _handle_reduce(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle reduce operations (torch.sum, torch.mean).

    ONNX uses 'keepdims' but PyTorch uses 'keepdim' (no 's').
    ONNX passes axes as second input, PyTorch uses 'dim' keyword.

    :param layer: Semantic layer IR.

    :return: Generated code line
    """
    inputs = _get_input_code_names(layer)
    output = layer.outputs[0].code_name

    # First input is data, second might be axes (for opset 13+)
    data = inputs[0]
    axes_input = inputs[1] if len(inputs) >= 2 else None

    # Build arguments
    args_parts = [data]

    # Add dim argument - can come from input or from arguments
    if axes_input:
        args_parts.append(f"{axes_input}.tolist()")
    else:
        # Check arguments for axes
        axes_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "axes"), None)
        if axes_arg and axes_arg.value is not None:
            args_parts.append(format_argument(axes_arg.value))
        else:
            # ONNX reduces over every axis when the optional axes input and
            # legacy axes attribute are both absent. PyTorch requires an
            # explicit dim whenever keepdim is passed.
            args_parts.append(f"dim=tuple(range({data}.dim()))")

    # Add keepdim (note: PyTorch uses 'keepdim' not 'keepdims')
    keepdims_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "keepdims"), None)
    if keepdims_arg and keepdims_arg.value is not None:
        args_parts.append(f"keepdim={format_argument(keepdims_arg.value)}")

    args_str = ", ".join(args_parts)
    return f"{output} = {layer.pytorch_type}({args_str})"


def _handle_global_average_pool(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Reduce every ONNX spatial dimension while preserving N and C."""
    _require_min_inputs(layer, 1, layer.onnx_op_type)
    data = _get_input_code_names(layer)[0]
    output = layer.outputs[0].code_name
    return f"{output} = torch.mean({data}, dim=tuple(range(2, {data}.dim())), keepdim=True)"


def _handle_variadic_minmax(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Fold ONNX variadic Min/Max with elementwise broadcasting."""
    _require_min_inputs(layer, 1, layer.onnx_op_type)
    inputs = _get_input_code_names(layer)
    function = "torch.minimum" if layer.onnx_op_type == "Min" else "torch.maximum"
    expression = inputs[0]
    for input_code in inputs[1:]:
        expression = f"{function}({expression}, {input_code})"
    return f"{layer.outputs[0].code_name} = {expression}"


def _handle_linear(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle a Gemm whose B (or C) is a runtime tensor.

    ONNX Gemm computes ``alpha * A' @ B' + beta * C`` where ``A'`` / ``B'``
    are transposed when ``transA`` / ``transB`` is set. The common case
    (``transA=0``, ``alpha=beta=1``) emits ``F.linear`` with ``B`` (or
    ``B^T`` when ``transB=0``) as the ``(out, in)`` weight; anything else
    emits the explicit matmul form.

    :param layer: Semantic layer IR.

    :return: Generated code line
    """
    _require_min_inputs(layer, 2, "Gemm")
    output = layer.outputs[0].code_name
    names = _get_input_code_names(layer)
    data, weight = names[0], names[1]
    bias = names[2] if len(layer.inputs) >= 3 and not _is_absent_input(layer.inputs[2]) else None
    args = {arg.pytorch_name: arg.value for arg in layer.arguments}
    alpha = float(args.get("alpha", 1.0))
    beta = float(args.get("beta", 1.0))
    trans_a = int(args.get("transA", 0))
    trans_b = int(args.get("transB", 0))

    if not trans_a and alpha == 1.0 and (bias is None or beta == 1.0):
        linear_weight = weight if trans_b else f"{weight}.transpose(-2, -1)"
        if bias is not None:
            return f"{output} = F.linear({data}, {linear_weight}, {bias})"
        return f"{output} = F.linear({data}, {linear_weight})"

    lhs = f"{data}.transpose(-2, -1)" if trans_a else data
    rhs = f"{weight}.transpose(-2, -1)" if trans_b else weight
    expression = f"torch.matmul({lhs}, {rhs})"
    if alpha != 1.0:
        expression = f"{alpha!r} * {expression}"
    if bias is not None and beta != 0.0:
        expression += f" + {bias}" if beta == 1.0 else f" + {beta!r} * {bias}"
    return f"{output} = {expression}"


def _get_conv_func_from_ndim(ndim: int) -> str | None:
    """Get conv function name from tensor dimensionality.

    :param ndim: Number of dimensions (3=1d, 4=2d, 5=3d).

    :return: Conv function name or None if invalid
    """
    if ndim == 3:
        return "F.conv1d"
    if ndim == 4:
        return "F.conv2d"
    if ndim == 5:
        return "F.conv3d"
    return None


def _determine_conv_func(layer: SemanticLayerIR) -> str:
    """Determine conv function type from shape information.

    First tries weight shape (most reliable), then data shape.
    Raises error if neither can be determined.

    :param layer: Semantic layer IR.

    :return: Conv function name (F.conv1d, F.conv2d, or F.conv3d)
    """
    # Try weight shape (most reliable)
    weight_input = layer.inputs[1]
    if weight_input.shape:
        conv_func = _get_conv_func_from_ndim(len(weight_input.shape))
        if conv_func:
            return conv_func

    # Try data input shape
    data_input = layer.inputs[0]
    if data_input.shape:
        conv_func = _get_conv_func_from_ndim(len(data_input.shape))
        if conv_func:
            return conv_func

    # Could not determine
    raise ValueError(
        f"Cannot determine conv dimensionality statically for layer {layer.name}. "
        "Missing shape information for both input and weight."
    )


def _handle_conv(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle F.conv operation with static dimension detection.

        Determines whether to use F.conv1d, F.conv2d, or F.conv3d based on shape information.

    :param layer: Semantic layer IR.
    :param layer_name_mapping: Mapping from ONNX layer name to clean Python name.

    :return: Generated code line
    """
    output = layer.outputs[0].code_name

    _require_min_inputs(layer, 2, "Conv")

    # Determine conv function type from shape information
    conv_func = _determine_conv_func(layer)

    # Build arguments
    args_str = _format_args_with_inputs(layer)

    return f"{output} = {conv_func}({args_str})"


def _handle_generic_torch_function(
    layer: SemanticLayerIR, layer_name_mapping: dict[str, str]
) -> str:
    """Handle generic torch.* functions.

    :param layer: Semantic layer IR.

    :return: Generated code line
    """
    output = layer.outputs[0].code_name
    args_str = _format_args_with_inputs(layer)
    return f"{output} = {layer.pytorch_type}({args_str})"


def _handle_generic_method(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Handle generic tensor methods.

    :param layer: Semantic layer IR.

    :return: Generated code line
    """
    inputs = _get_input_code_names(layer)
    output = layer.outputs[0].code_name

    if not inputs:
        raise ValueError(f"Method {layer.pytorch_type} requires at least one input")

    # Extract method name from pytorch_type (e.g., "reshape" from "reshape")
    method_name = layer.pytorch_type

    # Build arguments (excluding first input which is the object)
    remaining_inputs = inputs[1:] if len(inputs) > 1 else []
    args_parts = remaining_inputs.copy()

    # Add keyword arguments
    for arg in layer.arguments:
        if arg.pytorch_name and arg.value is not None:
            formatted_value = format_argument(arg.value)
            args_parts.append(f"{arg.pytorch_name}={formatted_value}")

    args_str = ", ".join(args_parts) if args_parts else ""

    return f"{output} = {inputs[0]}.{method_name}({args_str})"


def _handle_linear_quantization(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Emit QuantizeLinear or DequantizeLinear with an optional zero point."""
    if len(layer.inputs) not in (2, 3):
        raise ValueError(
            f"{layer.onnx_op_type} requires two or three inputs, got {len(layer.inputs)}"
        )
    inputs = [_get_input_code_name_selective(inp) for inp in layer.inputs[:2]]
    if len(layer.inputs) == 3:
        zero_point = layer.inputs[2]
        inputs.append(
            "None" if _is_absent_input(zero_point) else _get_input_code_name_selective(zero_point)
        )
    axis_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "axis"), None)
    if axis_arg is not None:
        inputs.append(f"axis={format_argument(axis_arg.value)}")
    return f"{layer.outputs[0].code_name} = {layer.pytorch_type}({', '.join(inputs)})"


def _handle_bias_gelu(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Emit the two-input Microsoft BiasGelu fusion."""
    if len(layer.inputs) != 2 or len(layer.outputs) != 1:
        raise ValueError("BiasGelu requires exactly two inputs and one output")
    return f"{layer.outputs[0].code_name} = bias_gelu({_format_args_with_inputs(layer)})"


def _normalization_arguments(layer: SemanticLayerIR) -> list[str]:
    """Render common LayerNormalization literal arguments."""
    arguments = []
    for name in ("axis", "epsilon"):
        argument = next((arg for arg in layer.arguments if arg.pytorch_name == name), None)
        if argument is not None:
            arguments.append(f"{name}={format_argument(argument.value)}")
    return arguments


def _handle_layer_normalization(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Emit standard or simplified LayerNormalization search semantics."""
    if len(layer.inputs) not in (2, 3) or len(layer.outputs) != 1:
        raise ValueError(f"{layer.onnx_op_type} requires two or three inputs and one output")
    inputs = [_get_input_code_name_selective(inp) for inp in layer.inputs[:2]]
    if len(layer.inputs) == 3:
        bias = layer.inputs[2]
        inputs.append("None" if _is_absent_input(bias) else _get_input_code_name_selective(bias))
    inputs.extend(_normalization_arguments(layer))
    if layer.onnx_op_type == "SimplifiedLayerNormalization":
        inputs.append("simplified=True")
    return f"{layer.outputs[0].code_name} = layer_normalization({', '.join(inputs)})"


def _handle_skip_layer_normalization(
    layer: SemanticLayerIR, layer_name_mapping: dict[str, str]
) -> str:
    """Emit the Microsoft residual-add plus LayerNormalization fusion."""
    if len(layer.inputs) not in (3, 4) or len(layer.outputs) != 1:
        raise ValueError("SkipLayerNormalization requires three or four inputs and one output")
    data = _get_input_code_name_selective(layer.inputs[0])
    skip = _get_input_code_name_selective(layer.inputs[1])
    inputs = [f"{data} + {skip}", _get_input_code_name_selective(layer.inputs[2])]
    if len(layer.inputs) == 4:
        bias = layer.inputs[3]
        inputs.append("None" if _is_absent_input(bias) else _get_input_code_name_selective(bias))
    inputs.extend(_normalization_arguments(layer))
    return f"{layer.outputs[0].code_name} = layer_normalization({', '.join(inputs)})"


def _handle_reshape(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Generate Reshape code with flatten/squeeze-first-dim optimizations.

    When the target shape is a 2-element constant with ``-1`` as the second
    dimension, emits ``.flatten(1)``. When the first dimension is 1 and the
    input has a leading batch-1 dimension, swaps the flatten dim from 0 to 1
    to avoid squeezing the batch.  Falls back to ``.reshape(new_shape)``.
    """
    output = layer.outputs[0].code_name
    _require_min_inputs(layer, 2, "Reshape")
    data = _get_input_code_name_selective(layer.inputs[0])
    shape_input = layer.inputs[1]
    allowzero = any(arg.pytorch_name == "allowzero" and arg.value for arg in layer.arguments)
    if isinstance(shape_input, ConstantInfo):
        shape_data = shape_input.data
        shape_list: list[int] = shape_data.tolist()
        if not isinstance(shape_list, list):
            shape_list = [shape_list]
        input_info = layer.inputs[0]
        input_shape = input_info.shape if hasattr(input_info, "shape") else None
        # ONNX Reshape with allowzero=0 (the default) treats a target dim of 0 as
        # "copy the input dim at the SAME index" -- NOT a literal zero. Resolve it
        # before emitting a literal .reshape(); mirrors pova's _extract_target_shape.
        # With allowzero=1 a 0 is a literal zero, which torch reshape matches.
        if not allowzero and 0 in shape_list:
            resolved: list[int | None] = []
            for i in range(len(shape_list)):
                dim = input_shape[i] if input_shape is not None and i < len(input_shape) else None
                resolved.append(dim if isinstance(dim, int) and dim >= 0 else None)
            if any(d == 0 and resolved[i] is None for i, d in enumerate(shape_list)):
                # A symbolic copied dim: read it from the runtime tensor.
                dims = [
                    f"{data}.shape[{i}]" if d == 0 else str(d) for i, d in enumerate(shape_list)
                ]
                return f"{output} = {data}.reshape({', '.join(dims)})"
            shape_list = [
                dim if d == 0 and dim is not None else d
                for d, dim in zip(shape_list, resolved, strict=True)
            ]
        if len(shape_list) == 2 and shape_list[1] == -1:
            return f"{output} = {data}.flatten(1)"
        input_has_batch_leading_one = bool(
            input_shape and len(input_shape) >= 1 and input_shape[0] == 1
        )
        if len(shape_list) >= 1 and shape_list[0] == 1 and input_has_batch_leading_one:
            if -1 in shape_list:
                if _can_infer_reshape_statically(input_shape, shape_list):
                    assert input_shape is not None
                    inferred_dim = _compute_inferred_dim(input_shape, shape_list)
                    if inferred_dim is not None:
                        minus_one_idx = shape_list.index(-1)
                        shape_list[minus_one_idx] = inferred_dim
                        shape_list[0] = -1
            else:
                shape_list[0] = -1
        return f"{output} = {data}.reshape{tuple(shape_list)}"
    shape_code = _get_input_code_name_selective(shape_input)
    if allowzero:
        return f"{output} = {data}.reshape([int(x) for x in {shape_code}.tolist()])"
    return (
        f"{output} = {data}.reshape([int(x) if int(x) != 0 else {data}.shape[i] "
        f"for i, x in enumerate({shape_code}.tolist())])"
    )


def _handle_flatten(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Generate the two-dimensional reshape required by ONNX Flatten."""
    _require_min_inputs(layer, 1, "Flatten")
    data = _get_input_code_name_selective(layer.inputs[0])
    output = layer.outputs[0].code_name
    axis_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "axis"), None)
    axis = int(axis_arg.value) if axis_arg is not None else 1
    return (
        f"{output} = {data}.reshape({data}.shape[:{axis}].numel(), {data}.shape[{axis}:].numel())"
    )


def _handle_transpose(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Generate Transpose code, reversing all dimensions when perm is omitted."""
    inputs = _get_input_code_names(layer)
    output = layer.outputs[0].code_name
    perm_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "perm"), None)
    if perm_arg and perm_arg.value is not None:
        perm = format_argument(perm_arg.value)
        return f"{output} = {inputs[0]}.permute({perm})"
    return f"{output} = {inputs[0]}.permute(tuple(range({inputs[0]}.dim() - 1, -1, -1)))"


def _handle_squeeze(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Generate Squeeze code with optional dim argument."""
    inputs = _get_input_code_names(layer)
    output = layer.outputs[0].code_name
    dim_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "dim"), None)
    if dim_arg:
        dim = format_argument(dim_arg.value)
        return f"{output} = {inputs[0]}.squeeze({dim})"
    return f"{output} = {inputs[0]}.squeeze()"


def _handle_unsqueeze(layer: SemanticLayerIR, layer_name_mapping: dict[str, str]) -> str:
    """Generate Unsqueeze code for constant axes or a proven scalar runtime axis."""
    output = layer.outputs[0].code_name
    dim_arg = next((arg for arg in layer.arguments if arg.pytorch_name == "dim"), None)
    data = _get_input_code_name_selective(layer.inputs[0])
    if dim_arg and dim_arg.value is not None:
        axes = dim_arg.value
        axes_count = 1 if isinstance(axes, int) else len(axes)
        output_shape = layer.outputs[0].shape
        input_shape = layer.inputs[0].shape
        if output_shape is not None:
            output_rank = len(output_shape)
        elif input_shape is not None:
            output_rank = len(input_shape) + axes_count
        else:
            raise ValueError("Unsqueeze with constant axes requires a known tensor rank")
        expression = _format_unsqueeze_expression(data, axes, output_rank)
        return f"{output} = {expression}"
    if len(layer.inputs) >= 2:
        axes_input = layer.inputs[1]
        if isinstance(axes_input, ConstantInfo):
            axes = axes_input.data.reshape(-1).tolist()
            output_shape = layer.outputs[0].shape
            input_shape = layer.inputs[0].shape
            if output_shape is not None:
                output_rank = len(output_shape)
            elif input_shape is not None:
                output_rank = len(input_shape) + len(axes)
            else:
                raise ValueError("Unsqueeze with constant axes requires a known tensor rank")
            expression = _format_unsqueeze_expression(data, axes, output_rank)
            return f"{output} = {expression}"
        if axes_input.shape != (1,):
            raise ValueError("Runtime Unsqueeze axes must have exactly one element")
        axes_code = _get_input_code_name_selective(axes_input)
        return f"{output} = {data}.unsqueeze({axes_code}.item())"
    return f"{output} = {data}.unsqueeze(0)"


def register_operation_handlers() -> None:
    """Register all OPERATION handlers."""
    # Tensor methods
    register_handler("flatten", _handle_flatten)
    register_handler("reshape", _handle_reshape)
    register_handler("permute", _handle_transpose)
    register_handler("squeeze", _handle_squeeze)
    register_handler("unsqueeze", _handle_unsqueeze)
    register_handler("shape", _handle_shape)
    register_handler("slice", _handle_slice)
    register_handler("sign", _handle_generic_method)
    register_handler("split", _handle_split)
    register_handler("atan", _handle_generic_method)
    register_handler("cos", _handle_generic_method)
    register_handler("erf", _handle_generic_method)
    register_handler("sin", _handle_generic_method)
    register_handler("floor", _handle_generic_method)
    register_handler("round", _handle_generic_method)
    register_handler("quantize_linear", _handle_linear_quantization)
    register_handler("dequantize_linear", _handle_linear_quantization)
    register_handler("bias_gelu", _handle_bias_gelu)
    register_handler("layer_normalization", _handle_layer_normalization)
    register_handler("skip_layer_normalization", _handle_skip_layer_normalization)
    register_handler("abs", _handle_generic_method)
    register_handler("sqrt", _handle_generic_method)
    register_handler("exp", _handle_generic_method)
    register_handler("log", _handle_generic_method)
    register_handler("reciprocal", _handle_generic_method)
    register_handler("expand", _handle_expand)
    register_handler("cast", _handle_cast)

    # torch.* functions
    register_handler("torch.cat", _handle_concat)
    register_handler("torch.gather", _handle_gather)
    register_handler("torch.argmax", _handle_generic_torch_function)
    register_handler("torch.min", _handle_variadic_minmax)
    register_handler("torch.max", _handle_variadic_minmax)
    register_handler("torch.clamp", _handle_clip)
    register_handler("torch.where", _handle_generic_torch_function)
    register_handler("torch.scatter", _handle_scatter_elements)
    register_handler("torch.full", _handle_constant_of_shape)
    register_handler("torch.arange", _handle_arange)
    register_handler("torch.mean", _handle_reduce)
    register_handler("torch.sum", _handle_reduce)
    register_handler("global_average_pool", _handle_global_average_pool)
    register_handler("scatter_nd", _handle_scatter_nd)

    # F.* functions
    register_handler("F.pad", _handle_pad)
    register_handler("F.conv", _handle_conv)
    register_handler("F.conv_transpose", _handle_generic_torch_function)
    register_handler("F.linear", _handle_linear)
    register_handler("F.interpolate", _handle_generic_torch_function)
